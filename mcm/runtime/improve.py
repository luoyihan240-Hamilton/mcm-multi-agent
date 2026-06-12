"""Improve loop (v0.6.1) — Review → group issues → rewrite flagged sections → re-review.

Terminates when any of:
  1. Reviewer returns APPROVE
  2. Rewrites have no impact (new review has ≥ as many critical+high as the prior)
  3. max_rounds reached
  4. Budget exhausted (BudgetExceeded bubbles up from the LLM caller)

Per round we:
  - Group issues by (section, sub_id)
  - For each flagged section with critical|high issues, call
    rewrite_section(guidance_issues=...) targeted at that section's issues
  - Run stage_review again, persist a new ReviewCard
  - Compare round-over-round: if readiness stops improving for 2 rounds,
    stop early to avoid burning budget on a plateau

Each ReviewCard is appended to state.review_cards so the user can see the
evolution in `mcm status` / `mcm review`.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

from ..agents import reviewer
from ..agents.section_rewrite import SectionRewriteError, rewrite_section
from ..runtime.llm import BudgetExceeded, DeepSeekClient, tracked_caller
from ..runtime.models import (
    PaperState,
    ReviewCard,
    ReviewIssue,
    ReviewSeverity,
    ReviewVerdict,
    SectionName,
)

log = logging.getLogger("mcm.improve")


DEFAULT_MAX_ROUNDS = 3
DEFAULT_TARGET_SEVERITIES: tuple[ReviewSeverity, ...] = (
    ReviewSeverity.CRITICAL,
    ReviewSeverity.HIGH,
)

# Readiness formula weights — mirrored here so code can compute without trusting LLM.
# Must stay in sync with the formula documented in REVIEWER_SYSTEM_PROMPT_*.
_READINESS_WEIGHTS = {
    ReviewSeverity.CRITICAL: 0.30,
    ReviewSeverity.HIGH:     0.10,
    ReviewSeverity.MEDIUM:   0.03,
    ReviewSeverity.LOW:      0.01,
}


def _compute_readiness(card: ReviewCard) -> float:
    """P10: Code-computed readiness — same formula as the reviewer prompt,
    but calculated from the actual issues list rather than trusting the LLM
    to apply it correctly.

    readiness = max(0, 1 - Σ(weight_i × count_i))

    This value replaces estimated_readiness for plateau detection. We do NOT
    overwrite card.estimated_readiness (that's LLM output, keep it for logging),
    but we use our own number for the stopping criterion.
    """
    penalty = sum(
        _READINESS_WEIGHTS.get(issue.severity, 0.0)
        for issue in card.issues
    )
    return max(0.0, 1.0 - penalty)


@dataclass
class RoundSummary:
    round_num: int                        # 1-indexed
    rewrites: list[tuple[SectionName, str]] = field(default_factory=list)
    rewrite_failures: list[str] = field(default_factory=list)
    post_card: ReviewCard | None = None
    cost_delta_usd: float = 0.0

    @property
    def ok(self) -> bool:
        return self.post_card is not None and self.post_card.verdict == ReviewVerdict.APPROVE


@dataclass
class ImproveReport:
    rounds: list[RoundSummary] = field(default_factory=list)
    final_verdict: ReviewVerdict = ReviewVerdict.REVISE
    stopped_reason: str = ""
    initial_readiness: float = 0.0
    final_readiness: float = 0.0

    def summary(self) -> str:
        lines = [
            f"rounds run:        {len(self.rounds)}",
            f"readiness change:  {self.initial_readiness:.2f} → {self.final_readiness:.2f}",
            f"final verdict:     {self.final_verdict.value}",
            f"stopped because:   {self.stopped_reason}",
        ]
        for r in self.rounds:
            rewrite_str = ", ".join(
                f"{s.value}{'/' + sid if sid else ''}" for s, sid in r.rewrites
            ) or "(none)"
            card_str = (
                f"{r.post_card.verdict.value} readiness={r.post_card.estimated_readiness:.2f}"
                if r.post_card is not None
                else "no card"
            )
            lines.append(
                f"  round {r.round_num}: rewrote [{rewrite_str}] "
                f"→ {card_str}, Δ=${r.cost_delta_usd:.3f}"
            )
            for failure in r.rewrite_failures:
                lines.append(f"    ! {failure}")
        return "\n".join(lines)


def _group_actionable_issues(
    issues: list[ReviewIssue],
    *,
    target_severities: tuple[ReviewSeverity, ...],
) -> dict[tuple[SectionName, str], list[ReviewIssue]]:
    """Group issues by target (section, sub_id), filtered to severities the
    loop is allowed to act on.

    Low/medium issues are typically left for human polish; overreacting to them
    wastes budget on rewriting fine text.
    """
    sev_set = set(target_severities)
    out: dict[tuple[SectionName, str], list[ReviewIssue]] = defaultdict(list)
    for iss in issues:
        if iss.severity not in sev_set:
            continue
        out[(iss.section, iss.sub_problem_id)].append(iss)
    return dict(out)


async def improve_loop(
    state: PaperState,
    *,
    client: DeepSeekClient,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    target_severities: tuple[ReviewSeverity, ...] = DEFAULT_TARGET_SEVERITIES,
) -> ImproveReport:
    """Run the REVISE → rewrite → re-review loop.

    Preconditions:
      - state.sections is non-empty (writer stage done)
      - state has a last review card *or* this call will create one first

    Returns an ImproveReport with per-round details. State is saved after
    every rewrite and every re-review so interruptions don't lose progress.
    """
    from ..skills.registry import get_skill

    if not state.sections:
        raise RuntimeError(
            "improve_loop called before writer stage. Run `mcm run "
            "--from write --to write` first."
        )
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")

    skill = get_skill(state.contest or "cumcm")
    reviewer_caller = tracked_caller(client, state.budget, agent_name="reviewer")
    rewrite_caller = tracked_caller(client, state.budget, agent_name="improve_rewrite")

    report = ImproveReport()

    # If we don't have a baseline card, do one review first (doesn't count as a round).
    if not state.review_cards:
        log.info("improve_loop: no existing review — taking baseline")
        baseline = await reviewer.review_paper(
            state, llm=reviewer_caller, language=skill.language,
        )
        state.review_cards.append(baseline)
        state.save()

    current_card = state.review_cards[-1]
    report.initial_readiness = current_card.estimated_readiness
    report.final_readiness = current_card.estimated_readiness
    report.final_verdict = current_card.verdict

    if current_card.verdict == ReviewVerdict.APPROVE:
        report.stopped_reason = "already approved — no rewrites needed"
        return report

    prev_critical_plus_high = sum(
        1 for i in current_card.issues
        if i.severity in {ReviewSeverity.CRITICAL, ReviewSeverity.HIGH}
    )
    # P10: initialize code-computed readiness for dual-signal plateau check
    prev_readiness = _compute_readiness(current_card)

    try:
        for round_num in range(1, max_rounds + 1):
            log.info(
                "improve_loop: round %d/%d (verdict=%s, readiness=%.2f)",
                round_num, max_rounds,
                current_card.verdict.value, current_card.estimated_readiness,
            )
            cost_before = state.budget.consumed_usd
            round_summary = RoundSummary(round_num=round_num)

            groups = _group_actionable_issues(
                current_card.issues, target_severities=target_severities,
            )
            if not groups:
                report.stopped_reason = (
                    "no actionable issues in current card (review returned REVISE "
                    "but with no critical/high items)"
                )
                round_summary.cost_delta_usd = state.budget.consumed_usd - cost_before
                report.rounds.append(round_summary)
                break

            for (section, sub_id), issues in groups.items():
                try:
                    await rewrite_section(
                        state, section,
                        llm=rewrite_caller,
                        sub_problem_id=sub_id,
                        guidance_issues=issues,
                    )
                    round_summary.rewrites.append((section, sub_id))
                    log.info(
                        "improve_loop: rewrote %s%s (addressing %d issues)",
                        section.value,
                        f"/{sub_id}" if sub_id else "",
                        len(issues),
                    )
                except SectionRewriteError as e:
                    # Don't abort whole loop; record and move on.
                    msg = f"{section.value}{'/' + sub_id if sub_id else ''}: {e}"
                    round_summary.rewrite_failures.append(msg)
                    log.warning("improve_loop: skipping %s", msg)
            state.save()

            # Re-review
            new_card = await reviewer.review_paper(
                state, llm=reviewer_caller, language=skill.language,
            )
            state.review_cards.append(new_card)
            state.save()

            round_summary.post_card = new_card
            round_summary.cost_delta_usd = state.budget.consumed_usd - cost_before
            report.rounds.append(round_summary)

            report.final_verdict = new_card.verdict
            report.final_readiness = new_card.estimated_readiness

            if new_card.verdict == ReviewVerdict.APPROVE:
                report.stopped_reason = f"reviewer approved at round {round_num}"
                log.info("improve_loop: APPROVED at round %d", round_num)
                return report

            # P10: Plateau check — dual signal: code-computed readiness + count.
            # Old: stopped if count didn't drop (single signal, easily gamed).
            # New: stopped only if BOTH signals show no progress.
            #   - count stayed the same or rose  (severity not improved)
            #   - code-computed readiness didn't improve by at least 0.02
            # If either signal shows progress, allow the loop to continue.
            new_critical_plus_high = sum(
                1 for i in new_card.issues
                if i.severity in {ReviewSeverity.CRITICAL, ReviewSeverity.HIGH}
            )
            new_readiness = _compute_readiness(new_card)
            count_no_progress    = new_critical_plus_high >= prev_critical_plus_high
            readiness_no_progress = new_readiness < prev_readiness + 0.02

            if count_no_progress and readiness_no_progress:
                report.stopped_reason = (
                    f"no progress: crit+high {prev_critical_plus_high}→{new_critical_plus_high}, "
                    f"readiness(code) {prev_readiness:.3f}→{new_readiness:.3f}"
                )
                log.info("improve_loop: plateau detected at round %d", round_num)
                return report

            prev_critical_plus_high = new_critical_plus_high
            prev_readiness = new_readiness
            current_card = new_card

        report.stopped_reason = f"reached max_rounds={max_rounds}"
    except BudgetExceeded as e:
        report.stopped_reason = f"budget exceeded: {e}"
        log.warning("improve_loop: %s", report.stopped_reason)
        # Don't re-raise — partial progress is still useful. State is saved.

    return report
