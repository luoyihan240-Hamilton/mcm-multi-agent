"""Improve loop (v0.6.1) tests — convergence, plateau, max-rounds, guidance.

All tests stub the LLM caller so we can deterministically drive the review
→ rewrite → re-review cycle.

Reviewer and Writer calls are distinguished by the system prompt content:
  - Reviewer prompt contains "critical/high/medium/low" (case-insensitive)
  - Writer prompts contain "目标字数" or "Target length"
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mcm.runtime.improve import (
    DEFAULT_MAX_ROUNDS,
    ImproveReport,
    _group_actionable_issues,
    improve_loop,
)
from mcm.runtime.llm import DeepSeekClient
from mcm.runtime.models import (
    Assumption,
    Budget,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    PaperState,
    ProblemSpec,
    ReviewCard,
    ReviewIssue,
    ReviewSeverity,
    ReviewVerdict,
    SectionDraft,
    SectionName,
    SubProblem,
    Symbol,
)


# ============================================================================
# Stub client — dispatches by prompt content type
# ============================================================================


def _is_reviewer_prompt(messages: list[dict[str, Any]]) -> bool:
    system = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")
    return "critical/high/medium/low" in system.lower()


class _ScriptedClient(DeepSeekClient):
    """Feeds canned review responses in order; all Writer calls return a generic draft."""

    def __init__(self, review_responses: list[str], writer_body: str = "已修订内容。" * 30) -> None:
        self.api_key = "stub"
        self.base_url = "https://stub.invalid"
        self.timeout = 5.0
        self._reviews = list(review_responses)
        self._writer_body = writer_body
        self.review_calls = 0
        self.writer_calls = 0
        self.last_writer_prompt = ""

    async def complete(self, req: LLMRequest) -> LLMResponse:  # type: ignore[override]
        if _is_reviewer_prompt(req.messages):
            if not self._reviews:
                raise AssertionError("Test ran out of scripted review responses")
            body = self._reviews.pop(0)
            self.review_calls += 1
        else:
            self.writer_calls += 1
            self.last_writer_prompt = next(
                (m.get("content", "") for m in req.messages if m.get("role") == "user"), "",
            )
            body = json.dumps({
                "markdown": self._writer_body,
                "word_count": len(self._writer_body),
                "figures_used": [],
                "tables_used": [],
            }, ensure_ascii=False)
        return LLMResponse(
            content=body, model="deepseek-chat",
            input_tokens=max(1, sum(len(m.get("content", "")) for m in req.messages) // 4),
            output_tokens=max(1, len(body) // 4),
            cost_usd=0.0001, duration_sec=0.0,
        )


# ============================================================================
# Fixtures
# ============================================================================


def _card_json(
    *,
    verdict: str,
    readiness: float = 0.5,
    issues: list[dict[str, Any]] | None = None,
    comment: str = "stub",
) -> str:
    return json.dumps({
        "verdict": verdict,
        "overall_comment": comment,
        "estimated_readiness": readiness,
        "issues": issues or [],
    }, ensure_ascii=False)


def _state_with_draft(tmp: Path) -> PaperState:
    """Baseline state: problem + model + minimal drafts for every required section."""
    state = PaperState(
        paper_slug="improve-t",
        workspace=str(tmp),
        budget=Budget(paper_slug="improve-t", budget_limit_usd=5.0),
        problem=ProblemSpec(
            title="t", background="bg",
            sub_problems=[SubProblem(id="Q1", statement="opt", problem_types=[])],
        ),
    )
    state.models = [ModelSpec(
        sub_problem_id="Q1", candidates=[], chosen="LP",
        rationale="", objective_latex="", constraints_latex=[],
        formulation_explanation="",
    )]
    state.assumptions = [Assumption(id="A1", statement="indep", justification="x")]
    state.symbols = [Symbol(symbol="x_i", meaning="decision", unit="")]
    state.sections = [
        SectionDraft(section=SectionName.ABSTRACT, markdown="摘要原稿" * 40,
                     word_count=160, generated_by="seed"),
        SectionDraft(section=SectionName.PROBLEM_RESTATE, markdown="重述原稿" * 40,
                     word_count=160, generated_by="seed"),
        SectionDraft(section=SectionName.MODEL_BUILD, sub_problem_id="Q1",
                     markdown="建模原稿" * 40, word_count=160, generated_by="seed"),
    ]
    return state


# ============================================================================
# Convergence: APPROVE ends the loop
# ============================================================================


@pytest.mark.asyncio
async def test_improve_stops_when_reviewer_approves(tmp_workspace: Path) -> None:
    state = _state_with_draft(tmp_workspace)
    # Baseline review (no prior card) → REVISE with critical issue on abstract
    # After one rewrite → APPROVE
    client = _ScriptedClient([
        _card_json(verdict="revise", readiness=0.5, issues=[
            {"severity": "critical", "section": "abstract",
             "issue": "vague", "suggestion": "be specific"},
        ]),
        _card_json(verdict="approve", readiness=0.85),
    ])

    report = await improve_loop(state, client=client, max_rounds=5)

    assert report.final_verdict == ReviewVerdict.APPROVE
    assert "approved" in report.stopped_reason.lower()
    assert len(report.rounds) == 1
    assert report.rounds[0].rewrites == [(SectionName.ABSTRACT, "")]
    assert report.initial_readiness == 0.5
    assert report.final_readiness == 0.85
    # state accumulated two cards: baseline + round 1
    assert len(state.review_cards) == 2


# ============================================================================
# No-op: already APPROVE
# ============================================================================


@pytest.mark.asyncio
async def test_improve_noop_when_last_card_already_approve(tmp_workspace: Path) -> None:
    state = _state_with_draft(tmp_workspace)
    state.review_cards.append(ReviewCard(
        run_id="rv_existing",
        verdict=ReviewVerdict.APPROVE,
        overall_comment="already good",
        issues=[],
        estimated_readiness=0.9,
    ))
    # No canned review responses — loop must not call reviewer/writer at all
    client = _ScriptedClient(review_responses=[])

    report = await improve_loop(state, client=client, max_rounds=3)

    assert report.rounds == []
    assert client.review_calls == 0
    assert client.writer_calls == 0
    assert "already approved" in report.stopped_reason.lower()


# ============================================================================
# Plateau: no progress → stop early
# ============================================================================


@pytest.mark.asyncio
async def test_improve_stops_on_plateau(tmp_workspace: Path) -> None:
    """If crit+high count doesn't drop after a rewrite, stop the loop — the
    rewrite wasn't actually fixing anything."""
    state = _state_with_draft(tmp_workspace)
    # Start with 1 critical on abstract; after rewrite, still 1 critical on abstract
    critical_issue = [{
        "severity": "critical", "section": "abstract",
        "issue": "still vague", "suggestion": "actually fix it",
    }]
    client = _ScriptedClient([
        _card_json(verdict="revise", readiness=0.5, issues=critical_issue),
        _card_json(verdict="revise", readiness=0.5, issues=critical_issue),
    ])

    report = await improve_loop(state, client=client, max_rounds=5)

    assert report.final_verdict == ReviewVerdict.REVISE
    assert "no progress" in report.stopped_reason
    # Stopped after exactly 1 round (didn't waste round 2)
    assert len(report.rounds) == 1


# ============================================================================
# Max rounds
# ============================================================================


@pytest.mark.asyncio
async def test_improve_respects_max_rounds(tmp_workspace: Path) -> None:
    """If progress keeps happening but no APPROVE, stop at max_rounds."""
    state = _state_with_draft(tmp_workspace)
    # Each round strictly reduces crit+high (2 → 1 → 0-on-revise-verdict)
    # Final card has 0 crit/high but verdict stays REVISE (medium-only issues)
    client = _ScriptedClient([
        _card_json(verdict="revise", readiness=0.3, issues=[
            {"severity": "critical", "section": "abstract", "issue": "c", "suggestion": "s"},
            {"severity": "high", "section": "problem_restate", "issue": "h", "suggestion": "s"},
        ]),
        _card_json(verdict="revise", readiness=0.5, issues=[
            {"severity": "high", "section": "abstract", "issue": "h2", "suggestion": "s"},
        ]),
        _card_json(verdict="revise", readiness=0.7, issues=[
            {"severity": "medium", "section": "abstract", "issue": "m", "suggestion": "s"},
        ]),
    ])

    report = await improve_loop(state, client=client, max_rounds=2)

    assert len(report.rounds) == 2
    assert "no actionable issues" in report.stopped_reason or \
           "max_rounds" in report.stopped_reason
    # readiness climbed monotonically
    assert report.initial_readiness < report.final_readiness


# ============================================================================
# Guidance actually reaches the writer prompt
# ============================================================================


@pytest.mark.asyncio
async def test_guidance_text_appears_in_writer_prompt(tmp_workspace: Path) -> None:
    """Regression: the rewrite must feed concrete reviewer guidance into the
    Writer. Otherwise rewrites regenerate blind and don't converge."""
    state = _state_with_draft(tmp_workspace)
    client = _ScriptedClient([
        _card_json(verdict="revise", readiness=0.5, issues=[
            {
                "severity": "critical",
                "section": "abstract",
                "quote": "vague claim",
                "issue": "The claim about results is vague.",
                "suggestion": "State the numerical outcome explicitly.",
            },
        ]),
        _card_json(verdict="approve", readiness=0.9),
    ])

    await improve_loop(state, client=client, max_rounds=3)

    # The last writer prompt (the one for the rewrite) should carry guidance markers
    prompt = client.last_writer_prompt
    assert "重写指引" in prompt or "Rewrite guidance" in prompt
    assert "The claim about results is vague" in prompt
    assert "State the numerical outcome explicitly" in prompt


# ============================================================================
# Issue grouping — filter + bucketing
# ============================================================================


def test_group_actionable_issues_filters_low_severity() -> None:
    issues = [
        ReviewIssue(severity=ReviewSeverity.CRITICAL, section=SectionName.ABSTRACT,
                    issue="a", suggestion=""),
        ReviewIssue(severity=ReviewSeverity.LOW, section=SectionName.ABSTRACT,
                    issue="b", suggestion=""),
        ReviewIssue(severity=ReviewSeverity.HIGH, section=SectionName.MODEL_BUILD,
                    sub_problem_id="Q1", issue="c", suggestion=""),
        ReviewIssue(severity=ReviewSeverity.MEDIUM, section=SectionName.MODEL_SOLVE,
                    sub_problem_id="Q1", issue="d", suggestion=""),
    ]
    grouped = _group_actionable_issues(
        issues,
        target_severities=(ReviewSeverity.CRITICAL, ReviewSeverity.HIGH),
    )
    assert set(grouped.keys()) == {
        (SectionName.ABSTRACT, ""),
        (SectionName.MODEL_BUILD, "Q1"),
    }
    # Only the critical made it into the abstract bucket
    assert len(grouped[(SectionName.ABSTRACT, "")]) == 1
    assert grouped[(SectionName.ABSTRACT, "")][0].severity == ReviewSeverity.CRITICAL


def test_group_actionable_issues_respects_custom_severities() -> None:
    issues = [
        ReviewIssue(severity=ReviewSeverity.MEDIUM, section=SectionName.ABSTRACT,
                    issue="a", suggestion=""),
    ]
    grouped = _group_actionable_issues(
        issues, target_severities=(ReviewSeverity.MEDIUM,),
    )
    assert (SectionName.ABSTRACT, "") in grouped


# ============================================================================
# Error tolerance: rewrite of one section fails, others still run
# ============================================================================


@pytest.mark.asyncio
async def test_failed_rewrite_does_not_abort_loop(tmp_workspace: Path) -> None:
    """Regression: if one section's rewrite fails (e.g. references an undrafted
    section), the loop must record the failure and continue with the rest."""
    state = _state_with_draft(tmp_workspace)
    # Issue targets VALIDATION, which is NOT in seeded sections → rewrite fails
    client = _ScriptedClient([
        _card_json(verdict="revise", readiness=0.5, issues=[
            {"severity": "critical", "section": "validation",
             "issue": "missing", "suggestion": "add it"},
            {"severity": "critical", "section": "abstract",
             "issue": "vague", "suggestion": "fix"},
        ]),
        _card_json(verdict="approve", readiness=0.85),
    ])

    report = await improve_loop(state, client=client, max_rounds=3)

    # The validation rewrite should be recorded as a failure, not explode
    assert len(report.rounds) >= 1
    first = report.rounds[0]
    assert any("validation" in f.lower() for f in first.rewrite_failures)
    # The abstract rewrite should have happened
    assert (SectionName.ABSTRACT, "") in first.rewrites


# ============================================================================
# Precondition checks
# ============================================================================


@pytest.mark.asyncio
async def test_improve_loop_rejects_empty_state(tmp_workspace: Path) -> None:
    state = PaperState(
        paper_slug="empty", workspace=str(tmp_workspace),
        budget=Budget(paper_slug="empty", budget_limit_usd=5.0),
    )
    client = _ScriptedClient([])

    with pytest.raises(RuntimeError, match="writer stage"):
        await improve_loop(state, client=client, max_rounds=3)


@pytest.mark.asyncio
async def test_improve_loop_rejects_zero_rounds(tmp_workspace: Path) -> None:
    state = _state_with_draft(tmp_workspace)
    client = _ScriptedClient([])

    with pytest.raises(ValueError, match="max_rounds"):
        await improve_loop(state, client=client, max_rounds=0)


def test_default_max_rounds_is_small() -> None:
    """Sanity: the default cannot be absurd (would destroy budgets by surprise)."""
    assert 1 <= DEFAULT_MAX_ROUNDS <= 5


# ============================================================================
# P10: _compute_readiness + dual-signal plateau
# ============================================================================

from mcm.runtime.improve import _compute_readiness, _READINESS_WEIGHTS  # noqa: E402


class TestComputeReadiness:

    def _card(self, issues: list[tuple[ReviewSeverity, SectionName]]) -> ReviewCard:
        return ReviewCard(
            run_id="r",
            verdict=ReviewVerdict.REVISE,
            overall_comment="",
            estimated_readiness=0.5,   # LLM value — intentionally different from code-computed
            issues=[
                ReviewIssue(severity=sev, section=sec, issue="x", suggestion="")
                for sev, sec in issues
            ],
        )

    def test_no_issues_gives_readiness_one(self) -> None:
        card = self._card([])
        assert abs(_compute_readiness(card) - 1.0) < 1e-9

    def test_single_critical_gives_correct_readiness(self) -> None:
        card = self._card([(ReviewSeverity.CRITICAL, SectionName.ABSTRACT)])
        expected = max(0.0, 1.0 - 0.30)
        assert abs(_compute_readiness(card) - expected) < 1e-9

    def test_mixed_issues_sum_correctly(self) -> None:
        card = self._card([
            (ReviewSeverity.CRITICAL, SectionName.ABSTRACT),
            (ReviewSeverity.HIGH,     SectionName.MODEL_SOLVE),
            (ReviewSeverity.MEDIUM,   SectionName.VALIDATION),
            (ReviewSeverity.LOW,      SectionName.ABSTRACT),
        ])
        expected = max(0.0, 1.0 - (0.30 + 0.10 + 0.03 + 0.01))
        assert abs(_compute_readiness(card) - expected) < 1e-9

    def test_many_issues_floors_at_zero(self) -> None:
        """10 criticals → penalty = 3.0 → readiness = max(0, -2.0) = 0."""
        card = self._card(
            [(ReviewSeverity.CRITICAL, SectionName.ABSTRACT)] * 10
        )
        assert _compute_readiness(card) == 0.0

    def test_readiness_weights_cover_all_severities(self) -> None:
        """All four severity levels must have a weight defined."""
        for sev in ReviewSeverity:
            assert sev in _READINESS_WEIGHTS, f"Missing weight for {sev}"

    def test_code_readiness_independent_of_llm_value(self) -> None:
        """LLM's estimated_readiness field doesn't affect _compute_readiness."""
        card = self._card([(ReviewSeverity.HIGH, SectionName.MODEL_SOLVE)])
        card2 = ReviewCard(
            run_id="r2", verdict=ReviewVerdict.REVISE, overall_comment="",
            estimated_readiness=0.99,   # LLM says it's great
            issues=[ReviewIssue(severity=ReviewSeverity.HIGH,
                                section=SectionName.MODEL_SOLVE,
                                issue="x", suggestion="")],
        )
        assert abs(_compute_readiness(card) - _compute_readiness(card2)) < 1e-9


@pytest.mark.asyncio
async def test_improve_loop_continues_when_count_same_but_readiness_improves(
    tmp_workspace: Path,
) -> None:
    """P10 dual-signal: count stays the same but readiness improves → loop continues.

    Scenario:
      Round 0 baseline: 2 critical  → count=2, readiness_code = 0.40
      Round 1 result:   2 high      → count=2 (same!), readiness_code = 0.80 (improved!)
      Old behaviour: would have stopped (count didn't drop).
      New behaviour: continues (readiness improved by > 0.02).
    """
    def _review(issues_json: list[dict]) -> str:
        return json.dumps({
            "verdict": "revise",
            "overall_comment": "needs work",
            "estimated_readiness": 0.5,
            "issues": issues_json,
        })

    baseline_issues = [
        {"severity": "critical", "section": "abstract",    "issue": "A", "suggestion": ""},
        {"severity": "critical", "section": "model_solve", "issue": "B", "suggestion": "",
         "sub_problem_id": "Q1"},
    ]
    round1_issues = [
        {"severity": "high",     "section": "abstract",    "issue": "C", "suggestion": ""},
        {"severity": "high",     "section": "model_solve", "issue": "D", "suggestion": "",
         "sub_problem_id": "Q1"},
    ]
    # extra review if loop continues past round 1 → approve
    round2_issues: list[dict] = []

    state = _state_with_draft(tmp_workspace)
    # Pre-load baseline review card (2 criticals)
    state.review_cards.append(ReviewCard(
        run_id="baseline",
        verdict=ReviewVerdict.REVISE,
        overall_comment="baseline",
        estimated_readiness=0.4,
        issues=[
            ReviewIssue(severity=ReviewSeverity.CRITICAL, section=SectionName.ABSTRACT,
                        issue="A", suggestion=""),
            ReviewIssue(severity=ReviewSeverity.CRITICAL, section=SectionName.MODEL_SOLVE,
                        issue="B", suggestion="", sub_problem_id="Q1"),
        ],
    ))

    client = _ScriptedClient([
        _review(round1_issues),    # round 1 review result
        json.dumps({               # round 2 review → approve
            "verdict": "approve",
            "overall_comment": "done",
            "estimated_readiness": 0.95,
            "issues": round2_issues,
        }),
    ])
    report = await improve_loop(state, client=client, max_rounds=3)

    # Should NOT have stopped at round 1 plateau (count same but readiness improved)
    assert report.final_verdict == ReviewVerdict.APPROVE or len(report.rounds) > 1, (
        f"Loop stopped too early: {report.stopped_reason}"
    )
    assert "no progress" not in report.stopped_reason


@pytest.mark.asyncio
async def test_improve_loop_stops_when_both_signals_flat(
    tmp_workspace: Path,
) -> None:
    """P10 dual-signal: count same AND readiness doesn't improve → stop.

    Scenario:
      Baseline: 2 high  → count=2, readiness_code=0.80
      Round 1:  2 high  → count=2, readiness_code=0.80 (no change)
      Should stop: both signals flat.
    """
    def _review_with_two_highs() -> str:
        return json.dumps({
            "verdict": "revise",
            "overall_comment": "still issues",
            "estimated_readiness": 0.80,
            "issues": [
                {"severity": "high", "section": "abstract", "issue": "X", "suggestion": ""},
                {"severity": "high", "section": "model_solve", "issue": "Y",
                 "suggestion": "", "sub_problem_id": "Q1"},
            ],
        })

    state = _state_with_draft(tmp_workspace)
    state.review_cards.append(ReviewCard(
        run_id="base",
        verdict=ReviewVerdict.REVISE,
        overall_comment="",
        estimated_readiness=0.80,
        issues=[
            ReviewIssue(severity=ReviewSeverity.HIGH, section=SectionName.ABSTRACT,
                        issue="X", suggestion=""),
            ReviewIssue(severity=ReviewSeverity.HIGH, section=SectionName.MODEL_SOLVE,
                        issue="Y", suggestion="", sub_problem_id="Q1"),
        ],
    ))
    client = _ScriptedClient([_review_with_two_highs()])
    report = await improve_loop(state, client=client, max_rounds=3)

    assert "no progress" in report.stopped_reason
    assert len(report.rounds) == 1
