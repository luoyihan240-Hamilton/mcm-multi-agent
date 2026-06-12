"""Reviewer agent (v0.4) — per-section critique with severity tags.

The Reviewer reads the finished paper and produces a structured ReviewCard:
  - Per-issue: severity (CRITICAL/HIGH/MEDIUM/LOW), section, quote, issue, suggestion
  - Overall: verdict (APPROVE/REVISE/REJECT), comment, readiness score

CRITICAL / HIGH issues can optionally gate the render step — like a contest
judge's pre-check. In v0.4 the gate is opt-in via `--review-gate`: default
behaviour keeps the existing quality guard (content-thinness only), and the
user can upgrade to a stricter critique-driven gate.

Design notes:
  - One LLM call — cheap, and per-section calls would lose cross-section
    coherence checks (abstract vs conclusion, etc.)
  - Uses 'pro' tier (reviewing benefits from reasoning)
  - Language follows Skill (zh for CUMCM/Tongjian, en for Meisai)
  - Output is JSON; malformed JSON falls back to a REVISE with a single
    "could not parse reviewer output" issue so the pipeline keeps state clean.
"""

from __future__ import annotations

import uuid
from typing import Any

from ..runtime.llm import LLMCaller, extract_json
from ..runtime.models import (
    LLMRequest,
    PaperState,
    ReviewCard,
    ReviewIssue,
    ReviewSeverity,
    ReviewVerdict,
    SectionName,
)


REVIEWER_SYSTEM_PROMPT_ZH = """你是国赛论文的评委 / 导师级评审。逐节批改 MCM 论文草稿,给出 critical/high/medium/low 四级问题清单。

输出必须是 JSON,结构如下:
{
  "verdict": "approve" | "revise" | "reject",
  "overall_comment": "2-4 句总评",
  "estimated_readiness": 0.0-1.0,
  "issues": [
    {
      "severity": "critical" | "high" | "medium" | "low",
      "section": "abstract" / "problem_restate" / ... (用 SectionName 字符串值),
      "sub_problem_id": "Q1" 或空字符串,
      "quote": "原文摘录(15-40 字,可为空)",
      "issue": "问题描述",
      "suggestion": "具体修改建议"
    }, ...
  ]
}

评审原则:
- critical: 事实性错误 / 数据造假 / 方法性漏洞 / 结构必需项缺失
- high: 建模或论述重要缺陷,会显著丢分
- medium: 表达不严谨 / 章节失衡
- low: 行文可优化,非决定性
verdict 给 reject 仅当存在 critical 且无法补救时。
readiness = 1 - (critical × 0.3 + high × 0.1 + medium × 0.03 + low × 0.01),最低 0。
"""


REVIEWER_SYSTEM_PROMPT_EN = """You are a judging-level reviewer for an MCM/ICM paper. Critique the draft section by section with a four-tier severity list (critical/high/medium/low).

Output strictly JSON:
{
  "verdict": "approve" | "revise" | "reject",
  "overall_comment": "2-4 sentence summary",
  "estimated_readiness": 0.0-1.0,
  "issues": [
    {
      "severity": "critical" | "high" | "medium" | "low",
      "section": "abstract" / "problem_restate" / ... (SectionName string value),
      "sub_problem_id": "Q1" or empty string,
      "quote": "15-30 word excerpt (optional)",
      "issue": "what's wrong",
      "suggestion": "how to fix"
    }, ...
  ]
}

Severity rules:
- critical: factual error / fabricated data / methodological hole / required structural piece missing
- high: important modeling or exposition flaw likely to cost significant points
- medium: stylistic imprecision / unbalanced sectioning
- low: polish; not decisive
Give 'reject' only when there is a critical issue that cannot be patched.
readiness = 1 - (critical × 0.3 + high × 0.1 + medium × 0.03 + low × 0.01), floored at 0.
"""


# P10: per-section-type truncation budgets (in chars).
# MODEL_SOLVE/MODEL_BUILD contain the core numerical results — give them more room.
# Abstract/Restate are short by design — 1500 is already generous.
_SECTION_TRUNCATION_BUDGET: dict[SectionName, int] = {
    SectionName.MODEL_SOLVE:   3000,
    SectionName.MODEL_BUILD:   3000,
    SectionName.VALIDATION:    2500,
    SectionName.SENSITIVITY:   2000,
    SectionName.ABSTRACT:      1500,
}
_SECTION_TRUNCATION_DEFAULT = 1500


def _build_paper_snapshot(state: PaperState) -> str:
    """Assemble a compact view the Reviewer can consume.

    P10 changes:
    - Truncation budgets are per-section-type (MODEL_SOLVE/MODEL_BUILD get 3000).
    - structured_metrics from coder_outcomes are appended as a
      '## Authoritative computed values' block so the reviewer can do
      number-consistency checks against the paper text.
    """
    parts: list[str] = []
    if state.problem is not None:
        parts.append(f"# Problem / 赛题\n{state.problem.title}")
        if state.problem.background:
            parts.append(f"Background: {state.problem.background[:1000]}")
        parts.append(
            "Sub-problems:\n"
            + "\n".join(
                f"  {s.id}: {s.statement[:200]}" for s in state.problem.sub_problems
            )
        )
    for d in state.sections:
        tag = f"{d.section.value}" + (f"/{d.sub_problem_id}" if d.sub_problem_id else "")
        body = (d.markdown or "").strip()
        budget = _SECTION_TRUNCATION_BUDGET.get(d.section, _SECTION_TRUNCATION_DEFAULT)
        if len(body) > budget:
            half = budget // 2
            body = body[:half] + "\n... [truncated] ...\n" + body[-half:]
        parts.append(f"## Section {tag}\n{body}")

    if state.figures:
        parts.append(
            "## Figures in state\n"
            + "\n".join(f"  - {f.figure_id}: {f.caption}" for f in state.figures[:20])
        )
    if state.tables:
        parts.append(
            "## Tables in state\n"
            + "\n".join(f"  - {t.table_id}: {t.caption}" for t in state.tables[:20])
        )

    # P10: inject structured_metrics so the reviewer can verify number consistency.
    sm_lines: list[str] = []
    for sub_id, outcomes in state.coder_outcomes.items():
        for o in outcomes:
            sm: dict | None = o.get("structured_metrics")
            if not sm or sm.get("_error"):
                continue
            task_type = sm.get("task_type", "other")
            purpose = o.get("task_purpose", "")[:50]
            fields: list[str] = []
            for key in ("ratio_adj", "ratio_base", "valid_panels",
                        "f_improvement_pct", "x_opt_max_abs", "bounds_violations",
                        "p_value", "p_hat", "rmse", "r2",
                        "sol_min", "sol_max"):
                v = sm.get(key)
                if v is not None:
                    fields.append(f"{key}={v}")
            if fields:
                sm_lines.append(f"  [{sub_id}/{task_type}] {purpose}: " + ", ".join(fields))

    if sm_lines:
        parts.append(
            "## Authoritative computed values (from kernel — use for number consistency check)\n"
            + "\n".join(sm_lines)
        )

    return "\n\n".join(parts)


def _coerce_severity(raw: Any) -> ReviewSeverity:
    if isinstance(raw, str):
        try:
            return ReviewSeverity(raw.lower().strip())
        except ValueError:
            pass
    return ReviewSeverity.MEDIUM


def _coerce_verdict(raw: Any) -> ReviewVerdict:
    if isinstance(raw, str):
        try:
            return ReviewVerdict(raw.lower().strip())
        except ValueError:
            pass
    return ReviewVerdict.REVISE


def _coerce_section(raw: Any) -> SectionName | None:
    if isinstance(raw, str):
        try:
            return SectionName(raw.lower().strip())
        except ValueError:
            return None
    return None


def _coerce_issues(raw: Any) -> list[ReviewIssue]:
    out: list[ReviewIssue] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        sec = _coerce_section(item.get("section"))
        if sec is None:
            continue
        out.append(ReviewIssue(
            severity=_coerce_severity(item.get("severity")),
            section=sec,
            sub_problem_id=str(item.get("sub_problem_id") or ""),
            quote=str(item.get("quote") or "")[:200],
            issue=str(item.get("issue") or ""),
            suggestion=str(item.get("suggestion") or ""),
        ))
    return out


async def review_paper(
    state: PaperState,
    *,
    llm: LLMCaller,
    language: str = "zh",
) -> ReviewCard:
    """Run the Reviewer once. Returns a ReviewCard; appending to state is the
    caller's job (orchestrator does this in stage_review)."""
    if not state.sections:
        # Nothing to review — return a trivial REJECT so the caller knows.
        return ReviewCard(
            run_id=f"rv_{uuid.uuid4().hex[:8]}",
            verdict=ReviewVerdict.REJECT,
            overall_comment=(
                "No sections present — run stage_write before reviewing."
                if language == "en"
                else "论文尚未包含任何章节 — 请先跑写作阶段。"
            ),
            issues=[],
            estimated_readiness=0.0,
        )

    snapshot = _build_paper_snapshot(state)
    sys_prompt = (
        REVIEWER_SYSTEM_PROMPT_EN if language == "en" else REVIEWER_SYSTEM_PROMPT_ZH
    )

    req = LLMRequest(
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": snapshot},
        ],
        model="pro",
        temperature=0.2,
        max_tokens=5000,
        response_format="json_object",
    )
    resp = await llm(req)

    try:
        parsed = extract_json(resp.content)
    except ValueError:
        # Graceful degradation: produce a REVISE card so pipeline state stays clean
        return ReviewCard(
            run_id=f"rv_{uuid.uuid4().hex[:8]}",
            verdict=ReviewVerdict.REVISE,
            overall_comment=(
                "Reviewer output could not be parsed as JSON. Treat as REVISE."
                if language == "en"
                else "评审输出无法解析为 JSON,按 REVISE 处理。"
            ),
            issues=[],
            estimated_readiness=0.3,
            model_used=resp.model,
        )

    issues = _coerce_issues(parsed.get("issues"))
    verdict = _coerce_verdict(parsed.get("verdict"))
    readiness = parsed.get("estimated_readiness")
    try:
        readiness_f = max(0.0, min(1.0, float(readiness)))
    except (TypeError, ValueError):
        readiness_f = 0.5

    # Invariant: a REJECT must have at least one critical issue; if not, downgrade
    # to REVISE. Keeps verdicts honest (LLM loves emitting REJECT with no specifics).
    crit_count = sum(1 for i in issues if i.severity == ReviewSeverity.CRITICAL)
    if verdict == ReviewVerdict.REJECT and crit_count == 0:
        verdict = ReviewVerdict.REVISE

    return ReviewCard(
        run_id=f"rv_{uuid.uuid4().hex[:8]}",
        verdict=verdict,
        overall_comment=str(parsed.get("overall_comment") or "")[:1200],
        issues=issues,
        estimated_readiness=readiness_f,
        model_used=resp.model,
    )


def has_blocking_issues(card: ReviewCard) -> bool:
    """Return True if the review contains any CRITICAL issue — used by the
    opt-in review gate."""
    return any(i.severity == ReviewSeverity.CRITICAL for i in card.issues)
