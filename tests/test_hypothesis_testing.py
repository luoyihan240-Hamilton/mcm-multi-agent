"""P0-4 (v0.6.5): hypothesis-testing five-tuple required.

These tests cover three loci where the constraint must show up:
  1. Writer prompt for write_model_solve must include the HT requirement block.
  2. Coder planner prompt must mention "hypothesis-testing" task requirement.
  3. quality.evaluate must WARN when a model_solve section lacks HT signal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcm.runtime.models import (
    Budget,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    PaperState,
    ProblemSpec,
    SectionDraft,
    SectionName,
    SubProblem,
)


# ----------------------------------------------------------------------------
# (1) Writer prompt — captures the prompt sent to the LLM, asserts HT block
# ----------------------------------------------------------------------------


def _capturing_llm(captured_prompts: list[str]):
    """LLM stub that records every user-prompt content and returns minimal JSON."""

    async def _call(req: LLMRequest) -> LLMResponse:
        for m in req.messages:
            if m.get("role") == "user":
                captured_prompts.append(m["content"])
        return LLMResponse(
            content=json.dumps({
                "markdown": "本节求解后已给出 H0/H1/p-value 五件套。",
                "word_count": 30,
                "figures_used": [],
                "tables_used": [],
            }, ensure_ascii=False),
            model="deepseek-chat",
            input_tokens=10, output_tokens=10, cost_usd=0.0001, duration_sec=0.0,
        )

    return _call


@pytest.mark.asyncio
async def test_writer_model_solve_prompt_zh_has_ht_requirement() -> None:
    """Regression: write_model_solve(language='zh') prompt must include the
    Chinese hypothesis-testing 5-tuple block."""
    from mcm.agents.writer import write_model_solve

    captured: list[str] = []
    sub = SubProblem(id="Q1", statement="t", problem_types=[])
    model = ModelSpec(
        sub_problem_id="Q1", candidates=[], chosen="LP",
        rationale="", objective_latex="", constraints_latex=[],
        formulation_explanation="",
    )
    await write_model_solve(
        sub, model, outcomes=[], figures=[], tables=[],
        llm=_capturing_llm(captured), language="zh",
    )

    assert captured, "no prompt captured"
    p = captured[0]
    # Five-tuple keywords:
    assert "假设检验强约束" in p
    assert "H0" in p and "H1" in p
    assert "p-value" in p
    assert "拒绝" in p
    assert "α=0.05" in p


@pytest.mark.asyncio
async def test_writer_model_solve_prompt_en_has_ht_requirement() -> None:
    from mcm.agents.writer import write_model_solve

    captured: list[str] = []
    sub = SubProblem(id="Q1", statement="t", problem_types=[])
    model = ModelSpec(
        sub_problem_id="Q1", candidates=[], chosen="LP",
        rationale="", objective_latex="", constraints_latex=[],
        formulation_explanation="",
    )
    await write_model_solve(
        sub, model, outcomes=[], figures=[], tables=[],
        llm=_capturing_llm(captured), language="en",
    )
    p = captured[0]
    assert "Hypothesis-testing 5-tuple" in p
    assert "reject H0" in p or "fail to reject" in p
    assert "p-value" in p
    assert "α=0.05" in p


# ----------------------------------------------------------------------------
# (2) Coder planner prompt
# ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coder_planner_prompt_demands_hypothesis_test_task() -> None:
    """Regression: planner prompt must require an explicit HT task in the plan,
    not let LLM bury it inside 'main solve'."""
    from mcm.agents.coder import plan_tasks_for_sub_problem

    captured: list[str] = []

    async def llm(req: LLMRequest) -> LLMResponse:
        for m in req.messages:
            if m.get("role") == "user":
                captured.append(m["content"])
        return LLMResponse(
            content=json.dumps({"tasks": [{"purpose": "x", "hint": "", "produces": []}]}),
            model="deepseek-chat", input_tokens=1, output_tokens=1,
            cost_usd=0.0001, duration_sec=0.0,
        )

    problem = ProblemSpec(
        title="t", background="bg",
        sub_problems=[SubProblem(id="Q1", statement="x", problem_types=[])],
    )
    sub = problem.sub_problems[0]
    model = ModelSpec(
        sub_problem_id="Q1", candidates=[], chosen="LP",
        rationale="", objective_latex="", constraints_latex=[],
        formulation_explanation="",
    )
    await plan_tasks_for_sub_problem(problem, sub, model, llm=llm)
    p = captured[0]
    assert "假设检验" in p
    assert "scipy.stats" in p
    assert "p-value" in p
    # binomtest / ttest must appear as concrete examples
    assert "binomtest" in p or "ttest" in p


# ----------------------------------------------------------------------------
# (3) quality.evaluate WARN behavior
# ----------------------------------------------------------------------------


def _state_with_model_solve(tmp: Path, body: str, sub_id: str = "Q1") -> PaperState:
    """Minimal state where the only model_solve section has the given body.

    Pads the other required sections heavily so we stay above the quality
    guard's fatal char threshold (1500) — we want to isolate the HT *warning*,
    not trip on unrelated fatal checks.
    """
    state = PaperState(
        paper_slug="ht-q",
        workspace=str(tmp),
        budget=Budget(paper_slug="ht-q", budget_limit_usd=1.0),
    )
    for sec, txt in (
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
    ):
        state.sections.append(SectionDraft(
            section=sec, markdown=txt, word_count=len(txt), generated_by="t",
        ))
    state.sections.append(SectionDraft(
        section=SectionName.MODEL_SOLVE, sub_problem_id=sub_id,
        markdown=body, word_count=len(body), generated_by="t",
    ))
    return state


def test_quality_warns_when_model_solve_lacks_ht_signal(tmp_workspace: Path) -> None:
    """The Q1/Q2/Q4 SWUFE failure mode: model_solve full of prose but no
    p-value/H0/test name → quality must WARN (not fatal, but visible)."""
    from mcm.runtime.quality import evaluate

    state = _state_with_model_solve(tmp_workspace, body="求解结果展示。" * 50)
    r = evaluate(state)
    assert r.ok    # warnings shouldn't fatally fail
    assert any("five-tuple absent" in w for w in r.warnings)


def test_quality_no_warn_when_model_solve_has_p_value(tmp_workspace: Path) -> None:
    from mcm.runtime.quality import evaluate

    state = _state_with_model_solve(
        tmp_workspace,
        body="H0: μ = 0;H1: μ > 0。t = 11.16,p-value < 0.0001,拒绝 H0。"
             + "求解过程详见下文。" * 30,
    )
    r = evaluate(state)
    assert not any("five-tuple absent" in w for w in r.warnings)


def test_quality_no_warn_when_model_solve_uses_wilson_or_ttest_keyword(
    tmp_workspace: Path,
) -> None:
    """Soft signals like 'binomtest' / 'wilson' / 'ttest' also count."""
    from mcm.runtime.quality import evaluate

    for kw in ("binomtest", "ttest_1samp", "Wilson 区间", "chi-squared 检验"):
        state = _state_with_model_solve(
            tmp_workspace, body=f"应用 {kw} 检验。" + "求解" * 80,
        )
        r = evaluate(state)
        assert not any("five-tuple absent" in w for w in r.warnings), (
            f"keyword {kw!r} did not match HT signal regex"
        )


def test_quality_warns_only_for_specific_sub_problems(tmp_workspace: Path) -> None:
    """Regression: WARN should list which subs are missing HT, not fail globally."""
    from mcm.runtime.quality import evaluate

    state = PaperState(
        paper_slug="multi", workspace=str(tmp_workspace),
        budget=Budget(paper_slug="multi", budget_limit_usd=1.0),
    )
    # Pad with healthy sections to dodge fatal checks
    for sec, txt in (
        (SectionName.ABSTRACT, "摘要" * 100),
        (SectionName.PROBLEM_RESTATE, "重述" * 100),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 100),
        (SectionName.ASSUMPTIONS, "假设" * 100),
        (SectionName.SYMBOLS, "符号" * 30),
        (SectionName.MODEL_BUILD, "建模" * 100),
    ):
        state.sections.append(SectionDraft(
            section=sec, markdown=txt, word_count=len(txt), generated_by="t",
        ))
    # Q1 has HT signal; Q2 doesn't
    state.sections.append(SectionDraft(
        section=SectionName.MODEL_SOLVE, sub_problem_id="Q1",
        markdown="t = 5.2, p-value = 0.001, 拒绝 H0",
        word_count=20, generated_by="t",
    ))
    state.sections.append(SectionDraft(
        section=SectionName.MODEL_SOLVE, sub_problem_id="Q2",
        markdown="求解结果都很好。" * 50,
        word_count=20, generated_by="t",
    ))

    r = evaluate(state)
    msgs = [w for w in r.warnings if "five-tuple absent" in w]
    assert len(msgs) == 1
    # The warning lists Q2 specifically, not Q1
    assert "Q2" in msgs[0]
    assert "Q1" not in msgs[0]


def test_quality_skips_empty_model_solve(tmp_workspace: Path) -> None:
    """Empty body ⇒ no HT warning (other validators handle empty-section).

    This is correct behavior because:
      1) quality already raises "section count < 6" / "% empty sections"
         fatal issues elsewhere when bodies are empty;
      2) we don't want to pile on duplicate noise with a HT warning whose
         remediation ("write more") is the same as the structural one.
    """
    from mcm.runtime.quality import evaluate

    state = _state_with_model_solve(tmp_workspace, body="")
    r = evaluate(state)
    # Empty body: no five-tuple WARN added (other validators handle it)
    msgs = [w for w in r.warnings if "five-tuple absent" in w]
    assert msgs == []
