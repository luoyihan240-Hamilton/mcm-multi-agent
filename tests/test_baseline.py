"""Tests for P1-2 baseline-comparison enforcement.

Two layers:
  1. Coder (strong): plan_tasks_for_sub_problem prompt MUST include the
     [P1-2 基线对照] block when the sub-problem is prediction/classification
     (heuristic) or DataSpec sub_problem_constraints.{Q}.requires_baseline=true.
  2. Quality (soft): _check_baseline_presence emits a warning when a
     sub-problem flagged as needing baseline lacks baseline keywords in
     MODEL_SOLVE markdown. Never fatal.

These tests pin the contract end-to-end (heuristic firing, DataSpec override,
heuristic skip for non-applicable types, quality-side soft warning).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mcm.agents.coder import _sub_needs_baseline, plan_tasks_for_sub_problem
from mcm.runtime.models import (
    Budget,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    PaperState,
    ProblemSpec,
    ProblemType,
    SectionDraft,
    SectionName,
    SubProblem,
)
from mcm.runtime.orchestrator import _baseline_overrides_from_spec
from mcm.runtime.quality import (
    _check_baseline_presence,
    _resolve_baseline_requirement,
    evaluate,
)


# ---------------------------------------------------------------------------
# _sub_needs_baseline / _resolve_baseline_requirement (heuristic + override)
# ---------------------------------------------------------------------------


class TestBaselineHeuristic:
    def test_prediction_triggers_heuristic(self):
        sub = SubProblem(
            id="Q1", statement="预测下一日涨跌",
            problem_types=[ProblemType.PREDICTION],
        )
        assert _sub_needs_baseline(sub) is True

    def test_classification_triggers_heuristic(self):
        sub = SubProblem(
            id="Q2", statement="分类金叉买点",
            problem_types=[ProblemType.CLASSIFICATION],
        )
        assert _sub_needs_baseline(sub) is True

    def test_optimization_does_not_trigger(self):
        sub = SubProblem(
            id="Q3", statement="最大化利润",
            problem_types=[ProblemType.OPTIMIZATION],
        )
        assert _sub_needs_baseline(sub) is False

    def test_evaluation_does_not_trigger(self):
        sub = SubProblem(
            id="Q4", statement="评估方案",
            problem_types=[ProblemType.EVALUATION],
        )
        assert _sub_needs_baseline(sub) is False

    def test_mixed_types_with_prediction_triggers(self):
        sub = SubProblem(
            id="Q5", statement="评价并预测",
            problem_types=[ProblemType.EVALUATION, ProblemType.PREDICTION],
        )
        assert _sub_needs_baseline(sub) is True

    def test_override_true_forces_on(self):
        sub = SubProblem(
            id="Q1", statement="优化",
            problem_types=[ProblemType.OPTIMIZATION],
        )
        assert _sub_needs_baseline(sub, override=True) is True

    def test_override_false_forces_off(self):
        sub = SubProblem(
            id="Q1", statement="预测",
            problem_types=[ProblemType.PREDICTION],
        )
        assert _sub_needs_baseline(sub, override=False) is False


class TestResolveBaselineQuality:
    """quality._resolve_baseline_requirement is the parallel of
    coder._sub_needs_baseline. Same answers from same inputs."""

    def test_heuristic_matches_coder_helper(self):
        types = [ProblemType.PREDICTION]
        assert _resolve_baseline_requirement("Q1", types, {}) is True
        assert _resolve_baseline_requirement(
            "Q1", types, {"Q1": {"requires_baseline": False}},
        ) is False

    def test_force_on_via_constraints(self):
        types = [ProblemType.OPTIMIZATION]
        assert _resolve_baseline_requirement(
            "Q1", types, {"Q1": {"requires_baseline": True}},
        ) is True

    def test_constraints_for_other_sub_irrelevant(self):
        types = [ProblemType.OPTIMIZATION]
        assert _resolve_baseline_requirement(
            "Q1", types, {"Q2": {"requires_baseline": True}},
        ) is False


# ---------------------------------------------------------------------------
# _baseline_overrides_from_spec — orchestrator helper
# ---------------------------------------------------------------------------


class TestBaselineOverrides:
    def test_no_data_spec_returns_empty(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="x", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="x", budget_limit_usd=1.0),
        )
        assert _baseline_overrides_from_spec(state) == {}

    def test_extracts_per_sub_overrides(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="x", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="x", budget_limit_usd=1.0),
            data_spec={
                "domain": {
                    "domain": "test",
                    "rules": {
                        "sub_problem_constraints": {
                            "Q1": {"requires_baseline": True},
                            "Q2": {"requires_baseline": False},
                            "Q3": {"min_n": 100},  # no baseline key
                        },
                    },
                },
            },
        )
        out = _baseline_overrides_from_spec(state)
        assert out == {"Q1": True, "Q2": False}

    def test_malformed_constraints_safely_empty(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="x", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="x", budget_limit_usd=1.0),
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": "not-a-dict"}},
            },
        )
        assert _baseline_overrides_from_spec(state) == {}


# ---------------------------------------------------------------------------
# Coder prompt injection — integration via plan_tasks_for_sub_problem
# ---------------------------------------------------------------------------


def _capture_prompt_caller(captured: list[str]):
    """Records every user prompt; returns a JSON-empty plan (we only test
    prompt content, not parsing logic)."""
    async def _call(req: LLMRequest) -> LLMResponse:
        for m in req.messages:
            if m.get("role") == "user":
                captured.append(m["content"])
        return LLMResponse(
            content='{"tasks": []}',
            model="deepseek-chat",
            input_tokens=1, output_tokens=1, cost_usd=0.0001, duration_sec=0.0,
        )
    return _call


def _problem_with_sub(sub: SubProblem) -> ProblemSpec:
    return ProblemSpec(
        title="t", background="b", sub_problems=[sub], data_files=[],
    )


def _model_for(sub_id: str) -> ModelSpec:
    return ModelSpec(
        sub_problem_id=sub_id, candidates=[],
        chosen="测试模型", rationale="r",
        objective_latex="", constraints_latex=[],
        formulation_explanation="explain",
    )


@pytest.mark.asyncio
class TestCoderBaselinePromptInjection:
    async def test_prediction_sub_gets_baseline_block(self):
        sub = SubProblem(
            id="Q1", statement="次日涨跌预测",
            problem_types=[ProblemType.PREDICTION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub),
            sub,
            _model_for("Q1"),
            llm=_capture_prompt_caller(captured),
        )
        assert captured, "planner should have made at least one LLM call"
        assert "[P1-2 基线对照]" in captured[0]
        assert "随机" in captured[0] or "buy-and-hold" in captured[0]

    async def test_optimization_sub_no_baseline_block(self):
        sub = SubProblem(
            id="Q3", statement="最大化",
            problem_types=[ProblemType.OPTIMIZATION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub),
            sub,
            _model_for("Q3"),
            llm=_capture_prompt_caller(captured),
        )
        assert captured
        assert "[P1-2 基线对照]" not in captured[0]

    async def test_override_false_suppresses_block(self):
        """User says 'this prediction problem doesn't need a baseline'."""
        sub = SubProblem(
            id="Q1", statement="预测",
            problem_types=[ProblemType.PREDICTION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub),
            sub,
            _model_for("Q1"),
            llm=_capture_prompt_caller(captured),
            requires_baseline_override=False,
        )
        assert "[P1-2 基线对照]" not in captured[0]

    async def test_override_true_adds_block_for_optimization(self):
        """User force-enables baseline for an otherwise non-applicable type."""
        sub = SubProblem(
            id="Q3", statement="优化",
            problem_types=[ProblemType.OPTIMIZATION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub),
            sub,
            _model_for("Q3"),
            llm=_capture_prompt_caller(captured),
            requires_baseline_override=True,
        )
        assert "[P1-2 基线对照]" in captured[0]


# ---------------------------------------------------------------------------
# Quality side: _check_baseline_presence soft warning
# ---------------------------------------------------------------------------


def _state_for_baseline(
    tmp: Path,
    sub_to_md: dict[str, tuple[list[ProblemType], str]],
    *,
    data_spec: dict[str, Any] | None = None,
) -> PaperState:
    """Build a state with subs (id -> (types, md)) and pass through DataSpec."""
    subs = [
        SubProblem(id=sid, statement=f"{sid} statement", problem_types=types)
        for sid, (types, _) in sub_to_md.items()
    ]
    state = PaperState(
        paper_slug="bl", workspace=str(tmp),
        budget=Budget(paper_slug="bl", budget_limit_usd=1.0),
        problem=ProblemSpec(title="t", background="b", sub_problems=subs),
        data_spec=data_spec,
    )
    # Pad baseline sections so other gates pass.
    for name, body in [
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
    ]:
        state.sections.append(
            SectionDraft(section=name, markdown=body,
                         word_count=len(body), generated_by="t")
        )
    for sub_id, (_, md) in sub_to_md.items():
        state.sections.append(
            SectionDraft(
                section=SectionName.MODEL_SOLVE,
                sub_problem_id=sub_id,
                markdown=md, word_count=len(md), generated_by="t",
            )
        )
    return state


class TestQualityBaselineWarning:
    def test_prediction_without_baseline_warns(self, tmp_workspace: Path):
        state = _state_for_baseline(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "策略 P(次日涨)=0.4729,Wilson CI [...]。"
                "H0: p ≤ 0.5;H1: p > 0.5;p-value < 0.0001,拒绝 H0。",
            ),
        })
        warnings = _check_baseline_presence(state)
        assert len(warnings) == 1
        assert "Q1" in warnings[0]
        assert "基线" in warnings[0]

    def test_prediction_with_baseline_keyword_passes(self, tmp_workspace: Path):
        state = _state_for_baseline(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "策略 P(次日涨)=0.4729 vs 基线 P(涨)=0.4500,差异 +2.3pp。"
                "H0: ...; p-value < 0.05,拒绝。",
            ),
        })
        warnings = _check_baseline_presence(state)
        assert warnings == []

    def test_baseline_keyword_buy_and_hold(self, tmp_workspace: Path):
        state = _state_for_baseline(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "对比 buy-and-hold 策略,信号策略累计收益高 3%。",
            ),
        })
        assert _check_baseline_presence(state) == []

    def test_optimization_does_not_warn(self, tmp_workspace: Path):
        state = _state_for_baseline(tmp_workspace, {
            "Q1": (
                [ProblemType.OPTIMIZATION],
                "最大化目标函数 = 1234.56,无需基线。",
            ),
        })
        assert _check_baseline_presence(state) == []

    def test_dataspec_force_on_for_optimization(self, tmp_workspace: Path):
        """User overrides: 'this opt problem DOES need a baseline'."""
        state = _state_for_baseline(
            tmp_workspace,
            {"Q1": ([ProblemType.OPTIMIZATION], "最大化目标 = 1234")},
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": True},
                }}},
            },
        )
        warnings = _check_baseline_presence(state)
        assert len(warnings) == 1
        assert "Q1" in warnings[0]

    def test_dataspec_force_off_for_prediction(self, tmp_workspace: Path):
        state = _state_for_baseline(
            tmp_workspace,
            {"Q1": ([ProblemType.PREDICTION], "P(涨) = 0.5234,无基线对照")},
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": False},
                }}},
            },
        )
        assert _check_baseline_presence(state) == []

    def test_no_problem_no_warning(self, tmp_workspace: Path):
        """Resume edge case — no problem yet, no warnings."""
        state = PaperState(
            paper_slug="np", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="np", budget_limit_usd=1.0),
        )
        assert _check_baseline_presence(state) == []

    def test_warning_appears_in_evaluate_report(self, tmp_workspace: Path):
        """End-to-end: evaluate() surfaces baseline warning, but stays ok=True."""
        state = _state_for_baseline(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "P(次日涨)=0.4729。"
                "H0: ...; p-value < 0.05;拒绝 H0。",
            ),
        })
        report = evaluate(state)
        assert report.ok  # warning, not fatal
        assert any("Q1" in w and "基线" in w for w in report.warnings)
