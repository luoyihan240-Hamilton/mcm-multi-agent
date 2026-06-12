"""Tests for P1-4 sensitivity-analysis enforcement.

Two layers (mirrors P1-2 / P1-3):
  1. Coder (strong): plan_tasks_for_sub_problem prompt MUST include the
     [P1-4 灵敏度分析] block when the sub-problem is prediction/classification
     (heuristic) or DataSpec requires_baseline=true.
  2. Quality (soft): _check_sensitivity_presence emits a warning when the
     paper has any sub-problem needing sensitivity but the SENSITIVITY
     section is missing, empty, or contains only a caveat ("未执行").
     Never fatal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mcm.agents.coder import plan_tasks_for_sub_problem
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
from mcm.runtime.quality import (
    _check_sensitivity_presence,
    _paper_needs_sensitivity,
    evaluate,
)


# ---------------------------------------------------------------------------
# Coder prompt injection
# ---------------------------------------------------------------------------


def _capture_prompt_caller(captured: list[str]):
    async def _call(req: LLMRequest) -> LLMResponse:
        for m in req.messages:
            if m.get("role") == "user":
                captured.append(m["content"])
        return LLMResponse(
            content='{"tasks": []}', model="deepseek-chat",
            input_tokens=1, output_tokens=1, cost_usd=0.0001, duration_sec=0.0,
        )
    return _call


def _problem_with_sub(sub: SubProblem) -> ProblemSpec:
    return ProblemSpec(
        title="t", background="b", sub_problems=[sub], data_files=[],
    )


def _model_for(sub_id: str) -> ModelSpec:
    return ModelSpec(
        sub_problem_id=sub_id, candidates=[], chosen="m",
        rationale="r", objective_latex="", constraints_latex=[],
        formulation_explanation="explain",
    )


@pytest.mark.asyncio
class TestCoderSensitivityPromptInjection:
    async def test_prediction_sub_gets_sensitivity_block(self):
        sub = SubProblem(
            id="Q1", statement="次日涨跌预测",
            problem_types=[ProblemType.PREDICTION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q1"),
            llm=_capture_prompt_caller(captured),
        )
        assert captured
        assert "[P1-4 灵敏度分析]" in captured[0]
        assert "扰动" in captured[0]
        assert "±10%" in captured[0]

    async def test_optimization_sub_no_sensitivity_block(self):
        sub = SubProblem(
            id="Q3", statement="最大化",
            problem_types=[ProblemType.OPTIMIZATION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q3"),
            llm=_capture_prompt_caller(captured),
        )
        assert "[P1-4 灵敏度分析]" not in captured[0]

    async def test_override_false_suppresses_sensitivity_block(self):
        sub = SubProblem(
            id="Q1", statement="预测",
            problem_types=[ProblemType.PREDICTION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q1"),
            llm=_capture_prompt_caller(captured),
            requires_baseline_override=False,
        )
        assert "[P1-4 灵敏度分析]" not in captured[0]

    async def test_override_true_adds_sensitivity_block(self):
        sub = SubProblem(
            id="Q3", statement="评估",
            problem_types=[ProblemType.EVALUATION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q3"),
            llm=_capture_prompt_caller(captured),
            requires_baseline_override=True,
        )
        assert "[P1-4 灵敏度分析]" in captured[0]


# ---------------------------------------------------------------------------
# Quality: _paper_needs_sensitivity
# ---------------------------------------------------------------------------


class TestPaperNeedsSensitivity:
    def test_no_problem_returns_false(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="x", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="x", budget_limit_usd=1.0),
        )
        assert _paper_needs_sensitivity(state) is False

    def test_prediction_sub_returns_true(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="x", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="x", budget_limit_usd=1.0),
            problem=ProblemSpec(
                title="t", background="b",
                sub_problems=[SubProblem(
                    id="Q1", statement="预测",
                    problem_types=[ProblemType.PREDICTION],
                )],
            ),
        )
        assert _paper_needs_sensitivity(state) is True

    def test_only_optimization_subs_returns_false(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="x", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="x", budget_limit_usd=1.0),
            problem=ProblemSpec(
                title="t", background="b",
                sub_problems=[SubProblem(
                    id="Q1", statement="优化",
                    problem_types=[ProblemType.OPTIMIZATION],
                )],
            ),
        )
        assert _paper_needs_sensitivity(state) is False

    def test_dataspec_force_on_for_optimization(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="x", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="x", budget_limit_usd=1.0),
            problem=ProblemSpec(
                title="t", background="b",
                sub_problems=[SubProblem(
                    id="Q1", statement="opt",
                    problem_types=[ProblemType.OPTIMIZATION],
                )],
            ),
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": True},
                }}},
            },
        )
        assert _paper_needs_sensitivity(state) is True


# ---------------------------------------------------------------------------
# Quality: _check_sensitivity_presence
# ---------------------------------------------------------------------------


def _state_with_sensitivity(
    tmp: Path,
    sub_types: list[ProblemType],
    sensitivity_md: str | None,
    *,
    data_spec: dict[str, Any] | None = None,
) -> PaperState:
    """Build a state with one sub-problem and an optional SENSITIVITY section."""
    state = PaperState(
        paper_slug="sa", workspace=str(tmp),
        budget=Budget(paper_slug="sa", budget_limit_usd=1.0),
        problem=ProblemSpec(
            title="t", background="b",
            sub_problems=[SubProblem(
                id="Q1", statement="stmt", problem_types=sub_types,
            )],
        ),
        data_spec=data_spec,
    )
    for name, body in [
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
        (SectionName.MODEL_SOLVE, "求解" * 200),
    ]:
        state.sections.append(
            SectionDraft(section=name, markdown=body,
                         word_count=len(body), generated_by="t")
        )
    if sensitivity_md is not None:
        state.sections.append(
            SectionDraft(
                section=SectionName.SENSITIVITY,
                markdown=sensitivity_md,
                word_count=len(sensitivity_md),
                generated_by="t",
            )
        )
    return state


class TestQualitySensitivityWarning:
    def test_real_sensitivity_no_warning(self, tmp_workspace: Path):
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.PREDICTION],
            "对涨停阈值做了 ±10% 的扰动,P(涨)从 0.4729 变化到 0.4612 (Δ=-0.0117)。"
            "对窗口长度做 ±20% 的扰动,结果稳健。",
        )
        assert _check_sensitivity_presence(state) == []

    def test_missing_section_warns(self, tmp_workspace: Path):
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.PREDICTION],
            None,  # No SENSITIVITY section
        )
        warnings = _check_sensitivity_presence(state)
        assert len(warnings) == 1
        assert "灵敏度分析章节缺失" in warnings[0]

    def test_empty_section_warns(self, tmp_workspace: Path):
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.PREDICTION],
            "",
        )
        warnings = _check_sensitivity_presence(state)
        assert len(warnings) == 1
        assert "内容为空" in warnings[0]

    def test_caveat_only_warns(self, tmp_workspace: Path):
        """Writer falls back to 'no sensitivity was performed' caveat — flag it."""
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.PREDICTION],
            "本文未执行灵敏度分析。建议后续工作中补充。",
        )
        warnings = _check_sensitivity_presence(state)
        assert len(warnings) == 1
        assert "未提供实质性扰动结果" in warnings[0]

    def test_keyword_without_caveat_passes(self, tmp_workspace: Path):
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.PREDICTION],
            "对参数做了扰动测试,结果稳健。",
        )
        assert _check_sensitivity_presence(state) == []

    def test_perturbation_keyword_passes(self, tmp_workspace: Path):
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.PREDICTION],
            "Sensitivity analysis: parameter perturbation shows robustness.",
        )
        assert _check_sensitivity_presence(state) == []

    def test_optimization_paper_skips_check(self, tmp_workspace: Path):
        """Pure optimization paper without baseline gate → no sensitivity warning
        even if section is missing."""
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.OPTIMIZATION],
            None,
        )
        assert _check_sensitivity_presence(state) == []

    def test_dataspec_force_on(self, tmp_workspace: Path):
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.OPTIMIZATION],
            None,
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": True},
                }}},
            },
        )
        warnings = _check_sensitivity_presence(state)
        assert len(warnings) == 1

    def test_dataspec_force_off(self, tmp_workspace: Path):
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.PREDICTION],
            None,
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": False},
                }}},
            },
        )
        assert _check_sensitivity_presence(state) == []

    def test_warning_appears_in_evaluate_report(self, tmp_workspace: Path):
        state = _state_with_sensitivity(
            tmp_workspace,
            [ProblemType.PREDICTION],
            "本文未执行灵敏度分析。",
        )
        report = evaluate(state)
        assert report.ok  # warning, not fatal
        assert any("灵敏度" in w for w in report.warnings)
