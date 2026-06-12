"""Tests for P1-3 multi-CI enforcement.

Two layers (mirrors P1-2):
  1. Coder (strong): plan_tasks_for_sub_problem prompt MUST include
     [P1-3 多重置信区间] block when the sub-problem is prediction/
     classification (heuristic) or DataSpec requires_baseline=true.
  2. Quality (soft): _check_multi_ci_presence emits a warning when a
     flagged sub-problem reports <3 distinct CI methods. Never fatal.

CI methods we detect: Wilson / Clopper-Pearson / Bootstrap / t-CI /
Normal-approx (Wald) / Percentile / BCa / Agresti-Coull / Jeffreys.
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
    _check_multi_ci_presence,
    _count_ci_methods,
    evaluate,
)


# ---------------------------------------------------------------------------
# _count_ci_methods — keyword detection
# ---------------------------------------------------------------------------


class TestCountCIMethods:
    def test_detects_wilson(self):
        assert "Wilson" in _count_ci_methods("Wilson 95% CI: [0.46, 0.48]")

    def test_detects_clopper_pearson_hyphen(self):
        assert "Clopper-Pearson" in _count_ci_methods("Clopper-Pearson CI [0.45, 0.49]")

    def test_detects_clopper_pearson_space(self):
        assert "Clopper-Pearson" in _count_ci_methods("Clopper Pearson exact CI")

    def test_detects_clopper_pearson_via_method_beta(self):
        """statsmodels.proportion_confint(method='beta') is Clopper-Pearson."""
        md = "proportion_confint(..., method='beta') = [0.45, 0.49]"
        assert "Clopper-Pearson" in _count_ci_methods(md)

    def test_detects_bootstrap(self):
        assert "Bootstrap" in _count_ci_methods("Bootstrap 95% CI: [...]")

    def test_detects_t_ci(self):
        assert "t-CI" in _count_ci_methods("scipy.stats.t.interval(0.95, ...)")

    def test_detects_t_ci_chinese(self):
        assert "t-CI" in _count_ci_methods("t 分布置信区间 [1.2, 3.4]")

    def test_detects_normal_approx(self):
        assert "Normal-approx" in _count_ci_methods("正态近似 95% CI")

    def test_detects_wald(self):
        assert "Normal-approx" in _count_ci_methods("Wald CI [0.4, 0.5]")

    def test_detects_percentile(self):
        assert "Percentile" in _count_ci_methods("Bootstrap percentile CI")

    def test_detects_bca(self):
        assert "BCa" in _count_ci_methods("BCa Bootstrap interval")

    def test_three_methods_returned_in_order(self):
        md = (
            "Wilson 95% CI: [0.46, 0.48]\n"
            "Clopper-Pearson 95% CI: [0.45, 0.49]\n"
            "Bootstrap 95% CI: [0.46, 0.48]"
        )
        found = _count_ci_methods(md)
        assert "Wilson" in found
        assert "Clopper-Pearson" in found
        assert "Bootstrap" in found
        assert len(found) >= 3

    def test_no_false_positive_on_plain_text(self):
        md = "策略 P(涨)=0.4729,共 N=63109 个金叉"
        assert _count_ci_methods(md) == []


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
class TestCoderMultiCIPromptInjection:
    async def test_prediction_sub_gets_multi_ci_block(self):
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
        assert "[P1-3 多重置信区间]" in captured[0]
        # Names of the standard trio should appear
        assert "Wilson" in captured[0]
        assert "Clopper-Pearson" in captured[0]
        assert "Bootstrap" in captured[0]

    async def test_optimization_sub_no_multi_ci_block(self):
        sub = SubProblem(
            id="Q3", statement="最大化",
            problem_types=[ProblemType.OPTIMIZATION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q3"),
            llm=_capture_prompt_caller(captured),
        )
        assert "[P1-3 多重置信区间]" not in captured[0]

    async def test_override_false_suppresses_multi_ci_block(self):
        """User says this prediction problem doesn't need baseline → also
        suppresses the multi-CI block (they share the same gate)."""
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
        assert "[P1-3 多重置信区间]" not in captured[0]

    async def test_override_true_adds_multi_ci_block(self):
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
        assert "[P1-3 多重置信区间]" in captured[0]


# ---------------------------------------------------------------------------
# Quality side: _check_multi_ci_presence
# ---------------------------------------------------------------------------


def _state_for_ci(
    tmp: Path,
    sub_to_md: dict[str, tuple[list[ProblemType], str]],
    *,
    data_spec: dict[str, Any] | None = None,
) -> PaperState:
    subs = [
        SubProblem(id=sid, statement=f"{sid} stmt", problem_types=types)
        for sid, (types, _) in sub_to_md.items()
    ]
    state = PaperState(
        paper_slug="ci", workspace=str(tmp),
        budget=Budget(paper_slug="ci", budget_limit_usd=1.0),
        problem=ProblemSpec(title="t", background="b", sub_problems=subs),
        data_spec=data_spec,
    )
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


class TestQualityMultiCIWarning:
    def test_three_methods_no_warning(self, tmp_workspace: Path):
        state = _state_for_ci(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "Wilson 95% CI [0.46, 0.48]; Clopper-Pearson [0.45, 0.49]; "
                "Bootstrap percentile [0.46, 0.48]。基线对比已完成。",
            ),
        })
        assert _check_multi_ci_presence(state) == []

    def test_one_method_warns(self, tmp_workspace: Path):
        state = _state_for_ci(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "P(涨)=0.4729,Wilson 95% CI [0.46, 0.48]。基线 P(涨)=0.45。",
            ),
        })
        warnings = _check_multi_ci_presence(state)
        assert len(warnings) == 1
        assert "Q1" in warnings[0]
        assert "1 种" in warnings[0]
        assert "Wilson" in warnings[0]

    def test_zero_methods_warns(self, tmp_workspace: Path):
        state = _state_for_ci(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "P(涨)=0.4729。基线 P(涨)=0.45。",
            ),
        })
        warnings = _check_multi_ci_presence(state)
        assert len(warnings) == 1
        assert "0 种" in warnings[0]

    def test_two_methods_warns(self, tmp_workspace: Path):
        state = _state_for_ci(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "Wilson 95% CI [0.46, 0.48]; Bootstrap [0.46, 0.48]。基线对比。",
            ),
        })
        warnings = _check_multi_ci_presence(state)
        assert len(warnings) == 1
        assert "2 种" in warnings[0]

    def test_optimization_sub_skipped(self, tmp_workspace: Path):
        """Opt problems aren't subject to multi-CI by default."""
        state = _state_for_ci(tmp_workspace, {
            "Q1": (
                [ProblemType.OPTIMIZATION],
                "目标函数最优值 = 1234,无 CI 需求。",
            ),
        })
        assert _check_multi_ci_presence(state) == []

    def test_dataspec_force_on(self, tmp_workspace: Path):
        state = _state_for_ci(
            tmp_workspace,
            {"Q1": ([ProblemType.OPTIMIZATION], "目标 = 1234")},
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": True},
                }}},
            },
        )
        warnings = _check_multi_ci_presence(state)
        assert len(warnings) == 1
        assert "Q1" in warnings[0]

    def test_dataspec_force_off(self, tmp_workspace: Path):
        state = _state_for_ci(
            tmp_workspace,
            {"Q1": ([ProblemType.PREDICTION], "P(涨)=0.5,Wilson [0.49, 0.51]")},
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": False},
                }}},
            },
        )
        assert _check_multi_ci_presence(state) == []

    def test_warning_appears_in_evaluate_report(self, tmp_workspace: Path):
        state = _state_for_ci(tmp_workspace, {
            "Q1": (
                [ProblemType.PREDICTION],
                "P(涨)=0.4729,Wilson CI [0.46, 0.48]。"
                "基线 P(涨)=0.45。"
                "H0: ...; p-value < 0.05;拒绝 H0。",
            ),
        })
        report = evaluate(state)
        assert report.ok  # warning, not fatal
        assert any("Q1" in w and "CI" in w for w in report.warnings)

    def test_no_problem_no_warning(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="np", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="np", budget_limit_usd=1.0),
        )
        assert _check_multi_ci_presence(state) == []
