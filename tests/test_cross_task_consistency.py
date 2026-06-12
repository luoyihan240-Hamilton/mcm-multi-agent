"""Tests for P1-5 cross-task data-consistency enforcement.

Two layers (mirrors P1-2/3/4):
  1. Coder (strong): plan_tasks_for_sub_problem prompt MUST include the
     [P1-5 一致性断言] block when the sub-problem needs baseline (P1-2 gate).
  2. Quality (soft): _check_cross_task_consistency scans coder_outcomes per
     sub-problem; when the same named integer (N_*, total_*, *_count, etc.)
     shows two different values across tasks → warning. Never fatal.

Targets the SWUFE-class bug: task A prints N=63109, task B re-filters and
prints N=58000, no agent catches the drift. P0-2 (load-evidence) only checks
"did data load at all"; reconcile aligns Writer text to one ground truth but
doesn't see cross-task discrepancies.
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
    SubProblem,
)
from mcm.runtime.quality import (
    _check_cross_task_consistency,
    _extract_named_ints,
    evaluate,
)


# ---------------------------------------------------------------------------
# _extract_named_ints
# ---------------------------------------------------------------------------


class TestExtractNamedInts:
    def test_n_underscore_name(self):
        out = _extract_named_ints("N_signals = 63109")
        assert "N_signals" in out
        assert 63109 in out["N_signals"]

    def test_n_signals_colon(self):
        out = _extract_named_ints("N_signals: 4045")
        assert 4045 in out["N_signals"]

    def test_total_prefix(self):
        out = _extract_named_ints("total_limitup = 9345")
        assert 9345 in out["total_limitup"]

    def test_count_suffix(self):
        out = _extract_named_ints("signal_count = 58692")
        assert 58692 in out["signal_count"]

    def test_size_suffix(self):
        out = _extract_named_ints("sample_size = 1000")
        assert 1000 in out["sample_size"]

    def test_multiple_in_one_text(self):
        text = "FINAL N_signals=63109, total_limitup=9345, n_test=200"
        out = _extract_named_ints(text)
        assert 63109 in out["N_signals"]
        assert 9345 in out["total_limitup"]
        assert 200 in out["n_test"]

    def test_same_name_two_values_collected(self):
        text = "Step 1: N_signals = 63109\nStep 2: N_signals = 58000"
        out = _extract_named_ints(text)
        assert out["N_signals"] == {63109, 58000}

    def test_ignores_random_decimals(self):
        out = _extract_named_ints("p_hat = 0.4729, t = 11.16")
        assert out == {}

    def test_ignores_bare_n(self):
        """Bare `N = 100` without prefix isn't picked up; we require a
        prefix/suffix to reduce false positives from generic math."""
        out = _extract_named_ints("statistical N = 100")
        # Bare N shouldn't match unless it has a prefix/suffix variant
        assert "N" not in out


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
class TestCoderConsistencyPromptInjection:
    async def test_prediction_sub_gets_consistency_block(self):
        sub = SubProblem(
            id="Q1", statement="预测",
            problem_types=[ProblemType.PREDICTION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q1"),
            llm=_capture_prompt_caller(captured),
        )
        assert "[P1-5 一致性断言]" in captured[0]
        assert "assert" in captured[0]

    async def test_optimization_sub_no_consistency_block(self):
        sub = SubProblem(
            id="Q3", statement="opt",
            problem_types=[ProblemType.OPTIMIZATION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q3"),
            llm=_capture_prompt_caller(captured),
        )
        assert "[P1-5 一致性断言]" not in captured[0]

    async def test_override_false_suppresses_consistency_block(self):
        sub = SubProblem(
            id="Q1", statement="predict",
            problem_types=[ProblemType.PREDICTION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q1"),
            llm=_capture_prompt_caller(captured),
            requires_baseline_override=False,
        )
        assert "[P1-5 一致性断言]" not in captured[0]

    async def test_override_true_adds_consistency_block(self):
        sub = SubProblem(
            id="Q3", statement="opt",
            problem_types=[ProblemType.OPTIMIZATION],
        )
        captured: list[str] = []
        await plan_tasks_for_sub_problem(
            _problem_with_sub(sub), sub, _model_for("Q3"),
            llm=_capture_prompt_caller(captured),
            requires_baseline_override=True,
        )
        assert "[P1-5 一致性断言]" in captured[0]


# ---------------------------------------------------------------------------
# Quality: _check_cross_task_consistency
# ---------------------------------------------------------------------------


def _state_with_outcomes(
    tmp: Path,
    sub_types: list[ProblemType],
    outcomes: list[dict[str, Any]],
    *,
    data_spec: dict[str, Any] | None = None,
    sub_id: str = "Q1",
) -> PaperState:
    state = PaperState(
        paper_slug="cc", workspace=str(tmp),
        budget=Budget(paper_slug="cc", budget_limit_usd=1.0),
        problem=ProblemSpec(
            title="t", background="b",
            sub_problems=[SubProblem(
                id=sub_id, statement="stmt", problem_types=sub_types,
            )],
        ),
        data_spec=data_spec,
    )
    state.coder_outcomes[sub_id] = outcomes
    return state


def _outcome(purpose: str, stdout: str) -> dict[str, Any]:
    return {
        "task_purpose": purpose,
        "task_hint": "",
        "success": True,
        "stdout_tail": stdout,
        "errors": [],
        "cell_ids": [],
        "saved_figures": [],
        "load_log": [],
    }


class TestCrossTaskConsistencyWarning:
    def test_consistent_values_no_warning(self, tmp_workspace: Path):
        state = _state_with_outcomes(tmp_workspace, [ProblemType.PREDICTION], [
            _outcome("load", "N_signals = 63109"),
            _outcome("ht", "N_signals=63109, p_hat=0.4729"),
        ])
        assert _check_cross_task_consistency(state) == []

    def test_disagreeing_values_warn(self, tmp_workspace: Path):
        """The classic SWUFE drift: task A says 63109, task B says 58000."""
        state = _state_with_outcomes(tmp_workspace, [ProblemType.PREDICTION], [
            _outcome("scan", "N_signals = 63109 found"),
            _outcome("filter", "after filter: N_signals = 58000"),
        ])
        warnings = _check_cross_task_consistency(state)
        assert len(warnings) == 1
        assert "Q1" in warnings[0]
        assert "N_signals" in warnings[0]
        assert "63109" in warnings[0]
        assert "58000" in warnings[0]

    def test_single_task_no_warning(self, tmp_workspace: Path):
        """One task → nothing to disagree with."""
        state = _state_with_outcomes(tmp_workspace, [ProblemType.PREDICTION], [
            _outcome("solve", "N_signals = 100"),
        ])
        assert _check_cross_task_consistency(state) == []

    def test_optimization_sub_skipped(self, tmp_workspace: Path):
        """Pure opt problem isn't subject to P1-5 by default."""
        state = _state_with_outcomes(tmp_workspace, [ProblemType.OPTIMIZATION], [
            _outcome("a", "N_iter = 100"),
            _outcome("b", "N_iter = 200"),
        ])
        assert _check_cross_task_consistency(state) == []

    def test_dataspec_force_on(self, tmp_workspace: Path):
        state = _state_with_outcomes(
            tmp_workspace, [ProblemType.OPTIMIZATION],
            [
                _outcome("a", "N_test = 100"),
                _outcome("b", "N_test = 200"),
            ],
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": True},
                }}},
            },
        )
        warnings = _check_cross_task_consistency(state)
        assert len(warnings) == 1
        assert "N_test" in warnings[0]

    def test_dataspec_force_off(self, tmp_workspace: Path):
        state = _state_with_outcomes(
            tmp_workspace, [ProblemType.PREDICTION],
            [
                _outcome("a", "N_x = 100"),
                _outcome("b", "N_x = 200"),
            ],
            data_spec={
                "domain": {"rules": {"sub_problem_constraints": {
                    "Q1": {"requires_baseline": False},
                }}},
            },
        )
        assert _check_cross_task_consistency(state) == []

    def test_multiple_drift_names_each_warned(self, tmp_workspace: Path):
        state = _state_with_outcomes(tmp_workspace, [ProblemType.PREDICTION], [
            _outcome("a", "N_signals=63109, total_limitup=9345"),
            _outcome("b", "N_signals=58000, total_limitup=9345"),
            _outcome("c", "N_signals=58000, total_limitup=7000"),
        ])
        warnings = _check_cross_task_consistency(state)
        # Both drifted names should appear in warnings
        all_text = " ".join(warnings)
        assert "N_signals" in all_text
        assert "total_limitup" in all_text

    def test_warning_appears_in_evaluate_report(self, tmp_workspace: Path):
        state = _state_with_outcomes(tmp_workspace, [ProblemType.PREDICTION], [
            _outcome("scan", "N_signals = 63109"),
            _outcome("filter", "N_signals = 58000"),
        ])
        # Minimal valid sections so other gates don't blow up
        from mcm.runtime.models import SectionDraft, SectionName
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
        report = evaluate(state)
        # Cross-task warning shouldn't be fatal
        assert any("N_signals" in w for w in report.warnings)

    def test_no_problem_no_warning(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="np", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="np", budget_limit_usd=1.0),
        )
        assert _check_cross_task_consistency(state) == []

    def test_no_outcomes_no_warning(self, tmp_workspace: Path):
        state = _state_with_outcomes(tmp_workspace, [ProblemType.PREDICTION], [])
        assert _check_cross_task_consistency(state) == []
