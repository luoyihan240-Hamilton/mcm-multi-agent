"""Tests for P1-7 degenerate-solution check (v0.7.3).

Targets the 2018A failure mode where the Crank-Nicolson PDE solver "succeeded"
but the boundary conditions never propagated, leaving temperature stuck at the
initial value (37.0 °C). Coder printed `T range: [37.00, 37.00]` and `Final
skin temperature: 37.00 °C`; the LLM treated this as success and never
self-repaired. This gate flags any "min == max" range print as suspicious.
"""

from __future__ import annotations

from pathlib import Path

from mcm.runtime.models import Budget, PaperState
from mcm.runtime.quality import _check_degenerate_solution, evaluate


def _state_with_outcome(tmp: Path, stdout: str, purpose: str = "PDE solve") -> PaperState:
    state = PaperState(
        paper_slug="dg", workspace=str(tmp),
        budget=Budget(paper_slug="dg", budget_limit_usd=1.0),
    )
    state.coder_outcomes["Q1"] = [{
        "task_purpose": purpose,
        "task_hint": "",
        "success": True,
        "stdout_tail": stdout,
        "errors": [],
        "cell_ids": [],
        "saved_figures": [],
        "load_log": [],
    }]
    return state


class TestDegenerateSolutionCheck:
    def test_range_min_equals_max_flagged(self, tmp_workspace: Path):
        """The 2018A real-world bug: T range printed as [37.00, 37.00]."""
        state = _state_with_outcome(
            tmp_workspace,
            "Simulation complete.\nT range: [37.00, 37.00]\nDone.",
            purpose="Crank-Nicolson 求解",
        )
        warnings = _check_degenerate_solution(state)
        assert len(warnings) == 1
        assert "Q1" in warnings[0]
        assert "退化" in warnings[0]
        assert "37" in warnings[0]

    def test_min_max_equal_kv_form_flagged(self, tmp_workspace: Path):
        """`min=42.0, max=42.0` form also caught."""
        state = _state_with_outcome(
            tmp_workspace,
            "Solver done. min=42.5, max=42.5, no change.",
        )
        warnings = _check_degenerate_solution(state)
        assert len(warnings) == 1
        assert "42.5" in warnings[0]

    def test_chinese_range_form_flagged(self, tmp_workspace: Path):
        state = _state_with_outcome(
            tmp_workspace,
            "迭代完成,温度范围 [25.0, 25.0]",
        )
        warnings = _check_degenerate_solution(state)
        assert len(warnings) == 1

    def test_min_zero_max_zero_not_flagged(self, tmp_workspace: Path):
        """Zero range often = uninitialized array, separate bug class."""
        state = _state_with_outcome(
            tmp_workspace,
            "T range: [0.0, 0.0]",
        )
        warnings = _check_degenerate_solution(state)
        assert warnings == [], "all-zero range is not flagged (likely uninit array)"

    def test_real_variation_not_flagged(self, tmp_workspace: Path):
        state = _state_with_outcome(
            tmp_workspace,
            "T range: [37.0, 48.5], 90 min simulation finished.",
        )
        assert _check_degenerate_solution(state) == []

    def test_min_max_close_but_not_equal_not_flagged(self, tmp_workspace: Path):
        state = _state_with_outcome(
            tmp_workspace,
            "T range: [37.0, 37.1]",
        )
        assert _check_degenerate_solution(state) == []

    def test_empty_coder_outcomes_no_warning(self, tmp_workspace: Path):
        state = PaperState(
            paper_slug="empty", workspace=str(tmp_workspace),
            budget=Budget(paper_slug="empty", budget_limit_usd=1.0),
        )
        assert _check_degenerate_solution(state) == []

    def test_multiple_outcomes_only_one_warning_per_outcome(self, tmp_workspace: Path):
        """One outcome can match multiple patterns — only one warning emitted."""
        state = _state_with_outcome(
            tmp_workspace,
            "T range: [37.0, 37.0]\nmin=37.0, max=37.0\n温度范围 [37.0, 37.0]",
        )
        warnings = _check_degenerate_solution(state)
        assert len(warnings) == 1

    def test_warning_surfaces_in_evaluate(self, tmp_workspace: Path):
        """End-to-end: evaluate() includes the warning."""
        # Make sections valid to avoid other gates failing the report
        from mcm.runtime.models import SectionDraft, SectionName
        state = _state_with_outcome(
            tmp_workspace,
            "T range: [37.00, 37.00]",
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
            state.sections.append(SectionDraft(
                section=name, markdown=body,
                word_count=len(body), generated_by="t",
            ))
        report = evaluate(state)
        assert any("退化" in w for w in report.warnings)
