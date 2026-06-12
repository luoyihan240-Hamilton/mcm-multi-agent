"""Tests for the content quality guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcm.runtime.models import (
    Budget,
    Figure,
    PaperState,
    ResultTable,
    SectionDraft,
    SectionName,
)
from mcm.runtime.quality import ContentTooThin, evaluate, guard


def _state_with_sections(tmp: Path, specs: list[tuple[SectionName, str]]) -> PaperState:
    s = PaperState(
        paper_slug="qt",
        workspace=str(tmp),
        budget=Budget(paper_slug="qt", budget_limit_usd=1.0),
    )
    for name, md in specs:
        s.sections.append(
            SectionDraft(
                section=name, markdown=md, word_count=len(md), generated_by="t",
            )
        )
    return s


def test_guard_blocks_empty_state(tmp_workspace: Path) -> None:
    state = _state_with_sections(tmp_workspace, [])
    with pytest.raises(ContentTooThin):
        guard(state)


def test_guard_blocks_insufficient_sections(tmp_workspace: Path) -> None:
    state = _state_with_sections(tmp_workspace, [
        (SectionName.ABSTRACT, "摘要" * 200),
    ])
    r = evaluate(state)
    assert not r.ok
    assert any("section count" in i for i in r.issues)


def test_guard_blocks_missing_required(tmp_workspace: Path) -> None:
    # 6+ sections in count but required ones missing
    state = _state_with_sections(tmp_workspace, [
        (SectionName.SENSITIVITY, "x" * 500),
        (SectionName.STRENGTHS_WEAKNESSES, "x" * 500),
        (SectionName.MODEL_BUILD, "x" * 500),
        (SectionName.MODEL_SOLVE, "x" * 500),
        (SectionName.VALIDATION, "x" * 500),
        (SectionName.EXTENSIONS, "x" * 500),
    ])
    r = evaluate(state)
    assert not r.ok
    assert any("missing required" in i for i in r.issues)


def test_guard_blocks_too_many_empty(tmp_workspace: Path) -> None:
    state = _state_with_sections(tmp_workspace, [
        (SectionName.ABSTRACT, ""),
        (SectionName.PROBLEM_RESTATE, ""),
        (SectionName.PROBLEM_ANALYSIS, ""),
        (SectionName.ASSUMPTIONS, ""),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 50),
        (SectionName.MODEL_SOLVE, "求解" * 50),
    ])
    r = evaluate(state)
    assert not r.ok
    assert any("empty" in i for i in r.issues)


def test_guard_blocks_all_coder_failed(tmp_workspace: Path) -> None:
    state = _state_with_sections(tmp_workspace, [
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
        (SectionName.MODEL_SOLVE, "求解" * 200),
    ])
    state.coder_outcomes = {
        "Q1": [
            {"task_purpose": "load", "success": False, "stdout_tail": "",
             "errors": ["error"], "cell_ids": [], "saved_figures": []},
            {"task_purpose": "fit", "success": False, "stdout_tail": "",
             "errors": ["error"], "cell_ids": [], "saved_figures": []},
        ]
    }
    r = evaluate(state)
    assert not r.ok
    assert any("all coder tasks failed" in i for i in r.issues)


def test_guard_passes_healthy_state(tmp_workspace: Path) -> None:
    state = _state_with_sections(tmp_workspace, [
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
        (SectionName.MODEL_SOLVE, "求解" * 200),
        (SectionName.SENSITIVITY, "灵敏" * 200),
    ])
    state.coder_outcomes = {
        "Q1": [
            {"task_purpose": "load", "success": True, "stdout_tail": "ok",
             "errors": [], "cell_ids": ["c1"], "saved_figures": []},
            {"task_purpose": "fit", "success": True, "stdout_tail": "ok",
             "errors": [], "cell_ids": ["c2"], "saved_figures": []},
        ]
    }
    # Must not raise
    r = guard(state)
    assert r.ok
    assert not r.issues


def test_guard_force_bypasses(tmp_workspace: Path) -> None:
    state = _state_with_sections(tmp_workspace, [])  # empty — would normally block
    r = guard(state, force=True)
    assert not r.ok                 # report still says "not ok"
    assert len(r.issues) > 0        # issues still listed
    # but no exception raised


def test_guard_partial_coder_ok(tmp_workspace: Path) -> None:
    """Mixed success is fine — we only flag 0% success rate."""
    state = _state_with_sections(tmp_workspace, [
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
        (SectionName.MODEL_SOLVE, "求解" * 200),
    ])
    state.coder_outcomes = {
        "Q1": [
            {"task_purpose": "load", "success": True, "stdout_tail": "ok",
             "errors": [], "cell_ids": ["c1"], "saved_figures": []},
            {"task_purpose": "fit", "success": False, "stdout_tail": "",
             "errors": ["x"], "cell_ids": ["c2"], "saved_figures": []},
        ]
    }
    r = evaluate(state)
    assert r.ok
    assert abs(r.code_success_rate - 0.5) < 1e-9


def _healthy_state(tmp: Path) -> PaperState:
    """A state that passes all fatal checks, so we can exercise warnings.

    P0-4 (v0.6.5): model_solve must include hypothesis-test signal (H0/p-value/...)
    or quality.evaluate emits a 'hypothesis-testing five-tuple absent' warning.
    Embed minimal HT keywords so this fixture stays warning-free by default;
    individual tests can override.
    """
    model_solve_body = (
        "求解" * 180
        + "\n\nH0: 策略均值收益 ≤ 0;H1: 均值 > 0。"
        + "采用单样本 t 检验,t = 11.16,p-value < 0.0001,在 α=0.05 下拒绝 H0。"
    )
    return _state_with_sections(tmp, [
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
        (SectionName.MODEL_SOLVE, model_solve_body),
    ])


def test_warns_on_dangling_figure_reference(tmp_workspace: Path) -> None:
    state = _healthy_state(tmp_workspace)
    # Section references a fig that doesn't exist in state.figures
    state.sections[-1].markdown += "\n\n见 {{fig:q1_nonexistent}}。"
    r = evaluate(state)
    assert r.ok    # not fatal
    assert any("dangling figure" in w for w in r.warnings)
    assert any("q1_nonexistent" in w for w in r.warnings)


def test_warns_on_dangling_table_reference(tmp_workspace: Path) -> None:
    state = _healthy_state(tmp_workspace)
    state.sections[-1].markdown += "\n\n如 {{tab:missing_table}} 所示。"
    r = evaluate(state)
    assert r.ok
    assert any("dangling table" in w for w in r.warnings)


def test_warns_on_orphan_figure(tmp_workspace: Path) -> None:
    state = _healthy_state(tmp_workspace)
    # A figure exists in state but no section references it
    state.figures.append(Figure(
        figure_id="unused_fig", caption="未用图",
        png_path="outputs/figures/unused.png", pdf_path="",
        source_cell_id="c_ignored", sub_problem_id="Q1",
    ))
    r = evaluate(state)
    assert r.ok
    assert any("never referenced" in w and "figure" in w for w in r.warnings)


def test_no_warnings_when_refs_consistent(tmp_workspace: Path) -> None:
    state = _healthy_state(tmp_workspace)
    state.sections[-1].markdown += "\n\n见 {{fig:fig_q1}} 和 {{tab:tab_q1}}。"
    state.figures.append(Figure(
        figure_id="fig_q1", caption="Q1",
        png_path="outputs/figures/fig_q1.png", pdf_path="",
        source_cell_id="c1", sub_problem_id="Q1",
    ))
    state.tables.append(ResultTable(
        table_id="tab_q1", caption="Q1 表", markdown="",
        latex=r"\begin{tabular}{c}1\end{tabular}",
        source_cell_id="c1", sub_problem_id="Q1",
    ))
    r = evaluate(state)
    assert r.ok
    assert not r.warnings


# ============================================================================
# P12: quality.evaluate — SKIPPED tasks excluded from code_success_rate
# ============================================================================

def test_skipped_tasks_excluded_from_success_rate(tmp_workspace: Path) -> None:
    """P12: SKIPPED tasks should not count in code_success_rate denominator.

    Scenario: 2 succeed, 1 fails, 2 SKIPPED.
    Old: rate = 2/5 = 0.40
    New: rate = 2/3 = 0.67 (SKIPPED excluded)
    """
    state = _healthy_state(tmp_workspace)
    state.coder_outcomes = {
        "Q1": [
            {"task_purpose": "加载", "task_type": "other",
             "success": True, "stdout_tail": "ok", "errors": []},
            {"task_purpose": "优化", "task_type": "optimization",
             "success": True, "stdout_tail": "ok", "errors": []},
            {"task_purpose": "验证", "task_type": "hypothesis-test",
             "success": False, "stdout_tail": "err", "errors": ["ValueError"]},
            {"task_purpose": "保存1", "task_type": "other",
             "success": False,
             "stdout_tail": "[SKIPPED: upstream critical task failed]",
             "errors": []},
            {"task_purpose": "保存2", "task_type": "other",
             "success": False, "stdout_tail": "",
             "errors": ["skipped: upstream critical task failed"]},
        ],
    }
    r = evaluate(state)
    expected = 2 / 3
    assert abs(r.code_success_rate - expected) < 1e-9, (
        f"Expected {expected:.4f}, got {r.code_success_rate:.4f}"
    )


def test_all_skipped_gives_zero_rate(tmp_workspace: Path) -> None:
    """全部 SKIPPED 时 total=0，rate=0.0（不报除零错）。"""
    state = _healthy_state(tmp_workspace)
    state.coder_outcomes = {
        "Q1": [
            {"task_purpose": "t1", "task_type": "other",
             "success": False,
             "stdout_tail": "[SKIPPED: upstream critical task failed]",
             "errors": []},
            {"task_purpose": "t2", "task_type": "other",
             "success": False, "stdout_tail": "",
             "errors": ["skipped: critical failure"]},
        ],
    }
    r = evaluate(state)
    assert r.code_success_rate == 0.0


def test_no_skipped_rate_unchanged(tmp_workspace: Path) -> None:
    """无 SKIPPED task 时，行为与旧逻辑完全相同。"""
    state = _healthy_state(tmp_workspace)
    state.coder_outcomes = {
        "Q1": [
            {"task_purpose": "ok1", "task_type": "other",
             "success": True, "stdout_tail": "ok", "errors": []},
            {"task_purpose": "fail1", "task_type": "other",
             "success": False, "stdout_tail": "err", "errors": ["E"]},
        ],
    }
    r = evaluate(state)
    assert abs(r.code_success_rate - 0.5) < 1e-9


def test_skipped_mixed_with_success_full_rate(tmp_workspace: Path) -> None:
    """全部非 SKIPPED 都成功 → rate=1.0，SKIPPED 不影响。"""
    state = _healthy_state(tmp_workspace)
    state.coder_outcomes = {
        "Q1": [
            {"task_purpose": "ok1", "task_type": "other",
             "success": True, "stdout_tail": "ok", "errors": []},
            {"task_purpose": "ok2", "task_type": "other",
             "success": True, "stdout_tail": "ok", "errors": []},
            {"task_purpose": "skip1", "task_type": "other",
             "success": False,
             "stdout_tail": "[SKIPPED: upstream critical task failed]",
             "errors": []},
        ],
    }
    r = evaluate(state)
    assert abs(r.code_success_rate - 1.0) < 1e-9
