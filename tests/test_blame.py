"""Tests for mcm.runtime.blame — plan vs actual, critique hit rate, SKIPPED tracking."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mcm.runtime.blame import (
    BlameEntry,
    BlameReport,
    CritiqueHit,
    PlanActualGap,
    _analyze_critique_hits,
    _analyze_plan_vs_actual,
    _check_consistency,
    _check_physical_sanity,
    _classify_failure,
    _extract_code_responses,
    _extract_plan_tasks,
    _load_traces,
    compute_layered_metrics,
    generate_blame_report,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_outcome(
    purpose: str = "优化求解",
    task_type: str = "optimization",
    success: bool = False,
    stdout: str = "",
    errors: list[str] | None = None,
    hint: str = "",
) -> dict:
    return {
        "task_purpose": purpose,
        "task_type": task_type,
        "task_hint": hint,
        "success": success,
        "stdout_tail": stdout,
        "errors": errors or [],
        "cell_ids": [],
        "saved_figures": [],
        "load_log": [],
    }


def _make_state(
    slug: str = "test-paper",
    workspace: str = "/tmp/test",
    coder_outcomes: dict | None = None,
    critique_result: dict | None = None,
) -> MagicMock:
    state = MagicMock()
    state.paper_slug = slug
    state.workspace = workspace
    state.coder_outcomes = coder_outcomes or {}
    state.critique_result = critique_result or {}
    return state


def _make_traces(plan_response: dict | None = None, code_response: dict | None = None) -> dict:
    traces: dict = {"coder": []}
    if plan_response:
        traces["coder"].append({
            "seq": 0, "agent": "coder",
            "prompt": [{"role": "user", "content": "plan tasks"}],
            "response": json.dumps(plan_response, ensure_ascii=False),
        })
    if code_response:
        traces["coder"].append({
            "seq": 1, "agent": "coder",
            "prompt": [{"role": "user", "content": "write code"}],
            "response": json.dumps(code_response, ensure_ascii=False),
        })
    return traces


# ---------------------------------------------------------------------------
# _load_traces
# ---------------------------------------------------------------------------

def test_load_traces_returns_empty_when_no_trace_dir(tmp_path: Path) -> None:
    result = _load_traces(tmp_path)
    assert result == {}


def test_load_traces_reads_jsonl(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    entry = {"seq": 0, "agent": "coder", "response": "hello"}
    (trace_dir / "coder.jsonl").write_text(
        json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    result = _load_traces(tmp_path)
    assert "coder" in result
    assert len(result["coder"]) == 1
    assert result["coder"][0]["response"] == "hello"


def test_load_traces_skips_malformed_lines(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    (trace_dir / "coder.jsonl").write_text(
        '{"seq": 0}\n{bad json}\n{"seq": 2}\n', encoding="utf-8"
    )
    result = _load_traces(tmp_path)
    assert len(result["coder"]) == 2  # 跳过 bad json


# ---------------------------------------------------------------------------
# _extract_plan_tasks / _extract_code_responses
# ---------------------------------------------------------------------------

def test_extract_plan_tasks_finds_tasks_array() -> None:
    traces = _make_traces(plan_response={"tasks": [{"purpose": "加载数据"}]})
    plans = _extract_plan_tasks(traces)
    assert len(plans) == 1
    assert plans[0]["tasks"][0]["purpose"] == "加载数据"


def test_extract_plan_tasks_ignores_non_tasks_responses() -> None:
    traces = _make_traces(code_response={"purpose": "加载", "code": "import pandas"})
    plans = _extract_plan_tasks(traces)
    assert plans == []


def test_extract_code_responses_finds_code_field() -> None:
    traces = _make_traces(code_response={"purpose": "优化", "code": "from scipy.optimize import minimize"})
    codes = _extract_code_responses(traces)
    assert len(codes) == 1
    assert "minimize" in codes[0]["code"]


# ---------------------------------------------------------------------------
# _classify_failure
# ---------------------------------------------------------------------------

def test_classify_failure_empty_llm_content() -> None:
    outcome = _make_outcome(errors=["Empty LLM content — using stub"])
    entry = _classify_failure(outcome, {}, "Q1")
    assert entry is not None
    assert entry.root_cause_type == "llm_capability"
    assert entry.severity == "high"


def test_classify_failure_name_error() -> None:
    outcome = _make_outcome(errors=["NameError: name 'x_opt' is not defined"])
    entry = _classify_failure(outcome, {}, "Q2")
    assert entry is not None
    assert entry.root_cause_type == "llm_capability"
    assert "NameError" in entry.description


def test_classify_failure_file_not_found() -> None:
    outcome = _make_outcome(errors=["FileNotFoundError: 附件1.csv not found"])
    entry = _classify_failure(outcome, {}, "Q1")
    assert entry is not None
    assert entry.root_cause_type == "data_issue"


def test_classify_failure_optimization_fail() -> None:
    outcome = _make_outcome(task_type="optimization", success=False, errors=["optimization failed"])
    entry = _classify_failure(outcome, {}, "Q2")
    assert entry is not None
    assert entry.root_cause_type == "constraint_ignored"
    assert entry.severity == "critical"


def test_classify_failure_skipped_returns_none() -> None:
    """SKIPPED task 不产生 BlameEntry。"""
    outcome = _make_outcome(stdout="[SKIPPED: upstream critical task failed]")
    entry = _classify_failure(outcome, {}, "Q2")
    assert entry is None


def test_classify_failure_success_returns_none() -> None:
    outcome = _make_outcome(success=True)
    entry = _classify_failure(outcome, {}, "Q1")
    assert entry is None


# ---------------------------------------------------------------------------
# _analyze_plan_vs_actual
# ---------------------------------------------------------------------------

def test_plan_vs_actual_detects_bounds_constraint_absent() -> None:
    """hint 里有 ±0.6m 约束,但代码里没有 bounds 参数。
    task 失败时 gap_type=task_failed_no_code;task 成功时 gap_type=constraint_absent。
    """
    # Case A: task 失败 → task_failed_no_code
    outcomes_fail = [_make_outcome(
        purpose="建立非线性规划模型",
        task_type="optimization",
        success=False,
        hint="约束包括：Δl_j∈[-0.6,0.6]；相邻节点距离变化不超过0.07%",
        errors=["optimization failed"],
    )]
    traces = _make_traces(code_response={
        "purpose": "建立非线性规划模型",
        "code": "result = minimize(obj, x0, method='SLSQP')",
    })
    gaps_fail = _analyze_plan_vs_actual(outcomes_fail, traces, "Q2")
    assert any(g.gap_type == "task_failed_no_code" for g in gaps_fail)
    assert all(g.severity == "critical" for g in gaps_fail)

    # Case B: task 成功但代码无 bounds → constraint_absent
    outcomes_ok = [_make_outcome(
        purpose="建立非线性规划模型",
        task_type="optimization",
        success=True,
        hint="约束包括：Δl_j∈[-0.6,0.6]；相邻节点距离变化不超过0.07%",
    )]
    gaps_ok = _analyze_plan_vs_actual(outcomes_ok, traces, "Q2")
    assert any(g.gap_type == "constraint_absent" for g in gaps_ok)


def test_plan_vs_actual_no_gap_when_bounds_present() -> None:
    """hint 里有 ±0.6m 约束,代码里也有 bounds,不产生 gap。"""
    outcomes = [_make_outcome(
        purpose="优化求解",
        task_type="optimization",
        success=True,
        hint="Δl_j∈[-0.6,0.6]",
    )]
    traces = _make_traces(code_response={
        "purpose": "优化求解",
        "code": "result = minimize(obj, x0, bounds=[(-0.6, 0.6)]*n)",
    })
    gaps = _analyze_plan_vs_actual(outcomes, traces, "Q2")
    bound_gaps = [g for g in gaps if g.gap_type == "constraint_absent"
                  and "0.6" in g.planned_constraint]
    assert len(bound_gaps) == 0


def test_plan_vs_actual_skipped_task_recorded() -> None:
    """SKIPPED task 产生 task_skipped gap。"""
    outcomes = [_make_outcome(
        purpose="保存结果",
        task_type="other",
        success=False,
        stdout="[SKIPPED: upstream critical task failed]",
        hint="保存到 result.xlsx",
    )]
    gaps = _analyze_plan_vs_actual(outcomes, {}, "Q2")
    assert any(g.gap_type == "task_skipped" for g in gaps)


def test_plan_vs_actual_empty_hint_no_gap() -> None:
    """hint 为空时不产生 gap。"""
    outcomes = [_make_outcome(purpose="加载数据", hint="", success=True)]
    gaps = _analyze_plan_vs_actual(outcomes, {}, "Q1")
    assert gaps == []


# ---------------------------------------------------------------------------
# _analyze_critique_hits
# ---------------------------------------------------------------------------

def test_critique_hits_empty_when_no_critique() -> None:
    state = _make_state(critique_result={})
    hits = _analyze_critique_hits(state, {})
    assert hits == []


def test_critique_hits_marks_observed_when_task_failed() -> None:
    """critique 预测了优化约束问题,对应 task 也失败了 → observed=True。"""
    state = _make_state(critique_result={
        "critiques": [
            {"issue": "未考虑促动器伸缩量约束范围", "severity": "high",
             "suggested_fix": "加 bounds 参数"},
        ]
    })
    outcomes = {"Q2": [_make_outcome(purpose="建立优化模型求解促动器伸缩量", success=False)]}
    hits = _analyze_critique_hits(state, outcomes)
    assert len(hits) == 1
    assert hits[0].observed is True
    assert "促动器" in hits[0].observed_task or "优化" in hits[0].observed_task


def test_critique_hits_not_observed_when_all_succeed() -> None:
    """critique 预测了问题,但所有 task 都成功 → observed=False。"""
    state = _make_state(critique_result={
        "critiques": [
            {"issue": "接收比计算方向错误", "severity": "critical",
             "suggested_fix": "用 SC 方向"},
        ]
    })
    outcomes = {"Q3": [_make_outcome(purpose="计算接收比", success=True)]}
    hits = _analyze_critique_hits(state, outcomes)
    assert len(hits) == 1
    assert hits[0].observed is False


# ---------------------------------------------------------------------------
# generate_blame_report (integration)
# ---------------------------------------------------------------------------

def test_generate_blame_report_counts_skipped(tmp_path: Path) -> None:
    """SKIPPED task 计入 skipped_tasks,不计入 failed_tasks。"""
    state = _make_state(
        workspace=str(tmp_path),
        coder_outcomes={
            "Q2": [
                _make_outcome("优化求解", "optimization", False, errors=["fail"]),
                _make_outcome("保存结果", "other", False,
                              stdout="[SKIPPED: upstream critical task failed]"),
            ]
        },
    )
    report = generate_blame_report(state)
    assert report.total_tasks == 2
    assert report.failed_tasks == 1
    assert report.skipped_tasks == 1


def test_generate_blame_report_summary_not_empty(tmp_path: Path) -> None:
    state = _make_state(
        workspace=str(tmp_path),
        coder_outcomes={
            "Q1": [_make_outcome("加载数据", "other", True)],
        },
    )
    report = generate_blame_report(state)
    assert report.summary != ""


# ---------------------------------------------------------------------------
# P3-B: _check_physical_sanity
# ---------------------------------------------------------------------------

class TestCheckPhysicalSanity:

    def test_nan_flagged(self) -> None:
        assert _check_physical_sanity("t统计量: nan\np值: nan") != []

    def test_zero_ratio_flagged(self) -> None:
        assert _check_physical_sanity("接收比: 0.000000\n调节后: 0.000000") != []

    def test_zero_ratio_with_0219_not_flagged(self) -> None:
        # 0.219814 是合法的非零接收比
        out = _check_physical_sanity("调节后接收比: 0.219814\n基准球面接收比: 0.219814")
        # 不应被 zero_ratio 规则标记（因为含 0.219）
        assert all("为零" not in issue for issue in out)

    def test_huge_objective_flagged(self) -> None:
        issues = _check_physical_sanity("f(x_opt) = 16386431.3\ndifferential_evolution")
        assert any("目标函数" in i for i in issues)

    def test_clean_output_no_issues(self) -> None:
        clean = "最优角速度: 0.0996 rad/ms\n目标值: 1234.5\n压力均值: 99.9 MPa"
        assert _check_physical_sanity(clean) == []

    def test_stat_nan_flagged(self) -> None:
        issues = _check_physical_sanity("t统计量 = nan\np值 = nan\n95%置信区间: [nan, nan]")
        assert any("nan" in i.lower() for i in issues)


# ---------------------------------------------------------------------------
# P3-D: _check_consistency + compute_layered_metrics
# ---------------------------------------------------------------------------

class TestCheckConsistency:

    def test_identical_ratios_flagged(self) -> None:
        stdout = "调节后接收比: 0.219814\n基准球面接收比: 0.219814\n接收比变化: -0.000000"
        issues = _check_consistency(stdout)
        assert len(issues) > 0

    def test_different_ratios_not_flagged(self) -> None:
        stdout = "调节后接收比: 0.2898\n基准球面接收比: 0.2584\n接收比变化: 0.0314"
        issues = _check_consistency(stdout)
        assert len(issues) == 0

    def test_zero_improvement_flagged(self) -> None:
        issues = _check_consistency("接收比变化: 0.000000\n接收比提升: 0.0000%")
        assert len(issues) > 0

    def test_clean_output_no_issues(self) -> None:
        clean = "最优值: 123.4\n对比值: 156.7\n差异: 33.3"
        assert _check_consistency(clean) == []


class TestComputeLayeredMetrics:

    def test_all_pass_all_layers(self, tmp_path: Path) -> None:
        """全部真实计算且有差异的 task 应四层全过。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [_make_outcome(
                    "求解抛物面参数", "optimization", True,
                    stdout="最优值: 1234.5\n目标改善: +45%\n结果合理",
                )],
            },
        )
        m = compute_layered_metrics(state)
        assert m.total_tasks == 1
        assert m.l1_execution == 1
        assert m.l2_data == 1
        assert m.l3_physical == 1
        assert m.l4_consistent == 1

    def test_failed_task_only_in_total(self, tmp_path: Path) -> None:
        """失败 task 不进入任何层。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [_make_outcome("求解", "optimization", False, errors=["RuntimeError"])],
            },
        )
        m = compute_layered_metrics(state)
        assert m.total_tasks == 1
        assert m.l1_execution == 0
        assert m.l2_data == 0

    def test_mock_task_stops_at_l1(self, tmp_path: Path) -> None:
        """MockDataDetected 的 task 通过 L1 但卡在 L2。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [_make_outcome(
                    "验证优化", "other", True,
                    stdout="x_opt = [0.5, 310.0]",
                    errors=["MockDataDetected(except_name_error): 使用了示例数据"],
                )],
            },
        )
        m = compute_layered_metrics(state)
        assert m.l1_execution == 1
        assert m.l2_data == 0
        assert len(m.mock_tasks) == 1

    def test_nan_output_stops_at_l2(self, tmp_path: Path) -> None:
        """stdout 含 nan 的 task 通过 L1/L2 但卡在 L3。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [_make_outcome(
                    "假设检验", "hypothesis-test", True,
                    stdout="t统计量: nan\np值: nan\n",
                )],
            },
        )
        m = compute_layered_metrics(state)
        assert m.l1_execution == 1
        assert m.l2_data == 1
        assert m.l3_physical == 0
        assert len(m.physical_fails) == 1

    def test_identical_ratio_stops_at_l3(self, tmp_path: Path) -> None:
        """调节前后相同的 task 通过 L1/L2/L3 但卡在 L4。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q3": [_make_outcome(
                    "计算接收比", "simulation", True,
                    stdout="调节后接收比: 0.219814\n基准球面接收比: 0.219814\n接收比变化: -0.000000",
                )],
            },
        )
        m = compute_layered_metrics(state)
        assert m.l3_physical == 1
        assert m.l4_consistent == 0
        assert len(m.consistency_fails) == 1

    def test_skipped_task_not_counted(self, tmp_path: Path) -> None:
        """SKIPPED task 不计入任何层。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q2": [
                    _make_outcome("优化", "optimization", False, errors=["fail"]),
                    _make_outcome("保存", "other", False,
                                  stdout="[SKIPPED: upstream critical task failed]"),
                ],
            },
        )
        m = compute_layered_metrics(state)
        assert m.total_tasks == 1   # SKIPPED 不计
        assert m.l1_execution == 0

    def test_layered_metrics_in_blame_report(self, tmp_path: Path) -> None:
        """generate_blame_report 应包含 layered_metrics。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [_make_outcome("加载", "other", True, stdout="shape=(100,4)")],
            },
        )
        report = generate_blame_report(state)
        assert report.layered_metrics is not None
        assert report.layered_metrics.total_tasks == 1

    def test_layered_metrics_markdown_contains_table(self, tmp_path: Path) -> None:
        """LayeredMetrics.to_markdown 输出包含四层表格。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [_make_outcome("求解", "optimization", True, stdout="最优值: 42")],
            },
        )
        report = generate_blame_report(state)
        md = report.to_markdown()
        assert "L1 执行层" in md
        assert "L2 数据层" in md
        assert "L3 物理层" in md
        assert "L4 一致性层" in md


def test_blame_report_to_markdown_contains_sections(tmp_path: Path) -> None:
    """to_markdown 包含三个主要章节标题。"""
    state = _make_state(
        workspace=str(tmp_path),
        coder_outcomes={
            "Q2": [
                _make_outcome("优化求解", "optimization", False,
                              hint="Δl_j∈[-0.6,0.6]", errors=["fail"]),
                _make_outcome("保存结果", "other", False,
                              stdout="[SKIPPED: upstream critical task failed]"),
            ]
        },
        critique_result={
            "critiques": [
                {"issue": "约束未处理", "severity": "high", "suggested_fix": "加 bounds"},
            ]
        },
    )
    report = generate_blame_report(state)
    md = report.to_markdown()

    assert "# 责任归因报告" in md
    assert "一、失败 Task 归因" in md
    assert "二、Plan vs Actual" in md
    assert "三、Critique 命中率" in md


def test_blame_report_to_markdown_no_fabrication_on_empty(tmp_path: Path) -> None:
    """全部成功时 markdown 不包含错误章节。"""
    state = _make_state(
        workspace=str(tmp_path),
        coder_outcomes={"Q1": [_make_outcome("加载", "other", True)]},
    )
    report = generate_blame_report(state)
    md = report.to_markdown()
    assert "一、失败 Task 归因" not in md
    assert "所有 task 成功" in report.summary


# ---------------------------------------------------------------------------
# P3-A: seeded_coder_plan — PaperState 字段和 compute_layered_metrics 不受影响
# ---------------------------------------------------------------------------

def test_seeded_coder_plan_field_default_empty() -> None:
    """PaperState.seeded_coder_plan 默认为空 dict。"""
    from mcm.runtime.models import PaperState
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        state = PaperState(paper_slug="test", workspace=tmp)
        assert state.seeded_coder_plan == {}


def test_seeded_coder_plan_persists_through_save_load(tmp_path: Path) -> None:
    """seeded_coder_plan 能序列化/反序列化。"""
    from mcm.runtime.models import PaperState

    ws = str(tmp_path)
    state = PaperState(paper_slug="test-seed", workspace=ws)
    state.seeded_coder_plan = {
        "Q1": [
            {"purpose": "加载数据", "hint": "", "task_type": "other",
             "produces": [], "critical": False},
            {"purpose": "优化求解", "hint": "使用 scipy.optimize", "task_type": "optimization",
             "produces": [], "critical": True},
        ],
    }
    save_path = state.save()
    loaded = PaperState.load(save_path)
    assert loaded.seeded_coder_plan == state.seeded_coder_plan
    assert loaded.seeded_coder_plan["Q1"][1]["critical"] is True
    assert loaded.seeded_coder_plan["Q1"][1]["task_type"] == "optimization"


def test_layered_metrics_unaffected_by_seeded_plan(tmp_path: Path) -> None:
    """seeded_coder_plan 字段不影响 compute_layered_metrics 的计算。"""
    from mcm.runtime.models import PaperState
    # 直接构造 PaperState 带 seeded_coder_plan，不依赖 _make_state 的 save
    ws = str(tmp_path)
    state = PaperState(paper_slug="test-seeded", workspace=ws)
    state.coder_outcomes = {
        "Q1": [{"task_purpose": "求解", "task_type": "optimization",
                "task_hint": "", "success": True,
                "stdout_tail": "最优值: 42", "errors": [],
                "cell_ids": [], "saved_figures": [], "load_log": []}],
    }
    state.seeded_coder_plan = {
        "Q1": [{"purpose": "a", "hint": "", "task_type": "other",
                "produces": [], "critical": False}],
    }
    m = compute_layered_metrics(state)
    assert m.total_tasks == 1
    assert m.l1_execution == 1


# ============================================================================
# P5: _check_physical_sanity_structured + _check_consistency_structured
# ============================================================================

from mcm.runtime.blame import (  # noqa: E402
    _check_physical_sanity_structured,
    _check_consistency_structured,
)


class TestCheckPhysicalSanityStructured:
    """structured_metrics 路径的物理合理性检测。"""

    # ── optimization ────────────────────────────────────────────────────────

    def test_optimization_degenerate_flagged(self) -> None:
        m = {"task_type": "optimization", "x_opt_defined": True, "x_opt_eq_x0": True}
        issues = _check_physical_sanity_structured(m, "optimization")
        assert any("退化" in i for i in issues)

    def test_optimization_no_improvement_flagged(self) -> None:
        m = {"task_type": "optimization", "f_improvement_pct": -5.0}
        issues = _check_physical_sanity_structured(m, "optimization")
        assert any("未改善" in i for i in issues)

    def test_optimization_bounds_violation_flagged(self) -> None:
        m = {"task_type": "optimization", "bounds_violations": 3}
        issues = _check_physical_sanity_structured(m, "optimization")
        assert any("bounds" in i or "约束" in i for i in issues)

    def test_optimization_clean_passes(self) -> None:
        m = {"task_type": "optimization", "x_opt_eq_x0": False,
             "f_improvement_pct": 45.0, "bounds_violations": 0}
        assert _check_physical_sanity_structured(m, "optimization") == []

    # ── pde-solve ────────────────────────────────────────────────────────────

    def test_pde_nan_flagged(self) -> None:
        m = {"task_type": "pde-solve", "sol_has_nan": True, "sol_range": 0.0}
        issues = _check_physical_sanity_structured(m, "pde-solve")
        assert any("nan" in i.lower() for i in issues)

    def test_pde_zero_range_flagged(self) -> None:
        m = {"task_type": "pde-solve", "sol_has_nan": False, "sol_range": 0.0}
        issues = _check_physical_sanity_structured(m, "pde-solve")
        assert any("range" in i.lower() or "恒定" in i for i in issues)

    def test_pde_valid_solution_passes(self) -> None:
        m = {"task_type": "pde-solve", "sol_has_nan": False,
             "sol_min": 25.0, "sol_max": 220.0, "sol_range": 195.0}
        assert _check_physical_sanity_structured(m, "pde-solve") == []

    # ── simulation ───────────────────────────────────────────────────────────

    def test_simulation_zero_ratio_flagged(self) -> None:
        m = {"task_type": "simulation", "ratio_adj": 0.0, "ratio_base": 0.0}
        issues = _check_physical_sanity_structured(m, "simulation")
        assert any("零" in i or "0.0" in i for i in issues)

    def test_simulation_zero_valid_panels_flagged(self) -> None:
        m = {"task_type": "simulation", "valid_panels": 0}
        issues = _check_physical_sanity_structured(m, "simulation")
        assert any("valid_panels" in i for i in issues)

    def test_simulation_valid_passes(self) -> None:
        m = {"task_type": "simulation", "ratio_adj": 0.847, "ratio_base": 0.796,
             "valid_panels": 4300}
        assert _check_physical_sanity_structured(m, "simulation") == []

    # ── hypothesis-test ──────────────────────────────────────────────────────

    def test_hypothesis_stat_nan_flagged(self) -> None:
        m = {"task_type": "hypothesis-test", "stat_is_nan": True}
        issues = _check_physical_sanity_structured(m, "hypothesis-test")
        assert any("nan" in i.lower() for i in issues)

    def test_hypothesis_p_hat_boundary_flagged(self) -> None:
        m = {"task_type": "hypothesis-test", "p_hat": 1.0}
        issues = _check_physical_sanity_structured(m, "hypothesis-test")
        assert any("p_hat" in i for i in issues)

    def test_hypothesis_valid_passes(self) -> None:
        m = {"task_type": "hypothesis-test", "p_value": 0.03,
             "p_hat": 0.472, "stat_is_nan": False}
        assert _check_physical_sanity_structured(m, "hypothesis-test") == []

    # ── 通用：empty_dataframes ──────────────────────────────────────────────

    def test_empty_dataframe_flagged_for_any_type(self) -> None:
        m = {"task_type": "simulation", "empty_dataframes": ["result_df"],
             "ratio_adj": 0.5}
        issues = _check_physical_sanity_structured(m, "simulation")
        assert any("result_df" in i or "空" in i for i in issues)

    # ── error/empty 字段处理 ─────────────────────────────────────────────────

    def test_error_key_returns_empty(self) -> None:
        """_error 字段表示提取失败，保守返回 [] 不降级。"""
        m = {"_error": "name x_opt is not defined"}
        assert _check_physical_sanity_structured(m, "optimization") == []

    def test_empty_dict_returns_empty(self) -> None:
        assert _check_physical_sanity_structured({}, "optimization") == []

    def test_none_metrics_returns_empty(self) -> None:
        assert _check_physical_sanity_structured(None, "optimization") == []  # type: ignore[arg-type]


class TestCheckConsistencyStructured:
    """structured_metrics 路径的一致性检测（L4）。"""

    def test_simulation_identical_ratios_flagged(self) -> None:
        m = {"ratio_adj": 0.219814, "ratio_base": 0.219814}
        issues = _check_consistency_structured(m, "simulation")
        assert len(issues) == 1
        assert "0.219814" in issues[0]

    def test_simulation_different_ratios_passes(self) -> None:
        m = {"ratio_adj": 0.847, "ratio_base": 0.796}
        assert _check_consistency_structured(m, "simulation") == []

    def test_non_simulation_not_checked(self) -> None:
        """optimization 类型不做 consistency 检测。"""
        m = {"ratio_adj": 0.5, "ratio_base": 0.5}
        assert _check_consistency_structured(m, "optimization") == []

    def test_error_key_returns_empty(self) -> None:
        m = {"_error": "some error", "ratio_adj": 0.5, "ratio_base": 0.5}
        assert _check_consistency_structured(m, "simulation") == []

    def test_missing_ratio_base_not_flagged(self) -> None:
        """只有 ratio_adj 没有 ratio_base 时不触发检测。"""
        m = {"ratio_adj": 0.5}
        assert _check_consistency_structured(m, "simulation") == []


class TestComputeLayeredMetricsStructuredPath:
    """compute_layered_metrics 的 P5 structured_metrics 路径。"""

    def test_structured_metrics_overrides_stdout_for_l3(self, tmp_path) -> None:
        """当 structured_metrics 有效时，L3 检测走结构化路径而非 stdout 正则。

        场景：stdout 里没有 'nan' 但 structured_metrics 报告 stat_is_nan=True。
        预期：L3 应失败（structured 路径更准确）。
        """
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [{
                    "task_purpose": "假设检验",
                    "task_type": "hypothesis-test",
                    "task_hint": "",
                    "success": True,
                    "stdout_tail": "检验完成",   # stdout 里没有 'nan' 关键词
                    "errors": [],
                    "cell_ids": [],
                    "saved_figures": [],
                    "load_log": [],
                    "structured_metrics": {
                        "task_type": "hypothesis-test",
                        "stat_is_nan": True,   # 结构化路径检测到问题
                    },
                }],
            },
        )
        m = compute_layered_metrics(state)
        assert m.l2_data == 1
        assert m.l3_physical == 0           # structured 路径正确拦截
        assert len(m.physical_fails) == 1

    def test_structured_metrics_empty_df_stops_at_l3(self, tmp_path) -> None:
        """empty_dataframes 出现时 L3 失败。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q3": [{
                    "task_purpose": "接收比计算",
                    "task_type": "simulation",
                    "task_hint": "",
                    "success": True,
                    "stdout_tail": "调节后接收比: 0.847",
                    "errors": [],
                    "cell_ids": [],
                    "saved_figures": [],
                    "load_log": [],
                    "structured_metrics": {
                        "task_type": "simulation",
                        "ratio_adj": 0.847,
                        "ratio_base": 0.796,
                        "empty_dataframes": ["result_df"],   # 垃圾输入被检出
                    },
                }],
            },
        )
        m = compute_layered_metrics(state)
        assert m.l3_physical == 0
        assert len(m.physical_fails) == 1

    def test_structured_metrics_none_falls_back_to_stdout_regex(self, tmp_path) -> None:
        """structured_metrics=None（旧版 run）时，fallback 旧 stdout 正则路径。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [{
                    "task_purpose": "假设检验",
                    "task_type": "hypothesis-test",
                    "task_hint": "",
                    "success": True,
                    "stdout_tail": "t统计量: nan\np值: nan",
                    "errors": [],
                    "cell_ids": [],
                    "saved_figures": [],
                    "load_log": [],
                    "structured_metrics": None,   # 旧版：无此字段
                }],
            },
        )
        m = compute_layered_metrics(state)
        assert m.l3_physical == 0       # 旧正则路径仍然拦截 nan
        assert len(m.physical_fails) == 1

    def test_structured_metrics_error_falls_back_to_stdout(self, tmp_path) -> None:
        """structured_metrics 含 _error 时 fallback stdout 正则（保守不降级）。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q1": [{
                    "task_purpose": "优化",
                    "task_type": "optimization",
                    "task_hint": "",
                    "success": True,
                    "stdout_tail": "最优值: 42",   # stdout 干净
                    "errors": [],
                    "cell_ids": [],
                    "saved_figures": [],
                    "load_log": [],
                    "structured_metrics": {"_error": "NameError"},
                }],
            },
        )
        m = compute_layered_metrics(state)
        assert m.l3_physical == 1   # fallback stdout 正则，干净通过

    def test_structured_consistency_identical_ratios_stops_at_l3(self, tmp_path) -> None:
        """structured_metrics 里 ratio_adj==ratio_base，L4 失败。"""
        state = _make_state(
            workspace=str(tmp_path),
            coder_outcomes={
                "Q3": [{
                    "task_purpose": "接收比",
                    "task_type": "simulation",
                    "task_hint": "",
                    "success": True,
                    "stdout_tail": "完成",   # stdout 里没有 regex 能抓的内容
                    "errors": [],
                    "cell_ids": [],
                    "saved_figures": [],
                    "load_log": [],
                    "structured_metrics": {
                        "task_type": "simulation",
                        "ratio_adj": 0.219814,
                        "ratio_base": 0.219814,   # 相同！
                        "valid_panels": 4300,
                    },
                }],
            },
        )
        m = compute_layered_metrics(state)
        assert m.l3_physical == 1
        assert m.l4_consistent == 0
        assert len(m.consistency_fails) == 1
