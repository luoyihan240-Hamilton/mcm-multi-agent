"""Tests for mcm.agents.writer — P8-A: _format_structured_metrics injection.

These tests are pure unit tests (no LLM calls, no kernel).
They verify that:
  1. _format_structured_metrics returns correct formatted strings per task_type
  2. None / empty / _error inputs are handled gracefully
  3. exec_block in write_model_solve contains structured metrics when available
"""

from __future__ import annotations

import pytest

from mcm.agents.writer import _format_structured_metrics


# ---------------------------------------------------------------------------
# _format_structured_metrics — pure function tests
# ---------------------------------------------------------------------------

class TestFormatStructuredMetricsNone:

    def test_none_returns_empty(self) -> None:
        assert _format_structured_metrics(None) == ""

    def test_empty_dict_returns_empty(self) -> None:
        assert _format_structured_metrics({}) == ""

    def test_error_key_returns_label_zh(self) -> None:
        r = _format_structured_metrics({"_error": "NameError"}, "zh")
        assert "结构化提取失败" in r

    def test_error_key_returns_label_en(self) -> None:
        r = _format_structured_metrics({"_error": "NameError"}, "en")
        assert "Structured extraction failed" in r


class TestFormatStructuredMetricsOptimization:

    def test_f_improvement_pct_formatted(self) -> None:
        r = _format_structured_metrics({
            "task_type": "optimization",
            "f_improvement_pct": 91.5234,
        })
        assert "f_improvement_pct" in r
        assert "91.52" in r

    def test_x_opt_max_abs_formatted(self) -> None:
        r = _format_structured_metrics({
            "task_type": "optimization",
            "x_opt_max_abs": 300.4,
        })
        assert "x_opt_max_abs" in r
        assert "300.4" in r

    def test_bounds_violations_shown(self) -> None:
        r = _format_structured_metrics({
            "task_type": "optimization",
            "bounds_violations": 3,
        })
        assert "bounds_violations" in r
        assert "3" in r

    def test_x_opt_eq_x0_shown(self) -> None:
        r = _format_structured_metrics({
            "task_type": "optimization",
            "x_opt_eq_x0": True,
        })
        assert "x_opt_eq_x0" in r
        assert "True" in r

    def test_missing_fields_skipped(self) -> None:
        """只有部分字段时，缺失字段不出现在输出里。"""
        r = _format_structured_metrics({
            "task_type": "optimization",
            "f_improvement_pct": 45.0,
            # x_opt_max_abs 缺失
        })
        assert "f_improvement_pct" in r
        assert "x_opt_max_abs" not in r

    def test_no_fields_present_returns_empty(self) -> None:
        """task_type=optimization 但没有任何已知字段 → 返回空。"""
        r = _format_structured_metrics({"task_type": "optimization"})
        assert r == ""


class TestFormatStructuredMetricsPdeSolve:

    def test_sol_min_max_formatted(self) -> None:
        r = _format_structured_metrics({
            "task_type": "pde-solve",
            "sol_min": 20.0,
            "sol_max": 250.0,
        })
        assert "sol_min" in r
        assert "sol_max" in r
        assert "20.0000" in r

    def test_sol_has_nan_shown(self) -> None:
        r = _format_structured_metrics({
            "task_type": "pde-solve",
            "sol_has_nan": True,
        })
        assert "sol_has_nan" in r
        assert "True" in r


class TestFormatStructuredMetricsSimulation:

    def test_ratio_adj_base_formatted(self) -> None:
        r = _format_structured_metrics({
            "task_type": "simulation",
            "ratio_adj": 0.847012,
            "ratio_base": 0.796543,
        })
        assert "ratio_adj" in r
        assert "0.847012" in r
        assert "ratio_base" in r

    def test_valid_panels_shown(self) -> None:
        r = _format_structured_metrics({
            "task_type": "simulation",
            "valid_panels": 4300,
        })
        assert "valid_panels" in r
        assert "4300" in r


class TestFormatStructuredMetricsHypothesisTest:

    def test_p_value_formatted(self) -> None:
        r = _format_structured_metrics({
            "task_type": "hypothesis-test",
            "p_value": 0.0012,
        })
        assert "p_value" in r
        assert "0.0012" in r

    def test_p_hat_formatted(self) -> None:
        r = _format_structured_metrics({
            "task_type": "hypothesis-test",
            "p_hat": 0.472,
        })
        assert "p_hat" in r

    def test_stat_is_nan_shown(self) -> None:
        r = _format_structured_metrics({
            "task_type": "hypothesis-test",
            "stat_is_nan": False,
        })
        assert "stat_is_nan" in r


class TestFormatStructuredMetricsFitting:

    def test_rmse_formatted(self) -> None:
        r = _format_structured_metrics({
            "task_type": "fitting",
            "rmse": 0.0342,
        })
        assert "rmse" in r
        assert "0.0342" in r

    def test_r2_formatted(self) -> None:
        r = _format_structured_metrics({
            "task_type": "fitting",
            "r2": 0.9876,
        })
        assert "r2" in r


class TestFormatStructuredMetricsEmptyDataframes:

    def test_empty_dataframes_shown_for_simulation(self) -> None:
        r = _format_structured_metrics({
            "task_type": "simulation",
            "empty_dataframes": ["result_df"],
            "ratio_adj": 0.5,
        })
        assert "result_df" in r
        assert "空DataFrame" in r or "Empty DataFrames" in r

    def test_empty_dataframes_shown_for_optimization(self) -> None:
        r = _format_structured_metrics({
            "task_type": "optimization",
            "empty_dataframes": ["nodes_df", "panels_df"],
        })
        assert "nodes_df" in r

    def test_empty_dataframes_en_label(self) -> None:
        r = _format_structured_metrics(
            {"task_type": "simulation", "empty_dataframes": ["df"]},
            language="en"
        )
        assert "Empty DataFrames" in r or "WARNING" in r

    def test_no_empty_dataframes_not_in_output(self) -> None:
        r = _format_structured_metrics({
            "task_type": "simulation",
            "ratio_adj": 0.847,
        })
        assert "empty_dataframes" not in r
        assert "空DataFrame" not in r


class TestFormatStructuredMetricsLanguage:

    def test_zh_label_for_error(self) -> None:
        r = _format_structured_metrics({"_error": "x"}, "zh")
        assert "结构化提取失败" in r

    def test_en_label_for_error(self) -> None:
        r = _format_structured_metrics({"_error": "x"}, "en")
        assert "Structured extraction failed" in r

    def test_default_language_is_zh(self) -> None:
        """默认语言为中文，_error 标签应是中文。"""
        r = _format_structured_metrics({"_error": "x"})
        assert "结构化提取失败" in r


# ---------------------------------------------------------------------------
# Integration: exec_block in write_model_solve contains structured metrics
# ---------------------------------------------------------------------------

def test_exec_block_contains_structured_metrics_when_present() -> None:
    """write_model_solve 的 exec_block 应包含 structured_metrics 的精确数值。

    用 _format_structured_metrics 直接验证格式逻辑，不调用 LLM。
    """
    sm = {
        "task_type": "optimization",
        "f_improvement_pct": 91.5,
        "x_opt_max_abs": 300.4,
        "bounds_violations": 0,
        "x_opt_eq_x0": False,
    }
    formatted = _format_structured_metrics(sm, "zh")
    assert "f_improvement_pct" in formatted
    assert "91.50" in formatted
    assert "x_opt_max_abs" in formatted
    assert "300.4000" in formatted
    assert "bounds_violations" in formatted
    assert "x_opt_eq_x0" in formatted


def test_exec_block_empty_when_no_structured_metrics() -> None:
    """outcomes 里 structured_metrics=None 时，_format_structured_metrics 返回空。"""
    assert _format_structured_metrics(None, "zh") == ""
    assert _format_structured_metrics(None, "en") == ""


def test_exec_block_handles_mixed_outcomes() -> None:
    """部分 task 有 structured_metrics，部分没有，不 crash。"""
    outcomes = [
        {"task_purpose": "加载数据", "success": True, "stdout_tail": "ok",
         "structured_metrics": None},
        {"task_purpose": "优化求解", "success": True, "stdout_tail": "x_opt=[1,2]",
         "structured_metrics": {"task_type": "optimization", "f_improvement_pct": 45.0}},
        {"task_purpose": "验证", "success": False, "stdout_tail": "error",
         "structured_metrics": {}},
    ]
    for o in outcomes:
        r = _format_structured_metrics(o.get("structured_metrics"), "zh")
        assert isinstance(r, str)   # 不 crash，返回字符串
