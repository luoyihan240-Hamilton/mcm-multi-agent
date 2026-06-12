"""Tests for mcm.runtime.instinct_feedback.

覆盖范围：
  - collect_run_signals: L3验证 task 的信号采集（success/fail/l3_pass/l3_fail）
  - apply_signals_to_yaml: confidence 更新、validated_by 追加、counter_examples 追加
  - status 晋升（candidate→promoted）和降级（promoted→deprecated）
  - ruamel.yaml 写回保留文件（文件确实被修改）
  - 幂等性：同一 contest_slug 重复运行不重复追加
  - 不存在的 instinct_id 跳过，不 crash
  - writing-style (layer=L2, inject_at=[]) instinct 不产生信号（无 L3验证 task）
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from mcm.runtime.instinct_feedback import (
    FeedbackResult,
    InstinctSignal,
    _CONF_FLOOR,
    _CONF_PENALTY,
    _CONF_REWARD,
    _DEPRECATE_MAX_CONFIDENCE,
    _DEPRECATE_MIN_COUNTERS,
    _PROMOTE_MIN_CONFIDENCE,
    _PROMOTE_MIN_VALIDATED,
    _dedup_list,
    apply_signals_to_yaml,
    collect_run_signals,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_state(coder_outcomes: dict) -> MagicMock:
    state = MagicMock()
    state.coder_outcomes = coder_outcomes
    return state


def _make_outcome(
    purpose: str,
    success: bool,
    task_type: str = "optimization",
    structured_metrics: dict | None = None,
    errors: list | None = None,
) -> dict:
    return {
        "task_purpose": purpose,
        "task_type": task_type,
        "task_hint": "",
        "success": success,
        "stdout_tail": "",
        "errors": errors or [],
        "cell_ids": [],
        "saved_figures": [],
        "load_log": [],
        "structured_metrics": structured_metrics,
    }


def _write_instinct_yaml(path: Path, data: dict) -> None:
    """Write a minimal valid v3 instinct YAML."""
    path.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False),
                    encoding="utf-8")


def _read_instinct_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _make_instinct_data(
    id: str,
    layer: str = "L3",
    status: str = "candidate",
    confidence: float = 0.70,
    validated_by: list | None = None,
    counter_examples: list | None = None,
) -> dict:
    return {
        "id": id,
        "domain": "test",
        "layer": layer,
        "status": status,
        "inject_mode": "post",
        "inject_scope": "task_type",
        "trigger": "test trigger",
        "action": "print('test')",
        "why": "test",
        "confidence": confidence,
        "source": "CUMCM-2020-A",
        "validated_by": validated_by or [],
        "counter_examples": counter_examples or [],
        "tags": {"domain": [], "trigger_task_type": ["optimization"], "keywords": []},
        "inject_at": [],
    }


# ---------------------------------------------------------------------------
# collect_run_signals
# ---------------------------------------------------------------------------

class TestCollectRunSignals:

    def test_l3_verify_task_success_produces_task_success_signal(self) -> None:
        state = _make_state({
            "Q1": [_make_outcome(
                "[L3验证] optimization-not-degenerate-check: 运行优化后",
                success=True,
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        assert any(s.signal_type == "task_success"
                   and s.instinct_id == "optimization-not-degenerate-check" for s in sigs)

    def test_l3_verify_task_fail_produces_task_fail_signal(self) -> None:
        state = _make_state({
            "Q2": [_make_outcome(
                "[L3验证] optimization-not-degenerate-check: 运行优化后",
                success=False,
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        assert any(s.signal_type == "task_fail" for s in sigs)
        assert not any(s.signal_type == "task_success" for s in sigs)

    def test_non_l3_task_ignored(self) -> None:
        """普通 task（purpose 不含 [L3验证] 前缀）不产生信号。"""
        state = _make_state({
            "Q1": [_make_outcome("加载数据", success=True)],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        assert sigs == []

    def test_l3_pass_signal_when_structured_metrics_clean(self) -> None:
        """task_success + structured_metrics 无物理报警 → 额外 l3_pass 信号。"""
        state = _make_state({
            "Q1": [_make_outcome(
                "[L3验证] optimization-not-degenerate-check: 优化",
                success=True,
                task_type="optimization",
                structured_metrics={
                    "task_type": "optimization",
                    "x_opt_eq_x0": False,
                    "f_improvement_pct": 45.0,
                    "bounds_violations": 0,
                },
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        types = {s.signal_type for s in sigs}
        assert "task_success" in types
        assert "l3_pass" in types
        assert "l3_fail" not in types

    def test_l3_fail_signal_when_structured_metrics_has_issue(self) -> None:
        """task_success + structured_metrics 有物理报警 → l3_fail 信号。"""
        state = _make_state({
            "Q1": [_make_outcome(
                "[L3验证] optimization-not-degenerate-check: 优化",
                success=True,
                task_type="optimization",
                structured_metrics={
                    "task_type": "optimization",
                    "x_opt_eq_x0": True,   # 退化
                },
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        types = {s.signal_type for s in sigs}
        assert "task_success" in types
        assert "l3_fail" in types
        assert "l3_pass" not in types

    def test_structured_metrics_none_no_l3_signal(self) -> None:
        """structured_metrics=None 时只产生 task_success，无 l3 信号。"""
        state = _make_state({
            "Q1": [_make_outcome(
                "[L3验证] pde-boundary-check: PDE 边界",
                success=True,
                structured_metrics=None,
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2018-A")
        types = {s.signal_type for s in sigs}
        assert "task_success" in types
        assert "l3_pass" not in types
        assert "l3_fail" not in types

    def test_structured_metrics_with_error_key_no_l3_signal(self) -> None:
        """structured_metrics 含 _error 时不产生 l3 信号（unknown，保守）。"""
        state = _make_state({
            "Q1": [_make_outcome(
                "[L3验证] optimization-not-degenerate-check: 优化",
                success=True,
                structured_metrics={"_error": "NameError: x_opt"},
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        types = {s.signal_type for s in sigs}
        assert "task_success" in types
        assert "l3_pass" not in types

    def test_multiple_subs_and_tasks(self) -> None:
        """多子问题多 task，信号各自独立。"""
        state = _make_state({
            "Q1": [
                _make_outcome("[L3验证] optimization-not-degenerate-check: 优化Q1", True),
                _make_outcome("加载数据Q1", True),
            ],
            "Q2": [
                _make_outcome("[L3验证] pde-boundary-check: PDE边界Q2", False),
            ],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        ids = {s.instinct_id for s in sigs}
        assert "optimization-not-degenerate-check" in ids
        assert "pde-boundary-check" in ids
        sub_ids = {s.sub_problem_id for s in sigs}
        assert "Q1" in sub_ids
        assert "Q2" in sub_ids

    def test_instinct_id_parsed_correctly(self) -> None:
        """instinct_id 正确从 purpose 里提取（冒号前的部分）。"""
        state = _make_state({
            "Q1": [_make_outcome(
                "[L3验证] csv-encoding-chinese-columns: 读取 CSV 时",
                success=True,
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2018-A")
        assert all(s.instinct_id == "csv-encoding-chinese-columns" for s in sigs)

    def test_contest_slug_propagated(self) -> None:
        state = _make_state({
            "Q1": [_make_outcome("[L3验证] pde-boundary-check: PDE", success=True)],
        })
        sigs = collect_run_signals(state, "CUMCM-2019-A")
        assert all(s.contest_slug == "CUMCM-2019-A" for s in sigs)


# ---------------------------------------------------------------------------
# apply_signals_to_yaml — confidence 更新
# ---------------------------------------------------------------------------

class TestApplySignalsConfidence:

    def test_task_success_increases_confidence(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check", confidence=0.70))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "purpose", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        expected = 0.70 + _CONF_REWARD * (1.0 - 0.70)
        assert abs(data["confidence"] - expected) < 1e-4

    def test_task_fail_decreases_confidence(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check", confidence=0.80))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_fail", "purpose", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert abs(data["confidence"] - (0.80 - _CONF_PENALTY)) < 1e-4

    def test_confidence_floor_respected(self, tmp_path: Path) -> None:
        """多次 task_fail 不应让 confidence 低于 _CONF_FLOOR。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check", confidence=0.20))
        sigs = [
            InstinctSignal("opt-check", "CUMCM-2021-A", "task_fail", "p", "Q1"),
            InstinctSignal("opt-check", "CUMCM-2021-A", "task_fail", "p", "Q2"),
        ]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["confidence"] >= _CONF_FLOOR

    def test_confidence_ceiling_respected(self, tmp_path: Path) -> None:
        """多次 task_success 不应超过 1.0。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check", confidence=0.99))
        sigs = [
            InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1"),
            InstinctSignal("opt-check", "CUMCM-2021-A", "l3_pass", "p", "Q1"),
        ]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["confidence"] <= 1.0

    def test_l3_pass_also_increases_confidence(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        start = 0.75
        _write_instinct_yaml(p, _make_instinct_data("opt-check", confidence=start))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "l3_pass", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["confidence"] > start

    def test_l3_fail_decreases_confidence(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check", confidence=0.85))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "l3_fail", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["confidence"] < 0.85


# ---------------------------------------------------------------------------
# apply_signals_to_yaml — validated_by + counter_examples
# ---------------------------------------------------------------------------

class TestApplySignalsLists:

    def test_task_success_appends_validated_by(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check", validated_by=["CUMCM-2020-A"]))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert "CUMCM-2021-A" in data["validated_by"]
        assert "CUMCM-2020-A" in data["validated_by"]  # 旧的保留

    def test_task_fail_appends_counter_examples(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check"))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_fail", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert "CUMCM-2021-A" in data["counter_examples"]

    def test_l3_fail_appends_counter_examples(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check"))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "l3_fail", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert "CUMCM-2021-A" in data["counter_examples"]

    def test_idempotent_same_slug_not_duplicated(self, tmp_path: Path) -> None:
        """同一 contest_slug 跑两次，validated_by 只出现一次。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check", validated_by=["CUMCM-2021-A"]))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["validated_by"].count("CUMCM-2021-A") == 1

    def test_task_success_does_not_append_counter(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check"))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert "CUMCM-2021-A" not in data["counter_examples"]


# ---------------------------------------------------------------------------
# apply_signals_to_yaml — status 晋升 / 降级
# ---------------------------------------------------------------------------

class TestApplySignalsStatus:

    def test_candidate_promotes_when_conditions_met(self, tmp_path: Path) -> None:
        """candidate + 已有 1 条 validated_by + confidence 已接近阈值 → task_success 追加第 2 条 → promoted。"""
        p = tmp_path / "opt.yaml"
        # 起始 confidence 设为 0.73，一次 reward 后约 0.743...
        # 需要两次正向信号才能过 0.75；改为直接给 task_success + l3_pass 两个信号
        _write_instinct_yaml(p, _make_instinct_data(
            "opt-check",
            status="candidate",
            confidence=0.73,
            validated_by=["CUMCM-2020-A"],
        ))
        # 两个正向信号：task_success + l3_pass，合计约 0.73 + 0.05*(1-0.73) + 0.05*(1-0.7435) ≈ 0.756
        sigs = [
            InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "purpose", "Q1"),
            InstinctSignal("opt-check", "CUMCM-2021-A", "l3_pass", "purpose", "Q1"),
        ]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["confidence"] >= _PROMOTE_MIN_CONFIDENCE
        assert len(data["validated_by"]) >= _PROMOTE_MIN_VALIDATED
        assert data["status"] == "promoted"

    def test_candidate_stays_candidate_when_single_validation(self, tmp_path: Path) -> None:
        """只有 1 条 validated_by → 不晋升。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data(
            "opt-check", status="candidate", confidence=0.50, validated_by=[],
        ))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["status"] == "candidate"

    def test_candidate_stays_candidate_when_counter_exists(self, tmp_path: Path) -> None:
        """有反例 → 即使有足够验证也不晋升。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data(
            "opt-check", status="candidate", confidence=0.80,
            validated_by=["CUMCM-2020-A", "CUMCM-2019-A"],
            counter_examples=["CUMCM-2018-A"],
        ))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["status"] == "candidate"

    def test_promoted_degrades_on_low_confidence(self, tmp_path: Path) -> None:
        """promoted + confidence 被惩罚到 < 0.50 → deprecated。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data(
            "opt-check", status="promoted", confidence=0.60,
        ))
        # 三次 task_fail 把 confidence 压到 < 0.50
        sigs = [
            InstinctSignal("opt-check", "CUMCM-2021-A", "task_fail", "p", "Q1"),
            InstinctSignal("opt-check", "CUMCM-2021-A", "task_fail", "p", "Q2"),
            InstinctSignal("opt-check", "CUMCM-2021-A", "task_fail", "p", "Q3"),
        ]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["confidence"] < _DEPRECATE_MAX_CONFIDENCE
        assert data["status"] == "deprecated"

    def test_promoted_degrades_on_two_counters(self, tmp_path: Path) -> None:
        """promoted + counter_examples ≥ 2 → deprecated（即使 confidence 还高）。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data(
            "opt-check", status="promoted", confidence=0.85,
            counter_examples=["CUMCM-2020-A"],
        ))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_fail", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert len(data["counter_examples"]) >= _DEPRECATE_MIN_COUNTERS
        assert data["status"] == "deprecated"

    def test_promoted_stays_promoted_on_success(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data(
            "opt-check", status="promoted", confidence=0.88,
            validated_by=["CUMCM-2020-A"],
        ))
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["status"] == "promoted"


# ---------------------------------------------------------------------------
# apply_signals_to_yaml — 边界情况
# ---------------------------------------------------------------------------

class TestApplySignalsEdgeCases:

    def test_unknown_instinct_id_does_not_crash(self, tmp_path: Path) -> None:
        """不存在的 instinct_id → 静默跳过，不 crash。"""
        sigs = [InstinctSignal("nonexistent-id", "CUMCM-2021-A", "task_success", "p", "Q1")]
        results = apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        assert results == []

    def test_no_change_when_no_signals(self, tmp_path: Path) -> None:
        p = tmp_path / "opt.yaml"
        orig = _make_instinct_data("opt-check", confidence=0.80)
        _write_instinct_yaml(p, orig)
        results = apply_signals_to_yaml([], knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert abs(data["confidence"] - 0.80) < 1e-6
        assert results == []

    def test_file_actually_modified(self, tmp_path: Path) -> None:
        """apply 后 YAML 文件应该实际被修改（mtime 变化 or 内容变化）。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data("opt-check", confidence=0.70,
                                                      validated_by=[]))
        content_before = p.read_text(encoding="utf-8")
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        content_after = p.read_text(encoding="utf-8")
        assert content_before != content_after

    def test_yaml_fields_not_clobbered(self, tmp_path: Path) -> None:
        """写回后 trigger / action / why 等字段不被删除。"""
        orig = _make_instinct_data("opt-check", confidence=0.70)
        orig["trigger"] = "这是触发条件，不应被删除"
        orig["action"] = "print('这是模板代码，不应被删除')"
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, orig)
        sigs = [InstinctSignal("opt-check", "CUMCM-2021-A", "task_success", "p", "Q1")]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        data = _read_instinct_yaml(p)
        assert data["trigger"] == "这是触发条件，不应被删除"
        assert "这是模板代码" in data["action"]

    def test_multiple_instincts_updated_independently(self, tmp_path: Path) -> None:
        """多条 instinct 各自独立更新，互不影响。"""
        p1 = tmp_path / "inst1.yaml"
        p2 = tmp_path / "inst2.yaml"
        _write_instinct_yaml(p1, _make_instinct_data("inst1", confidence=0.70))
        _write_instinct_yaml(p2, _make_instinct_data("inst2", confidence=0.80))
        sigs = [
            InstinctSignal("inst1", "CUMCM-2021-A", "task_success", "p1", "Q1"),
            InstinctSignal("inst2", "CUMCM-2021-A", "task_fail", "p2", "Q2"),
        ]
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)
        d1 = _read_instinct_yaml(p1)
        d2 = _read_instinct_yaml(p2)
        assert d1["confidence"] > 0.70   # 正向
        assert d2["confidence"] < 0.80   # 负向


# ---------------------------------------------------------------------------
# FeedbackResult helpers
# ---------------------------------------------------------------------------

class TestFeedbackResult:

    def test_changed_when_confidence_differs(self) -> None:
        r = FeedbackResult("id", "/p", 0.70, 0.75, "candidate", "candidate",
                           False, False)
        assert r.changed()

    def test_not_changed_when_identical(self) -> None:
        r = FeedbackResult("id", "/p", 0.70, 0.70, "candidate", "candidate",
                           False, False)
        assert not r.changed()

    def test_changed_when_status_differs(self) -> None:
        r = FeedbackResult("id", "/p", 0.80, 0.80, "candidate", "promoted",
                           False, False)
        assert r.changed()


# ---------------------------------------------------------------------------
# _dedup_list
# ---------------------------------------------------------------------------

def test_dedup_list_removes_duplicates() -> None:
    assert _dedup_list(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_dedup_list_preserves_order() -> None:
    assert _dedup_list(["c", "a", "b"]) == ["c", "a", "b"]


def test_dedup_list_empty() -> None:
    assert _dedup_list([]) == []


# ---------------------------------------------------------------------------
# Integration: collect → apply round-trip on real-ish state
# ---------------------------------------------------------------------------

class TestRoundTrip:

    def test_full_round_trip_success(self, tmp_path: Path) -> None:
        """collect_run_signals → apply_signals_to_yaml 端到端：
        一次成功运行后 validated_by 追加，confidence 上升。"""
        p = tmp_path / "opt.yaml"
        _write_instinct_yaml(p, _make_instinct_data(
            "optimization-not-degenerate-check",
            confidence=0.85,
            validated_by=["CUMCM-2020-A"],
        ))
        state = _make_state({
            "Q1": [_make_outcome(
                "[L3验证] optimization-not-degenerate-check: 优化后验证",
                success=True,
                task_type="optimization",
                structured_metrics={
                    "task_type": "optimization",
                    "x_opt_eq_x0": False,
                    "f_improvement_pct": 91.5,
                    "bounds_violations": 0,
                },
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        results = apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)

        assert len(results) == 1 or len(results) > 0
        data = _read_instinct_yaml(p)
        assert "CUMCM-2021-A" in data["validated_by"]
        assert data["confidence"] > 0.85

    def test_full_round_trip_failure_adds_counter(self, tmp_path: Path) -> None:
        """L3验证 task 失败 → counter_examples 追加，confidence 下降。"""
        p = tmp_path / "pde.yaml"
        _write_instinct_yaml(p, _make_instinct_data(
            "pde-boundary-check",
            confidence=0.85,
            validated_by=["CUMCM-2018-A"],
        ))
        state = _make_state({
            "Q1": [_make_outcome(
                "[L3验证] pde-boundary-check: PDE 边界条件",
                success=False,
                task_type="pde-solve",
            )],
        })
        sigs = collect_run_signals(state, "CUMCM-2021-A")
        apply_signals_to_yaml(sigs, knowledge_dir=tmp_path)

        data = _read_instinct_yaml(p)
        assert "CUMCM-2021-A" in data["counter_examples"]
        assert data["confidence"] < 0.85
