"""Tests for Coder task_type + L3 deterministic 拼接 (Phase 1.3)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from mcm.agents.coder import CoderTask, _append_l3_validation_tasks
from mcm.runtime.instincts import Instinct, InstinctTags


def _l3(id_: str, types: list[str]) -> Instinct:
    return Instinct(
        id=id_,
        domain="common-pitfall",
        layer="L3",
        status="promoted",
        trigger=f"{id_} trigger",
        action=f"{id_} action body",
        confidence=0.85,
        source="X",
        tags=InstinctTags(domain=[], trigger_task_type=types),
    )


def test_coder_task_default_task_type_is_other() -> None:
    """CoderTask.task_type 默认 'other',旧调用兼容。"""
    t = CoderTask(sub_problem_id="Q1", purpose="加载数据")
    assert t.task_type == "other"


def test_coder_task_accepts_task_type() -> None:
    t = CoderTask(sub_problem_id="Q1", purpose="跑 GA", task_type="optimization")
    assert t.task_type == "optimization"


def test_l3_appended_after_optimization_task() -> None:
    """task_type=optimization 命中 L3,验证 task 紧跟其后。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="加载", task_type="other"),
        CoderTask(sub_problem_id="Q1", purpose="跑 GA", task_type="optimization"),
    ]
    fake_instincts = [_l3("opt-degenerate", ["optimization"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1")

    assert len(out) == 3
    assert out[0].purpose == "加载"
    assert out[1].purpose == "跑 GA"
    assert "[L3验证]" in out[2].purpose
    assert "opt-degenerate" in out[2].purpose
    assert "opt-degenerate action body" == out[2].hint


def test_l3_not_appended_when_no_match() -> None:
    """task_type 不在任何 L3 trigger 列表里时,不拼接。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="加载", task_type="other"),
        CoderTask(sub_problem_id="Q1", purpose="画图", task_type="other"),
    ]
    fake_instincts = [_l3("opt-degenerate", ["optimization"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1")

    assert len(out) == 2  # 没拼接


def test_same_l3_only_appended_once_per_sub() -> None:
    """同 sub-problem 内同一 L3 只插一次,防止两个 optimization task 各拼一份。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="GA Q1a", task_type="optimization"),
        CoderTask(sub_problem_id="Q1", purpose="SA Q1b", task_type="optimization"),
    ]
    fake_instincts = [_l3("opt-degenerate", ["optimization"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1")

    # 只有一次 [L3验证]
    l3_count = sum(1 for t in out if "[L3验证]" in t.purpose)
    assert l3_count == 1


def test_multiple_l3_for_different_task_types() -> None:
    """不同 task_type 各自命中各自的 L3。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="GA", task_type="optimization"),
        CoderTask(sub_problem_id="Q1", purpose="PDE", task_type="pde-solve"),
    ]
    fake_instincts = [
        _l3("opt-degenerate", ["optimization"]),
        _l3("pde-boundary", ["pde-solve"]),
    ]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1")

    assert len(out) == 4
    assert "opt-degenerate" in out[1].purpose
    assert "pde-boundary" in out[3].purpose


def test_l3_validation_task_has_other_type_no_recursion() -> None:
    """验证 task 自己 task_type=other,不会引发再次 L3 拼接(防止递归)。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="GA", task_type="optimization"),
    ]
    fake_instincts = [_l3("opt-degenerate", ["optimization"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1")

    assert out[1].task_type == "other"


def test_l3_append_safe_when_load_fails() -> None:
    """load_instincts 抛异常时降级返回原列表,不阻断 pipeline。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="GA", task_type="optimization"),
    ]

    def _boom():
        raise RuntimeError("knowledge dir missing")

    with patch("mcm.runtime.instincts.load_instincts", side_effect=_boom):
        out = _append_l3_validation_tasks(tasks, "Q1")

    assert out == tasks


def test_unknown_task_type_does_not_match() -> None:
    """task_type=garbage 不在白名单,不会触发任何 L3。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="X", task_type="garbage"),
    ]
    fake_instincts = [_l3("opt", ["optimization"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1")

    assert out == tasks


def test_l3_keyword_inference_rescues_other_with_pde_purpose() -> None:
    """Phase 1.6b: task_type=other 但 purpose 含 'Crank-Nicolson' → 推断 pde-solve,L3 出手。"""
    tasks = [
        CoderTask(
            sub_problem_id="Q1",
            purpose="基线对照:用 Crank-Nicolson 计算固定厚度温度",
            hint="",
            task_type="other",
        ),
    ]
    fake_instincts = [_l3("pde-boundary", ["pde-solve"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1")

    assert len(out) == 2
    assert "pde-boundary" in out[1].purpose


def test_l3_keyword_inference_optimization_in_hint() -> None:
    """关键词在 hint 里也能命中。"""
    tasks = [
        CoderTask(
            sub_problem_id="Q2",
            purpose="计算最优厚度",
            hint="使用 scipy.optimize.minimize_scalar 二分搜索",
            task_type="other",
        ),
    ]
    fake_instincts = [_l3("opt-degenerate", ["optimization"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q2")

    assert len(out) == 2
    assert "opt-degenerate" in out[1].purpose


def test_l3_keyword_inference_no_match_keeps_other() -> None:
    """purpose+hint 都没 PDE/优化关键词时,task_type=other 仍不触发 L3。"""
    tasks = [
        CoderTask(
            sub_problem_id="Q1",
            purpose="加载并清洗数据",
            hint="读 Excel 文件,处理缺失",
            task_type="other",
        ),
    ]
    fake_instincts = [_l3("pde-boundary", ["pde-solve"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1")

    assert out == tasks


# === Phase 2.2 tests: inject_mode=pre + domain 双条件 ===


def _l3_pre(id_: str, types: list[str], domains: list[str], action: str = "# template body") -> Instinct:
    return Instinct(
        id=id_,
        domain="solver-recipe",
        layer="L3",
        status="promoted",
        inject_mode="pre",
        trigger=f"{id_} trigger",
        action=action,
        confidence=0.85,
        source="X",
        tags=InstinctTags(domain=domains, trigger_task_type=types),
    )


def test_l3_pre_mode_prepends_template_to_hint() -> None:
    """inject_mode=pre 的 L3 不新增 task,而是把模板拼到原 task hint 头部。"""
    tasks = [
        CoderTask(
            sub_problem_id="Q1",
            purpose="求解 PDE",
            hint="用 Crank-Nicolson",
            task_type="pde-solve",
        ),
    ]
    fake_instincts = [
        _l3_pre("cn-1d-template", ["pde-solve"], ["heat-transfer"], action="A = build_matrix()"),
    ]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1", domain="heat-transfer")

    assert len(out) == 1                       # pre 不新增 task
    assert "[L3模板 cn-1d-template]" in out[0].hint
    assert "A = build_matrix()" in out[0].hint
    assert "用 Crank-Nicolson" in out[0].hint   # 原 hint 保留


def test_l3_pre_mode_requires_domain_match() -> None:
    """pre L3 的 tags.domain 非空时,sub.domain 不命中则不注入。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="求解 PDE", hint="", task_type="pde-solve"),
    ]
    fake_instincts = [
        _l3_pre("cn-1d-template", ["pde-solve"], ["heat-transfer"], action="HEAT_BODY"),
    ]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        # domain 不匹配
        out_miss = _append_l3_validation_tasks(tasks, "Q1", domain="finance")
    assert "HEAT_BODY" not in out_miss[0].hint

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        # domain=None 时也不注入(L3 声明了 domain 但 sub 没 domain)
        out_none = _append_l3_validation_tasks(tasks, "Q1", domain=None)
    assert "HEAT_BODY" not in out_none[0].hint


def test_l3_post_mode_without_domain_still_works() -> None:
    """post 模式的 L3 tags.domain 为空时,不参与 domain 过滤(向后兼容)。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="跑 GA", hint="", task_type="optimization"),
    ]
    # 原有 _l3 helper 生成 tags.domain=[]
    fake_instincts = [_l3("opt-degenerate", ["optimization"])]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1", domain="finance")

    # tags.domain=[] 不参与过滤,仍触发
    assert len(out) == 2
    assert "[L3验证]" in out[1].purpose


def test_l3_pre_and_post_coexist() -> None:
    """同一 task_type 可以同时有 pre 模板和 post 验证两条 L3,各司其职。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="求解 PDE", hint="原 hint", task_type="pde-solve"),
    ]
    fake_instincts = [
        _l3_pre("cn-template", ["pde-solve"], ["heat-transfer"], action="TEMPLATE"),
        _l3("pde-check", ["pde-solve"]),       # post 模式,默认 tags.domain=[]
    ]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1", domain="heat-transfer")

    assert len(out) == 2                       # 原 task + 1 个 post 验证 task
    assert "TEMPLATE" in out[0].hint           # pre 拼到原 task hint
    assert "[L3验证]" in out[1].purpose        # post 是新 task


# === P2-5: L2 coder pre 注入测试 ===

from mcm.runtime.instincts import Instinct, InstinctTags


def _l2_coder(id_: str, domains: list[str], action: str = "# L2 body") -> Instinct:
    """构造 inject_at=['code'] 的 L2 instinct。"""
    return Instinct(
        id=id_,
        domain="geometry-optics",
        layer="L2",
        status="promoted",
        trigger=f"{id_} trigger",
        action=action,
        confidence=0.90,
        source="CUMCM-2021-A",
        tags=InstinctTags(domain=domains, trigger_task_type=[]),
        inject_at=["model", "code"],
    )


def test_l2_coder_instinct_injected_to_first_task() -> None:
    """inject_at=['code'] 的 L2 instinct 注入到第一个 task 的 hint 头部。"""
    tasks = [
        CoderTask(sub_problem_id="Q2", purpose="加载数据", hint="原 hint", task_type="other"),
        CoderTask(sub_problem_id="Q2", purpose="优化求解", hint="", task_type="optimization"),
    ]
    fake_instincts = [_l2_coder("radial-proj", ["geometry"], action="RADIAL_BODY")]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q2", domain="geometry")

    assert len(out) == 2                          # 不新增 task
    assert "[L2领域规则 radial-proj]" in out[0].hint
    assert "RADIAL_BODY" in out[0].hint
    assert "原 hint" in out[0].hint               # 原 hint 保留
    # 第二个 task 不重复注入
    assert "[L2领域规则" not in out[1].hint


def test_l2_coder_instinct_domain_filter() -> None:
    """domain 不命中时 L2 coder instinct 不注入。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="加载", hint="", task_type="other"),
    ]
    fake_instincts = [_l2_coder("radial-proj", ["geometry"], action="RADIAL_BODY")]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1", domain="finance")

    assert "RADIAL_BODY" not in out[0].hint


def test_l2_coder_instinct_only_once_across_tasks() -> None:
    """多个 task 时 L2 coder instinct 只注入到第一个 task。"""
    tasks = [
        CoderTask(sub_problem_id="Q2", purpose="task1", hint="h1", task_type="other"),
        CoderTask(sub_problem_id="Q2", purpose="task2", hint="h2", task_type="other"),
        CoderTask(sub_problem_id="Q2", purpose="task3", hint="h3", task_type="other"),
    ]
    fake_instincts = [_l2_coder("radial-proj", ["geometry"], action="RADIAL_BODY")]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q2", domain="geometry")

    injected_count = sum(1 for t in out if "RADIAL_BODY" in t.hint)
    assert injected_count == 1
    assert "RADIAL_BODY" in out[0].hint


def test_l2_coder_multiple_instincts_all_in_first_task() -> None:
    """多条 L2 coder instinct 都拼到第一个 task。"""
    tasks = [
        CoderTask(sub_problem_id="Q2", purpose="加载", hint="原", task_type="other"),
    ]
    fake_instincts = [
        _l2_coder("radial-proj", ["geometry"], action="RADIAL"),
        _l2_coder("coord-rot", ["geometry"], action="COORD_ROT"),
    ]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q2", domain="geometry")

    assert "RADIAL" in out[0].hint
    assert "COORD_ROT" in out[0].hint
    assert "原" in out[0].hint


def test_l2_coder_global_instinct_no_domain_constraint() -> None:
    """tags.domain=[] 的 L2 instinct 全局注入,不受 domain 限制。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="加载 CSV", hint="", task_type="other"),
    ]
    global_inst = Instinct(
        id="csv-encoding",
        domain="common-pitfall",
        layer="L2",
        status="promoted",
        trigger="读取中文 CSV",
        action="GBK_TEMPLATE",
        confidence=0.95,
        source="CUMCM-2021-A",
        tags=InstinctTags(domain=[], trigger_task_type=[]),
        inject_at=["code"],
    )

    with patch("mcm.runtime.instincts.load_instincts", return_value=[global_inst]):
        out = _append_l3_validation_tasks(tasks, "Q1", domain="finance")

    assert "GBK_TEMPLATE" in out[0].hint


def test_l2_coder_coexists_with_l3_pre() -> None:
    """L2 coder pre 和 L3 pre 可以同时注入同一个 task。"""
    tasks = [
        CoderTask(sub_problem_id="Q1", purpose="求解 PDE", hint="原", task_type="pde-solve"),
    ]
    fake_instincts = [
        _l2_coder("geo-rule", ["heat-transfer"], action="L2_BODY"),
        _l3_pre("cn-template", ["pde-solve"], ["heat-transfer"], action="L3_BODY"),
    ]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks(tasks, "Q1", domain="heat-transfer")

    assert len(out) == 1
    assert "L2_BODY" in out[0].hint
    assert "L3_BODY" in out[0].hint
    assert "原" in out[0].hint


def test_l2_coder_no_inject_when_no_tasks() -> None:
    """空 task 列表时不崩溃。"""
    fake_instincts = [_l2_coder("radial-proj", ["geometry"], action="RADIAL")]

    with patch("mcm.runtime.instincts.load_instincts", return_value=fake_instincts):
        out = _append_l3_validation_tasks([], "Q1", domain="geometry")

    assert out == []


def test_optimization_keyword_inference_geometry() -> None:
    """P2-5: 几何优化关键词(促动器/伸缩量)能推断出 optimization task_type。"""
    from mcm.runtime.instincts import _infer_task_type

    assert _infer_task_type("调节促动器伸缩量使节点贴近抛物面", "") == "optimization"
    assert _infer_task_type("非线性规划求解节点位移", "") == "optimization"
    assert _infer_task_type("最小化节点到抛物面距离平方和", "") == "optimization"
