"""Tests for the v3 three-layer instinct loader/selector (Phase 1.1)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mcm.runtime.instincts import (
    Instinct,
    load_instincts,
    render_for_modeler_prompt,
    select_for_modeler,
    select_l3_for_task,
)


def _write_instinct(dir_: Path, name: str, payload: dict) -> Path:
    path = dir_ / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def _make_l1(status: str = "promoted", id_: str = "simpler-first", source: str = "X") -> dict:
    return {
        "id": id_,
        "domain": "L1-meta",
        "layer": "L1",
        "status": status,
        "trigger": "选择模型时",
        "action": "先跑最简模型",
        "confidence": 0.7,
        "source": source,
        "tags": {"domain": [], "trigger_task_type": []},
    }


def _make_l2(domain: list[str], id_: str = "biot-judge", status: str = "promoted") -> dict:
    return {
        "id": id_,
        "domain": "modeling-method",
        "layer": "L2",
        "status": status,
        "trigger": "热传导建模",
        "action": "算 Biot 数选模型",
        "confidence": 0.85,
        "source": "CUMCM-2020-A",
        "tags": {"domain": domain, "trigger_task_type": []},
    }


def _make_l3(types: list[str], id_: str = "opt-degenerate", status: str = "promoted") -> dict:
    return {
        "id": id_,
        "domain": "common-pitfall",
        "layer": "L3",
        "status": status,
        "trigger": "优化后",
        "action": "assert x_opt != x0",
        "confidence": 0.85,
        "source": "CUMCM-2020-A",
        "tags": {"domain": [], "trigger_task_type": types},
    }


def test_load_instincts_round_trip(tmp_path: Path) -> None:
    """v3 instinct yaml 能被加载为 Instinct 对象,并保留所有字段。"""
    _write_instinct(tmp_path, "a", _make_l1())
    _write_instinct(tmp_path, "b", _make_l2(["heat-transfer"]))
    _write_instinct(tmp_path, "c", _make_l3(["optimization"]))

    insts = load_instincts(tmp_path)

    assert len(insts) == 3
    layers = sorted(i.layer for i in insts)
    assert layers == ["L1", "L2", "L3"]
    biot = next(i for i in insts if i.layer == "L2")
    assert biot.tags.domain == ["heat-transfer"]
    opt = next(i for i in insts if i.layer == "L3")
    assert opt.tags.trigger_task_type == ["optimization"]


def test_load_skips_v2_legacy_entries(tmp_path: Path) -> None:
    """无 layer 字段的 v2 旧 instinct 被跳过,不参与三层注入。"""
    legacy = {"id": "old", "domain": "common-pitfall", "confidence": 0.8}  # 无 layer
    _write_instinct(tmp_path, "legacy", legacy)
    _write_instinct(tmp_path, "new", _make_l1())

    insts = load_instincts(tmp_path)

    assert len(insts) == 1
    assert insts[0].id == "simpler-first"


def test_select_modeler_promoted_l1_always_in() -> None:
    """promoted L1 不论 domain 都入场。"""
    insts = [Instinct.model_validate(_make_l1(status="promoted"))]

    out = select_for_modeler(insts, domain="finance")

    assert len(out["promoted_l1"]) == 1
    assert out["candidate_l1"] == []
    assert out["l2"] == []


def test_select_modeler_candidate_l1_only_cross_domain() -> None:
    """candidate L1 只在跨 domain 时入场(本题 source ≠ instinct.source)。"""
    insts = [Instinct.model_validate(_make_l1(status="candidate", source="CUMCM-2020-A"))]

    # 同 source: 不入场
    out_same = select_for_modeler(insts, domain="heat-transfer", source_for_cross_domain="CUMCM-2020-A")
    assert out_same["candidate_l1"] == []

    # 跨 source: 入场
    out_cross = select_for_modeler(insts, domain="optimization", source_for_cross_domain="CUMCM-2018-A")
    assert len(out_cross["candidate_l1"]) == 1


def test_select_modeler_l2_strict_domain_match() -> None:
    """L2 仅在 tags.domain 严格命中当前 domain 时入场,跨域不入。"""
    insts = [Instinct.model_validate(_make_l2(["heat-transfer", "传热"]))]

    # 命中
    out_hit = select_for_modeler(insts, domain="heat-transfer")
    assert len(out_hit["l2"]) == 1

    # 别名命中
    out_alias = select_for_modeler(insts, domain="传热")
    assert len(out_alias["l2"]) == 1

    # 不命中
    out_miss = select_for_modeler(insts, domain="finance")
    assert out_miss["l2"] == []

    # domain=None 不命中(防止把所有 L2 误塞)
    out_none = select_for_modeler(insts, domain=None)
    assert out_none["l2"] == []


def test_select_l3_by_task_type_hit_and_miss() -> None:
    """L3 严格按 trigger_task_type 命中。task_type=other 永不触发。"""
    insts = [
        Instinct.model_validate(_make_l3(["optimization"], id_="opt")),
        Instinct.model_validate(_make_l3(["pde-solve", "simulation"], id_="pde")),
    ]

    # optimization 命中第一条
    hits_opt = select_l3_for_task(insts, "optimization")
    assert len(hits_opt) == 1 and hits_opt[0].id == "opt"

    # pde-solve 命中第二条
    hits_pde = select_l3_for_task(insts, "pde-solve")
    assert len(hits_pde) == 1 and hits_pde[0].id == "pde"

    # simulation 也命中第二条(共享 trigger)
    hits_sim = select_l3_for_task(insts, "simulation")
    assert len(hits_sim) == 1 and hits_sim[0].id == "pde"

    # other 永不触发
    assert select_l3_for_task(insts, "other") == []

    # 未知 task_type 不触发
    assert select_l3_for_task(insts, "garbage-type") == []


def test_deprecated_never_returned() -> None:
    """deprecated 状态的 instinct 在所有选择器中都不返回。"""
    deprecated_l1 = _make_l1(status="promoted")  # 先 promoted
    deprecated_l1_inst = Instinct.model_validate({**deprecated_l1, "status": "deprecated"})
    deprecated_l3_inst = Instinct.model_validate({**_make_l3(["optimization"]), "status": "deprecated"})

    out = select_for_modeler([deprecated_l1_inst], domain="any")
    assert out["promoted_l1"] == []
    assert out["candidate_l1"] == []

    assert select_l3_for_task([deprecated_l3_inst], "optimization") == []


def test_render_for_modeler_prompt_skips_empty_blocks() -> None:
    """空列表的块不出现标题(避免空 ## 标题污染 prompt)。"""
    promoted = [Instinct.model_validate(_make_l1(status="promoted"))]

    rendered = render_for_modeler_prompt(promoted, [], [], domain="heat-transfer")

    assert "通用建模原则" in rendered
    assert "实验性原则" not in rendered
    assert "本领域规则" not in rendered


def test_render_for_modeler_prompt_marks_candidates() -> None:
    """candidate L1 必须带 [实验中,谨慎参考] 前缀。"""
    candidate = [Instinct.model_validate(_make_l1(status="candidate"))]

    rendered = render_for_modeler_prompt([], candidate, [], domain=None)

    assert "[实验中,谨慎参考]" in rendered


# === P2-5: select_l2_for_coder 测试 ===

from mcm.runtime.instincts import select_l2_for_coder


def _make_l2_with_inject(domain: list[str], inject_at: list[str], id_: str = "geo-rule") -> dict:
    return {
        "id": id_,
        "domain": "geometry-optics",
        "layer": "L2",
        "status": "promoted",
        "trigger": "几何光学建模",
        "action": "径向投影计算伸缩量",
        "confidence": 0.90,
        "source": "CUMCM-2021-A",
        "tags": {"domain": domain, "trigger_task_type": []},
        "inject_at": inject_at,
    }


def test_select_l2_for_coder_domain_match() -> None:
    """inject_at 包含 'code' 且 domain 命中时返回。"""
    inst = Instinct.model_validate(_make_l2_with_inject(["geometry", "optics"], ["model", "code"]))
    result = select_l2_for_coder([inst], domain="geometry")
    assert len(result) == 1
    assert result[0].id == "geo-rule"


def test_select_l2_for_coder_domain_miss() -> None:
    """domain 不命中时不返回。"""
    inst = Instinct.model_validate(_make_l2_with_inject(["geometry", "optics"], ["model", "code"]))
    result = select_l2_for_coder([inst], domain="finance")
    assert result == []


def test_select_l2_for_coder_no_inject_at_code() -> None:
    """inject_at 不含 'code' 时不返回。"""
    inst = Instinct.model_validate(_make_l2_with_inject(["geometry"], ["model"]))
    result = select_l2_for_coder([inst], domain="geometry")
    assert result == []


def test_select_l2_for_coder_global_no_domain() -> None:
    """tags.domain=[] 的 L2 instinct 视为全局,任何 domain 都返回。"""
    inst = Instinct.model_validate(_make_l2_with_inject([], ["code"], id_="csv-encoding"))
    # 有 domain 时也返回
    assert len(select_l2_for_coder([inst], domain="geometry")) == 1
    assert len(select_l2_for_coder([inst], domain="finance")) == 1


def test_select_l2_for_coder_global_domain_none() -> None:
    """tags.domain=[] 的全局 instinct 在 domain=None 时也返回。"""
    inst = Instinct.model_validate(_make_l2_with_inject([], ["code"], id_="csv-encoding"))
    result = select_l2_for_coder([inst], domain=None)
    assert len(result) == 1


def test_select_l2_for_coder_domain_required_but_none() -> None:
    """tags.domain 非空但 domain=None 时不返回。"""
    inst = Instinct.model_validate(_make_l2_with_inject(["geometry"], ["code"]))
    result = select_l2_for_coder([inst], domain=None)
    assert result == []


def test_select_l2_for_coder_skips_l3() -> None:
    """L3 instinct 不被 select_l2_for_coder 返回。"""
    l3_inst = Instinct.model_validate({
        "id": "opt-check",
        "domain": "common-pitfall",
        "layer": "L3",
        "status": "promoted",
        "trigger": "优化",
        "action": "assert",
        "confidence": 0.85,
        "source": "X",
        "tags": {"domain": ["geometry"], "trigger_task_type": ["optimization"]},
        "inject_at": ["code"],
    })
    result = select_l2_for_coder([l3_inst], domain="geometry")
    assert result == []


def test_select_l2_for_coder_skips_deprecated() -> None:
    """deprecated 状态不返回。"""
    inst = Instinct.model_validate({**_make_l2_with_inject(["geometry"], ["code"]), "status": "deprecated"})
    result = select_l2_for_coder([inst], domain="geometry")
    assert result == []


# ── P2-9: inject_scope=global 测试 ──────────────────────────────────────────

def _make_l3_global_pre(id_: str = "csv-encoding") -> dict:
    return {
        "id": id_,
        "domain": "common-pitfall",
        "layer": "L3",
        "status": "promoted",
        "inject_mode": "pre",
        "inject_scope": "global",
        "trigger": "读取中文 CSV",
        "action": "import pandas as pd\ndef load_attachment(f): return pd.read_csv(f, encoding='gbk')",
        "confidence": 0.97,
        "source": "CUMCM-2021-A",
        "tags": {"domain": [], "trigger_task_type": []},
    }


def test_inject_scope_global_fires_on_other_task() -> None:
    """inject_scope=global 的 L3 instinct 在 task_type=other 时也返回。"""
    inst = Instinct.model_validate(_make_l3_global_pre())
    result = select_l3_for_task([inst], "other", purpose="加载附件数据", hint="")
    assert len(result) == 1
    assert result[0].id == "csv-encoding"


def test_inject_scope_global_fires_on_optimization_task() -> None:
    """inject_scope=global 的 L3 instinct 在 task_type=optimization 时也返回。"""
    inst = Instinct.model_validate(_make_l3_global_pre())
    result = select_l3_for_task([inst], "optimization", purpose="优化节点坐标", hint="")
    assert len(result) == 1


def test_inject_scope_global_domain_filter_still_applies() -> None:
    """inject_scope=global 但 tags.domain 非空时,domain 过滤仍然生效。"""
    inst = Instinct.model_validate({
        **_make_l3_global_pre(),
        "tags": {"domain": ["geometry"], "trigger_task_type": []},
    })
    # domain 命中
    assert len(select_l3_for_task([inst], "other", domain="geometry")) == 1
    # domain 不命中
    assert len(select_l3_for_task([inst], "other", domain="finance")) == 0
    # domain=None 时不命中(有 domain 约束)
    assert len(select_l3_for_task([inst], "other", domain=None)) == 0


def test_inject_scope_global_no_domain_fires_everywhere() -> None:
    """inject_scope=global + tags.domain=[] 时,任何 domain 都返回。"""
    inst = Instinct.model_validate(_make_l3_global_pre())
    assert len(select_l3_for_task([inst], "other", domain="geometry")) == 1
    assert len(select_l3_for_task([inst], "other", domain="finance")) == 1
    assert len(select_l3_for_task([inst], "other", domain=None)) == 1


def test_inject_scope_default_is_task_type() -> None:
    """inject_scope 默认值为 task_type,不影响现有行为。"""
    inst = Instinct.model_validate({
        "id": "opt-check",
        "domain": "common-pitfall",
        "layer": "L3",
        "status": "promoted",
        "inject_mode": "post",
        "trigger": "优化",
        "action": "assert x_opt is not None",
        "confidence": 0.85,
        "source": "X",
        "tags": {"domain": [], "trigger_task_type": ["optimization"]},
    })
    # inject_scope 默认 task_type,other task 不触发
    assert len(select_l3_for_task([inst], "other", purpose="加载数据", hint="")) == 0
    # optimization task 触发
    assert len(select_l3_for_task([inst], "optimization")) == 1
