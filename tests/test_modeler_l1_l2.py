"""Tests for Modeler three-layer instinct injection (Phase 1.4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mcm.agents.modeler import _render_instincts_block
from mcm.runtime.orchestrator import _contest_source_slug
from mcm.runtime.models import ProblemSpec


def _write_l1(dir_: Path, name: str, status: str, source: str) -> None:
    payload = {
        "id": name,
        "domain": "L1-meta",
        "layer": "L1",
        "status": status,
        "trigger": f"{name} 触发",
        "action": f"{name} 操作",
        "confidence": 0.7,
        "source": source,
        "tags": {"domain": [], "trigger_task_type": []},
    }
    (dir_ / f"{name}.yaml").write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")


def _write_l2(dir_: Path, name: str, domains: list[str]) -> None:
    payload = {
        "id": name,
        "domain": "modeling-method",
        "layer": "L2",
        "status": "promoted",
        "trigger": f"{name} 触发",
        "action": f"{name} 操作",
        "confidence": 0.85,
        "source": "X",
        "tags": {"domain": domains, "trigger_task_type": []},
    }
    (dir_ / f"{name}.yaml").write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")


def test_contest_source_slug_canonical() -> None:
    """contest+year+letter 拼成 CUMCM-2018-A 形式。"""
    p = ProblemSpec(title="t", contest="cumcm", year=2018, problem_letter="A",
                    background="", sub_problems=[])
    assert _contest_source_slug(p) == "CUMCM-2018-A"


def test_contest_source_slug_returns_none_when_missing_meta() -> None:
    """缺 year/letter 时返回 None,不拼半拉子。"""
    p = ProblemSpec(title="t", contest="cumcm", background="", sub_problems=[])
    assert _contest_source_slug(p) is None


def test_render_instincts_block_includes_promoted_l1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """promoted L1 不论 domain 都注入 modeler。"""
    knowledge = tmp_path / "instincts"
    knowledge.mkdir()
    _write_l1(knowledge, "simpler-first", status="promoted", source="X")

    # 让 load_instincts 默认目录指向 tmp
    monkeypatch.setattr(
        "mcm.runtime.instincts._default_knowledge_dir",
        lambda: knowledge,
    )

    out = _render_instincts_block(domain="finance", contest_source_slug="CUMCM-2018-A")

    assert "通用建模原则" in out
    assert "simpler-first" in out


def test_render_instincts_block_l2_domain_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """L2 仅在 domain 命中时进入 modeler。"""
    knowledge = tmp_path / "instincts"
    knowledge.mkdir()
    _write_l2(knowledge, "biot-judge", domains=["heat-transfer"])

    monkeypatch.setattr(
        "mcm.runtime.instincts._default_knowledge_dir",
        lambda: knowledge,
    )

    # 命中
    hit = _render_instincts_block(domain="heat-transfer", contest_source_slug=None)
    assert "biot-judge" in hit

    # 不命中
    miss = _render_instincts_block(domain="finance", contest_source_slug=None)
    assert "biot-judge" not in miss


def test_render_instincts_block_candidate_l1_only_cross_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """candidate L1 仅在 contest_source_slug ≠ instinct.source 时入场。"""
    knowledge = tmp_path / "instincts"
    knowledge.mkdir()
    _write_l1(knowledge, "exp", status="candidate", source="CUMCM-2020-A")

    monkeypatch.setattr(
        "mcm.runtime.instincts._default_knowledge_dir",
        lambda: knowledge,
    )

    # 同 source 不入场
    same = _render_instincts_block(domain="any", contest_source_slug="CUMCM-2020-A")
    assert "exp" not in same

    # 跨 source 入场,带实验中标记
    cross = _render_instincts_block(domain="any", contest_source_slug="CUMCM-2018-A")
    assert "实验性原则" in cross
    assert "[实验中,谨慎参考]" in cross
    assert "exp" in cross


def test_render_instincts_block_returns_empty_when_no_knowledge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """knowledge 目录不存在时降级为空字符串,不阻塞 modeler。"""
    monkeypatch.setattr(
        "mcm.runtime.instincts._default_knowledge_dir",
        lambda: tmp_path / "nonexistent",
    )

    out = _render_instincts_block(domain="x", contest_source_slug=None)
    assert out == ""
