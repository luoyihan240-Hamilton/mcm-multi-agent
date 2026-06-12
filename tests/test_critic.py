"""Tests for P2-4 critic agent (stage_critique + format_critique_for_modeler).

These tests do NOT call the real DeepSeek API. They monkeypatch the client
to return canned responses and verify the critic's parsing, dedup, sorting,
and prompt-injection logic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from mcm.agents import critic as critic_mod
from mcm.runtime.models import (
    PaperState,
    ProblemSpec,
    SubProblem,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _mk_state(n_subs: int = 3) -> PaperState:
    problem = ProblemSpec(
        title="FAST 主动反射面",
        background="FAST 是 500m 口径球面射电望远镜。",
        sub_problems=[
            SubProblem(id=f"Q{i+1}", statement=f"问题{i+1}描述", problem_types=[])
            for i in range(n_subs)
        ],
    )
    state = PaperState(paper_slug="test", workspace="/tmp/test")
    state.problem = problem
    return state


def _mk_client(responses: list[str]) -> MagicMock:
    """Build a mock DeepSeekClient that returns canned responses in order."""
    client = MagicMock()
    call_count = 0

    async def _complete(req):
        nonlocal call_count
        resp = MagicMock()
        resp.content = responses[min(call_count, len(responses) - 1)]
        resp.cost_usd = 0.01
        resp.input_tokens = 100
        resp.output_tokens = 200
        call_count += 1
        return resp

    client.complete = _complete
    return client


_SAMPLE_CRITIQUES = [
    {
        "severity": "critical",
        "category": "physics",
        "issue": "节点投影方向错误,应沿径向而非欧氏最近点",
        "evidence": "促动器沿基准球面径向安装",
        "suggested_fix": "用径向线与抛物面求交点",
    },
    {
        "severity": "high",
        "category": "math",
        "issue": "Q3入射光方向应为SC方向而非天顶",
        "evidence": "题目要求观测方向α=36.795°,β=78.169°",
        "suggested_fix": "用ŝ=(sinβcosα,sinβsinα,cosβ)作为入射方向",
    },
    {
        "severity": "medium",
        "category": "data",
        "issue": "CSV文件为GBK编码,需显式指定",
        "evidence": "国赛附件历年均为GBK",
        "suggested_fix": "pd.read_csv(path, encoding='gbk')",
    },
]


# ── Tests ─────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_critique_returns_sorted_by_severity() -> None:
    """Critiques are sorted critical→high→medium→low."""
    state = _mk_state()
    client = _mk_client([json.dumps(_SAMPLE_CRITIQUES)] * 2)

    result = await critic_mod.critique_problem_understanding(
        state, client=client, n_samples=1
    )

    critiques = result["critiques"]
    assert len(critiques) >= 1
    severities = [c["severity"] for c in critiques]
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    assert severities == sorted(severities, key=lambda s: order.get(s, 9))


@pytest.mark.asyncio
async def test_critique_deduplicates_across_runs() -> None:
    """Same issue appearing in both runs is deduplicated."""
    state = _mk_state()
    # Both runs return identical critiques
    client = _mk_client([json.dumps(_SAMPLE_CRITIQUES)] * 2)

    result = await critic_mod.critique_problem_understanding(
        state, client=client, n_samples=2
    )

    # Should have 3 unique issues, not 6
    assert len(result["critiques"]) == 3
    assert result["runs"] == 2


@pytest.mark.asyncio
async def test_critique_handles_wrapped_json() -> None:
    """Handles {'critiques': [...]} wrapper shape from some models."""
    state = _mk_state()
    wrapped = json.dumps({"critiques": _SAMPLE_CRITIQUES[:2]})
    client = _mk_client([wrapped])

    result = await critic_mod.critique_problem_understanding(
        state, client=client, n_samples=1
    )
    assert len(result["critiques"]) == 2


@pytest.mark.asyncio
async def test_critique_handles_markdown_fences() -> None:
    """Strips ```json ... ``` fences before parsing."""
    state = _mk_state()
    fenced = "```json\n" + json.dumps(_SAMPLE_CRITIQUES[:1]) + "\n```"
    client = _mk_client([fenced])

    result = await critic_mod.critique_problem_understanding(
        state, client=client, n_samples=1
    )
    assert len(result["critiques"]) == 1


@pytest.mark.asyncio
async def test_critique_non_blocking_on_api_failure() -> None:
    """If DeepSeek call raises, returns empty critiques without raising."""
    state = _mk_state()
    client = MagicMock()

    async def _fail(req):
        raise RuntimeError("API timeout")

    client.complete = _fail

    result = await critic_mod.critique_problem_understanding(
        state, client=client, n_samples=2
    )
    assert result["critiques"] == []
    assert result["runs"] == 0
    assert result["cost_usd"] == 0.0


@pytest.mark.asyncio
async def test_critique_skips_when_no_problem() -> None:
    """Returns empty result immediately if state.problem is None."""
    state = PaperState(paper_slug="test", workspace="/tmp/test")
    client = MagicMock()

    result = await critic_mod.critique_problem_understanding(
        state, client=client, n_samples=2
    )
    assert result["critiques"] == []
    assert result["runs"] == 0


def test_format_critique_for_modeler_contains_all_issues() -> None:
    """Formatted block contains all issue texts and severity labels."""
    result = {
        "critiques": _SAMPLE_CRITIQUES,
        "n_critical": 1,
        "n_high": 1,
    }
    md = critic_mod.format_critique_for_modeler(result)

    assert "CRITICAL" in md
    assert "HIGH" in md
    assert "节点投影方向错误" in md
    assert "Q3入射光方向" in md
    assert "CSV文件为GBK编码" in md
    assert "建模时必须逐条回应" in md


def test_format_critique_empty_returns_empty_string() -> None:
    """Empty critique list returns empty string (no injection)."""
    result = {"critiques": [], "n_critical": 0, "n_high": 0}
    assert critic_mod.format_critique_for_modeler(result) == ""


@pytest.mark.asyncio
async def test_critique_counts_critical_and_high() -> None:
    """n_critical and n_high are correctly counted."""
    state = _mk_state()
    client = _mk_client([json.dumps(_SAMPLE_CRITIQUES)])

    result = await critic_mod.critique_problem_understanding(
        state, client=client, n_samples=1
    )
    assert result["n_critical"] == 1
    assert result["n_high"] == 1


# ============================================================================
# P8-B: 双视角 critique 测试
# ============================================================================

def test_judge_and_hunter_system_prompts_are_different() -> None:
    """_SYSTEM_JUDGE 和 _SYSTEM_HUNTER 内容必须不同（真异构，不是同视角重复）。"""
    assert critic_mod._SYSTEM_JUDGE != critic_mod._SYSTEM_HUNTER


def test_system_backward_compat_alias() -> None:
    """_SYSTEM 是 _SYSTEM_JUDGE 的向后兼容别名。"""
    assert critic_mod._SYSTEM is critic_mod._SYSTEM_JUDGE


@pytest.mark.asyncio
async def test_dual_perspective_calls_complete_twice() -> None:
    """双视角改动后 client.complete 应被调用 2 次（各视角一次）。"""
    state = _mk_state()
    call_count = {"n": 0}

    async def _complete(req):
        call_count["n"] += 1
        resp = MagicMock()
        resp.content = json.dumps(_SAMPLE_CRITIQUES)
        resp.cost_usd = 0.01
        resp.input_tokens = 100
        resp.output_tokens = 200
        return resp

    client = MagicMock()
    client.complete = _complete

    result = await critic_mod.critique_problem_understanding(state, client=client)
    assert call_count["n"] == 2, (
        f"Expected 2 calls (judge + hunter), got {call_count['n']}"
    )


@pytest.mark.asyncio
async def test_dual_perspective_judge_uses_judge_prompt() -> None:
    """第一次调用的 system prompt 应来自 _SYSTEM_JUDGE。"""
    state = _mk_state()
    captured_systems: list[str] = []

    async def _complete(req):
        captured_systems.append(req.messages[0]["content"])
        resp = MagicMock()
        resp.content = json.dumps(_SAMPLE_CRITIQUES)
        resp.cost_usd = 0.01
        resp.input_tokens = 100
        resp.output_tokens = 200
        return resp

    client = MagicMock()
    client.complete = _complete

    await critic_mod.critique_problem_understanding(state, client=client)
    assert len(captured_systems) == 2
    assert critic_mod._SYSTEM_JUDGE in captured_systems
    assert critic_mod._SYSTEM_HUNTER in captured_systems


@pytest.mark.asyncio
async def test_dual_perspective_dedup_across_perspectives() -> None:
    """两个视角返回相同 issue 时，dedup 后只保留一条。"""
    state = _mk_state()
    duplicate_issue = {
        "severity": "critical",
        "category": "physics",
        "issue": "节点投影方向错误,应沿径向而非欧氏最近点",
        "evidence": "same",
        "suggested_fix": "same",
    }

    async def _complete(req):
        resp = MagicMock()
        resp.content = json.dumps([duplicate_issue])
        resp.cost_usd = 0.01
        resp.input_tokens = 100
        resp.output_tokens = 200
        return resp

    client = MagicMock()
    client.complete = _complete

    result = await critic_mod.critique_problem_understanding(state, client=client)
    # 两个视角各返回 1 条相同 issue → dedup 后应只有 1 条
    assert len(result["critiques"]) == 1


@pytest.mark.asyncio
async def test_dual_perspective_merges_unique_issues() -> None:
    """两个视角各返回不同 issue，合并后都保留。"""
    state = _mk_state()
    judge_issue = {
        "severity": "critical", "category": "physics",
        "issue": "judge视角发现的问题：物理约束缺失",
        "evidence": "e1", "suggested_fix": "f1",
    }
    hunter_issue = {
        "severity": "high", "category": "dependency",
        "issue": "hunter视角发现的问题：Q3依赖Q2输出未说明",
        "evidence": "e2", "suggested_fix": "f2",
    }
    call_idx = {"i": 0}

    async def _complete(req):
        call_idx["i"] += 1
        resp = MagicMock()
        resp.content = json.dumps(
            [judge_issue] if call_idx["i"] == 1 else [hunter_issue]
        )
        resp.cost_usd = 0.01
        resp.input_tokens = 100
        resp.output_tokens = 200
        return resp

    client = MagicMock()
    client.complete = _complete

    result = await critic_mod.critique_problem_understanding(state, client=client)
    issues = [c["issue"] for c in result["critiques"]]
    assert any("judge" in i for i in issues)
    assert any("hunter" in i for i in issues)
    assert result["runs"] == 2


@pytest.mark.asyncio
async def test_dual_perspective_one_fails_gracefully() -> None:
    """一个视角调用失败时，另一个的结果仍然返回，runs=1。"""
    state = _mk_state()
    call_idx = {"i": 0}

    async def _complete(req):
        call_idx["i"] += 1
        if call_idx["i"] == 2:
            raise RuntimeError("simulated hunter failure")
        resp = MagicMock()
        resp.content = json.dumps(_SAMPLE_CRITIQUES)
        resp.cost_usd = 0.01
        resp.input_tokens = 100
        resp.output_tokens = 200
        return resp

    client = MagicMock()
    client.complete = _complete

    result = await critic_mod.critique_problem_understanding(state, client=client)
    assert result["runs"] == 1
    assert len(result["critiques"]) > 0
