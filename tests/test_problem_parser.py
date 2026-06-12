"""Tests for ProblemParser domain field (Phase 1.2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcm.runtime.models import LLMResponse, SubProblem


def _mk_resp(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="chat",
        input_tokens=10,
        output_tokens=10,
        cost_usd=0.0,
        duration_sec=0.01,
    )


def test_subproblem_domain_default_none() -> None:
    """SubProblem.domain 默认 None,不破坏旧调用。"""
    sub = SubProblem(id="Q1", statement="...", problem_types=[])
    assert sub.domain is None


def test_subproblem_accepts_domain() -> None:
    """SubProblem 接受 domain 字段并保持。"""
    sub = SubProblem(id="Q1", statement="...", problem_types=[], domain="heat-transfer")
    assert sub.domain == "heat-transfer"


@pytest.mark.asyncio
async def test_parse_problem_extracts_domain(tmp_path: Path) -> None:
    """parse_problem 把 LLM 输出的 domain 字段填入 SubProblem。"""
    from mcm.agents.problem_parser import parse_problem

    problem_file = tmp_path / "p.txt"
    problem_file.write_text("题目原文(略)", encoding="utf-8")

    fake_responses = iter([
        _mk_resp('{"title": "T", "year": 2020, "problem_letter": "A", "background": "bg"}'),
        _mk_resp(
            '{"sub_problems": [{"id": "Q1", "statement": "求温度场", '
            '"problem_types": ["mechanism"], "domain": "heat-transfer", '
            '"known_quantities": [], "unknown_quantities": [], '
            '"deliverables": []}]}'
        ),
        _mk_resp('{"data_file_mapping": []}'),
    ])

    async def fake_llm(_req):
        return next(fake_responses)

    spec = await parse_problem(problem_file, [], llm=fake_llm)

    assert len(spec.sub_problems) == 1
    assert spec.sub_problems[0].domain == "heat-transfer"


@pytest.mark.asyncio
async def test_parse_problem_missing_domain_falls_back_to_none(tmp_path: Path) -> None:
    """LLM 没给 domain 字段时,SubProblem.domain = None 而非崩。"""
    from mcm.agents.problem_parser import parse_problem

    problem_file = tmp_path / "p.txt"
    problem_file.write_text("题目原文", encoding="utf-8")

    fake_responses = iter([
        _mk_resp('{"title": "T", "year": null, "problem_letter": null, "background": ""}'),
        _mk_resp(
            '{"sub_problems": [{"id": "Q1", "statement": "...", '
            '"problem_types": ["other"]}]}'  # 故意不给 domain
        ),
        _mk_resp('{"data_file_mapping": []}'),
    ])

    async def fake_llm(_req):
        return next(fake_responses)

    spec = await parse_problem(problem_file, [], llm=fake_llm)

    assert spec.sub_problems[0].domain is None
