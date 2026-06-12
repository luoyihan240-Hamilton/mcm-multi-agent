"""Orchestrator smoke tests — verify wiring end-to-end without real LLM / kernel.

Focus:
1. Persisted fields (assumptions, symbols, coder_outcomes) survive save/load
2. stage_parse produces a valid ProblemSpec with stubbed LLM
3. stage_model aggregates assumptions + symbols across sub-problems
4. stage_write consumes persisted coder_outcomes (no __dict__ hacks)

We stub DeepSeekClient.complete so no network traffic occurs. We skip
stage_code and stage_plot (they need a real Jupyter kernel and are
exercised in test_kernel.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mcm.runtime.llm import DeepSeekClient
from mcm.runtime.models import (
    Assumption,
    Budget,
    CodeCell,
    CellStatus,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    PaperState,
    PipelineStage,
    ProblemSpec,
    ProblemType,
    SectionName,
    SubProblem,
    Symbol,
)


# ============================================================================
# Test 1: new persisted fields survive save → load
# ============================================================================


def test_paper_state_persists_assumptions_symbols_outcomes(tmp_workspace: Path) -> None:
    """Regression: the old orchestrator stashed these in __dict__ so they
    were lost on resume. They must live on Pydantic fields now."""
    state = PaperState(
        paper_slug="persist-test",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="persist-test", budget_limit_usd=5.0),
    )
    state.assumptions = [
        Assumption(id="A1", statement="需求平稳", justification="历史方差小"),
        Assumption(id="A2", statement="产能固定", justification="无扩建"),
    ]
    state.symbols = [
        Symbol(symbol="x_i", meaning="第 i 单位决策", unit="件"),
        Symbol(symbol="c_i", meaning="单位成本", unit="元/件"),
    ]
    state.coder_outcomes = {
        "Q1": [
            {
                "task_purpose": "load_data",
                "task_hint": "",
                "success": True,
                "stdout_tail": "loaded 1000 rows",
                "errors": [],
                "cell_ids": ["c_abc123"],
                "saved_figures": [],
            },
            {
                "task_purpose": "fit_model",
                "success": False,
                "stdout_tail": "",
                "errors": ["ValueError: singular matrix"],
                "cell_ids": ["c_def456"],
                "saved_figures": [],
            },
        ]
    }
    p = state.save()

    reloaded = PaperState.load(p)
    assert len(reloaded.assumptions) == 2
    assert reloaded.assumptions[0].id == "A1"
    assert len(reloaded.symbols) == 2
    assert reloaded.symbols[1].symbol == "c_i"
    assert "Q1" in reloaded.coder_outcomes
    assert len(reloaded.coder_outcomes["Q1"]) == 2
    assert reloaded.coder_outcomes["Q1"][0]["success"] is True
    assert reloaded.coder_outcomes["Q1"][1]["success"] is False


# ============================================================================
# Test 2: stage_parse with stubbed LLM produces a usable ProblemSpec
# ============================================================================


class _StubClient(DeepSeekClient):
    """Returns canned responses keyed by which step is being invoked.

    We match on the user content's step id marker (e.g. '# 当前步骤: extract_meta')
    since the framework engine embeds that in the prompt.
    """

    def __init__(self, responses_by_step: dict[str, str]) -> None:
        # Bypass __init__ network checks
        self.api_key = "stub"
        self.base_url = "https://stub.invalid"
        self.timeout = 5.0
        self._responses = responses_by_step

    async def complete(self, req: LLMRequest) -> LLMResponse:  # type: ignore[override]
        user_content = ""
        for msg in req.messages:
            if msg.get("role") == "user":
                user_content = msg["content"]
        # Locate the step id in the prompt
        content = "{}"
        for step_id, canned in self._responses.items():
            if f"当前步骤: {step_id}" in user_content:
                content = canned
                break
        return LLMResponse(
            content=content, model="deepseek-chat",
            input_tokens=len(user_content) // 3,
            output_tokens=len(content) // 3,
            cost_usd=0.0001,
            duration_sec=0.01,
        )


@pytest.mark.asyncio
async def test_stage_parse_with_stubbed_llm(tmp_workspace: Path) -> None:
    from mcm.runtime.orchestrator import stage_parse

    # Minimal problem file
    problem_file = tmp_workspace / "p.txt"
    problem_file.write_text(
        "2024 年 A 题\n某工厂希望最小化生产成本,有三种产品。\n"
        "问题1:建立最优生产计划。\n问题2:如果需求波动,如何调整?\n",
        encoding="utf-8",
    )

    # Canned LLM responses for each parser step
    stub = _StubClient({
        "extract_meta": json.dumps({
            "title": "生产调度优化",
            "year": 2024,
            "problem_letter": "A",
            "background": "工厂希望最小化成本。",
        }, ensure_ascii=False),
        "decompose_subproblems": json.dumps({
            "sub_problems": [
                {
                    "id": "Q1",
                    "statement": "建立最优生产计划",
                    "problem_types": ["optimization"],
                    "known_quantities": ["需求", "产能"],
                    "unknown_quantities": ["产量"],
                    "deliverables": ["最优解"],
                },
                {
                    "id": "Q2",
                    "statement": "需求波动下的调整策略",
                    "problem_types": ["simulation"],
                    "known_quantities": [],
                    "unknown_quantities": [],
                    "deliverables": [],
                },
            ]
        }, ensure_ascii=False),
        "link_data_files": json.dumps({"data_file_mapping": []}, ensure_ascii=False),
    })

    state = PaperState(
        paper_slug="t",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="t", budget_limit_usd=5.0),
    )
    await stage_parse(state, problem_path=problem_file, data_paths=[], client=stub)

    assert state.problem is not None
    assert state.problem.title == "生产调度优化"
    assert state.problem.year == 2024
    assert state.problem.problem_letter == "A"
    assert len(state.problem.sub_problems) == 2
    assert state.problem.sub_problems[0].id == "Q1"
    assert ProblemType.OPTIMIZATION in state.problem.sub_problems[0].problem_types
    assert state.current_stage == PipelineStage.PROBLEM_PARSED
    assert PipelineStage.PROBLEM_PARSED in state.completed_stages


# ============================================================================
# Test 3: stage_model aggregates assumptions/symbols into state fields
# ============================================================================


@pytest.mark.asyncio
async def test_stage_model_aggregates_into_persisted_fields(tmp_workspace: Path) -> None:
    from mcm.runtime.orchestrator import stage_model

    stub = _StubClient({
        "state_assumptions": json.dumps({
            "assumptions": [
                {"id": "A1", "statement": "需求独立", "justification": "历史"},
            ]
        }, ensure_ascii=False),
        "define_symbols": json.dumps({
            "symbols": [
                {"symbol": "x_i", "meaning": "第 i 件", "unit": "件"},
            ]
        }, ensure_ascii=False),
        "enumerate_candidates": json.dumps({
            "candidates": [
                {"name": "LP", "pros": ["快"], "cons": ["线性"], "applicable_when": "线性问题"},
                {"name": "MILP", "pros": ["整数"], "cons": ["慢"], "applicable_when": "需整数"},
            ]
        }, ensure_ascii=False),
        "formulate": json.dumps({
            "chosen": "LP",
            "rationale": "线性可松弛",
            "objective_latex": r"\min c^T x",
            "constraints_latex": [r"Ax \le b"],
            "formulation_explanation": "标准 LP。",
        }, ensure_ascii=False),
    })

    state = PaperState(
        paper_slug="t2",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="t2", budget_limit_usd=5.0),
        problem=ProblemSpec(
            title="t",
            background="bg",
            sub_problems=[
                SubProblem(id="Q1", statement="opt", problem_types=[ProblemType.OPTIMIZATION]),
                SubProblem(id="Q2", statement="sim", problem_types=[ProblemType.SIMULATION]),
            ],
        ),
    )

    await stage_model(state, client=stub)

    # Both sub-problems modelled
    assert len(state.models) == 2
    assert state.models[0].chosen == "LP"
    # Assumptions + symbols aggregated into persisted fields (not __dict__)
    assert len(state.assumptions) == 2    # one per sub-problem
    assert len(state.symbols) == 1        # deduped — same x_i from both subs

    # Persistence check
    p = state.save()
    reloaded = PaperState.load(p)
    assert len(reloaded.assumptions) == 2
    assert len(reloaded.symbols) == 1
    assert reloaded.models[0].chosen == "LP"


# === P2-7: conclusions_per_sub 截断 + SKIPPED 过滤测试 ===

def _make_outcomes(outcomes: list[dict]) -> dict[str, list[dict]]:
    """Helper: wrap outcomes into the coder_outcomes dict format."""
    return {"Q1": outcomes}


def test_conclusions_per_sub_filters_skipped() -> None:
    """SKIPPED task 的 stdout 不进入 conclusions_per_sub。"""
    # 模拟 orchestrator 的 conclusions_per_sub 构建逻辑
    outs = [
        {"task_purpose": "优化求解", "success": False,
         "stdout_tail": "[SKIPPED: upstream critical task failed]"},
        {"task_purpose": "保存结果", "success": False,
         "stdout_tail": "[SKIPPED: upstream critical task failed]"},
    ]
    parts = []
    for o in outs:
        tail = str(o.get("stdout_tail", ""))
        if "[SKIPPED:" in tail:
            continue
        status = "成功" if o.get("success") else "失败"
        parts.append(f"[{status}] {o.get('task_purpose', '')}\n{tail[-1500:]}")
    result = "\n\n".join(parts)

    assert result == ""   # 全部被过滤掉


def test_conclusions_per_sub_keeps_failed_with_real_stdout() -> None:
    """失败但有真实 stdout 的 task 保留在 conclusions_per_sub 中。"""
    outs = [
        {"task_purpose": "计算接收比", "success": False,
         "stdout_tail": "eta = 0.000000\n有效面板: 0 / 4300"},
    ]
    parts = []
    for o in outs:
        tail = str(o.get("stdout_tail", ""))
        if "[SKIPPED:" in tail:
            continue
        status = "成功" if o.get("success") else "失败"
        parts.append(f"[{status}] {o.get('task_purpose', '')}\n{tail[-1500:]}")
    result = "\n\n".join(parts)

    assert "eta = 0.000000" in result
    assert "[失败]" in result


def test_conclusions_per_sub_truncation_1500() -> None:
    """每个 task 的 stdout 截断到 1500 字(而非旧的 500 字)。"""
    long_stdout = "x" * 3000
    outs = [{"task_purpose": "计算", "success": True, "stdout_tail": long_stdout}]
    parts = []
    for o in outs:
        tail = str(o.get("stdout_tail", ""))
        if "[SKIPPED:" in tail:
            continue
        status = "成功" if o.get("success") else "失败"
        parts.append(f"[{status}] {o.get('task_purpose', '')}\n{tail[-1500:]}")
    result = "\n\n".join(parts)

    # 截断后 stdout 部分最多 1500 字
    stdout_part = result.split("\n", 1)[1]
    assert len(stdout_part) <= 1500


@pytest.mark.asyncio
async def test_write_abstract_prompt_has_no_fabrication_constraint() -> None:
    """write_abstract 的中文 prompt 包含'不得编造'约束。(P2-7)"""
    from mcm.agents.writer import write_abstract
    from mcm.runtime.models import LLMRequest, LLMResponse, ModelSpec, ProblemSpec, SubProblem, ProblemType

    captured_prompts: list[str] = []

    async def _capture_llm(req: LLMRequest) -> LLMResponse:
        captured_prompts.append(req.messages[-1]["content"] if req.messages else "")
        return LLMResponse(content="摘要内容\n\n**关键词**: 测试", model="stub", input_tokens=10, output_tokens=10, cost_usd=0.0, duration_sec=0.1)

    problem = ProblemSpec(
        title="FAST 主动反射面",
        background="中国天眼",
        sub_problems=[SubProblem(id="Q1", statement="确定抛物面", problem_types=[ProblemType.OPTIMIZATION])],
    )
    models = [ModelSpec(sub_problem_id="Q1", chosen="非线性规划", rationale="", objective_latex="", constraints_latex=[], formulation_explanation="", assumptions=[], symbols=[], candidates=[])]
    conclusions = {"Q1": "eta = 0.000000\n有效面板: 0 / 4300"}

    await write_abstract(problem, models, conclusions, llm=_capture_llm, language="zh")

    assert captured_prompts, "LLM 未被调用"
    prompt = captured_prompts[-1]
    assert "不得编造" in prompt or "禁止编造" in prompt
