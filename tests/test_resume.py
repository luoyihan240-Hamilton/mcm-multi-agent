"""Resume / cross-session persistence smoke test.

Regression harness: simulate `mcm start --to-stage model` → exit → `mcm resume`
by saving state to disk mid-pipeline, reloading it, and continuing. All
inter-stage data must flow through PaperState fields, never through
in-memory `__dict__` side channels.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcm.runtime.llm import DeepSeekClient
from mcm.runtime.models import (
    Assumption,
    Budget,
    LLMRequest,
    LLMResponse,
    PaperState,
    PipelineStage,
    ProblemSpec,
    ProblemType,
    SubProblem,
    Symbol,
)


class _RecordingStub(DeepSeekClient):
    """Returns canned JSON per step id found in the prompt."""

    def __init__(self, responses: dict[str, str]) -> None:
        self.api_key = "stub"
        self.base_url = "https://stub.invalid"
        self.timeout = 5.0
        self._responses = responses
        self.call_count = 0

    async def complete(self, req: LLMRequest) -> LLMResponse:  # type: ignore[override]
        self.call_count += 1
        user_content = next(
            (m["content"] for m in req.messages if m.get("role") == "user"), ""
        )
        body = "{}"
        for step_id, canned in self._responses.items():
            if f"当前步骤: {step_id}" in user_content:
                body = canned
                break
        return LLMResponse(
            content=body, model="deepseek-chat",
            input_tokens=max(1, len(user_content) // 4),
            output_tokens=max(1, len(body) // 4),
            cost_usd=0.0001, duration_sec=0.001,
        )


@pytest.mark.asyncio
async def test_resume_after_parse_continues_to_model(tmp_workspace: Path) -> None:
    """Save state after parse; reload; run model stage; verify assumptions /
    symbols / models landed on persisted fields (not __dict__)."""
    from mcm.runtime.orchestrator import stage_parse, stage_model

    problem_file = tmp_workspace / "p.txt"
    problem_file.write_text(
        "2024A 测试题\n问题1:优化问题。\n问题2:评价问题。",
        encoding="utf-8",
    )

    stub = _RecordingStub({
        "extract_meta": json.dumps({
            "title": "测试", "year": 2024, "problem_letter": "A",
            "background": "简短背景"
        }, ensure_ascii=False),
        "decompose_subproblems": json.dumps({
            "sub_problems": [
                {"id": "Q1", "statement": "opt", "problem_types": ["optimization"],
                 "known_quantities": [], "unknown_quantities": [], "deliverables": []},
                {"id": "Q2", "statement": "eval", "problem_types": ["evaluation"],
                 "known_quantities": [], "unknown_quantities": [], "deliverables": []},
            ]
        }, ensure_ascii=False),
        "link_data_files": json.dumps({"data_file_mapping": []}),
        "state_assumptions": json.dumps({
            "assumptions": [{"id": "A1", "statement": "独立", "justification": "历史"}]
        }, ensure_ascii=False),
        "define_symbols": json.dumps({
            "symbols": [{"symbol": "x", "meaning": "决策", "unit": ""}]
        }, ensure_ascii=False),
        "enumerate_candidates": json.dumps({
            "candidates": [
                {"name": "LP", "pros": ["快"], "cons": ["线性"], "applicable_when": "线性"},
                {"name": "Heuristic", "pros": ["灵活"], "cons": ["不保证最优"],
                 "applicable_when": "复杂"},
            ]
        }, ensure_ascii=False),
        "formulate": json.dumps({
            "chosen": "LP", "rationale": "线性",
            "objective_latex": r"\min c^T x",
            "constraints_latex": [r"Ax \le b"],
            "formulation_explanation": "LP",
        }, ensure_ascii=False),
    })

    # ── Session 1: parse only ──
    state = PaperState(
        paper_slug="resume-t",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="resume-t", budget_limit_usd=5.0),
    )
    await stage_parse(state, problem_path=problem_file, data_paths=[], client=stub)
    assert state.current_stage == PipelineStage.PROBLEM_PARSED

    # Simulate process exit — drop the in-memory state
    state_path = Path(state.workspace) / "paper_state.json"
    assert state_path.exists()
    del state

    # ── Session 2: resume, run model ──
    reloaded = PaperState.load(state_path)
    assert reloaded.problem is not None
    assert len(reloaded.problem.sub_problems) == 2
    assert reloaded.current_stage == PipelineStage.PROBLEM_PARSED
    # Critical: no assumptions/symbols yet — they come from the model stage
    assert reloaded.assumptions == []
    assert reloaded.symbols == []

    await stage_model(reloaded, client=stub)
    assert reloaded.current_stage == PipelineStage.MODELED
    assert len(reloaded.models) == 2
    assert len(reloaded.assumptions) == 2     # 1 per sub-problem
    assert len(reloaded.symbols) == 1          # deduped

    # ── Session 3: save → reload again, assumptions + models survive ──
    reloaded.save()
    final = PaperState.load(state_path)
    assert len(final.models) == 2
    assert final.models[0].chosen == "LP"
    assert len(final.assumptions) == 2
    assert len(final.symbols) == 1


def test_completed_stages_are_append_only(tmp_workspace: Path) -> None:
    """Regression: completed_stages list must grow across sessions, not reset."""
    state = PaperState(
        paper_slug="append-t",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="append-t", budget_limit_usd=5.0),
    )
    state.current_stage = PipelineStage.PROBLEM_PARSED
    state.completed_stages.append(PipelineStage.PROBLEM_PARSED)
    p = state.save()

    reloaded = PaperState.load(p)
    assert PipelineStage.PROBLEM_PARSED in reloaded.completed_stages
    reloaded.current_stage = PipelineStage.MODELED
    reloaded.completed_stages.append(PipelineStage.MODELED)
    reloaded.save()

    reloaded2 = PaperState.load(p)
    assert reloaded2.completed_stages == [
        PipelineStage.PROBLEM_PARSED, PipelineStage.MODELED,
    ]


def test_budget_survives_resume(tmp_workspace: Path) -> None:
    """Budget consumption during stage 1 must carry into stage 2 enforcement."""
    from mcm.runtime.models import CostRecord

    state = PaperState(
        paper_slug="budget-t",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="budget-t", budget_limit_usd=5.0),
    )
    state.budget.add(CostRecord(agent="a1", model="m", input_tokens=100,
                                output_tokens=200, cost_usd=3.0))
    p = state.save()

    reloaded = PaperState.load(p)
    assert abs(reloaded.budget.consumed_usd - 3.0) < 1e-9
    assert abs(reloaded.budget.remaining() - 2.0) < 1e-9
    assert len(reloaded.budget.records) == 1
