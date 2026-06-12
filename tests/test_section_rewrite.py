"""Section-rewrite tests — dispatch, state mutation, and error paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcm.agents.section_rewrite import SectionRewriteError, rewrite_section
from mcm.runtime.models import (
    Assumption,
    Budget,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    PaperState,
    ProblemSpec,
    ProblemType,
    SectionDraft,
    SectionName,
    SubProblem,
    Symbol,
)


def _make_stub_llm(canned: str):
    async def _call(req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content=canned, model="deepseek-chat",
            input_tokens=1, output_tokens=1, cost_usd=0.0, duration_sec=0.0,
        )
    return _call


def _writer_json(body: str = "新版章节") -> str:
    return json.dumps({
        "markdown": body,
        "word_count": len(body),
        "figures_used": [],
        "tables_used": [],
    }, ensure_ascii=False)


def _seed_state(tmp: Path) -> PaperState:
    state = PaperState(
        paper_slug="rw",
        workspace=str(tmp),
        budget=Budget(paper_slug="rw", budget_limit_usd=5.0),
        problem=ProblemSpec(
            title="t", background="bg",
            sub_problems=[
                SubProblem(id="Q1", statement="opt",
                           problem_types=[ProblemType.OPTIMIZATION]),
            ],
        ),
    )
    state.models = [ModelSpec(sub_problem_id="Q1", candidates=[], chosen="LP",
                              rationale="", objective_latex="",
                              constraints_latex=[], formulation_explanation="")]
    state.assumptions = [Assumption(id="A1", statement="独立", justification="历史")]
    state.symbols = [Symbol(symbol="x_i", meaning="决策", unit="")]
    # Pre-seed drafts — rewrite requires the section to already exist
    for s in (SectionName.ABSTRACT, SectionName.PROBLEM_RESTATE,
              SectionName.PROBLEM_ANALYSIS, SectionName.ASSUMPTIONS,
              SectionName.SYMBOLS, SectionName.SENSITIVITY,
              SectionName.STRENGTHS_WEAKNESSES):
        state.sections.append(
            SectionDraft(section=s, markdown="旧版内容",
                         word_count=4, generated_by="seed"),
        )
    # per-sub sections
    state.sections.append(SectionDraft(
        section=SectionName.MODEL_BUILD, sub_problem_id="Q1",
        markdown="旧 Q1 建模", word_count=5, generated_by="seed",
    ))
    state.sections.append(SectionDraft(
        section=SectionName.MODEL_SOLVE, sub_problem_id="Q1",
        markdown="旧 Q1 求解", word_count=5, generated_by="seed",
    ))
    return state


@pytest.mark.asyncio
async def test_rewrite_replaces_abstract_in_place(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    original_count = len(state.sections)
    stub = _make_stub_llm(_writer_json("新摘要内容\n\n**关键词**: a; b; c"))

    draft = await rewrite_section(state, SectionName.ABSTRACT, llm=stub)

    # Section count unchanged — we replaced, not appended
    assert len(state.sections) == original_count
    # Abstract is now the new draft
    abs_ = [s for s in state.sections if s.section == SectionName.ABSTRACT]
    assert len(abs_) == 1
    assert "新摘要" in abs_[0].markdown
    assert draft.markdown == abs_[0].markdown


@pytest.mark.asyncio
async def test_rewrite_per_sub_requires_sub_id(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    stub = _make_stub_llm(_writer_json())
    with pytest.raises(SectionRewriteError, match="per-sub-problem"):
        await rewrite_section(state, SectionName.MODEL_BUILD, llm=stub)


@pytest.mark.asyncio
async def test_rewrite_per_sub_with_id(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    stub = _make_stub_llm(_writer_json("新 Q1 建模段"))

    draft = await rewrite_section(
        state, SectionName.MODEL_BUILD, llm=stub, sub_problem_id="Q1",
    )
    builds = [s for s in state.sections
              if s.section == SectionName.MODEL_BUILD and s.sub_problem_id == "Q1"]
    assert len(builds) == 1
    assert "新 Q1" in builds[0].markdown
    assert draft.sub_problem_id == "Q1"


@pytest.mark.asyncio
async def test_rewrite_nonexistent_section_errors(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    # VALIDATION isn't pre-seeded
    stub = _make_stub_llm(_writer_json())
    with pytest.raises(SectionRewriteError, match="not yet drafted"):
        await rewrite_section(state, SectionName.VALIDATION, llm=stub)


@pytest.mark.asyncio
async def test_rewrite_unknown_subid_errors(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    stub = _make_stub_llm(_writer_json())
    with pytest.raises(SectionRewriteError, match="not found"):
        await rewrite_section(
            state, SectionName.MODEL_BUILD, llm=stub, sub_problem_id="Q99",
        )


@pytest.mark.asyncio
async def test_rewrite_problem_analysis_needs_models(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    state.models = []  # wipe models
    stub = _make_stub_llm(_writer_json())
    with pytest.raises(SectionRewriteError, match="models"):
        await rewrite_section(state, SectionName.PROBLEM_ANALYSIS, llm=stub)


@pytest.mark.asyncio
async def test_rewrite_preserves_other_sections(tmp_workspace: Path) -> None:
    """Rewriting one section must not mutate any other section's markdown."""
    state = _seed_state(tmp_workspace)
    before_q1_solve = next(
        s for s in state.sections
        if s.section == SectionName.MODEL_SOLVE and s.sub_problem_id == "Q1"
    ).markdown
    before_assumptions = next(
        s for s in state.sections if s.section == SectionName.ASSUMPTIONS
    ).markdown

    stub = _make_stub_llm(_writer_json("只改 abstract"))
    await rewrite_section(state, SectionName.ABSTRACT, llm=stub)

    after_q1_solve = next(
        s for s in state.sections
        if s.section == SectionName.MODEL_SOLVE and s.sub_problem_id == "Q1"
    ).markdown
    after_assumptions = next(
        s for s in state.sections if s.section == SectionName.ASSUMPTIONS
    ).markdown
    assert after_q1_solve == before_q1_solve
    assert after_assumptions == before_assumptions


@pytest.mark.asyncio
async def test_rewrite_no_problem_errors(tmp_workspace: Path) -> None:
    state = PaperState(
        paper_slug="empty",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="empty", budget_limit_usd=1.0),
    )
    stub = _make_stub_llm(_writer_json())
    with pytest.raises(SectionRewriteError, match="No problem parsed"):
        await rewrite_section(state, SectionName.ABSTRACT, llm=stub)
