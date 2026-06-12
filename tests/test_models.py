"""Pydantic model smoke tests + save/load round-trip."""

from __future__ import annotations

from pathlib import Path

from mcm.runtime.models import (
    Assumption,
    Budget,
    CandidateModel,
    CellStatus,
    CodeCell,
    CostRecord,
    DataFile,
    Figure,
    ModelSpec,
    PaperState,
    PipelineStage,
    ProblemSpec,
    ProblemType,
    ResultTable,
    SectionDraft,
    SectionName,
    SubProblem,
    Symbol,
)


def test_problem_spec_roundtrip() -> None:
    ps = ProblemSpec(
        title="2024A 生产调度",
        year=2024,
        problem_letter="A",
        background="某工厂希望最小化生产成本。",
        sub_problems=[
            SubProblem(
                id="Q1",
                statement="建立最优生产计划。",
                problem_types=[ProblemType.OPTIMIZATION],
                known_quantities=["需求", "产能"],
                unknown_quantities=["x_ij"],
                deliverables=["最优解", "灵敏度"],
            )
        ],
        data_files=[
            DataFile(filename="demand.csv", path="/tmp/demand.csv", format="csv",
                     size_bytes=1024, preview_head="a,b,c")
        ],
        raw_text="全文...",
    )
    js = ps.model_dump_json()
    ps2 = ProblemSpec.model_validate_json(js)
    assert ps2.sub_problems[0].problem_types == [ProblemType.OPTIMIZATION]
    assert ps2.data_files[0].format == "csv"


def test_paper_state_save_load(tmp_workspace: Path) -> None:
    state = PaperState(
        paper_slug="t1",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="t1", budget_limit_usd=5.0),
    )
    state.code_cells.append(CodeCell(cell_id="c1", purpose="load", source="x=1",
                                      status=CellStatus.OK))
    state.figures.append(Figure(figure_id="fig1", caption="test", png_path="a.png",
                                source_cell_id="c1"))
    state.tables.append(ResultTable(table_id="t1", caption="c", markdown="|a|",
                                    latex="\\begin{tabular}{c}a\\end{tabular}",
                                    source_cell_id="c1"))
    state.sections.append(SectionDraft(section=SectionName.ABSTRACT,
                                       markdown="# abs\n", word_count=6,
                                       generated_by="test"))
    p = state.save()
    assert p.exists()

    state2 = PaperState.load(p)
    assert state2.paper_slug == "t1"
    assert state2.code_cells[0].cell_id == "c1"
    assert state2.sections[0].section == SectionName.ABSTRACT


def test_budget_add_and_remaining() -> None:
    b = Budget(paper_slug="t", budget_limit_usd=10.0)
    b.add(CostRecord(agent="a", model="m", input_tokens=100, output_tokens=200, cost_usd=3.5))
    b.add(CostRecord(agent="b", model="m", input_tokens=100, output_tokens=200, cost_usd=2.0))
    assert abs(b.consumed_usd - 5.5) < 1e-9
    assert abs(b.remaining() - 4.5) < 1e-9


def test_model_spec_with_candidates() -> None:
    ms = ModelSpec(
        sub_problem_id="Q1",
        candidates=[
            CandidateModel(name="LP", pros=["快"], cons=["线性"], applicable_when="线性问题"),
            CandidateModel(name="MILP", pros=["整数"], cons=["慢"], applicable_when="需整数决策"),
        ],
        chosen="LP",
        rationale="线性目标,整数需求可松弛",
        objective_latex=r"\min c^T x",
        constraints_latex=[r"Ax \le b", r"x \ge 0"],
        formulation_explanation="标准 LP 形式。",
    )
    assert len(ms.candidates) == 2
    assert ms.chosen == "LP"


def test_assumptions_and_symbols_frozen() -> None:
    a = Assumption(id="A1", statement="独立", justification="历史数据独立")
    s = Symbol(symbol="x_i", meaning="第 i 个决策", unit="件")
    # frozen — mutation should error
    import pydantic
    try:
        a.id = "A2"  # type: ignore[misc]
    except (pydantic.ValidationError, TypeError, AttributeError):
        pass
    else:
        raise AssertionError("Assumption should be frozen")

    try:
        s.symbol = "y"  # type: ignore[misc]
    except (pydantic.ValidationError, TypeError, AttributeError):
        pass
    else:
        raise AssertionError("Symbol should be frozen")


# ============================================================================
# P8-C: Budget.extend + run_pipeline resume guard
# ============================================================================

def test_budget_extend_increases_limit() -> None:
    b = Budget(paper_slug="t", budget_limit_usd=5.0, consumed_usd=0.0)
    b.extend(3.0)
    assert abs(b.budget_limit_usd - 8.0) < 1e-9


def test_budget_extend_rejects_zero() -> None:
    b = Budget(paper_slug="t", budget_limit_usd=5.0)
    import pytest as _pytest
    with _pytest.raises(ValueError):
        b.extend(0.0)


def test_budget_extend_rejects_negative() -> None:
    b = Budget(paper_slug="t", budget_limit_usd=5.0)
    import pytest as _pytest
    with _pytest.raises(ValueError):
        b.extend(-1.0)


def test_budget_extend_multiple_times_accumulates() -> None:
    b = Budget(paper_slug="t", budget_limit_usd=5.0)
    b.extend(2.0)
    b.extend(3.0)
    assert abs(b.budget_limit_usd - 10.0) < 1e-9


def test_budget_remaining_after_extend() -> None:
    b = Budget(paper_slug="t", budget_limit_usd=10.0, consumed_usd=9.5)
    assert b.remaining() < 1.0
    b.extend(5.0)
    assert abs(b.remaining() - 5.5) < 1e-6


def test_run_pipeline_resume_guard_auto_extends_when_exceeded(tmp_path: Path) -> None:
    """run_pipeline 在 consumed >= limit 时自动扩 budget，防止 resume 立即失败。"""
    import asyncio
    from unittest.mock import MagicMock, patch
    from mcm.runtime.orchestrator import run_pipeline
    from mcm.runtime.models import PaperState, PipelineStage

    state = PaperState(paper_slug="guard-test", workspace=str(tmp_path))
    state.budget.budget_limit_usd = 5.0
    state.budget.consumed_usd = 5.5   # already over limit

    # 让 run_pipeline 直接返回（stage_parse 会因无 problem_path 而 raise，
    # 我们只需验证 budget 在 guard 处被扩展，不需要 pipeline 真正跑完）
    old_limit = state.budget.budget_limit_usd
    try:
        asyncio.run(run_pipeline(state, from_stage="parse", to_stage="parse"))
    except Exception:
        pass  # pipeline 可能因缺 problem_path 等报错，无关 budget guard

    # guard 应已将 limit 扩到 consumed*1.2 + 1.0
    expected_new_limit = round(5.5 * 1.2 + 1.0, 3)
    assert state.budget.budget_limit_usd >= expected_new_limit - 1e-6, (
        f"Expected limit >= {expected_new_limit}, got {state.budget.budget_limit_usd}"
    )
    assert state.budget.budget_limit_usd > old_limit
