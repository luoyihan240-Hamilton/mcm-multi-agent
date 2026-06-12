"""Meisai (MCM/ICM) E2E test — verify contest='meisai' produces English LaTeX
end-to-end. Stubbed LLM, no Jupyter kernel.

Specifically guards against future regressions where:
  - state.contest gets ignored by stage_write (paper would render in Chinese)
  - renderer falls back to CUMCM Skill (English headings would be wrong)
  - Summary Sheet keyword line ("**Keywords**:") loses its parser
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mcm.runtime.llm import DeepSeekClient
from mcm.runtime.models import (
    Budget,
    CellStatus,
    CodeCell,
    Figure,
    LLMRequest,
    LLMResponse,
    PaperState,
    PipelineStage,
    ResultTable,
)
from mcm.runtime.orchestrator import stage_model, stage_parse, stage_render, stage_write


class _StubClient(DeepSeekClient):
    """Returns canned JSON keyed by step id (FrameworkEngine prompts) or by
    English Writer keywords (free-form prompts)."""

    def __init__(self, responses_step: dict[str, str], responses_kw: dict[str, str]) -> None:
        self.api_key = "stub"
        self.base_url = "https://stub.invalid"
        self.timeout = 5.0
        self._step = responses_step
        self._kw = responses_kw

    async def complete(self, req: LLMRequest) -> LLMResponse:  # type: ignore[override]
        user_content = next(
            (m["content"] for m in req.messages if m.get("role") == "user"), ""
        )
        body = "{}"
        for step_id, canned in self._step.items():
            if f"当前步骤: {step_id}" in user_content:
                body = canned
                break
        else:
            for kw, canned in self._kw.items():
                if kw in user_content:
                    body = canned
                    break
        return LLMResponse(
            content=body, model="deepseek-chat",
            input_tokens=max(1, len(user_content) // 4),
            output_tokens=max(1, len(body) // 4),
            cost_usd=0.0001, duration_sec=0.001,
        )


def _writer_en(tag: str) -> str:
    body = (
        "This section presents the analysis. " * 30
        + "\n\n"
        + "We elaborate further on the methodology. " * 30
    )
    if tag == "abstract":
        body = (
            "This paper formulates a logistics optimisation model. " * 8
            + "\n\n**Keywords**: optimisation, sensitivity, Monte Carlo, MCM"
        )
    elif tag == "model_solve":
        body += "\n\nSee {{fig:fig_q1_headline}} and {{tab:tab_q1_baseline}}."
    return json.dumps({
        "markdown": body,
        "word_count": len(body),
        "figures_used": ["fig_q1_headline"] if tag == "model_solve" else [],
        "tables_used": ["tab_q1_baseline"] if tag == "model_solve" else [],
    }, ensure_ascii=False)


def _build_meisai_stub() -> _StubClient:
    return _StubClient(
        responses_step={
            "extract_meta": json.dumps({
                "title": "Coffee Roastery Logistics", "year": 2024,
                "problem_letter": "B",
                "background": "A small roastery wants to minimise delivery cost.",
            }),
            "decompose_subproblems": json.dumps({
                "sub_problems": [{
                    "id": "Q1",
                    "statement": "Find the minimum-cost delivery schedule.",
                    "problem_types": ["optimization"],
                    "known_quantities": ["demand", "capacity"],
                    "unknown_quantities": ["routes"],
                    "deliverables": ["optimal cost"],
                }]
            }),
            "link_data_files": json.dumps({"data_file_mapping": []}),

            "state_assumptions": json.dumps({
                "assumptions": [
                    {"id": "A1", "statement": "Demand is stationary",
                     "justification": "Three-year historical variance is small."},
                ]
            }),
            "define_symbols": json.dumps({
                "symbols": [{"symbol": "x_i", "meaning": "Volume routed via path i", "unit": "kg"}],
            }),
            "enumerate_candidates": json.dumps({
                "candidates": [
                    {"name": "MILP", "pros": ["exact"], "cons": ["NP-hard"],
                     "applicable_when": "modest size"},
                    {"name": "Heuristic", "pros": ["scalable"], "cons": ["no guarantee"],
                     "applicable_when": "large instances"},
                ]
            }),
            "formulate": json.dumps({
                "chosen": "MILP", "rationale": "Instance is small enough.",
                "objective_latex": r"\min \sum_i c_i x_i",
                "constraints_latex": [r"\sum_i x_i = D", r"x_i \ge 0"],
                "formulation_explanation": "Standard transportation LP.",
            }),
        },
        responses_kw={
            # English Writer prompts contain these task headers
            "Introduction / Problem Restatement": _writer_en("restate"),
            "Analysis of the Problem": _writer_en("analysis"),
            "Assumptions and Justifications": _writer_en("assumptions"),
            "Notations": _writer_en("symbols"),
            "Strengths and Weaknesses": _writer_en("strengths"),
            "Model Development": _writer_en("model_build"),
            "Model Results": _writer_en("model_solve"),
            "Sensitivity Analysis": _writer_en("sensitivity"),
            "Summary Sheet": _writer_en("abstract"),
        },
    )


async def _drive_meisai_through_write(tmp_workspace: Path) -> PaperState:
    """Shared setup: parse → model → inject artifacts → write. Returns state.
    Does NOT call render — caller decides whether pandoc is available."""
    problem_file = tmp_workspace / "p.txt"
    problem_file.write_text(
        "MCM 2024 Problem B\nA small roastery needs minimum-cost delivery.\n",
        encoding="utf-8",
    )
    state = PaperState(
        paper_slug="meisai-e2e",
        workspace=str(tmp_workspace),
        contest="meisai",
        budget=Budget(paper_slug="meisai-e2e", budget_limit_usd=10.0),
    )
    stub = _build_meisai_stub()

    await stage_parse(state, problem_path=problem_file, data_paths=[], client=stub)
    state = PaperState.load(tmp_workspace / "paper_state.json")
    assert state.contest == "meisai"
    assert state.problem.title == "Coffee Roastery Logistics"

    await stage_model(state, client=stub)
    state = PaperState.load(tmp_workspace / "paper_state.json")
    assert state.models[0].chosen == "MILP"

    # inject fake code/plot artifacts
    state.code_cells.append(CodeCell(
        cell_id="c_meisai_1", purpose="solve milp",
        source="from scipy.optimize import linprog\nres = linprog(...)",
        status=CellStatus.OK, stdout="Optimal value: 9876.50",
    ))
    state.coder_outcomes["Q1"] = [{
        "task_purpose": "solve milp",
        "task_hint": "",
        "success": True,
        "stdout_tail": "Optimal value: 9876.50",
        "errors": [],
        "cell_ids": ["c_meisai_1"],
        "saved_figures": [],
    }]
    figs_dir = tmp_workspace / "outputs" / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    (figs_dir / "fig_q1_headline.png").write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c626001000000050001a5f645400000000049454e44ae426082"
    ))
    state.figures.append(Figure(
        figure_id="fig_q1_headline", caption="Optimal route map",
        png_path="outputs/figures/fig_q1_headline.png", pdf_path="",
        source_cell_id="c_meisai_1", sub_problem_id="Q1",
    ))
    state.tables.append(ResultTable(
        table_id="tab_q1_baseline", caption="Baseline solution",
        markdown="| route | volume |\n|---|---|\n| r1 | 100 |",
        latex=r"\begin{tabular}{cc}\hline route & volume \\ \hline r1 & 100 \\ \hline \end{tabular}",
        source_cell_id="c_meisai_1", sub_problem_id="Q1",
    ))
    state.current_stage = PipelineStage.PLOTTED
    state.completed_stages.extend([PipelineStage.CODED, PipelineStage.PLOTTED])
    state.save()

    state = PaperState.load(tmp_workspace / "paper_state.json")
    await stage_write(state, client=stub)
    state = PaperState.load(tmp_workspace / "paper_state.json")
    return state


@pytest.mark.asyncio
async def test_meisai_writer_produces_english_drafts(tmp_workspace: Path) -> None:
    """No pandoc needed: stops at write stage. Verifies the Writer respects
    contest=meisai and emits English markdown."""
    state = await _drive_meisai_through_write(tmp_workspace)

    abstract = next(s for s in state.sections if s.section.value == "abstract")
    assert "Keywords" in abstract.markdown
    assert "关键词" not in abstract.markdown

    # generated_by tag must record .en suffix
    assert all(s.generated_by.endswith(".en") for s in state.sections)

    # All section markdown should look English (no Chinese stop words)
    chinese_markers = ["本文", "因此", "分析", "建模"]
    for s in state.sections:
        # Some may incidentally contain isolated Chinese chars; check the
        # macro-level markers don't appear.
        for marker in chinese_markers:
            assert marker not in s.markdown, (
                f"Section {s.section.value} contains Chinese marker "
                f"{marker!r} despite contest=meisai"
            )


@pytest.mark.asyncio
async def test_meisai_e2e_renders_english_paper(tmp_workspace: Path) -> None:
    """Full E2E: parse → model → write → render. Skipped if pandoc absent."""
    if shutil.which("pandoc") is None:
        pytest.skip("pandoc not installed — meisai E2E needs md → tex conversion")

    state = await _drive_meisai_through_write(tmp_workspace)

    await stage_render(state, produce_pdf=False, force=False)
    tex_path = tmp_workspace / "outputs" / "paper.tex"
    assert tex_path.exists()
    tex = tex_path.read_text(encoding="utf-8")

    # English headings from the meisai Skill must flow through
    assert r"\section{Introduction}" in tex
    assert r"\section{Model Development}" in tex
    assert r"\subsection{Q1 Model Development}" in tex
    assert r"\section{Model Results}" in tex
    assert r"\section{Strengths and Weaknesses}" in tex
    # English fig/tab refs (regression: never emit 图~\ref or 表~\ref for meisai)
    assert r"Figure~\ref{fig:fig_q1_headline}" in tex
    assert r"Table~\ref{tab:tab_q1_baseline}" in tex
    assert "图~" not in tex
    assert "表~" not in tex
    # Title and team-control placeholder must be filled in
    assert "Coffee Roastery Logistics" in tex
    assert "Problem B" in tex
    # Pipeline marked complete
    assert PipelineStage.RENDERED in state.completed_stages
