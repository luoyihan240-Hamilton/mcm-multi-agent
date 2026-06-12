"""End-to-end integration test: parse → model → write → render.

This is the highest-value regression net. Unit tests catch per-module bugs;
this catches wiring bugs between modules. We skip stage_code and stage_plot
(they need a real Jupyter kernel; covered in test_kernel.py + test_coder.py)
and instead populate state.code_cells / figures / tables manually to
simulate what those stages would produce.

All LLM calls are stubbed. We verify:
  1. Each stage mutates persisted fields (not __dict__)
  2. Save/load round-trips cleanly between stages
  3. Writer references resolve against real figure/table IDs
  4. The quality guard passes with a healthy state
  5. The renderer produces a .tex file (skip xelatex — no TeX in CI)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mcm.render import latex as latex_mod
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
    ProblemType,
    ResultTable,
)
from mcm.runtime.orchestrator import stage_model, stage_parse, stage_render, stage_write


class _StubClient(DeepSeekClient):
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
        # Step-framework prompts include '# 当前步骤: <step_id>'
        for step_id, canned in self._responses.items():
            if f"当前步骤: {step_id}" in user_content:
                body = canned
                break
        else:
            # Writer agents don't use FrameworkEngine — route by content keyword
            for key, canned in self._responses.items():
                if key.startswith("writer:") and key.split(":", 1)[1] in user_content:
                    body = canned
                    break
        return LLMResponse(
            content=body, model="deepseek-chat",
            input_tokens=max(1, len(user_content) // 4),
            output_tokens=max(1, len(body) // 4),
            cost_usd=0.0001, duration_sec=0.001,
        )


def _writer_response(section_tag: str) -> str:
    """Build a plausibly-sized Writer JSON response."""
    body = (
        "本节内容。" * 80
        + "\n\n"
        + "本段论述。" * 80
        + "\n\n"
        + "再一段。" * 80
    )
    if section_tag == "abstract":
        body = (
            "本文针对生产调度问题建立了线性规划模型。" * 20
            + "\n\n**关键词**: 线性规划; 灵敏度分析; 生产调度"
        )
    elif section_tag == "model_solve":
        # Reference an actual figure/table that the test will put in state
        body += "\n\n如 {{fig:fig_q1_headline}} 所示,见 {{tab:tab_q1_baseline}}。"
    return json.dumps({
        "markdown": body,
        "word_count": len(body),
        "figures_used": ["fig_q1_headline"] if section_tag == "model_solve" else [],
        "tables_used": ["tab_q1_baseline"] if section_tag == "model_solve" else [],
    }, ensure_ascii=False)


def _build_stub() -> _StubClient:
    return _StubClient({
        # ProblemParser steps
        "extract_meta": json.dumps({
            "title": "生产调度", "year": 2024, "problem_letter": "A",
            "background": "某工厂希望最小化生产成本。",
        }, ensure_ascii=False),
        "decompose_subproblems": json.dumps({
            "sub_problems": [{
                "id": "Q1",
                "statement": "建立最优生产计划。",
                "problem_types": ["optimization"],
                "known_quantities": ["需求", "产能"],
                "unknown_quantities": ["产量"],
                "deliverables": ["最优解"],
            }]
        }, ensure_ascii=False),
        "link_data_files": json.dumps({"data_file_mapping": []}),

        # Modeler steps
        "state_assumptions": json.dumps({
            "assumptions": [
                {"id": "A1", "statement": "需求平稳", "justification": "历史数据"},
            ]
        }, ensure_ascii=False),
        "define_symbols": json.dumps({
            "symbols": [{"symbol": "x_i", "meaning": "第 i 种产量", "unit": "件"}]
        }, ensure_ascii=False),
        "enumerate_candidates": json.dumps({
            "candidates": [
                {"name": "LP", "pros": ["快"], "cons": ["线性"], "applicable_when": "线性"},
                {"name": "MILP", "pros": ["整数"], "cons": ["慢"], "applicable_when": "整数"},
            ]
        }, ensure_ascii=False),
        "formulate": json.dumps({
            "chosen": "LP", "rationale": "线性可解",
            "objective_latex": r"\min c^T x",
            "constraints_latex": [r"Ax \le b", r"x \ge 0"],
            "formulation_explanation": "标准 LP。",
        }, ensure_ascii=False),

        # Writer responses keyed by content in the prompt
        "writer:问题重述": _writer_response("restate"),
        "writer:问题分析": _writer_response("analysis"),
        "writer:模型假设": _writer_response("assumptions"),
        "writer:符号说明": _writer_response("symbols"),
        "writer:模型优缺点": _writer_response("swot"),
        "writer:模型建立": _writer_response("model_build"),
        "writer:模型求解与结果": _writer_response("model_solve"),
        "writer:灵敏度分析": _writer_response("sensitivity"),
        "writer:摘要": _writer_response("abstract"),
    })


@pytest.mark.asyncio
async def test_e2e_pipeline_produces_valid_state(tmp_workspace: Path) -> None:
    """Drive parse → model → (skip code/plot) → write → render-dryrun.

    Stops short of real xelatex (which needs TeX Live in the test env) but
    checks the .tex output was produced.
    """
    if shutil.which("pandoc") is None:
        pytest.skip("pandoc not installed — E2E test needs it for md → tex")

    # ─── Setup ───
    problem_file = tmp_workspace / "p.txt"
    problem_file.write_text(
        "2024A 生产调度题\n问题1:建立最优生产计划。\n",
        encoding="utf-8",
    )
    state = PaperState(
        paper_slug="e2e",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="e2e", budget_limit_usd=10.0),
    )
    stub = _build_stub()

    # ─── Stage 1: parse ───
    await stage_parse(state, problem_path=problem_file, data_paths=[], client=stub)
    assert state.current_stage == PipelineStage.PROBLEM_PARSED
    assert state.problem is not None
    assert state.problem.title == "生产调度"
    assert len(state.problem.sub_problems) == 1

    # Round-trip via disk to simulate resume
    state = PaperState.load(tmp_workspace / "paper_state.json")

    # ─── Stage 2: model ───
    await stage_model(state, client=stub)
    assert state.current_stage == PipelineStage.MODELED
    assert len(state.models) == 1
    assert state.models[0].chosen == "LP"
    assert len(state.assumptions) == 1
    assert len(state.symbols) == 1

    state = PaperState.load(tmp_workspace / "paper_state.json")

    # ─── Fake stages 3 & 4 (code + plot) by injecting artifacts manually ───
    # This is what a real Jupyter run would produce.
    state.code_cells.append(CodeCell(
        cell_id="c_e2e_1", purpose="solve LP",
        source="from scipy.optimize import linprog\nres = linprog(...)",
        status=CellStatus.OK, stdout="Optimal value: 1234.56",
    ))
    state.coder_outcomes["Q1"] = [{
        "task_purpose": "solve LP",
        "task_hint": "",
        "success": True,
        "stdout_tail": "Optimal value: 1234.56",
        "errors": [],
        "cell_ids": ["c_e2e_1"],
        "saved_figures": [],
    }]
    # Create a real PNG (1x1 pixel) so renderer's \includegraphics doesn't fail
    figs_dir = tmp_workspace / "outputs" / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    png_path = figs_dir / "fig_q1_headline.png"
    # Minimal valid PNG (1x1 transparent)
    png_path.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c626001000000050001a5f645400000000049454e44ae426082"
    ))
    state.figures.append(Figure(
        figure_id="fig_q1_headline",
        caption="Q1 最优解可视化",
        png_path="outputs/figures/fig_q1_headline.png",
        pdf_path="", source_cell_id="c_e2e_1", sub_problem_id="Q1",
    ))
    state.tables.append(ResultTable(
        table_id="tab_q1_baseline",
        caption="Q1 基准结果",
        markdown="| 变量 | 值 |\n|---|---|\n| x1 | 10 |",
        latex=r"\begin{tabular}{cc}\hline 变量 & 值 \\ \hline x1 & 10 \\ \hline \end{tabular}",
        source_cell_id="c_e2e_1", sub_problem_id="Q1",
    ))
    state.current_stage = PipelineStage.PLOTTED
    state.completed_stages.extend([PipelineStage.CODED, PipelineStage.PLOTTED])
    state.save()

    # ─── Stage 5: write ───
    state = PaperState.load(tmp_workspace / "paper_state.json")
    await stage_write(state, client=stub)
    assert state.current_stage == PipelineStage.WRITTEN
    # Should have at least: restate, analysis, assumptions, symbols, SWOT,
    # model_build × 1, model_solve × 1, sensitivity, abstract = 9 sections
    assert len(state.sections) >= 8
    # Abstract is the last section and has keywords
    abstract = next(s for s in state.sections if s.section.value == "abstract")
    assert "关键词" in abstract.markdown

    # ─── Stage 6: render (tex only — xelatex may not be installed in CI) ───
    state = PaperState.load(tmp_workspace / "paper_state.json")
    await stage_render(state, produce_pdf=False, force=False)

    tex_path = tmp_workspace / "outputs" / "paper.tex"
    assert tex_path.exists()
    tex = tex_path.read_text(encoding="utf-8")

    # Structural asserts on the output
    assert "生产调度" in tex                  # title in
    assert r"\section{问题重述}" in tex
    assert r"\section{模型建立}" in tex
    assert r"\subsection{Q1" in tex
    # v0.7.3: figures/tables are now inlined as full LaTeX blocks at the
    # placeholder position (not appended as \ref{...} at the end). Verify the
    # labels are present (both \label{...} from inline blocks and any \ref{...}
    # from second-mention placeholders satisfy the original intent).
    assert (r"\label{fig:fig_q1_headline}" in tex
            or r"\ref{fig:fig_q1_headline}" in tex)
    assert (r"\label{tab:tab_q1_baseline}" in tex
            or r"\ref{tab:tab_q1_baseline}" in tex)
    assert "关键词" in tex or "线性规划" in tex   # keywords line rendered
    # Pipeline marked complete
    assert PipelineStage.RENDERED in state.completed_stages


@pytest.mark.asyncio
async def test_stage_model_aborts_when_all_modelers_fail(tmp_workspace: Path) -> None:
    """If every sub-problem's Modeler raises, stage_model must mark FAILED
    and raise instead of producing a ghost state with empty models."""
    from mcm.runtime.models import ProblemSpec, SubProblem

    class _BrokenClient(DeepSeekClient):
        def __init__(self) -> None:
            self.api_key = "stub"
            self.base_url = "https://stub.invalid"
            self.timeout = 5.0

        async def complete(self, req: LLMRequest) -> LLMResponse:  # type: ignore[override]
            raise RuntimeError("simulated LLM outage")

    state = PaperState(
        paper_slug="bust",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="bust", budget_limit_usd=5.0),
        problem=ProblemSpec(
            title="t", background="bg",
            sub_problems=[
                SubProblem(id="Q1", statement="x", problem_types=[ProblemType.OPTIMIZATION]),
                SubProblem(id="Q2", statement="y", problem_types=[ProblemType.PREDICTION]),
            ],
        ),
    )

    with pytest.raises(RuntimeError, match="All Modeler runs failed"):
        await stage_model(state, client=_BrokenClient())

    # State should be persisted as FAILED — not silently "modeled with 0 models"
    reloaded = PaperState.load(tmp_workspace / "paper_state.json")
    assert reloaded.current_stage == PipelineStage.FAILED
    assert len(reloaded.models) == 0
