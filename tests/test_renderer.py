"""LaTeX renderer unit tests — placeholders, abstract/keyword split, body assembly.

These tests don't invoke pandoc or xelatex. Instead we monkeypatch
_pandoc_md_to_tex to echo input so we can assert the renderer's structural
choices (headings, subsections, figure/table placement).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mcm.render import latex as latex_mod
from mcm.runtime.models import (
    Figure,
    ModelSpec,
    PaperState,
    ProblemSpec,
    ResultTable,
    SectionDraft,
    SectionName,
    SubProblem,
)


def test_resolve_placeholders_fig_and_tab() -> None:
    md = "见 {{fig:q1_headline}} 和 {{tab:q2_sensitivity}}。"
    out = latex_mod._resolve_placeholders(md)
    assert r"图~\ref{fig:q1_headline}" in out
    assert r"表~\ref{tab:q2_sensitivity}" in out


def test_resolve_placeholders_ignores_invalid() -> None:
    md = "未解析:{{notfig:x}} 和 {{something else}}"
    out = latex_mod._resolve_placeholders(md)
    # invalid prefixes should pass through untouched
    assert "{{notfig:x}}" in out


def test_resolve_placeholders_strips_dangling_refs() -> None:
    """Regression: dangling {{fig:id}} must not render as '图??' in PDF."""
    md = "见 {{fig:exists}} 和 {{fig:gone}},以及 {{tab:present}} 与 {{tab:missing}}。"
    out = latex_mod._resolve_placeholders(
        md,
        available_figs={"exists"},
        available_tabs={"present"},
    )
    # real refs rewritten to \ref
    assert r"图~\ref{fig:exists}" in out
    assert r"表~\ref{tab:present}" in out
    # dangling refs replaced by neutral phrase (no \ref, no {{}} leftovers)
    assert "fig:gone" not in out
    assert "tab:missing" not in out
    assert "{{fig:gone}}" not in out
    assert "相关图示略" in out
    assert "相关表格略" in out


def test_resolve_placeholders_none_means_allow_all() -> None:
    """Legacy call without available sets: all refs pass through."""
    md = "见 {{fig:anything}} 和 {{tab:whatever}}。"
    out = latex_mod._resolve_placeholders(md)
    assert r"图~\ref{fig:anything}" in out
    assert r"表~\ref{tab:whatever}" in out


def test_split_abstract_keywords_with_bold_mark() -> None:
    md = (
        "本文针对问题建立了模型...\n\n"
        "**关键词**: 线性规划; 灵敏度; 整数优化\n"
    )
    body, kw = latex_mod._split_abstract_keywords(md)
    assert "线性规划" in kw
    assert "关键词" not in body


def test_split_abstract_without_keywords() -> None:
    md = "本文针对问题建立了模型。"
    body, kw = latex_mod._split_abstract_keywords(md)
    assert body == "本文针对问题建立了模型。"
    assert kw == ""


def test_figure_block_uses_pdf_if_present(tmp_workspace: Path) -> None:
    fig = Figure(
        figure_id="q1_main",
        caption="收敛曲线",
        png_path="outputs/figures/q1_main.png",
        pdf_path="outputs/figures/q1_main.pdf",
        source_cell_id="c1",
        sub_problem_id="Q1",
    )
    block = latex_mod._figure_block(fig, workspace=tmp_workspace)
    assert "outputs/figures/q1_main.pdf" in block
    assert r"\label{fig:q1_main}" in block
    assert "收敛曲线" in block


def test_table_block_skipped_if_empty() -> None:
    empty = ResultTable(table_id="t0", caption="c", markdown="", latex="  ",
                        source_cell_id="c1")
    assert latex_mod._table_block(empty) == ""

    real = ResultTable(table_id="t1", caption="灵敏度", markdown="",
                       latex=r"\begin{tabular}{c}a\\b\end{tabular}",
                       source_cell_id="c1")
    block = latex_mod._table_block(real)
    assert r"\label{tab:t1}" in block
    assert "灵敏度" in block
    assert r"\begin{tabular}" in block


def _mk_state_with_drafts() -> PaperState:
    problem = ProblemSpec(
        title="测试题",
        background="...",
        sub_problems=[
            SubProblem(id="Q1", statement="问题1", problem_types=[]),
            SubProblem(id="Q2", statement="问题2", problem_types=[]),
        ],
    )
    state = PaperState(paper_slug="t", workspace="/tmp/x", problem=problem)
    state.models = [
        ModelSpec(sub_problem_id="Q1", candidates=[], chosen="LP", rationale="",
                  objective_latex="", constraints_latex=[], formulation_explanation=""),
        ModelSpec(sub_problem_id="Q2", candidates=[], chosen="KMeans", rationale="",
                  objective_latex="", constraints_latex=[], formulation_explanation=""),
    ]
    state.sections = [
        SectionDraft(section=SectionName.PROBLEM_RESTATE, markdown="重述...",
                     word_count=3, generated_by="t"),
        SectionDraft(section=SectionName.MODEL_BUILD, sub_problem_id="Q1",
                     markdown="Q1 建模", word_count=4, generated_by="t"),
        SectionDraft(section=SectionName.MODEL_BUILD, sub_problem_id="Q2",
                     markdown="Q2 建模", word_count=4, generated_by="t"),
        SectionDraft(section=SectionName.MODEL_SOLVE, sub_problem_id="Q1",
                     markdown="Q1 求解", word_count=4, generated_by="t",
                     figures_referenced=["fig_q1"]),
    ]
    state.figures = [Figure(figure_id="fig_q1", caption="Q1 图",
                            png_path="outputs/figures/q1.png",
                            pdf_path="", source_cell_id="c1", sub_problem_id="Q1")]
    return state


def test_assemble_body_creates_section_and_subsections(
    tmp_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify body ordering: per-subproblem sections expand into \\subsection,
    fig for Q1 model_solve is emitted right after its \\subsection block."""
    # Stub pandoc so we don't need the binary
    monkeypatch.setattr(latex_mod, "_pandoc_md_to_tex",
                        lambda md, *, workspace: f"[TEX:{md}]")

    state = _mk_state_with_drafts()
    body = latex_mod._assemble_body(state, tmp_workspace)

    assert r"\section{问题重述}" in body
    assert r"\section{模型建立}" in body
    assert r"\subsection{Q1 模型建立}" in body
    assert r"\subsection{Q2 模型建立}" in body
    assert r"\section{模型求解与结果}" in body
    assert r"\subsection{Q1 模型求解与结果}" in body

    # figure reference is rendered after Q1 model_solve subsection
    q1_solve_pos = body.index(r"\subsection{Q1 模型求解与结果}")
    fig_pos = body.index(r"\label{fig:fig_q1}")
    assert q1_solve_pos < fig_pos

    # Q1 ordering precedes Q2 in per-subproblem sections
    q1_build = body.index(r"\subsection{Q1 模型建立}")
    q2_build = body.index(r"\subsection{Q2 模型建立}")
    assert q1_build < q2_build


def test_run_tex_to_docx_skips_when_pandoc_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If pandoc is unavailable, docx generation returns (None, message) without raising."""
    monkeypatch.setattr(latex_mod, "_have", lambda name: name != "pandoc")
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    tex = outputs / "paper.tex"
    tex.write_text(r"\documentclass{article}\begin{document}hi\end{document}", encoding="utf-8")

    docx_path, log = latex_mod._run_tex_to_docx(tex, outputs_dir=outputs)
    assert docx_path is None
    assert "pandoc" in log.lower()


def test_normalize_docx_layout_enforces_25cm_and_simsun(tmp_path: Path) -> None:
    """python-docx layout normalization sets A4, 2.5cm margins, SimSun 12pt, 1.5x."""
    from docx import Document
    from docx.shared import Cm, Pt

    docx_path = tmp_path / "t.docx"
    doc = Document()
    doc.add_paragraph("test")
    # Distort defaults so we can prove the normalizer reset them
    section = doc.sections[0]
    section.top_margin = Cm(1.0)
    section.left_margin = Cm(1.0)
    doc.save(str(docx_path))

    latex_mod._normalize_docx_layout(docx_path)

    doc2 = Document(str(docx_path))
    s = doc2.sections[0]
    assert abs(s.top_margin.cm - 2.5) < 0.01
    assert abs(s.bottom_margin.cm - 2.5) < 0.01
    assert abs(s.left_margin.cm - 2.5) < 0.01
    assert abs(s.right_margin.cm - 2.5) < 0.01
    assert abs(s.page_width.cm - 21.0) < 0.01
    assert abs(s.page_height.cm - 29.7) < 0.01

    normal = doc2.styles["Normal"]
    assert normal.font.size == Pt(12)
    assert normal.paragraph_format.line_spacing == 1.5


def test_run_tex_to_docx_skips_when_docx_locked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the target docx exists and can't be unlinked, return a warning, don't raise."""
    monkeypatch.setattr(latex_mod, "_have", lambda name: True)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "paper.tex").write_text("dummy", encoding="utf-8")
    target = outputs / "paper.docx"
    target.write_text("locked", encoding="utf-8")

    def _raise_perm(self: Path) -> None:
        raise PermissionError("locked by Word")
    monkeypatch.setattr(Path, "unlink", _raise_perm)

    docx_path, log = latex_mod._run_tex_to_docx(outputs / "paper.tex", outputs_dir=outputs)
    assert docx_path is None
    assert "locked" in log.lower()


# === P2-8: caption 特殊字符转义测试 ===

def test_escape_caption_chinese_quotes() -> None:
    """中文引号被转义为 LaTeX 宏。"""
    result = latex_mod._escape_caption("图表展示「关键」数据")
    assert "\\textquotedblleft{}" in result
    assert "\\textquotedblright{}" in result
    assert "「" not in result
    assert "」" not in result


def test_escape_caption_em_dash() -> None:
    """中文破折号被转义。"""
    result = latex_mod._escape_caption("灵敏度分析——参数扰动")
    assert "\\textemdash{}" in result
    assert "——" not in result


def test_escape_caption_latex_specials() -> None:
    """LaTeX 特殊字符被转义。"""
    result = latex_mod._escape_caption("100% 准确率 & 对比 $R^2$")
    assert "\\%" in result
    assert "\\&" in result
    assert "\\$" in result
    assert "\\^" in result


def test_escape_caption_backslash_not_double_escaped() -> None:
    """反斜杠只转义一次,不会被二次转义。"""
    result = latex_mod._escape_caption("a\\b")
    assert result == "a\\textbackslash{}b"
    assert "textbackslash{}textbackslash" not in result


def test_figure_block_escapes_caption() -> None:
    """_figure_block 对 caption 做完整转义。"""
    fig = Figure(
        figure_id="q1_test",
        caption="图表展示「关键」数据——对比",
        png_path="outputs/figures/q1.png",
        pdf_path="",
        source_cell_id="c1",
        sub_problem_id="Q1",
    )
    block = latex_mod._figure_block(fig, workspace=Path("/tmp"))
    assert "\\textquotedblleft{}" in block
    assert "\\textemdash{}" in block
    assert "「" not in block
    assert "——" not in block


def test_table_block_escapes_caption() -> None:
    """_table_block 对 caption 做完整转义。"""
    tab = ResultTable(
        table_id="t1",
        caption="灵敏度分析——参数扰动结果",
        markdown="",
        latex=r"\begin{tabular}{c}a\\b\end{tabular}",
        source_cell_id="c1",
    )
    block = latex_mod._table_block(tab)
    assert "\\textemdash{}" in block
    assert "——" not in block


def test_escape_caption_plain_text_unchanged() -> None:
    """普通中文文本不被误转义。"""
    plain = "FAST主动反射面形状调节结果分析"
    result = latex_mod._escape_caption(plain)
    assert result == plain
