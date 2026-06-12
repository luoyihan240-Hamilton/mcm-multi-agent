r"""LaTeX renderer — Markdown sections → concatenated LaTeX → PDF via xelatex.

Pipeline:
  sections[] (Markdown, in paper_state order)
       │
       ├── resolve {{fig:id}} / {{tab:id}} placeholders to \ref{...}
       ├── call pandoc (markdown → latex fragment, no preamble)
       ├── collect figure/table \includegraphics and wrap with captions
       │
       v
  CUMCM template (cumcm.tex) with {{TITLE}} / {{ABSTRACT}} / {{BODY}} slots filled
       │
       v
  xelatex 2x (first pass builds toc, second resolves refs)
       │
       v
  outputs/paper.pdf

The pandoc path is chosen because it handles math ($...$), tables, and
inline LaTeX cleanly. We require pandoc + a xelatex-capable TeX distro
(TeX Live / MiKTeX) on PATH — both are standard on modelling-team machines.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..runtime.models import Figure, PaperState, ResultTable, SectionName
from ..skills.registry import Skill, get_skill


class RenderError(Exception):
    pass


@dataclass
class RenderReport:
    ok: bool
    tex_path: Path
    pdf_path: Path | None
    docx_path: Path | None
    pandoc_warnings: list[str]
    xelatex_warnings: list[str]
    docx_warnings: list[str]
    message: str = ""


# ============================================================================
# Placeholder resolution
# ============================================================================


_FIG_PLACEHOLDER = re.compile(r"\{\{fig:([A-Za-z0-9_\-]+)\}\}")
_TAB_PLACEHOLDER = re.compile(r"\{\{tab:([A-Za-z0-9_\-]+)\}\}")


def _resolve_placeholders(
    md: str,
    *,
    available_figs: set[str] | None = None,
    available_tabs: set[str] | None = None,
    language: str = "zh",
) -> str:
    """Replace {{fig:id}} / {{tab:id}} with \\ref{...} (prefixed with the
    language-appropriate word for figure/table).

    Dangling refs (ids not in available_figs/tabs) are rewritten to an inline
    neutral phrase so the PDF never displays '图??' or a broken \\ref.
    """
    # Language-aware prefixes (what reads nicely before "\ref{fig:id}")
    if language == "en":
        fig_prefix = "Figure~"
        tab_prefix = "Table~"
        lang_fig_dangling = "(figure omitted)"
        lang_tab_dangling = "(table omitted)"
    else:
        fig_prefix = "图~"
        tab_prefix = "表~"
        lang_fig_dangling = "(相关图示略)"
        lang_tab_dangling = "(相关表格略)"

    def _fig_sub(m: re.Match[str]) -> str:
        fid = m.group(1)
        if available_figs is None or fid in available_figs:
            return fig_prefix + r"\ref{fig:" + fid + "}"
        return lang_fig_dangling

    def _tab_sub(m: re.Match[str]) -> str:
        tid = m.group(1)
        if available_tabs is None or tid in available_tabs:
            return tab_prefix + r"\ref{tab:" + tid + "}"
        return lang_tab_dangling

    md = _FIG_PLACEHOLDER.sub(_fig_sub, md)
    md = _TAB_PLACEHOLDER.sub(_tab_sub, md)
    return md


# ============================================================================
# Section → LaTeX heading map
# ============================================================================


# Legacy default (CUMCM) headings; runtime pulls from Skill.headings instead.
# Kept only so existing test helpers that call _assemble_body directly still work.
_SECTION_HEADINGS: dict[SectionName, str] = {
    SectionName.PROBLEM_RESTATE: "问题重述",
    SectionName.PROBLEM_ANALYSIS: "问题分析",
    SectionName.ASSUMPTIONS: "模型假设",
    SectionName.SYMBOLS: "符号说明",
    SectionName.MODEL_BUILD: "模型建立",
    SectionName.MODEL_SOLVE: "模型求解与结果",
    SectionName.VALIDATION: "模型检验",
    SectionName.SENSITIVITY: "灵敏度分析",
    SectionName.STRENGTHS_WEAKNESSES: "模型优缺点与推广",
    SectionName.EXTENSIONS: "模型推广",
    SectionName.REFERENCES: "参考文献",
    SectionName.APPENDIX: "附录",
}


# ============================================================================
# Pandoc bridge
# ============================================================================


def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def _pandoc_md_to_tex(md: str, *, workspace: Path) -> str:
    """Run pandoc to convert a markdown fragment to a LaTeX fragment (no preamble)."""
    if not _have("pandoc"):
        raise RenderError("pandoc not found on PATH. Install pandoc >= 2.0.")

    # Write markdown to a temp file to avoid shell-quoting nightmares with
    # Chinese + math + multiline content.
    tmp_md = workspace / ".render_tmp.md"
    tmp_tex = workspace / ".render_tmp.tex"
    tmp_md.write_text(md, encoding="utf-8")
    try:
        proc = subprocess.run(
            [
                "pandoc",
                str(tmp_md),
                "-f", "markdown+tex_math_dollars+raw_tex",
                "-t", "latex",
                "--wrap=none",
                "-o", str(tmp_tex),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        if proc.returncode != 0:
            raise RenderError(f"pandoc failed: {proc.stderr[:1000]}")
        return tmp_tex.read_text(encoding="utf-8")
    finally:
        tmp_md.unlink(missing_ok=True)
        tmp_tex.unlink(missing_ok=True)


# ============================================================================
# Figure / table block rendering
# ============================================================================


def _escape_caption(caption: str) -> str:
    r"""Escape special characters in figure/table captions for xelatex. (P2-8)

    Handles Chinese punctuation that triggers caption@xdblarg errors, plus
    standard LaTeX special characters.

    Order is critical:
      1. backslash first (so later replacements don't double-escape it)
      2. braces before ^ and ~ (so \^{} / \textasciitilde{} don't get re-escaped)
      3. everything else
    """
    _PH_OPEN  = "\x00LBRACE\x00"
    _PH_CLOSE = "\x00RBRACE\x00"
    # 1. Backslash — must be first; use placeholders for the {} suffix
    caption = caption.replace("\\", f"\\textbackslash{_PH_OPEN}{_PH_CLOSE}")
    # 2. Braces — before ^ and ~ so their {} suffixes survive
    caption = caption.replace("{", "\\{")
    caption = caption.replace("}", "\\}")
    # 3. Restore placeholder braces from step 1
    caption = caption.replace(_PH_OPEN, "{")
    caption = caption.replace(_PH_CLOSE, "}")
    # 4. Remaining LaTeX specials
    caption = caption.replace("#", "\\#")
    caption = caption.replace("$", "\\$")
    caption = caption.replace("%", "\\%")
    caption = caption.replace("&", "\\&")
    caption = caption.replace("_", "\\_")
    caption = caption.replace("^", "\\^")
    caption = caption.replace("~", "\\textasciitilde{}")
    # 5. Chinese punctuation that breaks caption@xdblarg
    caption = caption.replace("「", "\\textquotedblleft{}")
    caption = caption.replace("」", "\\textquotedblright{}")
    caption = caption.replace("『", "\\textquotedblleft{}")
    caption = caption.replace("』", "\\textquotedblright{}")
    caption = caption.replace("——", "\\textemdash{}")
    caption = caption.replace("—",  "\\textemdash{}")
    caption = caption.replace("·",  "\\textperiodcentered{}")
    caption = caption.replace("…",  "\\ldots{}")
    return caption


def _figure_block(fig: Figure, *, workspace: Path) -> str:
    """Emit a LaTeX figure environment, preferring PDF over PNG."""
    img = fig.pdf_path or fig.png_path
    if not img:
        return ""
    # Pandoc-friendly path: forward slashes, relative to workspace root.
    # xelatex is invoked with cwd=workspace so this path is right (see
    # _run_xelatex).
    img_rel = img.replace("\\", "/")
    caption = _escape_caption(fig.caption)
    return (
        "\\begin{figure}[H]\n"
        "\\centering\n"
        f"\\includegraphics[width=0.78\\textwidth]{{{img_rel}}}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{fig:{fig.figure_id}}}\n"
        "\\end{figure}\n"
    )


def _strip_leading_heading(md: str) -> str:
    """v0.7.3: Writer's first line is often `## Q1 模型求解` which pandoc would
    convert into `\\subsection{...}` — but render already emits a \\subsection
    above this content. Strip the leading H1/H2 (and following blank line) so
    we don't produce duplicate titles.

    Only the FIRST heading is stripped; nested ### subheadings stay intact.
    """
    if not md:
        return md
    lines = md.split("\n")
    # Skip blank lines at the top
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i < len(lines) and re.match(r"^\s*#{1,2}\s+\S", lines[i]):
        # Drop the heading line
        del lines[i]
        # Drop one trailing blank line if present
        if i < len(lines) and not lines[i].strip():
            del lines[i]
    return "\n".join(lines)


def _inline_figures_and_tables(
    md: str,
    state: PaperState,
    section: SectionName,
    sub_id: str,
    workspace: Path,
) -> str:
    """v0.7.3: replace each `{{fig:id}}` / `{{tab:id}}` placeholder in markdown
    with the **full LaTeX block** for that figure/table (wrapped in a raw-LaTeX
    pandoc fence) so the artifact lands at the exact spot the Writer referenced
    it instead of being appended at the end of the subsection.

    Figures/tables not referenced anywhere in the markdown are appended at the
    end as a fallback so they're not silently dropped. Each figure is inlined
    only on its FIRST occurrence; subsequent `{{fig:id}}` mentions become
    \\ref{fig:id} via _resolve_placeholders.
    """
    figs_by_id = {f.figure_id: f for f in _figures_for_section(state, section, sub_id)}
    tabs_by_id = {t.table_id: t for t in _tables_for_section(state, section, sub_id)}
    inlined_figs: set[str] = set()
    inlined_tabs: set[str] = set()

    def _fig_inline(m: re.Match[str]) -> str:
        fid = m.group(1)
        if fid in figs_by_id and fid not in inlined_figs:
            inlined_figs.add(fid)
            block = _figure_block(figs_by_id[fid], workspace=workspace)
            # Wrap raw LaTeX so pandoc passes it through verbatim.
            return "\n\n```{=latex}\n" + block + "```\n\n"
        return m.group(0)  # let _resolve_placeholders handle it as \ref

    def _tab_inline(m: re.Match[str]) -> str:
        tid = m.group(1)
        if tid in tabs_by_id and tid not in inlined_tabs:
            inlined_tabs.add(tid)
            block = _table_block(tabs_by_id[tid])
            return "\n\n```{=latex}\n" + block + "```\n\n"
        return m.group(0)

    md = _FIG_PLACEHOLDER.sub(_fig_inline, md)
    md = _TAB_PLACEHOLDER.sub(_tab_inline, md)

    # Append any never-referenced fig/tab so they're not lost.
    leftover_parts: list[str] = []
    for fid, fig in figs_by_id.items():
        if fid not in inlined_figs:
            leftover_parts.append("\n\n```{=latex}\n" + _figure_block(fig, workspace=workspace) + "```\n\n")
    for tid, tab in tabs_by_id.items():
        if tid not in inlined_tabs:
            leftover_parts.append("\n\n```{=latex}\n" + _table_block(tab) + "```\n\n")
    if leftover_parts:
        md = md + "\n".join(leftover_parts)
    return md


def _table_block(tab: ResultTable) -> str:
    """Emit a LaTeX table environment wrapping the table's LaTeX body."""
    if not tab.latex.strip():
        return ""
    return (
        "\\begin{table}[H]\n"
        "\\centering\n"
        f"\\caption{{{_escape_caption(tab.caption)}}}\n"
        f"\\label{{tab:{tab.table_id}}}\n"
        f"{tab.latex}\n"
        "\\end{table}\n"
    )


def _figures_for_section(
    state: PaperState,
    section: SectionName,
    sub_id: str,
) -> list[Figure]:
    """Return figures to include in this section, based on which figures the
    Writer's draft referenced.

    Tolerates both bare ids ("fig_q1") and prefixed ids ("fig:fig_q1") in the
    draft's figures_referenced list — Writer agents have written both forms
    historically.

    Fallback (v0.7.3): if Writer's figures_referenced is empty for this
    sub_problem's MODEL_SOLVE section AND state has figures attached to the
    sub_problem_id but no other section in this paper claims them, emit them
    here so plotter-produced figures aren't silently dropped just because
    Writer forgot the placeholder.
    """
    for d in state.sections:
        if d.section == section and d.sub_problem_id == sub_id:
            referenced = {
                r.split(":", 1)[1] if r.startswith("fig:") else r
                for r in d.figures_referenced
            }
            if referenced:
                return [f for f in state.figures if f.figure_id in referenced]
            # Fallback only for MODEL_SOLVE (the natural home for result figures)
            # and only for figures NOT referenced anywhere else in the paper.
            if sub_id and section == SectionName.MODEL_SOLVE:
                globally_referenced: set[str] = set()
                for other in state.sections:
                    for r in other.figures_referenced:
                        globally_referenced.add(
                            r.split(":", 1)[1] if r.startswith("fig:") else r
                        )
                return [
                    f for f in state.figures
                    if f.sub_problem_id == sub_id
                    and f.figure_id not in globally_referenced
                ]
    return []


def _tables_for_section(
    state: PaperState,
    section: SectionName,
    sub_id: str,
) -> list[ResultTable]:
    for d in state.sections:
        if d.section == section and d.sub_problem_id == sub_id:
            referenced = {
                r.split(":", 1)[1] if r.startswith("tab:") else r
                for r in d.tables_referenced
            }
            if referenced:
                return [t for t in state.tables if t.table_id in referenced]
            if sub_id and section == SectionName.MODEL_SOLVE:
                globally_referenced: set[str] = set()
                for other in state.sections:
                    for r in other.tables_referenced:
                        globally_referenced.add(
                            r.split(":", 1)[1] if r.startswith("tab:") else r
                        )
                return [
                    t for t in state.tables
                    if t.sub_problem_id == sub_id
                    and t.table_id not in globally_referenced
                ]
    return []


# ============================================================================
# Body assembly
# ============================================================================


def _assemble_body(state: PaperState, workspace: Path, skill: Skill | None = None) -> str:
    """Turn all SectionDrafts into one big LaTeX body string.

    Emits:
      \\section{<heading>}
      ...pandoc(markdown)...
      \\section{<heading>}
      \\subsection{Qn <heading>}
      ...

    Skill controls section order, headings, per-subproblem behaviour and the
    output language. If skill is None (legacy test helpers), we default to
    CUMCM so old tests keep passing.
    """
    if skill is None:
        skill = get_skill("cumcm")

    # Index drafts by (section, sub_id) for ordered retrieval
    drafts_by_key: dict[tuple[SectionName, str], str] = {}
    for d in state.sections:
        drafts_by_key[(d.section, d.sub_problem_id)] = d.markdown

    # Available figure / table ids — the renderer will strip any references
    # to ids not in these sets so the PDF never shows '图??'.
    available_figs = {f.figure_id for f in state.figures}
    available_tabs = {t.table_id for t in state.tables}

    def _resolve(md: str) -> str:
        return _resolve_placeholders(
            md,
            available_figs=available_figs,
            available_tabs=available_tabs,
            language=skill.language,
        )

    body_parts: list[str] = []

    skip = {SectionName.ABSTRACT, SectionName.REFERENCES, SectionName.APPENDIX}

    for section in skill.section_order:
        if section in skip:
            continue
        heading = skill.headings.get(section)
        if heading is None:
            continue

        if section in skill.per_subproblem_sections:
            # Section header first, then one subsection per sub-problem
            sub_drafts = [
                (sid, md)
                for (sec, sid), md in drafts_by_key.items()
                if sec == section and sid
            ]
            if not sub_drafts:
                continue
            body_parts.append(f"\\section{{{heading}}}")
            # Keep sub-problem order consistent with ProblemSpec
            sub_ids = (
                [sp.id for sp in state.problem.sub_problems]
                if state.problem
                else [sid for sid, _ in sub_drafts]
            )
            for sid in sub_ids:
                md = drafts_by_key.get((section, sid))
                if md is None:
                    continue
                body_parts.append(f"\\subsection{{{sid} {heading}}}")
                # v0.7.3 fix: strip leading H2/H1 from Writer markdown to avoid
                # duplicate subsection titles. Writer often writes "## Q1 模型求解"
                # as the first line, but render already emits \subsection above.
                md_clean = _strip_leading_heading(md)
                # v0.7.3: inline figure/table blocks at {{fig:id}} positions
                # instead of appending them all at the end of the subsection.
                md_with_figs = _inline_figures_and_tables(
                    md_clean, state, section, sid, workspace,
                )
                body_parts.append(_pandoc_md_to_tex(_resolve(md_with_figs), workspace=workspace))
        else:
            md = drafts_by_key.get((section, ""))
            if md is None:
                continue
            body_parts.append(f"\\section{{{heading}}}")
            md_clean = _strip_leading_heading(md)
            md_with_figs = _inline_figures_and_tables(
                md_clean, state, section, "", workspace,
            )
            body_parts.append(_pandoc_md_to_tex(_resolve(md_with_figs), workspace=workspace))

    return "\n\n".join(body_parts)


# ============================================================================
# Template filling
# ============================================================================


def _fill_template(
    template_path: Path,
    *,
    title: str,
    abstract_tex: str,
    keywords: str,
    body_tex: str,
    references_tex: str,
    appendix_tex: str,
    extra: dict[str, str] | None = None,
) -> str:
    tpl = template_path.read_text(encoding="utf-8")
    rendered = (
        tpl.replace("{{TITLE}}", title)
        .replace("{{ABSTRACT}}", abstract_tex)
        .replace("{{KEYWORDS}}", keywords)
        .replace("{{BODY}}", body_tex)
        .replace("{{REFERENCES}}", references_tex)
        .replace("{{APPENDIX}}", appendix_tex)
    )
    for k, v in (extra or {}).items():
        rendered = rendered.replace("{{" + k + "}}", v)
    return rendered


_KEYWORDS_MARK_ZH = re.compile(r"\*\*关键词\*\*[::]\s*(.+?)(?:\n\s*\n|$)", re.DOTALL)
_KEYWORDS_MARK_EN = re.compile(
    r"\*\*Keywords?\*\*\s*[::]\s*(.+?)(?:\n\s*\n|$)",
    re.DOTALL | re.IGNORECASE,
)


def _split_abstract_keywords(abstract_md: str) -> tuple[str, str]:
    """Abstract writer emits a trailing '**关键词**:...' (zh) or '**Keywords**:...' (en)
    line. Split them. Tries both patterns so callers don't need to know which
    language the abstract is in."""
    for pat in (_KEYWORDS_MARK_ZH, _KEYWORDS_MARK_EN):
        m = pat.search(abstract_md)
        if m:
            keywords = m.group(1).strip().rstrip("。").rstrip(".").strip()
            body = abstract_md[: m.start()].rstrip()
            return body, keywords
    return abstract_md.strip(), ""


# ============================================================================
# xelatex bridge
# ============================================================================


def _run_xelatex(tex_path: Path, *, outputs_dir: Path) -> tuple[bool, str]:
    """Compile tex_path with xelatex.

    Important: xelatex is invoked with `cwd = outputs_dir.parent` (the paper
    workspace root) so that `\\includegraphics{outputs/figures/foo.pdf}` paths
    in the .tex resolve correctly. Without this, paths starting with
    `outputs/...` would expand to `outputs/outputs/...` and figures would be
    missing in the PDF (silently — xelatex still exits 1 but produces a partial
    pdf, so the failure was easy to miss).

    Output files (.log, .aux, .pdf, ...) still land in outputs_dir via
    -output-directory.
    """
    if not _have("xelatex"):
        return False, "xelatex not found on PATH. Install TeX Live / MiKTeX."
    workspace_root = outputs_dir.parent
    logs: list[str] = []
    for _ in range(2):  # two passes for toc / refs
        proc = subprocess.run(
            [
                "xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-file-line-error",
                f"-output-directory={outputs_dir}",
                str(tex_path),
            ],
            cwd=str(workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        logs.append(proc.stdout[-4000:] if proc.stdout else "")
        if proc.returncode != 0:
            return False, "\n\n".join(logs) + (proc.stderr or "")[:2000]
    return True, "\n\n".join(logs)


def _run_tex_to_docx(
    tex_path: Path,
    *,
    outputs_dir: Path,
) -> tuple[Path | None, str]:
    """Compile tex_path to docx via pandoc, then normalize layout via python-docx.

    Enforces 2025 CUMCM regulations:
      - A4 page (21.0 cm × 29.7 cm)
      - 2.5 cm margins on all four sides
      - Body font: SimSun (宋体) 12 pt (小四号)
      - Heading font: SimHei (黑体)
      - Line spacing: 1.5

    Pandoc is invoked with cwd=workspace_root so that
    \\includegraphics{outputs/figures/foo.pdf} paths resolve. .pdf paths
    are rewritten to .png in-memory because pandoc/docx renders .png reliably
    but .pdf images are skipped.

    Returns (docx_path | None, log).
    """
    if not _have("pandoc"):
        return None, "pandoc not found on PATH; docx skipped."
    workspace_root = outputs_dir.parent
    docx_path = outputs_dir / (tex_path.stem + ".docx")
    if docx_path.exists():
        try:
            docx_path.unlink()
        except PermissionError:
            return None, f"{docx_path} locked (Word/WPS open?); docx skipped."

    tex_src = tex_path.read_text(encoding="utf-8")
    tex_for_docx = re.sub(
        r"(\\includegraphics\[[^\]]*\]\{[^}]+)\.pdf\}",
        r"\1.png}",
        tex_src,
    )
    tex_docx_path = outputs_dir / (tex_path.stem + "_for_docx.tex")
    tex_docx_path.write_text(tex_for_docx, encoding="utf-8")

    proc = subprocess.run(
        [
            "pandoc",
            str(tex_docx_path),
            "-f", "latex",
            "-t", "docx",
            "-o", str(docx_path),
            "--standalone",
        ],
        cwd=str(workspace_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
    )
    if proc.returncode != 0 or not docx_path.exists():
        return None, f"pandoc tex→docx failed: {(proc.stderr or '')[-1500:]}"

    log_parts = [f"pandoc tex→docx OK ({docx_path.stat().st_size / 1024:.1f} KB)"]
    try:
        _normalize_docx_layout(docx_path)
        log_parts.append("docx layout normalized (A4, 2.5cm margins, SimSun 12pt, 1.5x)")
    except Exception as e:  # python-docx errors shouldn't kill the pipeline
        log_parts.append(f"docx normalization warning: {e}")

    return docx_path, "\n".join(log_parts)


def _normalize_docx_layout(docx_path: Path) -> None:
    """Force CUMCM regulation layout on an existing docx file.

    2025 CUMCM rules (论文格式规范第一条/第八条):
      - Paper: A4
      - Margins: at least 2.5 cm on all four sides — we set exactly 2.5
      - Font/size/spacing: not strictly mandated, but body 宋体 小四 (12pt) +
        1.5x line spacing is the conventional choice that won't trip any
        reviewer.
    """
    from docx import Document  # type: ignore
    from docx.oxml.ns import qn  # type: ignore
    from docx.shared import Cm, Pt  # type: ignore

    doc = Document(str(docx_path))

    for section in doc.sections:
        section.page_height = Cm(29.7)
        section.page_width = Cm(21.0)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        from docx.oxml import OxmlElement  # type: ignore
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "SimSun")
    normal.paragraph_format.line_spacing = 1.5

    for level in range(1, 5):
        name = f"Heading {level}"
        if name in doc.styles:
            style = doc.styles[name]
            style.font.size = Pt(16 if level == 1 else 14 if level == 2 else 12)
            style.font.bold = True
            srpr = style.element.get_or_add_rPr()
            srfonts = srpr.find(qn("w:rFonts"))
            if srfonts is None:
                from docx.oxml import OxmlElement  # type: ignore
                srfonts = OxmlElement("w:rFonts")
                srpr.append(srfonts)
            srfonts.set(qn("w:ascii"), "Times New Roman")
            srfonts.set(qn("w:hAnsi"), "Times New Roman")
            srfonts.set(qn("w:eastAsia"), "SimHei")

    doc.save(str(docx_path))


# ============================================================================
# Public entrypoint
# ============================================================================


def render(
    state: PaperState,
    *,
    produce_pdf: bool = True,
    produce_docx: bool = True,
) -> RenderReport:
    """Render a PaperState to LaTeX, then docx (default), then PDF (default).

    Writes:
      - outputs/paper.tex            (always)
      - outputs/paper.docx           (when produce_docx=True and pandoc available)
      - outputs/paper.pdf            (when produce_pdf=True and xelatex available)

    Per 2025 CUMCM rules, the docx is the primary submitted artifact (PDF or
    Word, the latter is more common in practice). PDF is kept as a preview.
    Skill is selected from state.contest, defaulting to 'cumcm'.
    """
    workspace = Path(state.workspace).expanduser().resolve()
    outputs = workspace / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)

    skill = get_skill(state.contest or "cumcm")

    # 1. Abstract split
    abstract_md = next(
        (d.markdown for d in state.sections if d.section == SectionName.ABSTRACT),
        "",
    )
    abstract_body_md, keywords = _split_abstract_keywords(abstract_md)

    _figs = {f.figure_id for f in state.figures}
    _tabs = {t.table_id for t in state.tables}

    def _resolve(md: str) -> str:
        return _resolve_placeholders(
            md, available_figs=_figs, available_tabs=_tabs, language=skill.language,
        )

    abstract_tex = (
        _pandoc_md_to_tex(_resolve(abstract_body_md), workspace=workspace)
        if abstract_body_md
        else ""
    )

    # 2. Body
    body_tex = _assemble_body(state, workspace, skill=skill)

    # 3. References (for MVP: placeholder — user adds manually)
    refs_placeholder_zh = "\\bibitem{placeholder} 请在此添加参考文献。"
    refs_placeholder_en = "\\bibitem{placeholder} Add references here."
    references_md = next(
        (d.markdown for d in state.sections if d.section == SectionName.REFERENCES),
        "",
    )
    if references_md:
        references_tex = _pandoc_md_to_tex(_resolve(references_md), workspace=workspace)
    else:
        references_tex = (
            refs_placeholder_zh if skill.language == "zh" else refs_placeholder_en
        )

    # 4. Appendix (optional)
    appendix_md = next(
        (d.markdown for d in state.sections if d.section == SectionName.APPENDIX),
        "",
    )
    appendix_heading = skill.headings.get(SectionName.APPENDIX, "Appendix")
    appendix_tex = (
        f"\\appendix\n\\section{{{appendix_heading}}}\n"
        + _pandoc_md_to_tex(_resolve(appendix_md), workspace=workspace)
        if appendix_md
        else ""
    )

    title = state.problem.title if state.problem else state.paper_slug

    # Default keyword fallbacks per language
    if skill.language == "zh":
        kw_default = "建模;优化;数据分析"
    else:
        kw_default = "modeling, optimization, data analysis"

    # Extra placeholders for the meisai template (team / problem labels)
    extra: dict[str, str] = {}
    if skill.contest == "meisai":
        extra["TEAM_CONTROL"] = "XXXXXXX"          # users override post-hoc
        extra["PROBLEM"] = (
            state.problem.problem_letter
            if state.problem and state.problem.problem_letter
            else "X"
        )

    # 5. Fill template
    tex = _fill_template(
        skill.latex_template,
        title=title,
        abstract_tex=abstract_tex,
        keywords=keywords or kw_default,
        body_tex=body_tex,
        references_tex=references_tex,
        appendix_tex=appendix_tex,
        extra=extra,
    )

    tex_path = outputs / "paper.tex"
    tex_path.write_text(tex, encoding="utf-8")

    docx_path: Path | None = None
    docx_warnings: list[str] = []
    if produce_docx:
        docx_path, docx_log = _run_tex_to_docx(tex_path, outputs_dir=outputs)
        if docx_path is None:
            docx_warnings.append(docx_log)

    if not produce_pdf:
        ok = True if (not produce_docx or docx_path is not None) else False
        return RenderReport(
            ok=ok,
            tex_path=tex_path,
            pdf_path=None,
            docx_path=docx_path,
            pandoc_warnings=[],
            xelatex_warnings=[],
            docx_warnings=docx_warnings,
            message="LaTeX generated; PDF skipped." + (
                "" if docx_path else " docx also unavailable."
            ),
        )

    pdf_ok, pdf_log = _run_xelatex(tex_path, outputs_dir=outputs)
    pdf_path = outputs / "paper.pdf" if pdf_ok else None
    overall_ok = pdf_ok or (docx_path is not None)
    return RenderReport(
        ok=overall_ok,
        tex_path=tex_path,
        pdf_path=pdf_path,
        docx_path=docx_path,
        pandoc_warnings=[],
        xelatex_warnings=[pdf_log] if not pdf_ok else [],
        docx_warnings=docx_warnings,
        message=(
            "OK" if pdf_ok and docx_path else
            "docx OK, PDF failed" if not pdf_ok and docx_path else
            "PDF OK, docx failed" if pdf_ok and not docx_path else
            "both PDF and docx failed"
        ),
    )
