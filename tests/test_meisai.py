"""Meisai (MCM/ICM) Skill tests — verifies registry routing + EN renderer paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcm.render import latex as latex_mod
from mcm.runtime.models import (
    Figure,
    ModelSpec,
    PaperState,
    ProblemSpec,
    SectionDraft,
    SectionName,
    SubProblem,
)
from mcm.skills.registry import Skill, available_contests, get_skill


# ============================================================================
# Skill registry
# ============================================================================


def test_registry_has_both_contests() -> None:
    contests = available_contests()
    assert "cumcm" in contests
    assert "meisai" in contests


def test_get_skill_cumcm_returns_chinese() -> None:
    s = get_skill("cumcm")
    assert s.language == "zh"
    assert s.contest == "cumcm"
    assert s.headings[SectionName.PROBLEM_RESTATE] == "问题重述"


def test_get_skill_meisai_returns_english() -> None:
    s = get_skill("meisai")
    assert s.language == "en"
    assert s.contest == "meisai"
    assert s.headings[SectionName.PROBLEM_RESTATE] == "Introduction"


def test_get_skill_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown contest"):
        get_skill("not_a_real_contest")


def test_meisai_template_exists() -> None:
    s = get_skill("meisai")
    assert s.latex_template.exists()
    body = s.latex_template.read_text(encoding="utf-8")
    # Critical placeholders that the renderer fills
    for ph in ["{{TITLE}}", "{{ABSTRACT}}", "{{KEYWORDS}}", "{{BODY}}",
               "{{REFERENCES}}", "{{TEAM_CONTROL}}", "{{PROBLEM}}"]:
        assert ph in body, f"missing placeholder {ph} in meisai template"


# ============================================================================
# Renderer dispatches by language
# ============================================================================


def test_resolve_placeholders_english_uses_figure_word() -> None:
    md = "See {{fig:f1}} and {{tab:t1}}."
    out = latex_mod._resolve_placeholders(
        md,
        available_figs={"f1"},
        available_tabs={"t1"},
        language="en",
    )
    assert r"Figure~\ref{fig:f1}" in out
    assert r"Table~\ref{tab:t1}" in out


def test_resolve_placeholders_english_dangling_says_omitted() -> None:
    md = "See {{fig:gone}} and {{tab:missing}}."
    out = latex_mod._resolve_placeholders(
        md,
        available_figs=set(),
        available_tabs=set(),
        language="en",
    )
    assert "figure omitted" in out
    assert "table omitted" in out
    assert "{{fig:gone}}" not in out
    assert "{{tab:missing}}" not in out


def test_split_keywords_handles_english_marker() -> None:
    md = (
        "This paper builds a model.\n\n"
        "**Keywords**: optimization, sensitivity, Monte Carlo\n"
    )
    body, kw = latex_mod._split_abstract_keywords(md)
    assert "optimization" in kw
    assert "Keywords" not in body


def test_split_keywords_still_handles_chinese_marker() -> None:
    md = (
        "本文针对问题建立了模型。\n\n"
        "**关键词**: 线性规划; 灵敏度\n"
    )
    body, kw = latex_mod._split_abstract_keywords(md)
    assert "线性规划" in kw
    assert "关键词" not in body


# ============================================================================
# Body assembly with meisai Skill — verifies English headings flow through
# ============================================================================


def _meisai_state_with_drafts(tmp_workspace: Path) -> PaperState:
    problem = ProblemSpec(
        title="Coffee Roastery Logistics",
        contest="meisai",
        problem_letter="A",
        background="...",
        sub_problems=[
            SubProblem(id="Q1", statement="optimize routes", problem_types=[]),
        ],
    )
    state = PaperState(
        paper_slug="meisai-t",
        workspace=str(tmp_workspace),
        contest="meisai",
        problem=problem,
    )
    state.models = [
        ModelSpec(sub_problem_id="Q1", candidates=[], chosen="MILP",
                  rationale="", objective_latex="", constraints_latex=[],
                  formulation_explanation=""),
    ]
    state.sections = [
        SectionDraft(section=SectionName.PROBLEM_RESTATE, markdown="The problem is...",
                     word_count=20, generated_by="t"),
        SectionDraft(section=SectionName.MODEL_BUILD, sub_problem_id="Q1",
                     markdown="We formulate ...", word_count=20, generated_by="t"),
        SectionDraft(section=SectionName.MODEL_SOLVE, sub_problem_id="Q1",
                     markdown="See {{fig:fig_q1}}.", word_count=20,
                     generated_by="t", figures_referenced=["fig_q1"]),
    ]
    state.figures = [Figure(figure_id="fig_q1", caption="Routing schematic",
                            png_path="outputs/figures/q1.png", pdf_path="",
                            source_cell_id="c1", sub_problem_id="Q1")]
    return state


def test_meisai_body_uses_english_headings(
    tmp_workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_assemble_body, when fed the meisai Skill, must emit English section
    titles ('Introduction', 'Model Development', etc.) — not the Chinese ones."""
    monkeypatch.setattr(latex_mod, "_pandoc_md_to_tex",
                        lambda md, *, workspace: f"[TEX:{md[:60]}]")

    state = _meisai_state_with_drafts(tmp_workspace)
    skill = get_skill("meisai")
    body = latex_mod._assemble_body(state, tmp_workspace, skill=skill)

    assert r"\section{Introduction}" in body
    assert r"\section{Model Development}" in body
    assert r"\subsection{Q1 Model Development}" in body
    assert r"\section{Model Results}" in body
    # Chinese headings must not leak through
    assert "问题重述" not in body
    assert "模型建立" not in body


def test_meisai_renders_figure_with_english_word(
    tmp_workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(latex_mod, "_pandoc_md_to_tex",
                        lambda md, *, workspace: md)        # echo to inspect refs

    state = _meisai_state_with_drafts(tmp_workspace)
    skill = get_skill("meisai")
    body = latex_mod._assemble_body(state, tmp_workspace, skill=skill)

    # v0.7.3: first {{fig:id}} occurrence is now inlined as a full \begin{figure}
    # block (so the figure lands at the exact spot the writer referenced it),
    # not a \ref. Verify the label landed and no Chinese fig word leaked.
    assert r"\label{fig:fig_q1}" in body
    assert r"\includegraphics" in body
    assert "图~" not in body                              # Chinese fig word absent


def test_paper_state_persists_meisai_contest(tmp_workspace: Path) -> None:
    """state.contest must survive save/load so the renderer picks the right Skill."""
    state = PaperState(
        paper_slug="m-rt", workspace=str(tmp_workspace), contest="meisai",
    )
    state.save()

    reloaded = PaperState.load(tmp_workspace / "paper_state.json")
    assert reloaded.contest == "meisai"
