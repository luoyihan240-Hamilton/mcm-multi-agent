"""Section-level rewrite — regenerate one section in place without touching others.

Dispatcher from SectionName → the appropriate writer.write_* function with
all dependencies assembled from PaperState. Used by `mcm rewrite-section`
and by the v0.6.1 improve loop.

Why this exists:
- Users often just want "摘要再写一版", not a full pipeline rerun.
- Rewriting one section must not invalidate figures/tables/code that
  downstream sections depend on — so we mutate only state.sections.
- Per-subproblem sections (MODEL_BUILD, MODEL_SOLVE) take an extra sub_id arg.
- The improve loop passes Reviewer issues as guidance so rewrites address
  specific problems instead of re-rolling blindly.
"""

from __future__ import annotations

from typing import Any

from ..runtime.llm import LLMCaller
from ..runtime.models import (
    PaperState,
    ReviewIssue,
    SectionDraft,
    SectionName,
)
from . import writer


class SectionRewriteError(Exception):
    """Raised when we can't rewrite the requested section."""


_PER_SUB_SECTIONS = {SectionName.MODEL_BUILD, SectionName.MODEL_SOLVE}


def _format_guidance(issues: list[ReviewIssue], *, language: str = "zh") -> str:
    """Render a compact guidance block listing the issues to address in a rewrite.

    The block is appended to the section's existing prompt so the Writer sees
    the original task plus a targeted "fix these specific things" list.
    Empty input yields an empty string (no-op).
    """
    if not issues:
        return ""

    lines_zh: list[str] = ["", "# 重写指引:请在修订时重点解决以下评审意见"]
    lines_en: list[str] = ["", "# Rewrite guidance: address the following reviewer issues"]
    lines = lines_en if language == "en" else lines_zh

    for i, iss in enumerate(issues, start=1):
        sev_label = {
            "critical": ("[严重] ", "[CRITICAL] "),
            "high":     ("[重要] ", "[HIGH] "),
            "medium":   ("[中等] ", "[MEDIUM] "),
            "low":      ("[轻微] ", "[LOW] "),
        }.get(iss.severity.value, ("", ""))
        label = sev_label[1] if language == "en" else sev_label[0]
        if language == "en":
            lines.append(f"{i}. {label}Issue: {iss.issue}")
            if iss.quote:
                lines.append(f"   Offending excerpt: \"{iss.quote}\"")
            if iss.suggestion:
                lines.append(f"   Suggested fix: {iss.suggestion}")
        else:
            lines.append(f"{i}. {label}问题:{iss.issue}")
            if iss.quote:
                lines.append(f"   原文片段:「{iss.quote}」")
            if iss.suggestion:
                lines.append(f"   建议修法:{iss.suggestion}")
    if language == "en":
        lines.append(
            "\nPreserve all other claims unchanged; modify only what the "
            "reviewer flagged. Do not shorten the section; quality over brevity."
        )
    else:
        lines.append(
            "\n其他论述保持不变,只修订评审指出的问题。不要缩短章节,"
            "请保证质量优于长度。"
        )
    return "\n".join(lines)


async def rewrite_section(
    state: PaperState,
    section: SectionName,
    *,
    llm: LLMCaller,
    sub_problem_id: str = "",
    guidance_issues: list[ReviewIssue] | None = None,
) -> SectionDraft:
    """Regenerate `section` (+ optional sub_problem_id) and replace in state.sections.

    If `guidance_issues` is non-empty, the Writer receives a "fix these issues"
    block so the rewrite is targeted rather than a blind regenerate. Used by
    the improve loop.

    Returns the new draft. State is mutated in place; caller is responsible
    for state.save() after a successful rewrite.
    """
    if state.problem is None:
        raise SectionRewriteError("No problem parsed yet — nothing to rewrite.")

    # Determine writing language from Skill. Rewrite must match what stage_write
    # produced originally, otherwise mixed-language output shows up in the PDF.
    from ..skills.registry import get_skill
    try:
        skill = get_skill(state.contest or "cumcm")
    except ValueError:
        skill = get_skill("cumcm")
    lang = skill.language

    # Per-sub-problem sections need a sub_id; validate it up front before we
    # check anything else, so the error message matches the user's real mistake.
    if section in _PER_SUB_SECTIONS:
        if not sub_problem_id:
            raise SectionRewriteError(
                f"Section {section.value} is per-sub-problem — pass --sub-id Qn"
            )
        if not any(s.id == sub_problem_id for s in state.problem.sub_problems):
            raise SectionRewriteError(
                f"sub-problem {sub_problem_id!r} not found in problem spec"
            )

    in_state = [d for d in state.sections
                if d.section == section and d.sub_problem_id == sub_problem_id]
    if not in_state:
        raise SectionRewriteError(
            f"Section {section.value}"
            f"{'/' + sub_problem_id if sub_problem_id else ''} not yet drafted. "
            "Run stage_write first."
        )

    # Build guidance block once — passed to every writer branch below.
    guidance = _format_guidance(guidance_issues or [], language=lang)

    # Dispatch by section type. We replicate stage_write's dependency assembly
    # but for a single section.
    new_draft: SectionDraft

    if section == SectionName.PROBLEM_RESTATE:
        new_draft = await writer.write_problem_restate(
            state.problem, llm=llm, language=lang, extra_guidance=guidance,
        )

    elif section == SectionName.PROBLEM_ANALYSIS:
        if not state.models:
            raise SectionRewriteError("problem_analysis depends on models; run model stage first.")
        new_draft = await writer.write_problem_analysis(
            state.problem, state.models, llm=llm, language=lang,
            extra_guidance=guidance,
        )

    elif section == SectionName.ASSUMPTIONS:
        new_draft = await writer.write_assumptions(
            state.assumptions, llm=llm, language=lang, extra_guidance=guidance,
        )

    elif section == SectionName.SYMBOLS:
        new_draft = await writer.write_symbols(
            state.symbols, llm=llm, language=lang, extra_guidance=guidance,
        )

    elif section == SectionName.STRENGTHS_WEAKNESSES:
        new_draft = await writer.write_strengths_weaknesses(
            state.problem, state.models, llm=llm, language=lang,
            extra_guidance=guidance,
        )

    elif section == SectionName.SENSITIVITY:
        all_outcomes: list[dict[str, Any]] = []
        for outs in state.coder_outcomes.values():
            all_outcomes.extend(outs)
        new_draft = await writer.write_sensitivity(
            all_outcomes, state.figures, state.tables, llm=llm, language=lang,
            extra_guidance=guidance,
        )

    elif section == SectionName.ABSTRACT:
        conclusions_per_sub: dict[str, str] = {}
        for sub in state.problem.sub_problems:
            outs = state.coder_outcomes.get(sub.id, [])
            if outs:
                from .writer import _format_structured_metrics
                parts = []
                for o in outs:
                    tail = str(o.get("stdout_tail", ""))[-500:]
                    entry = tail
                    sm_text = _format_structured_metrics(o.get("structured_metrics"), lang)
                    if sm_text:
                        entry += f"\n{('Structured metrics' if lang == 'en' else '结构化数值')}:\n{sm_text}"
                    parts.append(entry)
                conclusions_per_sub[sub.id] = "\n".join(parts)
        new_draft = await writer.write_abstract(
            state.problem, state.models, conclusions_per_sub, llm=llm,
            language=lang, extra_guidance=guidance,
        )

    elif section in _PER_SUB_SECTIONS:
        # sub_id validated above; the section-is-drafted check above ensures
        # a seed exists. Still need to check a model is available.
        sub = next(s for s in state.problem.sub_problems if s.id == sub_problem_id)
        model = next(
            (m for m in state.models if m.sub_problem_id == sub_problem_id), None,
        )
        if model is None:
            raise SectionRewriteError(
                f"No model for {sub_problem_id}; run model stage first."
            )
        if section == SectionName.MODEL_BUILD:
            new_draft = await writer.write_model_build(
                sub, model, llm=llm, language=lang, extra_guidance=guidance,
            )
        else:  # MODEL_SOLVE
            outcomes = state.coder_outcomes.get(sub_problem_id, [])
            figs = [f for f in state.figures if f.sub_problem_id == sub_problem_id]
            tabs = [t for t in state.tables if t.sub_problem_id == sub_problem_id]
            new_draft = await writer.write_model_solve(
                sub, model, outcomes, figs, tabs, llm=llm, language=lang,
                extra_guidance=guidance,
            )
    else:
        raise SectionRewriteError(
            f"Rewrite not wired up for section {section.value} yet. "
            "Add the dispatch branch in agents/section_rewrite.py."
        )

    # Replace in place to preserve ordering; remove the old drafts, append new.
    state.sections = [
        d for d in state.sections
        if not (d.section == section and d.sub_problem_id == sub_problem_id)
    ]
    state.sections.append(new_draft)
    return new_draft
