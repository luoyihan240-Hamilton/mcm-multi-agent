"""Skill abstraction — route section order / headings / LaTeX template by contest.

Adding a new contest = adding a new module under skills/<name>/ + one entry
in get_skill(). Everything else (orchestrator, agents, renderer) reads
from this single registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..runtime.models import SectionName


@dataclass(frozen=True)
class Skill:
    """Per-contest configuration the rest of the system reads from."""

    contest: Literal["cumcm", "meisai", "tongjian"]
    section_order: list[SectionName]
    per_subproblem_sections: set[SectionName]
    headings: dict[SectionName, str]              # SectionName → display heading
    latex_template: Path
    language: Literal["zh", "en"]                  # main writing language
    keyword_separator: str = ";"                   # zh: ; / en: ,
    abstract_label: str = "摘要"                   # heading on summary box
    keywords_label: str = "关键词"                 # label before keyword list


# ============================================================================
# CUMCM (国赛)
# ============================================================================


def _cumcm_skill() -> Skill:
    from .cumcm.skill import (
        CUMCM_SECTION_ORDER, PER_SUBPROBLEM_SECTIONS, LATEX_TEMPLATE,
    )
    headings = {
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
    return Skill(
        contest="cumcm",
        section_order=CUMCM_SECTION_ORDER,
        per_subproblem_sections=PER_SUBPROBLEM_SECTIONS,
        headings=headings,
        latex_template=LATEX_TEMPLATE,
        language="zh",
        keyword_separator=";",
        abstract_label="摘 要",
        keywords_label="关键词",
    )


# ============================================================================
# Meisai (美赛 MCM/ICM)
# ============================================================================


def _meisai_skill() -> Skill:
    from .meisai.skill import (
        ENGLISH_HEADINGS, LATEX_TEMPLATE, MEISAI_SECTION_ORDER,
        PER_SUBPROBLEM_SECTIONS,
    )
    return Skill(
        contest="meisai",
        section_order=MEISAI_SECTION_ORDER,
        per_subproblem_sections=PER_SUBPROBLEM_SECTIONS,
        headings=ENGLISH_HEADINGS,
        latex_template=LATEX_TEMPLATE,
        language="en",
        keyword_separator=",",
        abstract_label="Summary",
        keywords_label="Keywords",
    )


# ============================================================================
# Tongjian (统计建模大赛)
# ============================================================================


def _tongjian_skill() -> Skill:
    from .tongjian.skill import (
        HEADINGS, LATEX_TEMPLATE, PER_SUBPROBLEM_SECTIONS,
        TONGJIAN_SECTION_ORDER,
    )
    return Skill(
        contest="tongjian",
        section_order=TONGJIAN_SECTION_ORDER,
        per_subproblem_sections=PER_SUBPROBLEM_SECTIONS,
        headings=HEADINGS,
        latex_template=LATEX_TEMPLATE,
        language="zh",
        keyword_separator=";",
        abstract_label="摘 要",
        keywords_label="关键词",
    )


# ============================================================================
# Registry
# ============================================================================


_REGISTRY: dict[str, callable] = {
    "cumcm": _cumcm_skill,
    "meisai": _meisai_skill,
    "tongjian": _tongjian_skill,
}


def get_skill(contest: str) -> Skill:
    """Look up a Skill by contest name. Raises ValueError on unknown contest."""
    if contest not in _REGISTRY:
        raise ValueError(
            f"Unknown contest {contest!r}. Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[contest]()


def available_contests() -> list[str]:
    return sorted(_REGISTRY)
