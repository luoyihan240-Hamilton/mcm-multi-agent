"""CUMCM (China Undergraduate Mathematical Contest in Modeling) skill.

Ties together agents + templates for the national contest. For MVP v0.1 we
keep this thin: the skill exposes (a) the section order for the paper, and
(b) pointers to the LaTeX template files. Routing by contest type happens in
the orchestrator.
"""

from __future__ import annotations

from pathlib import Path

from ...runtime.models import SectionName


CUMCM_SECTION_ORDER: list[SectionName] = [
    SectionName.ABSTRACT,
    SectionName.PROBLEM_RESTATE,
    SectionName.PROBLEM_ANALYSIS,
    SectionName.ASSUMPTIONS,
    SectionName.SYMBOLS,
    SectionName.MODEL_BUILD,          # 每子问题一节
    SectionName.MODEL_SOLVE,          # 每子问题一节
    SectionName.VALIDATION,
    SectionName.SENSITIVITY,
    SectionName.STRENGTHS_WEAKNESSES,
    SectionName.EXTENSIONS,
    SectionName.REFERENCES,
    SectionName.APPENDIX,
]


# Sections that expand to one per sub-problem
PER_SUBPROBLEM_SECTIONS: set[SectionName] = {
    SectionName.MODEL_BUILD,
    SectionName.MODEL_SOLVE,
}


TEMPLATE_DIR = Path(__file__).parent / "templates"
LATEX_TEMPLATE = TEMPLATE_DIR / "cumcm.tex"
