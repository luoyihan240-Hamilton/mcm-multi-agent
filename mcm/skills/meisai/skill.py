"""MCM/ICM (美赛) Skill.

Differences vs CUMCM:
  - English paper (EN Markdown → pandoc → xelatex with English fonts)
  - Cover letter / memo + Summary Sheet instead of 摘要
  - Section order lightly different (Summary Sheet is first, "Strengths and
    Weaknesses" before conclusion, plus "Letter/Memo" before body)
  - No Chinese-specific typography (no ctex needed)
"""

from __future__ import annotations

from pathlib import Path

from ...runtime.models import SectionName


# MCM/ICM standard order. ABSTRACT in our model maps to "Summary Sheet" here.
MEISAI_SECTION_ORDER: list[SectionName] = [
    SectionName.ABSTRACT,              # "Summary Sheet" (one page, heavily weighted)
    SectionName.PROBLEM_RESTATE,       # "Introduction / Problem Restatement"
    SectionName.PROBLEM_ANALYSIS,      # "Analysis of the Problem"
    SectionName.ASSUMPTIONS,           # "Assumptions and Justifications"
    SectionName.SYMBOLS,               # "Notations"
    SectionName.MODEL_BUILD,           # per sub-problem — "Model N Development"
    SectionName.MODEL_SOLVE,           # per sub-problem — "Model N Results"
    SectionName.SENSITIVITY,           # "Sensitivity Analysis"
    SectionName.STRENGTHS_WEAKNESSES,  # "Strengths and Weaknesses"
    SectionName.EXTENSIONS,            # "Further Discussion"
    SectionName.REFERENCES,            # "References"
    SectionName.APPENDIX,              # "Appendices"
]


PER_SUBPROBLEM_SECTIONS: set[SectionName] = {
    SectionName.MODEL_BUILD,
    SectionName.MODEL_SOLVE,
}


TEMPLATE_DIR = Path(__file__).parent / "templates"
LATEX_TEMPLATE = TEMPLATE_DIR / "meisai.tex"


# English section headings — used by the renderer.
ENGLISH_HEADINGS: dict[SectionName, str] = {
    SectionName.PROBLEM_RESTATE: "Introduction",
    SectionName.PROBLEM_ANALYSIS: "Analysis of the Problem",
    SectionName.ASSUMPTIONS: "Assumptions and Justifications",
    SectionName.SYMBOLS: "Notations",
    SectionName.MODEL_BUILD: "Model Development",
    SectionName.MODEL_SOLVE: "Model Results",
    SectionName.VALIDATION: "Model Validation",
    SectionName.SENSITIVITY: "Sensitivity Analysis",
    SectionName.STRENGTHS_WEAKNESSES: "Strengths and Weaknesses",
    SectionName.EXTENSIONS: "Further Discussion",
    SectionName.REFERENCES: "References",
    SectionName.APPENDIX: "Appendix",
}
