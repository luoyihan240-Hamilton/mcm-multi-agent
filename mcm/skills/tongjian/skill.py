"""Tongjian (全国大学生统计建模大赛) skill.

Differences vs CUMCM:
  - Statistical methodology emphasized over pure optimization
  - "数据说明 / 数据预处理" explicitly separated (treated as Validation section)
  - Appendix of code + raw tables is expected
  - Writing style closer to applied-statistics report (methodology + results
    interpretation) than classical MCM
"""

from __future__ import annotations

from pathlib import Path

from ...runtime.models import SectionName


TONGJIAN_SECTION_ORDER: list[SectionName] = [
    SectionName.ABSTRACT,
    SectionName.PROBLEM_RESTATE,        # "研究背景与数据介绍"
    SectionName.PROBLEM_ANALYSIS,       # "研究方法选择"
    SectionName.ASSUMPTIONS,
    SectionName.SYMBOLS,
    SectionName.VALIDATION,             # "数据清洗与预处理" (statistics-specific)
    SectionName.MODEL_BUILD,            # per sub-problem — "统计建模"
    SectionName.MODEL_SOLVE,            # per sub-problem — "结果与解读"
    SectionName.SENSITIVITY,            # "稳健性检验"
    SectionName.STRENGTHS_WEAKNESSES,
    SectionName.EXTENSIONS,
    SectionName.REFERENCES,
    SectionName.APPENDIX,               # code + raw tables expected
]


PER_SUBPROBLEM_SECTIONS: set[SectionName] = {
    SectionName.MODEL_BUILD,
    SectionName.MODEL_SOLVE,
}


TEMPLATE_DIR = Path(__file__).parent / "templates"
LATEX_TEMPLATE = TEMPLATE_DIR / "tongjian.tex"


# Statistics-flavored Chinese headings (different wording from pure CUMCM)
HEADINGS: dict[SectionName, str] = {
    SectionName.PROBLEM_RESTATE: "研究背景与数据介绍",
    SectionName.PROBLEM_ANALYSIS: "研究方法选择",
    SectionName.ASSUMPTIONS: "研究假设",
    SectionName.SYMBOLS: "变量与符号说明",
    SectionName.VALIDATION: "数据清洗与预处理",
    SectionName.MODEL_BUILD: "统计建模",
    SectionName.MODEL_SOLVE: "结果与解读",
    SectionName.SENSITIVITY: "稳健性检验",
    SectionName.STRENGTHS_WEAKNESSES: "模型评价",
    SectionName.EXTENSIONS: "结论与展望",
    SectionName.REFERENCES: "参考文献",
    SectionName.APPENDIX: "附录",
}
