"""Tongjian (统计建模大赛) skill tests — registry routing + heading customization."""

from __future__ import annotations

import pytest

from mcm.runtime.models import SectionName
from mcm.skills.registry import available_contests, get_skill


def test_tongjian_registered() -> None:
    assert "tongjian" in available_contests()


def test_tongjian_is_chinese_statistics_flavor() -> None:
    s = get_skill("tongjian")
    assert s.contest == "tongjian"
    assert s.language == "zh"
    # Distinct from CUMCM — headings reflect statistics-report wording
    assert s.headings[SectionName.PROBLEM_RESTATE] == "研究背景与数据介绍"
    assert s.headings[SectionName.PROBLEM_ANALYSIS] == "研究方法选择"
    assert s.headings[SectionName.VALIDATION] == "数据清洗与预处理"
    assert s.headings[SectionName.MODEL_BUILD] == "统计建模"
    assert s.headings[SectionName.MODEL_SOLVE] == "结果与解读"


def test_tongjian_template_exists_and_valid() -> None:
    s = get_skill("tongjian")
    assert s.latex_template.exists()
    body = s.latex_template.read_text(encoding="utf-8")
    for ph in ["{{TITLE}}", "{{ABSTRACT}}", "{{BODY}}", "{{KEYWORDS}}",
               "{{REFERENCES}}", "{{APPENDIX}}"]:
        assert ph in body
    # ctex for Chinese rendering
    assert "ctex" in body


def test_tongjian_includes_validation_section() -> None:
    """Regression: Tongjian must reserve a slot for data cleaning/preprocessing
    in its section order — statistics papers cannot skip this."""
    s = get_skill("tongjian")
    assert SectionName.VALIDATION in s.section_order


def test_tongjian_vs_cumcm_headings_differ() -> None:
    zh_classic = get_skill("cumcm")
    zh_stats = get_skill("tongjian")
    # Both Chinese, both overlap on most sections — but differ on key headings
    assert zh_classic.headings[SectionName.PROBLEM_ANALYSIS] != zh_stats.headings[SectionName.PROBLEM_ANALYSIS]
    assert zh_classic.headings[SectionName.MODEL_SOLVE] != zh_stats.headings[SectionName.MODEL_SOLVE]


def test_cli_accepts_tongjian_contest() -> None:
    """Regression: `mcm start --contest tongjian` must not be rejected."""
    from typer.testing import CliRunner

    from mcm.cli import app
    runner = CliRunner()

    # `start` with no problem file will fail downstream; we only care it gets
    # past the contest validation step.
    result = runner.invoke(app, [
        "start", "--slug", "tj-t", "--contest", "tongjian",
        "--problem", "/nonexistent.pdf",  # typer will reject this, not the contest validator
    ])
    # typer rejects missing problem with exit=2, but the message about contests
    # should NOT appear.
    assert "Unknown contest" not in result.stdout
