"""Tests for P1-1 business-semantics quality gate.

Targets two real bugs from the SWUFE 2026 校赛 run:
  - Q3 N=100: Coder accidentally `.head(100)` truncated the金山谷 set.
    The paper rendered "信号数 N=100" without anyone catching it.
  - Q4 p_hat=1.0: hypothesis-testing cell wrote 上涨次数=总次数,
    so the printed "P(次日涨)=1.0000" is a logic bug, not a real result.

These tests pin down:
  1. _extract_business_numbers parses MODEL_SOLVE markdown for N / p_hat.
  2. _check_business_semantics issues warnings for min_n violations and
     fatal issues for p_hat boundary violations.
  3. The two real-world bugs (N=100, p_hat=1.0) are caught by default for
     p_hat (no DataSpec needed), and by DataSpec-supplied min_n for N.
  4. Healthy numbers + missing constraints → silent (legacy behavior).
"""

from __future__ import annotations

from pathlib import Path

from mcm.runtime.models import (
    Budget,
    PaperState,
    SectionDraft,
    SectionName,
)
from mcm.runtime.quality import (
    _check_business_semantics,
    _extract_business_numbers,
    evaluate,
)


def _state_with_solve(
    tmp: Path,
    sub_to_md: dict[str, str],
    *,
    data_spec: dict | None = None,
) -> PaperState:
    s = PaperState(
        paper_slug="bs",
        workspace=str(tmp),
        budget=Budget(paper_slug="bs", budget_limit_usd=1.0),
        data_spec=data_spec,
    )
    # Padded baseline so other quality checks don't trip.
    for name, body in [
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
    ]:
        s.sections.append(
            SectionDraft(
                section=name, markdown=body, word_count=len(body), generated_by="t",
            )
        )
    for sub_id, body in sub_to_md.items():
        s.sections.append(
            SectionDraft(
                section=SectionName.MODEL_SOLVE,
                sub_problem_id=sub_id,
                markdown=body,
                word_count=len(body),
                generated_by="t",
            )
        )
    return s


# ---------------------------------------------------------------------------
# _extract_business_numbers
# ---------------------------------------------------------------------------


class TestExtractBusinessNumbers:
    def test_extracts_explicit_n(self):
        md = "金叉信号共 N=63109 个,统计后..."
        nums = _extract_business_numbers(md)
        assert 63109 in nums.sample_sizes

    def test_extracts_chinese_n_phrase(self):
        md = "共 4045 个金山谷信号,持有 10 日"
        nums = _extract_business_numbers(md)
        assert 4045 in nums.sample_sizes

    def test_extracts_n_equals_lower(self):
        md = "样本量 n = 100,远低于预期"
        nums = _extract_business_numbers(md)
        assert 100 in nums.sample_sizes

    def test_extracts_p_hat_decimal(self):
        md = "P(次日上涨) = 0.4729,Wilson CI [...]"
        nums = _extract_business_numbers(md)
        assert any(abs(p - 0.4729) < 1e-6 for p in nums.proportions)

    def test_extracts_p_hat_percent(self):
        md = "次日上涨概率 47.29%,统计显著。"
        nums = _extract_business_numbers(md)
        assert any(abs(p - 0.4729) < 1e-3 for p in nums.proportions)

    def test_extracts_p_hat_one_point_zero_bug(self):
        """The Q4 Y=N bug literally prints 'p_hat = 1.0000'."""
        md = "估计概率 p_hat = 1.0000,95% CI [1.0, 1.0]"
        nums = _extract_business_numbers(md)
        assert any(abs(p - 1.0) < 1e-9 for p in nums.proportions)

    def test_ignores_non_proportion_decimals(self):
        """t-statistic, p-value etc. shouldn't be misread as proportions."""
        md = "t = 11.16, p-value < 0.0001。 信号数 N = 63109。"
        nums = _extract_business_numbers(md)
        # 11.16 > 1, must not become a proportion
        assert all(p <= 1.0 for p in nums.proportions)
        # p-value < 0.0001 is NOT a proportion (it's a test stat)
        assert 63109 in nums.sample_sizes


# ---------------------------------------------------------------------------
# _check_business_semantics — boundary cases
# ---------------------------------------------------------------------------


class TestPHatBoundary:
    def test_p_hat_exactly_one_is_fatal(self, tmp_workspace: Path):
        """The Q4 Y=N bug: p_hat=1.0 must surface as fatal issue."""
        state = _state_with_solve(tmp_workspace, {
            "Q4": "早盘组 P(次日涨) = 1.0000,Wilson CI [1.0, 1.0]。"
        })
        issues, warnings = _check_business_semantics(state)
        assert any("Q4" in i and "p" in i.lower() for i in issues)

    def test_p_hat_exactly_zero_is_fatal(self, tmp_workspace: Path):
        state = _state_with_solve(tmp_workspace, {
            "Q4": "P(次日涨) = 0.0000,共 5000 样本"
        })
        issues, _ = _check_business_semantics(state)
        assert any("Q4" in i for i in issues)

    def test_p_hat_in_normal_range_is_ok(self, tmp_workspace: Path):
        state = _state_with_solve(tmp_workspace, {
            "Q4": "P(次日涨) = 0.4729,Wilson CI 合理"
        })
        issues, warnings = _check_business_semantics(state)
        assert not issues
        assert not warnings

    def test_p_hat_can_be_tuned_via_dataspec(self, tmp_workspace: Path):
        """User can widen the suspect range via per-sub-problem constraint."""
        state = _state_with_solve(
            tmp_workspace,
            {"Q4": "P(次日涨) = 0.99 ,样本 100"},
            data_spec={
                "domain": {
                    "domain": "test",
                    "rules": {
                        "sub_problem_constraints": {
                            "Q4": {"p_hat_range": [0.0, 1.0]},  # disable
                        },
                    },
                },
            },
        )
        issues, _ = _check_business_semantics(state)
        assert not any("Q4" in i and "p" in i.lower() for i in issues)


class TestMinNWarning:
    def test_min_n_violation_is_warning_not_fatal(self, tmp_workspace: Path):
        """The Q3 N=100 bug: min_n violation is non-fatal — sample size is a
        judgment call, not a defects-of-arithmetic guarantee."""
        state = _state_with_solve(
            tmp_workspace,
            {"Q3": "金山谷信号共 N=100 个,持有 10 日累计涨跌幅..."},
            data_spec={
                "domain": {
                    "domain": "test",
                    "rules": {
                        "sub_problem_constraints": {
                            "Q3": {"min_n": 1000},
                        },
                    },
                },
            },
        )
        issues, warnings = _check_business_semantics(state)
        # min_n is severity=warning per design
        assert any("Q3" in w and "100" in w for w in warnings)
        assert not any("Q3" in i and ("min_n" in i or "样本" in i) for i in issues)

    def test_min_n_satisfied_no_warning(self, tmp_workspace: Path):
        state = _state_with_solve(
            tmp_workspace,
            {"Q3": "金山谷信号 N=4045 个"},
            data_spec={
                "domain": {
                    "domain": "test",
                    "rules": {
                        "sub_problem_constraints": {
                            "Q3": {"min_n": 1000},
                        },
                    },
                },
            },
        )
        issues, warnings = _check_business_semantics(state)
        assert not warnings
        assert not issues

    def test_no_min_n_constraint_no_check(self, tmp_workspace: Path):
        """Without per-sub-problem min_n, small N alone is silent (opt-in)."""
        state = _state_with_solve(tmp_workspace, {
            "Q3": "金山谷信号 N=100 个"  # No DataSpec, so silent
        })
        issues, warnings = _check_business_semantics(state)
        assert not warnings
        assert not issues


# ---------------------------------------------------------------------------
# Integration: evaluate() surfaces business-semantics findings
# ---------------------------------------------------------------------------


class TestEvaluateIntegration:
    def test_p_hat_one_pollutes_quality_report(self, tmp_workspace: Path):
        """Hooking _check_business_semantics into evaluate() produces a fatal
        issue, so guard() will block render unless force=True."""
        # Add hypothesis-testing keywords so P0-4 doesn't also flag it,
        # isolating the P1-1 signal in this test.
        state = _state_with_solve(tmp_workspace, {
            "Q4": (
                "H0: p ≤ 0.5;H1: p > 0.5。"
                "二项检验 p-value < 0.0001,在 α=0.05 下拒绝 H0。"
                "估计 P(次日涨) = 1.0000,Wilson CI [1.0, 1.0]。"
            ),
        })
        report = evaluate(state)
        assert not report.ok
        assert any(
            "Q4" in i and ("p_hat" in i.lower() or "比例" in i or "概率" in i)
            for i in report.issues
        )

    def test_min_n_only_appears_in_warnings_not_issues(
        self, tmp_workspace: Path,
    ):
        state = _state_with_solve(
            tmp_workspace,
            {"Q3": (
                "H0: μ ≤ 0;H1: μ > 0。t = 1.5, p-value = 0.07,不能拒绝 H0。"
                "金山谷信号 N = 100 个,持有 10 日累计涨跌幅"
            )},
            data_spec={
                "domain": {
                    "domain": "test",
                    "rules": {
                        "sub_problem_constraints": {
                            "Q3": {"min_n": 1000},
                        },
                    },
                },
            },
        )
        report = evaluate(state)
        # min_n alone shouldn't make the report fatal
        assert report.ok
        assert any("Q3" in w and "100" in w for w in report.warnings)

    def test_legacy_no_dataspec_does_not_break_existing_state(
        self, tmp_workspace: Path,
    ):
        """Backward compat: a state without data_spec and with normal
        proportions stays exactly as before — no new issues, no new warnings
        from P1-1."""
        # NB: model_solve here lacks HT 5-tuple, which P0-4 already warns
        # about — that's fine. We only assert P1-1 doesn't add anything.
        state = _state_with_solve(tmp_workspace, {
            "Q1": "9345 只主板涨停股,P(次日涨)=0.5234"
        })
        issues, warnings = _check_business_semantics(state)
        assert not issues
        assert not warnings
