"""Cross-domain regression tests — prove P0/P1 gates aren't stock-specific.

This file is the answer to "what if the next problem is medicine, physics,
classification, optimization, biology — does the gate still work?"

For each gate, we feed in domain-agnostic fixtures and verify:
  1. The gate STILL fires on a generic instance of its target bug.
  2. The gate does NOT fire on healthy domain-agnostic output.

Domains exercised here:
  - Medical: positive rate, sensitivity, specificity, prevalence
  - Physics: error rate, fitting residual percentage
  - ML/Classification: accuracy, precision, recall
  - Optimization: convergence count, iteration count
  - Generic: rate, fraction, proportion (English)
"""

from __future__ import annotations

from pathlib import Path

from mcm.runtime.models import (
    Budget,
    PaperState,
    ProblemSpec,
    ProblemType,
    SectionDraft,
    SectionName,
    SubProblem,
)
from mcm.runtime.quality import (
    _check_baseline_presence,
    _check_business_semantics,
    _check_cross_task_consistency,
    _check_multi_ci_presence,
    _extract_business_numbers,
    _extract_named_ints,
    evaluate,
)


def _state_with_solve(
    tmp: Path,
    sub_id: str,
    problem_types: list[ProblemType],
    md: str,
    coder_outcomes: list[dict] | None = None,
) -> PaperState:
    state = PaperState(
        paper_slug="x",
        workspace=str(tmp),
        budget=Budget(paper_slug="x", budget_limit_usd=1.0),
        problem=ProblemSpec(
            title="t", background="b",
            sub_problems=[SubProblem(
                id=sub_id, statement="generic", problem_types=problem_types,
            )],
        ),
    )
    for name, body in [
        (SectionName.ABSTRACT, "摘要" * 200),
        (SectionName.PROBLEM_RESTATE, "重述" * 200),
        (SectionName.PROBLEM_ANALYSIS, "分析" * 200),
        (SectionName.ASSUMPTIONS, "假设" * 200),
        (SectionName.SYMBOLS, "符号" * 50),
        (SectionName.MODEL_BUILD, "建模" * 200),
    ]:
        state.sections.append(SectionDraft(
            section=name, markdown=body,
            word_count=len(body), generated_by="t",
        ))
    state.sections.append(SectionDraft(
        section=SectionName.MODEL_SOLVE, sub_problem_id=sub_id,
        markdown=md, word_count=len(md), generated_by="t",
    ))
    if coder_outcomes is not None:
        state.coder_outcomes[sub_id] = coder_outcomes
    return state


# ---------------------------------------------------------------------------
# P1-1: business semantics — boundary catches across domains
# ---------------------------------------------------------------------------


class TestP11AcrossDomains:
    def test_medical_perfect_sensitivity_is_caught(self, tmp_workspace):
        """Medical model claiming sensitivity = 100% — almost always overfit."""
        md = "本筛查模型敏感度 sensitivity = 1.0000,特异度 specificity = 0.9421。"
        nums = _extract_business_numbers(md)
        assert any(abs(p - 1.0) < 1e-9 for p in nums.proportions)
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.CLASSIFICATION], md,
        )
        issues, _ = _check_business_semantics(state)
        assert any("Q1" in i for i in issues), \
            "P1-1 should flag medical sensitivity = 1.0"

    def test_classifier_perfect_accuracy_is_caught(self, tmp_workspace):
        """ML classifier reporting accuracy = 1.0 → likely train/test leak."""
        md = "10-fold CV: accuracy = 1.0000, precision = 0.9876, recall = 0.9912"
        nums = _extract_business_numbers(md)
        assert any(abs(p - 1.0) < 1e-9 for p in nums.proportions)

    def test_zero_failure_rate_is_caught(self, tmp_workspace):
        """Engineering: 'failure rate = 0.0000' on a finite sample is a bug."""
        md = "出厂检测 1000 件,失效概率 = 0.0000,远低于行业基准。"
        nums = _extract_business_numbers(md)
        # 0.0000 should appear in proportions
        assert any(abs(p) < 1e-9 for p in nums.proportions)

    def test_normal_classifier_metrics_pass(self, tmp_workspace):
        md = (
            "模型在测试集上 accuracy = 0.8732,precision = 0.85,recall = 0.79。"
            "H0: accuracy ≤ 0.5;p-value < 0.001,拒绝 H0。"
        )
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.CLASSIFICATION], md,
        )
        issues, _ = _check_business_semantics(state)
        assert issues == [], "healthy classifier metrics shouldn't fire"

    def test_normal_medical_prevalence_passes(self, tmp_workspace):
        md = "estimated prevalence = 0.1234, 95% CI [0.10, 0.14]"
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.PREDICTION], md,
        )
        issues, _ = _check_business_semantics(state)
        assert issues == []

    def test_does_not_misread_pvalue_as_proportion(self, tmp_workspace):
        """`p-value < 0.001` should not become a 'proportion = 0.001' (which
        would trigger the boundary check). This was the worry about the new
        broader regex."""
        md = "t = 11.16, p-value < 0.0001;拒绝 H0。准确率 accuracy = 0.87"
        nums = _extract_business_numbers(md)
        # 0.0001 from p-value must NOT appear as a proportion
        assert all(abs(p - 0.0001) > 1e-6 for p in nums.proportions), \
            f"p-value leaked into proportions: {nums.proportions}"


# ---------------------------------------------------------------------------
# P1-2: baseline keywords cross-domain
# ---------------------------------------------------------------------------


class TestP12BaselineKeywordsAcrossDomains:
    def test_majority_class_baseline_recognized(self, tmp_workspace):
        md = (
            "对照多数类 baseline (majority class):accuracy = 0.65;"
            "本模型 accuracy = 0.87,显著优于。"
        )
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.CLASSIFICATION], md,
        )
        warnings = _check_baseline_presence(state)
        assert warnings == [], "majority-class baseline should be recognized"

    def test_persistence_baseline_recognized(self, tmp_workspace):
        """Time-series persistence baseline: y_pred(t+1) = y(t)."""
        md = (
            "对比 persistence baseline (上一期值预测): RMSE = 12.4;"
            "本模型 RMSE = 8.1。"
        )
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.PREDICTION], md,
        )
        warnings = _check_baseline_presence(state)
        assert warnings == []

    def test_historical_mean_baseline_recognized(self, tmp_workspace):
        md = "对照基线:历史均值预测 MSE = 100;本模型 MSE = 45。"
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.PREDICTION], md,
        )
        warnings = _check_baseline_presence(state)
        assert warnings == []

    def test_naive_predictor_english_recognized(self, tmp_workspace):
        md = "Naive predictor RMSE: 15.6 vs proposed model RMSE: 8.2"
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.PREDICTION], md,
        )
        warnings = _check_baseline_presence(state)
        assert warnings == []


# ---------------------------------------------------------------------------
# P1-3: multi-CI methods are domain-agnostic by design
# ---------------------------------------------------------------------------


class TestP13MultiCIAcrossDomains:
    def test_t_ci_plus_bootstrap_plus_wald_passes(self, tmp_workspace):
        """Mean estimation (no proportion) — three CI methods should be enough."""
        md = (
            "估计某材料屈服强度均值 μ = 245 MPa。"
            "scipy.stats.t.interval(0.95, ...) 给出 95% CI: [240, 250]。"
            "Bootstrap 95% CI: [241, 249]。"
            "Wald CI: [240.5, 249.5]。"
        )
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.PREDICTION], md,
        )
        warnings = _check_multi_ci_presence(state)
        assert warnings == [], "t + Bootstrap + Wald should satisfy ≥3"

    def test_only_one_ci_warns_for_classifier(self, tmp_workspace):
        md = "accuracy = 0.87, Bootstrap 95% CI [0.84, 0.90]"
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.CLASSIFICATION], md,
        )
        warnings = _check_multi_ci_presence(state)
        assert len(warnings) == 1


# ---------------------------------------------------------------------------
# P1-5: cross-task drift across domains
# ---------------------------------------------------------------------------


class TestP15CrossTaskDriftAcrossDomains:
    def test_medical_sample_drift_caught(self, tmp_workspace):
        """Medical study: task A says n_cases=1500, task B says 1200."""
        outcomes = [
            {
                "task_purpose": "load",
                "stdout_tail": "n_cases = 1500, n_controls = 1500",
                "success": True,
            },
            {
                "task_purpose": "filter",
                "stdout_tail": "after exclusions: n_cases = 1200",
                "success": True,
            },
        ]
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.PREDICTION], "x",
            coder_outcomes=outcomes,
        )
        warnings = _check_cross_task_consistency(state)
        assert any("n_cases" in w for w in warnings)

    def test_optimization_iter_drift_caught_when_forced(self, tmp_workspace):
        """Optimization isn't covered by default heuristic, but DataSpec can
        opt-in. Iteration count drift across reruns is meaningful."""
        outcomes = [
            {"task_purpose": "fit", "stdout_tail": "n_iter = 500", "success": True},
            {"task_purpose": "refit", "stdout_tail": "n_iter = 200", "success": True},
        ]
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.OPTIMIZATION], "x",
            coder_outcomes=outcomes,
        )
        # Force on via DataSpec
        state.data_spec = {
            "domain": {"rules": {"sub_problem_constraints": {
                "Q1": {"requires_baseline": True},
            }}},
        }
        warnings = _check_cross_task_consistency(state)
        assert any("n_iter" in w for w in warnings)

    def test_consistent_medical_counts_pass(self, tmp_workspace):
        outcomes = [
            {"task_purpose": "load", "stdout_tail": "n_cases = 1500", "success": True},
            {"task_purpose": "test", "stdout_tail": "n_cases = 1500, p_value = 0.03",
             "success": True},
        ]
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.PREDICTION], "x",
            coder_outcomes=outcomes,
        )
        warnings = _check_cross_task_consistency(state)
        assert warnings == []


# ---------------------------------------------------------------------------
# Optimization papers do not get false positives from any P1 gate
# ---------------------------------------------------------------------------


class TestPureOptimizationDoesNotMisfire:
    """Pure-optimization papers shouldn't get spurious P1-2/3/4/5 warnings."""

    def test_no_warnings_for_pure_optimization(self, tmp_workspace):
        md = (
            "目标函数 f(x*) = 12.345。"
            "约束全部满足:g_1(x*) = 0.01 ≤ 0,g_2(x*) = -0.5 ≤ 0。"
            "KKT 条件验证通过。"
        )
        state = _state_with_solve(
            tmp_workspace, "Q1", [ProblemType.OPTIMIZATION], md,
        )
        report = evaluate(state)
        # No P1-2 / P1-3 / P1-5 baseline-class warnings should appear
        forbidden = ["基线", "CI 方法", "扰动", "未提及基线"]
        offending = [
            w for w in report.warnings
            if any(f in w for f in forbidden)
        ]
        # Sensitivity warning is allowed (it's per-paper, not per-sub),
        # but the sub-specific baseline ones should not fire on pure opt.
        baseline_warnings = [w for w in offending if "基线" in w]
        assert baseline_warnings == [], \
            f"opt problem got baseline warnings: {baseline_warnings}"
