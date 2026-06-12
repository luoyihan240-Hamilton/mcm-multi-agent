"""Reconciler (P0-3, v0.6.5) tests — ground truth assembly + diff guard +
LLM-replace-only-numbers contract + stage wiring.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcm.agents.reconciler import (
    ReconcileReport,
    _safe_diff,
    _strip_numbers,
    collect_ground_truth,
    count_ground_truth_rows,
    reconcile_all_sections,
    reconcile_section,
)
from mcm.runtime.models import (
    Budget,
    LLMRequest,
    LLMResponse,
    PaperState,
    SectionDraft,
    SectionName,
)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _llm_returning(response_json: dict | str):
    """LLM stub that returns the given JSON (or a literal already-JSON string)."""
    if isinstance(response_json, dict):
        body = json.dumps(response_json, ensure_ascii=False)
    else:
        body = response_json

    async def _call(req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content=body, model="deepseek-chat",
            input_tokens=10, output_tokens=20, cost_usd=0.0001, duration_sec=0.0,
        )

    return _call


def _llm_raising(exc: Exception):
    async def _call(req: LLMRequest) -> LLMResponse:
        raise exc
    return _call


def _state_with_sections(tmp: Path, *body: tuple[SectionName, str, str]) -> PaperState:
    state = PaperState(
        paper_slug="rc",
        workspace=str(tmp),
        budget=Budget(paper_slug="rc", budget_limit_usd=1.0),
    )
    for sec, sub_id, md in body:
        state.sections.append(SectionDraft(
            section=sec, sub_problem_id=sub_id, markdown=md,
            word_count=len(md), generated_by="t",
        ))
    return state


# ----------------------------------------------------------------------------
# _strip_numbers / _safe_diff — defense-in-depth diff guard
# ----------------------------------------------------------------------------


def test_strip_numbers_removes_percentages_and_decimals() -> None:
    s = "上涨概率 51.30%,均值 0.1223%,样本 63,041 个"
    stripped = _strip_numbers(s)
    assert "51.30" not in stripped
    assert "63,041" not in stripped
    assert "0.1223" not in stripped
    # Words preserved
    assert "上涨概率" in stripped
    assert "均值" in stripped
    assert "样本" in stripped


def test_safe_diff_accepts_pure_number_changes() -> None:
    """Only numbers differ → diff guard accepts."""
    a = "样本 5000 个,p_up = 47.20%,均值 0.1223%"
    b = "样本 63,041 个,p_up = 56.82%,均值 1.7815%"
    assert _safe_diff(a, b) is True


def test_safe_diff_rejects_word_changes() -> None:
    """Word-level edit → diff guard rolls back."""
    a = "金叉策略统计上有效"
    b = "金叉策略统计上无效"
    assert _safe_diff(a, b) is False


def test_safe_diff_rejects_paragraph_addition() -> None:
    """LLM tried to append a new sentence → roll back."""
    a = "p_up = 47%。"
    b = "p_up = 56%。我们认为该结论很有意义,值得进一步研究。"
    assert _safe_diff(a, b) is False


def test_safe_diff_handles_identical_input() -> None:
    s = "无任何数字的纯文字段落。"
    assert _safe_diff(s, s) is True


# ----------------------------------------------------------------------------
# Ground truth assembly
# ----------------------------------------------------------------------------


def test_collect_ground_truth_reads_csv(tmp_workspace: Path) -> None:
    csv_path = tmp_workspace / "result_q1.csv"
    csv_path.write_text(
        "区间,样本数,概率\n涨停,2856,0.2296\n>7%,335,0.0269\n",
        encoding="utf-8-sig",
    )
    state = PaperState(
        paper_slug="gt", workspace=str(tmp_workspace),
        budget=Budget(paper_slug="gt", budget_limit_usd=1.0),
    )
    gt = collect_ground_truth(state)
    assert "result_q1.csv" in gt
    assert "0.2296" in gt
    assert "2856" in gt


def test_collect_ground_truth_reads_outputs_subdir(tmp_workspace: Path) -> None:
    out = tmp_workspace / "outputs" / "tables"
    out.mkdir(parents=True)
    (out / "summary.csv").write_text("k,v\nn,5000\np,0.61\n", encoding="utf-8-sig")
    state = PaperState(
        paper_slug="gt2", workspace=str(tmp_workspace),
        budget=Budget(paper_slug="gt2", budget_limit_usd=1.0),
    )
    gt = collect_ground_truth(state)
    assert "summary.csv" in gt
    assert "5000" in gt


def test_collect_ground_truth_includes_coder_stdout_with_numbers(
    tmp_workspace: Path,
) -> None:
    state = PaperState(
        paper_slug="gt3", workspace=str(tmp_workspace),
        budget=Budget(paper_slug="gt3", budget_limit_usd=1.0),
        coder_outcomes={
            "Q1": [{
                "task_purpose": "compute p_up",
                "task_hint": "",
                "success": True,
                "stdout_tail": "p_up: 0.5602\nn_samples: 11777\np-value: 0.0001",
                "errors": [],
                "cell_ids": [],
                "saved_figures": [],
            }],
        },
    )
    gt = collect_ground_truth(state)
    assert "0.5602" in gt
    assert "11777" in gt
    assert "p-value" in gt


def test_collect_ground_truth_empty_when_no_data(tmp_workspace: Path) -> None:
    state = PaperState(
        paper_slug="gt4", workspace=str(tmp_workspace),
        budget=Budget(paper_slug="gt4", budget_limit_usd=1.0),
    )
    assert collect_ground_truth(state) == ""


def test_count_ground_truth_rows_proxies_signal_strength() -> None:
    text = "name,value\nfoo,1\nbar,2\nbaz: 3\nrandom prose\n"
    # CSV header + 2 csv rows + key:value line = 4 (random prose excluded)
    assert count_ground_truth_rows(text) == 4


# ----------------------------------------------------------------------------
# reconcile_section — single-section happy / rollback / error paths
# ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconcile_section_replaces_only_numbers(tmp_workspace: Path) -> None:
    """Happy path: LLM swaps 51.3% → 56.0%, prose untouched."""
    sec = SectionDraft(
        section=SectionName.MODEL_SOLVE, sub_problem_id="Q1",
        markdown="经过分析,主板涨停次日上涨概率为 51.3%,样本 12000 个。",
        word_count=30, generated_by="t",
    )
    llm = _llm_returning({
        "revised_markdown": "经过分析,主板涨停次日上涨概率为 56.0%,样本 11777 个。",
        "changes": [
            {"old": "51.3%", "new": "56.0%", "reason": "csv 真值"},
            {"old": "12000", "new": "11777", "reason": "csv 真值"},
        ],
    })

    revised, changes, rolled_back, err = await reconcile_section(
        sec, ground_truth="dummy gt", llm=llm,
    )
    assert err is None
    assert rolled_back is False
    assert "56.0%" in revised
    assert "11777" in revised
    assert "经过分析" in revised      # 文字未动
    assert len(changes) == 2


@pytest.mark.asyncio
async def test_reconcile_section_rolls_back_when_llm_rewrites_prose() -> None:
    """LLM tried to change prose, not just numbers → rolled_back True, original kept."""
    sec = SectionDraft(
        section=SectionName.MODEL_SOLVE, sub_problem_id="Q1",
        markdown="金叉策略次日上涨概率为 47.2%,在 0.5 之下。",
        word_count=20, generated_by="t",
    )
    # LLM sneakily rewrote "在 0.5 之下" → "高于 0.5,策略有效"
    llm = _llm_returning({
        "revised_markdown": "金叉策略次日上涨概率为 47.2%,高于 0.5,策略有效。",
        "changes": [],
    })

    revised, changes, rolled_back, err = await reconcile_section(
        sec, ground_truth="dummy", llm=llm,
    )
    assert rolled_back is True
    # Original preserved
    assert revised == sec.markdown


@pytest.mark.asyncio
async def test_reconcile_section_no_changes_returned() -> None:
    """LLM said nothing to change → original kept, no rollback flag."""
    sec = SectionDraft(
        section=SectionName.ABSTRACT, markdown="本文研究涨停次日表现。",
        word_count=15, generated_by="t",
    )
    llm = _llm_returning({
        "revised_markdown": "本文研究涨停次日表现。",
        "changes": [],
    })
    revised, changes, rolled_back, err = await reconcile_section(
        sec, ground_truth="gt", llm=llm,
    )
    assert revised == sec.markdown
    assert changes == []
    assert rolled_back is False
    assert err is None


@pytest.mark.asyncio
async def test_reconcile_section_handles_llm_error() -> None:
    """LLM raises → keep original, return error string."""
    sec = SectionDraft(
        section=SectionName.ABSTRACT, markdown="some 12.34% claim",
        word_count=20, generated_by="t",
    )
    llm = _llm_raising(RuntimeError("simulated outage"))
    revised, changes, rolled_back, err = await reconcile_section(
        sec, ground_truth="gt", llm=llm,
    )
    assert revised == sec.markdown
    assert err is not None
    assert "outage" in err
    assert rolled_back is False


@pytest.mark.asyncio
async def test_reconcile_section_handles_unparseable_json() -> None:
    """LLM returns prose, not JSON → keep original, error logged."""
    sec = SectionDraft(
        section=SectionName.ABSTRACT, markdown="x 12% y",
        word_count=10, generated_by="t",
    )
    llm = _llm_returning("sorry I forgot the JSON")
    revised, changes, rolled_back, err = await reconcile_section(
        sec, ground_truth="gt", llm=llm,
    )
    assert revised == sec.markdown
    assert err is not None
    assert "parse" in err.lower()


@pytest.mark.asyncio
async def test_reconcile_section_skips_empty_body() -> None:
    """Empty body ⇒ no LLM call, returns immediately."""
    sec = SectionDraft(
        section=SectionName.APPENDIX, markdown="", word_count=0, generated_by="t",
    )

    call_count = {"n": 0}

    async def llm(req: LLMRequest) -> LLMResponse:
        call_count["n"] += 1
        return LLMResponse(
            content='{}', model="x", input_tokens=1, output_tokens=1,
            cost_usd=0.0, duration_sec=0.0,
        )

    revised, changes, rolled_back, err = await reconcile_section(
        sec, ground_truth="gt", llm=llm,
    )
    assert call_count["n"] == 0
    assert revised == ""


# ----------------------------------------------------------------------------
# reconcile_all_sections — batch + state mutation
# ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconcile_all_sections_no_op_without_ground_truth(
    tmp_workspace: Path,
) -> None:
    """No csv, no Coder stdout ⇒ no LLM call, sections untouched."""
    state = _state_with_sections(
        tmp_workspace, (SectionName.ABSTRACT, "", "数字 12.5%"),
    )
    call_count = {"n": 0}

    async def llm(req: LLMRequest) -> LLMResponse:
        call_count["n"] += 1
        return LLMResponse(
            content='{"revised_markdown": "...", "changes": []}',
            model="x", input_tokens=1, output_tokens=1, cost_usd=0.0,
            duration_sec=0.0,
        )

    report = await reconcile_all_sections(state, llm=llm)
    assert call_count["n"] == 0
    assert report.llm_calls == 0
    # state.sections untouched
    assert state.sections[0].markdown == "数字 12.5%"


@pytest.mark.asyncio
async def test_reconcile_all_sections_revises_one(tmp_workspace: Path) -> None:
    csv_path = tmp_workspace / "truth.csv"
    csv_path.write_text("k,v\np_up,0.5602\n", encoding="utf-8-sig")
    state = _state_with_sections(
        tmp_workspace,
        (SectionName.ABSTRACT, "", "上涨概率 0.4720。"),
    )
    llm = _llm_returning({
        "revised_markdown": "上涨概率 0.5602。",
        "changes": [{"old": "0.4720", "new": "0.5602", "reason": "truth.csv"}],
    })

    report = await reconcile_all_sections(state, llm=llm)
    assert report.sections_revised == 1
    assert report.sections_inspected == 1
    assert "0.5602" in state.sections[0].markdown
    # generated_by trail records the reconcile pass
    assert state.sections[0].generated_by.endswith(".reconciled")


@pytest.mark.asyncio
async def test_reconcile_all_sections_counts_rollbacks(tmp_workspace: Path) -> None:
    """Mix one valid revise + one rollback."""
    csv_path = tmp_workspace / "truth.csv"
    csv_path.write_text("k,v\nx,1\n", encoding="utf-8-sig")
    state = _state_with_sections(
        tmp_workspace,
        (SectionName.ABSTRACT, "", "数字 12.5%。"),
        (SectionName.PROBLEM_RESTATE, "", "原文 47.2%。"),
    )
    # First call (abstract): valid number-only swap
    # Second call (restate): LLM tried to add prose → rollback
    responses = [
        json.dumps({
            "revised_markdown": "数字 56.0%。",
            "changes": [{"old": "12.5%", "new": "56.0%", "reason": "x"}],
        }, ensure_ascii=False),
        json.dumps({
            "revised_markdown": "原文 56.8%,这非常重要。",
            "changes": [],
        }, ensure_ascii=False),
    ]

    idx = {"i": 0}

    async def llm(req: LLMRequest) -> LLMResponse:
        body = responses[idx["i"]]
        idx["i"] += 1
        return LLMResponse(
            content=body, model="x", input_tokens=1, output_tokens=1,
            cost_usd=0.0001, duration_sec=0.0,
        )

    report = await reconcile_all_sections(state, llm=llm)
    assert report.sections_inspected == 2
    assert report.sections_revised == 1
    assert report.sections_rolled_back == 1
    # First section accepted, second restored
    assert "56.0%" in state.sections[0].markdown
    assert state.sections[1].markdown == "原文 47.2%。"


# ----------------------------------------------------------------------------
# Stage-level wiring
# ----------------------------------------------------------------------------


def test_stage_order_includes_reconcile() -> None:
    from mcm.runtime.orchestrator import STAGE_ORDER

    assert "reconcile" in STAGE_ORDER
    # Must be between write and render
    assert STAGE_ORDER.index("reconcile") > STAGE_ORDER.index("write")
    assert STAGE_ORDER.index("reconcile") < STAGE_ORDER.index("render")


def test_reconcile_report_summary_safe_when_empty() -> None:
    """ReconcileReport.summary should never crash on a zero-state report."""
    r = ReconcileReport()
    s = r.summary()
    assert "inspected:" in s
    assert "0" in s


# ============================================================================
# P9: collect_ground_truth — structured_metrics 注入测试
# ============================================================================

def _make_state_with_outcomes(tmp_path: Path, outcomes: dict) -> PaperState:
    state = PaperState(paper_slug="gt-test", workspace=str(tmp_path))
    state.coder_outcomes = outcomes
    return state


class TestCollectGroundTruthStructuredMetrics:

    def test_simulation_metrics_in_ground_truth(self, tmp_path: Path) -> None:
        """ratio_adj / ratio_base 应出现在 ground_truth 里（AUTHORITATIVE 块）。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q3": [{
                "task_purpose": "接收比计算",
                "task_type": "simulation",
                "success": True,
                "stdout_tail": "done",
                "structured_metrics": {
                    "task_type": "simulation",
                    "ratio_adj": 0.847012,
                    "ratio_base": 0.796543,
                    "valid_panels": 4300,
                },
            }],
        })
        gt = collect_ground_truth(state)
        assert "AUTHORITATIVE" in gt
        assert "ratio_adj" in gt
        assert "0.847012" in gt
        assert "ratio_base" in gt
        assert "valid_panels" in gt

    def test_optimization_metrics_in_ground_truth(self, tmp_path: Path) -> None:
        """f_improvement_pct / bounds_violations 应出现在 ground_truth 里。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q2": [{
                "task_purpose": "优化求解",
                "task_type": "optimization",
                "success": True,
                "stdout_tail": "ok",
                "structured_metrics": {
                    "task_type": "optimization",
                    "f_improvement_pct": 91.52,
                    "x_opt_max_abs": 300.4,
                    "bounds_violations": 0,
                    "x_opt_eq_x0": False,
                },
            }],
        })
        gt = collect_ground_truth(state)
        assert "AUTHORITATIVE" in gt
        assert "f_improvement_pct" in gt
        assert "91.52" in gt
        assert "bounds_violations" in gt

    def test_hypothesis_test_metrics_in_ground_truth(self, tmp_path: Path) -> None:
        """p_value / p_hat 应出现在 ground_truth 里。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q1": [{
                "task_purpose": "假设检验",
                "task_type": "hypothesis-test",
                "success": True,
                "stdout_tail": "ok",
                "structured_metrics": {
                    "task_type": "hypothesis-test",
                    "p_value": 0.0012,
                    "p_hat": 0.472,
                    "stat_is_nan": False,
                },
            }],
        })
        gt = collect_ground_truth(state)
        assert "p_value" in gt
        assert "0.0012" in gt
        assert "p_hat" in gt

    def test_pde_solve_metrics_in_ground_truth(self, tmp_path: Path) -> None:
        state = _make_state_with_outcomes(tmp_path, {
            "Q1": [{
                "task_purpose": "PDE求解",
                "task_type": "pde-solve",
                "success": True,
                "stdout_tail": "ok",
                "structured_metrics": {
                    "task_type": "pde-solve",
                    "sol_min": 20.0,
                    "sol_max": 250.0,
                    "sol_has_nan": False,
                },
            }],
        })
        gt = collect_ground_truth(state)
        assert "sol_min" in gt
        assert "sol_max" in gt

    def test_fitting_metrics_in_ground_truth(self, tmp_path: Path) -> None:
        state = _make_state_with_outcomes(tmp_path, {
            "Q1": [{
                "task_purpose": "拟合",
                "task_type": "fitting",
                "success": True,
                "stdout_tail": "ok",
                "structured_metrics": {
                    "task_type": "fitting",
                    "rmse": 0.0342,
                    "r2": 0.9876,
                },
            }],
        })
        gt = collect_ground_truth(state)
        assert "rmse" in gt
        assert "0.0342" in gt
        assert "r2" in gt

    def test_none_metrics_not_in_ground_truth(self, tmp_path: Path) -> None:
        """structured_metrics=None（旧版 run）时，不产生 AUTHORITATIVE 块。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q1": [{
                "task_purpose": "旧版任务",
                "task_type": "optimization",
                "success": True,
                "stdout_tail": "x_opt: 1.0",
                "structured_metrics": None,
            }],
        })
        gt = collect_ground_truth(state)
        assert "AUTHORITATIVE" not in gt

    def test_error_metrics_not_in_ground_truth(self, tmp_path: Path) -> None:
        """structured_metrics 含 _error 时跳过，不产生 AUTHORITATIVE 块。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q1": [{
                "task_purpose": "失败提取",
                "task_type": "optimization",
                "success": True,
                "stdout_tail": "x_opt: 1.0",
                "structured_metrics": {"_error": "NameError: x_opt"},
            }],
        })
        gt = collect_ground_truth(state)
        assert "AUTHORITATIVE" not in gt

    def test_empty_metrics_not_in_ground_truth(self, tmp_path: Path) -> None:
        """structured_metrics={} 时不产生 AUTHORITATIVE 块。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q1": [{
                "task_purpose": "empty",
                "task_type": "other",
                "success": True,
                "stdout_tail": "done",
                "structured_metrics": {},
            }],
        })
        gt = collect_ground_truth(state)
        assert "AUTHORITATIVE" not in gt

    def test_authoritative_block_appears_after_stdout(self, tmp_path: Path) -> None:
        """AUTHORITATIVE 块在 stdout 块之后（precedence ordering 正确）。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q3": [{
                "task_purpose": "接收比",
                "task_type": "simulation",
                "success": True,
                "stdout_tail": "ratio_adj: 0.85",
                "structured_metrics": {
                    "task_type": "simulation",
                    "ratio_adj": 0.847012,
                    "ratio_base": 0.796543,
                },
            }],
        })
        gt = collect_ground_truth(state)
        stdout_pos = gt.find("Coder stdout")
        auth_pos = gt.find("AUTHORITATIVE")
        assert stdout_pos != -1
        assert auth_pos != -1
        assert auth_pos > stdout_pos, "AUTHORITATIVE 块应在 stdout 块之后"

    def test_multiple_subs_all_included(self, tmp_path: Path) -> None:
        """多个子问题的 structured_metrics 都出现在 ground_truth 里。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q1": [{
                "task_purpose": "Q1优化",
                "task_type": "optimization",
                "success": True,
                "stdout_tail": "ok",
                "structured_metrics": {
                    "task_type": "optimization",
                    "f_improvement_pct": 45.0,
                },
            }],
            "Q3": [{
                "task_purpose": "Q3接收比",
                "task_type": "simulation",
                "success": True,
                "stdout_tail": "ok",
                "structured_metrics": {
                    "task_type": "simulation",
                    "ratio_adj": 0.847,
                    "ratio_base": 0.796,
                },
            }],
        })
        gt = collect_ground_truth(state)
        assert "f_improvement_pct" in gt
        assert "ratio_adj" in gt

    def test_garbled_stdout_does_not_suppress_authoritative_block(
        self, tmp_path: Path
    ) -> None:
        """stdout_tail 含乱码时，structured_metrics 的 AUTHORITATIVE 块仍然出现。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q3": [{
                "task_purpose": "接收比",
                "task_type": "simulation",
                "success": True,
                # 模拟 GBK 乱码（v14 实测）
                "stdout_tail": "result.xlsx ��: shape=(0, 6)",
                "structured_metrics": {
                    "task_type": "simulation",
                    "ratio_adj": 0.847012,
                    "ratio_base": 0.796543,
                },
            }],
        })
        gt = collect_ground_truth(state)
        assert "AUTHORITATIVE" in gt
        assert "0.847012" in gt

    def test_authoritative_precedence_message_present(self, tmp_path: Path) -> None:
        """ground_truth 里应包含 '以此处为准' 的指导语，让 LLM 知道优先级。"""
        state = _make_state_with_outcomes(tmp_path, {
            "Q1": [{
                "task_purpose": "优化",
                "task_type": "optimization",
                "success": True,
                "stdout_tail": "ok",
                "structured_metrics": {
                    "task_type": "optimization",
                    "f_improvement_pct": 50.0,
                },
            }],
        })
        gt = collect_ground_truth(state)
        assert "以此处为准" in gt or "最可信来源" in gt

