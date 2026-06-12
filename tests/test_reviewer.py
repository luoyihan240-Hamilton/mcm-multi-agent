"""Reviewer agent (v0.4) tests — JSON parsing, severity coercion, persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcm.agents.reviewer import has_blocking_issues, review_paper
from mcm.runtime.models import (
    Budget,
    LLMRequest,
    LLMResponse,
    PaperState,
    ProblemSpec,
    ReviewCard,
    ReviewIssue,
    ReviewSeverity,
    ReviewVerdict,
    SectionDraft,
    SectionName,
    SubProblem,
)


def _stub_llm(canned: str):
    async def _call(req: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content=canned, model="deepseek-reasoner",
            input_tokens=100, output_tokens=200, cost_usd=0.001, duration_sec=0.01,
        )
    return _call


def _seed_state(tmp: Path) -> PaperState:
    state = PaperState(
        paper_slug="r",
        workspace=str(tmp),
        budget=Budget(paper_slug="r", budget_limit_usd=5.0),
        problem=ProblemSpec(
            title="t", background="bg",
            sub_problems=[SubProblem(id="Q1", statement="opt", problem_types=[])],
        ),
    )
    state.sections = [
        SectionDraft(section=SectionName.ABSTRACT, markdown="摘要 ..." * 50,
                     word_count=200, generated_by="t"),
        SectionDraft(section=SectionName.PROBLEM_RESTATE, markdown="重述 ..." * 50,
                     word_count=200, generated_by="t"),
        SectionDraft(section=SectionName.MODEL_BUILD, sub_problem_id="Q1",
                     markdown="建模 ..." * 50, word_count=200, generated_by="t"),
    ]
    return state


# ============================================================================
# Happy path
# ============================================================================


@pytest.mark.asyncio
async def test_reviewer_parses_well_formed_json(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    canned = json.dumps({
        "verdict": "revise",
        "overall_comment": "Decent first draft, but missing the limitations section.",
        "estimated_readiness": 0.55,
        "issues": [
            {
                "severity": "critical",
                "section": "abstract",
                "sub_problem_id": "",
                "quote": "本文针对所有问题",
                "issue": "Abstract claims results that are not in body.",
                "suggestion": "Tighten claims to what was actually computed.",
            },
            {
                "severity": "medium",
                "section": "model_build",
                "sub_problem_id": "Q1",
                "quote": "",
                "issue": "Missing rationale.",
                "suggestion": "Add 1-2 sentences justifying LP choice.",
            },
        ],
    }, ensure_ascii=False)

    card = await review_paper(state, llm=_stub_llm(canned), language="zh")
    assert card.verdict == ReviewVerdict.REVISE
    assert abs(card.estimated_readiness - 0.55) < 1e-9
    assert len(card.issues) == 2
    assert card.issues[0].severity == ReviewSeverity.CRITICAL
    assert card.issues[0].section == SectionName.ABSTRACT
    assert card.issues[1].sub_problem_id == "Q1"


@pytest.mark.asyncio
async def test_review_card_persists_in_state(tmp_workspace: Path) -> None:
    """Regression: review_cards must round-trip through PaperState save/load."""
    state = _seed_state(tmp_workspace)
    canned = json.dumps({
        "verdict": "approve",
        "overall_comment": "Solid.",
        "estimated_readiness": 0.85,
        "issues": [],
    })
    card = await review_paper(state, llm=_stub_llm(canned), language="zh")
    state.review_cards.append(card)
    state.save()

    reloaded = PaperState.load(tmp_workspace / "paper_state.json")
    assert len(reloaded.review_cards) == 1
    assert reloaded.review_cards[0].verdict == ReviewVerdict.APPROVE
    assert reloaded.review_cards[0].estimated_readiness == 0.85


# ============================================================================
# Defensive parsing
# ============================================================================


@pytest.mark.asyncio
async def test_reviewer_falls_back_on_unparseable_output(tmp_workspace: Path) -> None:
    """If the LLM emits prose, we must NOT crash; produce a REVISE card."""
    state = _seed_state(tmp_workspace)
    card = await review_paper(state, llm=_stub_llm("sorry I forgot the JSON"), language="zh")
    assert card.verdict == ReviewVerdict.REVISE
    assert "解析" in card.overall_comment or "parse" in card.overall_comment.lower()
    assert card.issues == []


@pytest.mark.asyncio
async def test_reviewer_with_empty_state_returns_reject(tmp_workspace: Path) -> None:
    state = PaperState(
        paper_slug="empty", workspace=str(tmp_workspace),
        budget=Budget(paper_slug="empty", budget_limit_usd=1.0),
    )

    async def llm_should_not_be_called(req: LLMRequest) -> LLMResponse:
        raise AssertionError("LLM should not be invoked when state is empty")

    card = await review_paper(state, llm=llm_should_not_be_called, language="zh")
    assert card.verdict == ReviewVerdict.REJECT
    assert card.estimated_readiness == 0.0


@pytest.mark.asyncio
async def test_reviewer_drops_issues_with_unknown_section(tmp_workspace: Path) -> None:
    """Garbage section labels in LLM output should not poison the card."""
    state = _seed_state(tmp_workspace)
    canned = json.dumps({
        "verdict": "revise",
        "overall_comment": "ok",
        "estimated_readiness": 0.5,
        "issues": [
            {"severity": "high", "section": "made_up_section",
             "issue": "x", "suggestion": "y"},
            {"severity": "medium", "section": "abstract",
             "issue": "real", "suggestion": "fix"},
        ],
    })
    card = await review_paper(state, llm=_stub_llm(canned), language="zh")
    assert len(card.issues) == 1
    assert card.issues[0].section == SectionName.ABSTRACT


@pytest.mark.asyncio
async def test_reviewer_clamps_invalid_readiness(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    canned = json.dumps({
        "verdict": "revise",
        "overall_comment": "x",
        "estimated_readiness": 5.0,    # out of [0, 1]
        "issues": [],
    })
    card = await review_paper(state, llm=_stub_llm(canned), language="zh")
    assert 0.0 <= card.estimated_readiness <= 1.0


@pytest.mark.asyncio
async def test_reviewer_unknown_severity_falls_back_to_medium(
    tmp_workspace: Path,
) -> None:
    state = _seed_state(tmp_workspace)
    canned = json.dumps({
        "verdict": "revise",
        "overall_comment": "x",
        "estimated_readiness": 0.5,
        "issues": [{"severity": "WHATEVER", "section": "abstract",
                    "issue": "x", "suggestion": "y"}],
    })
    card = await review_paper(state, llm=_stub_llm(canned), language="zh")
    assert card.issues[0].severity == ReviewSeverity.MEDIUM


# ============================================================================
# Verdict invariants
# ============================================================================


@pytest.mark.asyncio
async def test_reject_without_critical_downgrades_to_revise(
    tmp_workspace: Path,
) -> None:
    """Regression: a 'reject' verdict must be backed by at least one critical
    issue; otherwise downgrade to 'revise'. Keeps verdicts honest."""
    state = _seed_state(tmp_workspace)
    canned = json.dumps({
        "verdict": "reject",
        "overall_comment": "I just don't like it",
        "estimated_readiness": 0.4,
        "issues": [{"severity": "high", "section": "abstract",
                    "issue": "vague", "suggestion": "be more specific"}],
    })
    card = await review_paper(state, llm=_stub_llm(canned), language="zh")
    assert card.verdict == ReviewVerdict.REVISE     # downgraded


@pytest.mark.asyncio
async def test_reject_with_critical_stays_reject(tmp_workspace: Path) -> None:
    state = _seed_state(tmp_workspace)
    canned = json.dumps({
        "verdict": "reject",
        "overall_comment": "data fabrication detected",
        "estimated_readiness": 0.1,
        "issues": [{"severity": "critical", "section": "model_solve",
                    "sub_problem_id": "Q1",
                    "issue": "numbers don't match stdout",
                    "suggestion": "rerun with real data"}],
    })
    card = await review_paper(state, llm=_stub_llm(canned), language="zh")
    assert card.verdict == ReviewVerdict.REJECT


# ============================================================================
# Helper: has_blocking_issues
# ============================================================================


def test_has_blocking_issues_true_when_critical_present() -> None:
    card = ReviewCard(
        run_id="r1", verdict=ReviewVerdict.REVISE,
        overall_comment="", estimated_readiness=0.5,
        issues=[
            ReviewIssue(severity=ReviewSeverity.LOW, section=SectionName.ABSTRACT,
                        issue="x", suggestion=""),
            ReviewIssue(severity=ReviewSeverity.CRITICAL, section=SectionName.MODEL_SOLVE,
                        issue="y", suggestion=""),
        ],
    )
    assert has_blocking_issues(card) is True


def test_has_blocking_issues_false_without_critical() -> None:
    card = ReviewCard(
        run_id="r2", verdict=ReviewVerdict.APPROVE,
        overall_comment="", estimated_readiness=0.9,
        issues=[
            ReviewIssue(severity=ReviewSeverity.HIGH, section=SectionName.ABSTRACT,
                        issue="x", suggestion=""),
        ],
    )
    assert has_blocking_issues(card) is False


# ============================================================================
# P10: _build_paper_snapshot — per-section truncation + structured_metrics
# ============================================================================

from mcm.agents.reviewer import (  # noqa: E402
    _build_paper_snapshot,
    _SECTION_TRUNCATION_BUDGET,
    _SECTION_TRUNCATION_DEFAULT,
)


class TestBuildPaperSnapshotTruncation:

    def test_model_solve_budget_larger_than_default(self) -> None:
        assert _SECTION_TRUNCATION_BUDGET[SectionName.MODEL_SOLVE] > _SECTION_TRUNCATION_DEFAULT

    def test_model_build_budget_larger_than_default(self) -> None:
        assert _SECTION_TRUNCATION_BUDGET[SectionName.MODEL_BUILD] > _SECTION_TRUNCATION_DEFAULT

    def test_model_solve_not_truncated_to_1500(self, tmp_path: Path) -> None:
        """MODEL_SOLVE 5000 chars → visible window should exceed 1500 (old limit)."""
        state = _seed_state(tmp_path)
        state.sections = [SectionDraft(
            section=SectionName.MODEL_SOLVE,
            sub_problem_id="Q1",
            markdown="x" * 5000,
            word_count=2000,
            generated_by="t",
        )]
        snap = _build_paper_snapshot(state)
        x_count = snap.count("x")
        assert x_count > _SECTION_TRUNCATION_DEFAULT, (
            f"MODEL_SOLVE visible chars ({x_count}) not greater than old limit "
            f"({_SECTION_TRUNCATION_DEFAULT})"
        )
        assert x_count <= _SECTION_TRUNCATION_BUDGET[SectionName.MODEL_SOLVE]

    def test_abstract_uses_default_budget(self, tmp_path: Path) -> None:
        """Abstract 2000 chars gets default (1500) budget — should be truncated."""
        state = _seed_state(tmp_path)
        state.sections = [SectionDraft(
            section=SectionName.ABSTRACT,
            markdown="a" * 2000,
            word_count=500,
            generated_by="t",
        )]
        snap = _build_paper_snapshot(state)
        # 2000 > 1500 → should be truncated
        assert "[truncated]" in snap
        # The MODEL_SOLVE budget (3000) is larger than ABSTRACT default (1500),
        # so abstract is truncated where MODEL_SOLVE of same length would not be.
        # Verify by constructing a MODEL_SOLVE with same body — it should NOT be truncated.
        state2 = _seed_state(tmp_path)
        state2.sections = [SectionDraft(
            section=SectionName.MODEL_SOLVE,
            sub_problem_id="Q1",
            markdown="a" * 2000,
            word_count=500,
            generated_by="t",
        )]
        snap2 = _build_paper_snapshot(state2)
        assert "[truncated]" not in snap2, (
            "MODEL_SOLVE with 2000 chars should NOT be truncated (budget=3000)"
        )

    def test_short_section_not_truncated(self, tmp_path: Path) -> None:
        state = _seed_state(tmp_path)
        state.sections = [SectionDraft(
            section=SectionName.MODEL_SOLVE,
            sub_problem_id="Q1",
            markdown="short content " * 10,
            word_count=20,
            generated_by="t",
        )]
        snap = _build_paper_snapshot(state)
        assert "short content" in snap
        assert "[truncated]" not in snap

    def test_truncation_sentinel_when_over_budget(self, tmp_path: Path) -> None:
        state = _seed_state(tmp_path)
        state.sections = [SectionDraft(
            section=SectionName.MODEL_SOLVE,
            sub_problem_id="Q1",
            markdown="x" * 5000,
            word_count=2000,
            generated_by="t",
        )]
        snap = _build_paper_snapshot(state)
        assert "[truncated]" in snap


class TestBuildPaperSnapshotStructuredMetrics:

    def test_simulation_metrics_appear_in_snapshot(self, tmp_path: Path) -> None:
        state = _seed_state(tmp_path)
        state.coder_outcomes = {"Q1": [{
            "task_purpose": "接收比",
            "task_type": "simulation",
            "success": True,
            "stdout_tail": "done",
            "structured_metrics": {
                "task_type": "simulation",
                "ratio_adj": 0.847012,
                "ratio_base": 0.796543,
                "valid_panels": 4300,
            },
        }]}
        snap = _build_paper_snapshot(state)
        assert "ratio_adj=0.847012" in snap
        assert "Authoritative" in snap

    def test_optimization_metrics_appear(self, tmp_path: Path) -> None:
        state = _seed_state(tmp_path)
        state.coder_outcomes = {"Q2": [{
            "task_purpose": "优化",
            "task_type": "optimization",
            "success": True,
            "stdout_tail": "ok",
            "structured_metrics": {
                "task_type": "optimization",
                "f_improvement_pct": 91.5,
                "bounds_violations": 0,
            },
        }]}
        snap = _build_paper_snapshot(state)
        assert "f_improvement_pct=91.5" in snap
        assert "bounds_violations=0" in snap

    def test_none_metrics_excluded(self, tmp_path: Path) -> None:
        state = _seed_state(tmp_path)
        state.coder_outcomes = {"Q1": [{
            "task_purpose": "old",
            "task_type": "optimization",
            "success": True,
            "stdout_tail": "ok",
            "structured_metrics": None,
        }]}
        snap = _build_paper_snapshot(state)
        assert "Authoritative" not in snap

    def test_error_metrics_excluded(self, tmp_path: Path) -> None:
        state = _seed_state(tmp_path)
        state.coder_outcomes = {"Q1": [{
            "task_purpose": "x",
            "task_type": "optimization",
            "success": True,
            "stdout_tail": "ok",
            "structured_metrics": {"_error": "NameError"},
        }]}
        snap = _build_paper_snapshot(state)
        assert "Authoritative" not in snap

    def test_multiple_subs_all_appear(self, tmp_path: Path) -> None:
        state = _seed_state(tmp_path)
        state.coder_outcomes = {
            "Q1": [{"task_purpose": "Q1", "task_type": "optimization",
                    "success": True, "stdout_tail": "ok",
                    "structured_metrics": {"task_type": "optimization", "f_improvement_pct": 45.0}}],
            "Q3": [{"task_purpose": "Q3", "task_type": "simulation",
                    "success": True, "stdout_tail": "ok",
                    "structured_metrics": {"task_type": "simulation", "ratio_adj": 0.847}}],
        }
        snap = _build_paper_snapshot(state)
        assert "f_improvement_pct=45.0" in snap
        assert "ratio_adj=0.847" in snap
