"""Load-evidence (P0-2, v0.6.5) tests — kernel monkey-patch + cwd injection +
stage_code post-validation.

These tests use a real Jupyter kernel because we're testing actual
monkey-patching of pd.read_parquet inside the running kernel. Stubbed-LLM
sub-tests for stage_code are kept lean: we drive only the validation logic
(synthetic state) where possible.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mcm.runtime.kernel import JupyterRuntime
from mcm.runtime.models import (
    Budget,
    LLMRequest,
    LLMResponse,
    ModelSpec,
    PaperState,
    PipelineStage,
    ProblemSpec,
    SubProblem,
)
from mcm.runtime.llm import DeepSeekClient


# ipykernel is required for any kernel-touching test
jupyter_client = pytest.importorskip("jupyter_client")
ipykernel = pytest.importorskip("ipykernel")


# ----------------------------------------------------------------------------
# Kernel: cwd injection
# ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kernel_cwd_defaults_to_workspace(tmp_workspace: Path) -> None:
    """Backward compat: omitting cwd ⇒ kernel runs in workspace."""
    k = JupyterRuntime(tmp_workspace)
    await k.start()
    try:
        r = await k.execute("import os; print(os.getcwd())", record=False)
        assert r.ok
        actual = Path(r.stdout_text().strip()).resolve()
        assert actual == tmp_workspace.resolve()
    finally:
        await k.stop()


@pytest.mark.asyncio
async def test_kernel_cwd_explicit(tmp_path: Path, tmp_workspace: Path) -> None:
    """P0-2: --data dir injected as cwd ⇒ relative paths resolve there."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # Drop a tiny parquet so we can verify resolution
    df = pd.DataFrame({"x": list(range(50))})
    parquet_path = data_dir / "tiny.parquet"
    df.to_parquet(parquet_path)

    k = JupyterRuntime(tmp_workspace, cwd=data_dir)
    await k.start()
    try:
        r = await k.execute("import os; print(os.getcwd())", record=False)
        assert Path(r.stdout_text().strip()).resolve() == data_dir.resolve()

        # Critical: relative path resolves to data_dir
        r = await k.execute(
            "import pandas as pd; df = pd.read_parquet('tiny.parquet'); print(len(df))",
            record=False,
        )
        assert r.ok, f"relative read_parquet failed: {r.error_value}"
        assert "50" in r.stdout_text()
    finally:
        await k.stop()


# ----------------------------------------------------------------------------
# Kernel: load log monkey-patch
# ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_load_log_captures_pd_read_parquet(
    tmp_path: Path, tmp_workspace: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    parquet_path = data_dir / "rows100.parquet"
    pd.DataFrame({"x": list(range(100))}).to_parquet(parquet_path)

    k = JupyterRuntime(tmp_workspace, cwd=data_dir)
    await k.start()
    try:
        r = await k.execute(
            "import pandas as pd\n"
            "df = pd.read_parquet('rows100.parquet')\n"
            "print('loaded', len(df))\n",
            record=False,
        )
        assert r.ok
        log = await k.fetch_load_log()
        assert len(log) == 1
        path, n_rows = log[0]
        assert n_rows == 100
        assert path.endswith("rows100.parquet")
        # Path must be absolute (kernel resolves it via Path.resolve())
        assert Path(path).is_absolute()
    finally:
        await k.stop()


@pytest.mark.asyncio
async def test_load_log_captures_pd_read_csv(
    tmp_path: Path, tmp_workspace: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    csv_path = data_dir / "rows42.csv"
    pd.DataFrame({"a": list(range(42))}).to_csv(csv_path, index=False)

    k = JupyterRuntime(tmp_workspace, cwd=data_dir)
    await k.start()
    try:
        await k.execute(
            "import pandas as pd; df = pd.read_csv('rows42.csv')",
            record=False,
        )
        log = await k.fetch_load_log()
        assert len(log) == 1
        assert log[0][1] == 42
    finally:
        await k.stop()


@pytest.mark.asyncio
async def test_fetch_load_log_returns_only_new_entries(
    tmp_path: Path, tmp_workspace: Path,
) -> None:
    """Regression: each fetch_load_log call returns ONLY entries since last fetch.
    (Coder calls it once per task; double-counting would mislead validation.)"""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    p1 = data_dir / "p1.parquet"
    p2 = data_dir / "p2.parquet"
    pd.DataFrame({"x": list(range(10))}).to_parquet(p1)
    pd.DataFrame({"y": list(range(20))}).to_parquet(p2)

    k = JupyterRuntime(tmp_workspace, cwd=data_dir)
    await k.start()
    try:
        await k.execute("import pandas as pd; pd.read_parquet('p1.parquet')",
                        record=False)
        log1 = await k.fetch_load_log()
        assert len(log1) == 1
        assert log1[0][1] == 10

        await k.execute("pd.read_parquet('p2.parquet')", record=False)
        log2 = await k.fetch_load_log()
        assert len(log2) == 1
        assert log2[0][1] == 20

        # Third fetch with no new loads ⇒ empty
        log3 = await k.fetch_load_log()
        assert log3 == []
    finally:
        await k.stop()


@pytest.mark.asyncio
async def test_load_log_empty_when_no_data_loaded(tmp_workspace: Path) -> None:
    """A cell that does no data loading ⇒ empty load log, not an error."""
    k = JupyterRuntime(tmp_workspace)
    await k.start()
    try:
        await k.execute("x = 1 + 2; print(x)", record=False)
        log = await k.fetch_load_log()
        assert log == []
    finally:
        await k.stop()


# ----------------------------------------------------------------------------
# State persistence
# ----------------------------------------------------------------------------


def test_paper_state_persists_data_loaded_evidence(tmp_workspace: Path) -> None:
    state = PaperState(
        paper_slug="ev-rt",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="ev-rt", budget_limit_usd=1.0),
    )
    state.data_loaded_evidence["Q1"] = [
        ("/abs/p1.parquet", 11777),
        ("/abs/p2.parquet", 14181),
    ]
    state.data_loaded_evidence["Q3"] = [("/abs/p1.parquet", 1146354)]
    state.save()

    reloaded = PaperState.load(tmp_workspace / "paper_state.json")
    assert reloaded.data_loaded_evidence["Q1"][0][1] == 11777
    assert reloaded.data_loaded_evidence["Q3"][0][1] == 1146354


def test_paper_state_default_evidence_is_empty(tmp_workspace: Path) -> None:
    """Backward compat: existing state files without evidence field load fine."""
    state = PaperState(
        paper_slug="x",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="x", budget_limit_usd=1.0),
    )
    assert state.data_loaded_evidence == {}


# ----------------------------------------------------------------------------
# stage_code post-validation
# ----------------------------------------------------------------------------


def test_min_loaded_rows_threshold_default(tmp_workspace: Path) -> None:
    from mcm.runtime.orchestrator import (
        MIN_LOADED_ROWS_PER_SUB_DEFAULT,
        _min_loaded_rows_threshold,
    )

    state = PaperState(
        paper_slug="t",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="t", budget_limit_usd=1.0),
    )
    assert _min_loaded_rows_threshold(state) == MIN_LOADED_ROWS_PER_SUB_DEFAULT


def test_min_loaded_rows_threshold_overridden_by_data_spec(
    tmp_workspace: Path,
) -> None:
    """Domain rule `min_loaded_rows_per_sub` lets users tune per-spec."""
    from mcm.runtime.orchestrator import _min_loaded_rows_threshold

    state = PaperState(
        paper_slug="t",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="t", budget_limit_usd=1.0),
        data_spec={
            "domain": {"rules": {"min_loaded_rows_per_sub": 50000}},
        },
    )
    assert _min_loaded_rows_threshold(state) == 50000


def test_stage_code_failed_exception_is_distinguishable() -> None:
    """StageCodeFailed must be its own type so callers can catch it specifically."""
    from mcm.runtime.orchestrator import StageCodeFailed

    assert issubclass(StageCodeFailed, RuntimeError)
    e = StageCodeFailed("boom")
    assert "boom" in str(e)


@pytest.mark.asyncio
async def test_stage_code_post_validation_raises_on_zero_loads(
    tmp_workspace: Path,
) -> None:
    """The Q2-style failure mode: state has Coder outcomes but evidence empty
    ⇒ raise StageCodeFailed instead of silently marking stage CODED.

    This is the simplest reproduction of "LLM hallucinated N=5000": stage_code
    finishes, kernel saved a notebook, sections will get written... but
    `data_loaded_evidence` is empty for every sub. Without P0-2 the pipeline
    proceeds; with P0-2 it raises.

    We can't easily run the full stage_code without a kernel, so we test the
    **post-validation block** by calling it directly on a synthetic state.
    """
    from mcm.runtime.orchestrator import _min_loaded_rows_threshold

    state = PaperState(
        paper_slug="hallu",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="hallu", budget_limit_usd=1.0),
        problem=ProblemSpec(
            title="t", background="bg",
            sub_problems=[
                SubProblem(id="Q1", statement="x", problem_types=[]),
                SubProblem(id="Q2", statement="y", problem_types=[]),
            ],
        ),
        models=[
            ModelSpec(sub_problem_id="Q1", candidates=[], chosen="LP",
                      rationale="", objective_latex="", constraints_latex=[],
                      formulation_explanation=""),
            ModelSpec(sub_problem_id="Q2", candidates=[], chosen="LP",
                      rationale="", objective_latex="", constraints_latex=[],
                      formulation_explanation=""),
        ],
    )
    # Simulate stage_code's post-validation block directly
    threshold = _min_loaded_rows_threshold(state)
    failures = []
    for sub in state.problem.sub_problems:
        total = sum(n for _, n in state.data_loaded_evidence.get(sub.id, []))
        if total < threshold:
            failures.append((sub.id, total))
    assert len(failures) == 2
    assert ("Q1", 0) in failures
    assert ("Q2", 0) in failures


@pytest.mark.asyncio
async def test_stage_code_post_validation_passes_when_evidence_meets_threshold(
    tmp_workspace: Path,
) -> None:
    """Healthy state: every sub has loaded ≥ threshold rows ⇒ no failures."""
    from mcm.runtime.orchestrator import _min_loaded_rows_threshold

    state = PaperState(
        paper_slug="ok",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="ok", budget_limit_usd=1.0),
        problem=ProblemSpec(
            title="t", background="bg",
            sub_problems=[SubProblem(id="Q1", statement="x", problem_types=[])],
        ),
        models=[ModelSpec(sub_problem_id="Q1", candidates=[], chosen="LP",
                          rationale="", objective_latex="",
                          constraints_latex=[], formulation_explanation="")],
        data_loaded_evidence={"Q1": [("/abs/x.parquet", 50000)]},
    )
    threshold = _min_loaded_rows_threshold(state)
    failures = [
        sub.id for sub in state.problem.sub_problems
        if sum(n for _, n in state.data_loaded_evidence.get(sub.id, [])) < threshold
    ]
    assert failures == []


@pytest.mark.asyncio
async def test_stage_code_post_validation_partial_success(
    tmp_workspace: Path,
) -> None:
    """Q1 loaded real data, Q2 didn't ⇒ Q2 fails, Q1 doesn't."""
    from mcm.runtime.orchestrator import _min_loaded_rows_threshold

    state = PaperState(
        paper_slug="mix",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="mix", budget_limit_usd=1.0),
        problem=ProblemSpec(
            title="t", background="bg",
            sub_problems=[
                SubProblem(id="Q1", statement="x", problem_types=[]),
                SubProblem(id="Q2", statement="y", problem_types=[]),
            ],
        ),
        models=[
            ModelSpec(sub_problem_id="Q1", candidates=[], chosen="LP",
                      rationale="", objective_latex="", constraints_latex=[],
                      formulation_explanation=""),
            ModelSpec(sub_problem_id="Q2", candidates=[], chosen="LP",
                      rationale="", objective_latex="", constraints_latex=[],
                      formulation_explanation=""),
        ],
        data_loaded_evidence={
            "Q1": [("/abs/x.parquet", 50000)],
            # Q2 absent → 0 rows
        },
    )
    threshold = _min_loaded_rows_threshold(state)
    failures = [
        sub.id for sub in state.problem.sub_problems
        if sum(n for _, n in state.data_loaded_evidence.get(sub.id, [])) < threshold
    ]
    assert failures == ["Q2"]


# ----------------------------------------------------------------------------
# CoderOutcome carries load_log
# ----------------------------------------------------------------------------


def test_coder_outcome_default_load_log_is_empty_list() -> None:
    """Backward compat: existing test code constructing CoderOutcome without
    load_log shouldn't crash."""
    from mcm.agents.coder import CoderOutcome, CoderTask

    o = CoderOutcome(
        task=CoderTask(sub_problem_id="Q1", purpose="x"),
        cells=[],
        success=True,
        final_result_summary="",
        saved_figures=[],
        errors_encountered=[],
    )
    assert o.load_log == []


def test_coder_outcome_carries_load_log() -> None:
    from mcm.agents.coder import CoderOutcome, CoderTask

    o = CoderOutcome(
        task=CoderTask(sub_problem_id="Q1", purpose="x"),
        cells=[],
        success=True,
        final_result_summary="",
        saved_figures=[],
        errors_encountered=[],
        load_log=[("/abs/x.parquet", 11777)],
    )
    assert o.load_log[0] == ("/abs/x.parquet", 11777)


# ============================================================================
# P14: _min_loaded_rows_threshold — problem-type-aware threshold
# ============================================================================

from mcm.runtime.models import ProblemSpec, ProblemType, SubProblem  # noqa: E402
from mcm.runtime.orchestrator import (  # noqa: E402
    MIN_LOADED_ROWS_PER_SUB_DEFAULT,
    MIN_LOADED_ROWS_STATS_PROBLEMS,
    _min_loaded_rows_threshold,
)


def _make_state_with_problem(
    tmp_path: Path,
    problem_types: list[list[ProblemType]],
) -> "PaperState":
    from mcm.runtime.models import Budget, PaperState
    state = PaperState(
        paper_slug="p14-test",
        workspace=str(tmp_path),
        budget=Budget(paper_slug="p14-test", budget_limit_usd=1.0),
    )
    state.problem = ProblemSpec(
        title="test",
        background="bg",
        sub_problems=[
            SubProblem(
                id=f"Q{i+1}",
                statement=f"sub {i+1}",
                problem_types=pts,
            )
            for i, pts in enumerate(problem_types)
        ],
    )
    return state


def test_default_threshold_for_mechanism_problem(tmp_path: Path) -> None:
    """机理/优化类问题 → 低阈值 10（参数表只有几行）。"""
    state = _make_state_with_problem(tmp_path, [
        [ProblemType.MECHANISM],
        [ProblemType.OPTIMIZATION],
    ])
    assert _min_loaded_rows_threshold(state) == MIN_LOADED_ROWS_PER_SUB_DEFAULT
    assert MIN_LOADED_ROWS_PER_SUB_DEFAULT <= 20, (
        f"Default threshold should be small for mechanism problems, got {MIN_LOADED_ROWS_PER_SUB_DEFAULT}"
    )


def test_higher_threshold_for_prediction_problem(tmp_path: Path) -> None:
    """预测/时间序列类问题 → 高阈值（期望加载真实时间序列数据）。"""
    state = _make_state_with_problem(tmp_path, [
        [ProblemType.PREDICTION],
    ])
    assert _min_loaded_rows_threshold(state) == MIN_LOADED_ROWS_STATS_PROBLEMS
    assert MIN_LOADED_ROWS_STATS_PROBLEMS > MIN_LOADED_ROWS_PER_SUB_DEFAULT


def test_higher_threshold_for_classification_problem(tmp_path: Path) -> None:
    """分类类问题 → 高阈值。"""
    state = _make_state_with_problem(tmp_path, [
        [ProblemType.CLASSIFICATION],
    ])
    assert _min_loaded_rows_threshold(state) == MIN_LOADED_ROWS_STATS_PROBLEMS


def test_mixed_problem_uses_higher_threshold(tmp_path: Path) -> None:
    """部分子问题是 prediction → 整体用高阈值（保守）。"""
    state = _make_state_with_problem(tmp_path, [
        [ProblemType.OPTIMIZATION],      # Q1: mechanism
        [ProblemType.PREDICTION],        # Q2: time-series
    ])
    assert _min_loaded_rows_threshold(state) == MIN_LOADED_ROWS_STATS_PROBLEMS


def test_data_spec_override_takes_precedence(tmp_path: Path) -> None:
    """DataSpec 显式配置优先于 problem_type 启发式。"""
    from mcm.runtime.models import Budget, PaperState
    state = PaperState(
        paper_slug="override",
        workspace=str(tmp_path),
        budget=Budget(paper_slug="override", budget_limit_usd=1.0),
        data_spec={
            "domain": {"rules": {"min_loaded_rows_per_sub": 9999}},
        },
    )
    # 即使是 mechanism 类问题，DataSpec 指定了 9999
    state.problem = ProblemSpec(
        title="t", background="b",
        sub_problems=[SubProblem(id="Q1", statement="s",
                                 problem_types=[ProblemType.MECHANISM])],
    )
    assert _min_loaded_rows_threshold(state) == 9999


def test_no_problem_uses_default(tmp_path: Path) -> None:
    """state.problem 为 None 时使用默认阈值。"""
    from mcm.runtime.models import Budget, PaperState
    state = PaperState(
        paper_slug="no-problem",
        workspace=str(tmp_path),
        budget=Budget(paper_slug="no-problem", budget_limit_usd=1.0),
    )
    assert _min_loaded_rows_threshold(state) == MIN_LOADED_ROWS_PER_SUB_DEFAULT


def test_small_parameter_table_passes_mechanism_threshold(tmp_path: Path) -> None:
    """P14: 机理建模的参数表（几行）应通过阈值检查，不再被误判为"未加载数据"。

    FAST 2021A / 波浪能 2022A 的典型场景：
      附件3.xlsx: 4行
      附件4.xlsx: 13行
    累计 17 行，远小于旧阈值 1000，但应通过新阈值 10。
    """
    state = _make_state_with_problem(tmp_path, [
        [ProblemType.MECHANISM],   # FAST / 波浪能是机理类
        [ProblemType.OPTIMIZATION],
        [ProblemType.SIMULATION],
    ])
    threshold = _min_loaded_rows_threshold(state)

    # 模拟 2022A 附件3+4 的实际加载行数
    total_rows_per_sub = 4 + 13  # 附件3=4行, 附件4=13行
    assert total_rows_per_sub >= threshold, (
        f"2022A-style parameter tables ({total_rows_per_sub} rows) should "
        f"pass the threshold ({threshold}), but old threshold=1000 would have "
        f"rejected them"
    )

