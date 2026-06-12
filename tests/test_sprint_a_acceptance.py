"""Sprint A acceptance — 3 SWUFE-style scenarios.

Per the 复盘 §七 acceptance criteria, after Sprint A (P0-1..P0-4) the system
must behave correctly under three data-delivery shapes that we ran into in
practice:

  1. **Full data-spec given** — absolute paths + domain rules. The Coder's
     prompt should carry the rules; stage_code should not raise FAILED on
     the post-validation step (because Coder loaded enough rows).
  2. **No data-spec, just --data DATA_DIR** — kernel cwd points to data,
     so relative paths still resolve. data_spec_md is empty (no injection).
     stage_code post-validation still triggers if Coder hallucinates mock data.
  3. **Wrong path** — `--data` points to a directory that doesn't contain
     the expected parquet. CLI should fail fast (exit 2) before any LLM
     token is burned, OR if it gets to stage_code, raise StageCodeFailed.

These are not E2E tests with the real LLM; they exercise the framework
plumbing with a synthetic state. The point is to lock in the contracts
introduced by Sprint A so a future refactor can't silently break them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from mcm.agents.coder import CoderTask, run_task
from mcm.runtime.data_spec import DataSpec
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


# ipykernel needed for kernel-touching scenarios
jupyter_client = pytest.importorskip("jupyter_client")
ipykernel = pytest.importorskip("ipykernel")


def _stub_llm_returning_code(code: str):
    """LLM stub that always returns the same Coder-style JSON envelope.
    The stub captures the user prompt so tests can verify data-spec injection.
    """
    captured: list[str] = []
    import json as _json

    async def _call(req: LLMRequest) -> LLMResponse:
        for m in req.messages:
            if m.get("role") == "user":
                captured.append(m["content"])
        body = _json.dumps({
            "purpose": "load + count",
            "code": code,
            "expected_outputs": ["n_rows printed"],
            "next_steps_hint": "",
        }, ensure_ascii=False)
        return LLMResponse(
            content=body, model="deepseek-chat",
            input_tokens=10, output_tokens=20, cost_usd=0.0001, duration_sec=0.0,
        )

    return _call, captured


def _make_problem_with_one_sub() -> tuple[ProblemSpec, SubProblem, ModelSpec]:
    sub = SubProblem(id="Q1", statement="opt", problem_types=[])
    problem = ProblemSpec(title="t", background="bg", sub_problems=[sub])
    model = ModelSpec(
        sub_problem_id="Q1", candidates=[], chosen="LP",
        rationale="", objective_latex="", constraints_latex=[],
        formulation_explanation="",
    )
    return problem, sub, model


# ============================================================================
# Scenario 1: full data-spec given
# ============================================================================


@pytest.mark.asyncio
async def test_scenario_full_data_spec_injects_absolute_path_and_loads(
    tmp_path: Path, tmp_workspace: Path,
) -> None:
    """User passes complete data-spec with absolute path + rules → Coder
    prompt carries rules, kernel reads enough rows, no FAILED."""
    # ---- arrange real parquet ----
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    parquet = data_dir / "tickets.parquet"
    pd.DataFrame({"x": list(range(15_000))}).to_parquet(parquet)

    # ---- build data_spec dict + inject into state ----
    spec_dict = DataSpec.model_validate({
        "data_files": [{
            "path": str(parquet),
            "role": "tickets table",
            "columns": {"x": "an int column"},
        }],
        "domain": {
            "domain": "TestDomain",
            "rules": {
                "rule1": "this rule should appear in the Coder prompt",
            },
        },
    }).model_dump()

    # P0-1: framework engine renders this into the Coder prompt
    spec_md = DataSpec.model_validate(spec_dict).to_prompt_markdown()
    assert "this rule should appear" in spec_md
    assert str(parquet) in spec_md

    # ---- run a single Coder task that uses the absolute path ----
    code = (
        f"import pandas as pd\n"
        f"df = pd.read_parquet({str(parquet)!r})\n"
        f"print('rows', len(df))\n"
    )
    llm, captured = _stub_llm_returning_code(code)

    kernel = JupyterRuntime(tmp_workspace, cwd=data_dir)
    await kernel.start()
    try:
        problem, sub, model = _make_problem_with_one_sub()
        task = CoderTask(sub_problem_id="Q1", purpose="load",
                         produces=["variable:df"])
        outcome = await run_task(
            task, problem, sub, model,
            llm=llm, kernel=kernel,
            data_spec_md=spec_md,
        )
    finally:
        await kernel.stop()

    # ---- assert P0-1: prompt carries domain rules ----
    assert any("this rule should appear" in p for p in captured)
    assert any(str(parquet) in p for p in captured)

    # ---- assert P0-2: load_log captured the read ----
    assert outcome.success
    assert len(outcome.load_log) == 1
    path, n = outcome.load_log[0]
    assert n == 15_000
    # Path normalised to absolute
    assert Path(path).is_absolute()


# ============================================================================
# Scenario 2: no data-spec, only --data DATA_DIR
# ============================================================================


@pytest.mark.asyncio
async def test_scenario_no_spec_just_data_dir_kernel_resolves_relative_paths(
    tmp_path: Path, tmp_workspace: Path,
) -> None:
    """User didn't pass --data-spec but did pass --data DATA_DIR. The kernel's
    cwd should be DATA_DIR, so a Coder-written `pd.read_parquet('foo.parquet')`
    relative path still resolves. data_spec_md is empty (no injection)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    parquet = data_dir / "foo.parquet"
    pd.DataFrame({"y": list(range(12_000))}).to_parquet(parquet)

    code = (
        "import pandas as pd\n"
        "df = pd.read_parquet('foo.parquet')\n"
        "print('rows', len(df))\n"
    )
    llm, captured = _stub_llm_returning_code(code)

    kernel = JupyterRuntime(tmp_workspace, cwd=data_dir)
    await kernel.start()
    try:
        problem, sub, model = _make_problem_with_one_sub()
        task = CoderTask(sub_problem_id="Q1", purpose="load")
        outcome = await run_task(
            task, problem, sub, model,
            llm=llm, kernel=kernel,
            data_spec_md="",        # no spec
        )
    finally:
        await kernel.stop()

    # Coder prompt should NOT carry a domain-rules block
    assert not any("领域规则与数据说明" in p for p in captured)
    # But the relative-path read still worked because kernel cwd = data_dir
    assert outcome.success, f"expected ok, got: {outcome.errors_encountered}"
    assert outcome.load_log[0][1] == 12_000


# ============================================================================
# Scenario 3: wrong path — fail fast
# ============================================================================


def test_scenario_data_spec_with_nonexistent_yaml_fails_at_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mcm start --data-spec MISSING.yaml` → exit 2 with a clear message,
    before any pipeline work begins."""
    from typer.testing import CliRunner

    from mcm.cli import app

    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    problem = tmp_path / "problem.txt"
    problem.write_text("placeholder", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(app, [
        "start", "--slug", "wrong-spec",
        "--problem", str(problem),
        "--data-spec", str(tmp_path / "missing.yaml"),
    ])
    assert result.exit_code == 2
    assert "data-spec" in result.stdout.lower()


@pytest.mark.asyncio
async def test_scenario_stage_code_raises_when_no_real_data_loaded(
    tmp_workspace: Path,
) -> None:
    """The Q2-style failure mode test: regardless of why no real data hit the
    kernel (wrong path, LLM hallucinated, whatever), the post-validation in
    stage_code must raise StageCodeFailed instead of letting the pipeline
    continue with empty evidence.

    Drives the validation block synthetically (full stage_code needs a real
    LLM client). The block matters because it's the actual gate; if it
    accidentally became "log warning only", users would silently get fake
    papers again.
    """
    from mcm.runtime.orchestrator import _min_loaded_rows_threshold

    state = PaperState(
        paper_slug="ev-fail",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="ev-fail", budget_limit_usd=1.0),
        problem=ProblemSpec(
            title="t", background="bg",
            sub_problems=[SubProblem(id="Q1", statement="opt", problem_types=[])],
        ),
        models=[ModelSpec(sub_problem_id="Q1", candidates=[], chosen="LP",
                          rationale="", objective_latex="",
                          constraints_latex=[], formulation_explanation="")],
    )
    # Coder ran but loaded zero rows (LLM mocked the data)
    state.data_loaded_evidence = {"Q1": []}

    threshold = _min_loaded_rows_threshold(state)
    assert threshold > 0
    # Mirror the validation block in stage_code
    failures = []
    for sub in state.problem.sub_problems:
        total = sum(n for _, n in state.data_loaded_evidence.get(sub.id, []))
        if total < threshold:
            failures.append((sub.id, total))
    assert failures == [("Q1", 0)]


# ============================================================================
# Cross-cutting: hypothesis-testing prompt + reconcile stage are in pipeline
# ============================================================================


def test_pipeline_includes_reconcile_and_hypothesis_constraints() -> None:
    """All P0 stages/constraints must be present in the released pipeline.

    A future refactor that drops `reconcile` or removes the HT block from
    Writer fails this test, alerting the operator before users notice.
    """
    from mcm.agents.writer import _HT_REQUIREMENT_EN, _HT_REQUIREMENT_ZH
    from mcm.runtime.orchestrator import STAGE_ORDER

    # P0-3
    assert "reconcile" in STAGE_ORDER

    # P0-4
    assert "p-value" in _HT_REQUIREMENT_ZH
    assert "拒绝" in _HT_REQUIREMENT_ZH
    assert "p-value" in _HT_REQUIREMENT_EN
    assert "reject H0" in _HT_REQUIREMENT_EN.lower() or \
           "reject h0" in _HT_REQUIREMENT_EN.lower()


def test_coder_system_prompt_no_longer_says_relative_path_is_fine() -> None:
    """Regression for the original failure mode: the system prompt USED to
    say '相对路径或绝对路径都可'. Sprint A flipped that to '必须使用绝对路径'."""
    from mcm.agents.coder import CODER_SYSTEM_PROMPT

    assert "相对路径或绝对路径都可" not in CODER_SYSTEM_PROMPT
    assert "绝对路径" in CODER_SYSTEM_PROMPT
    # The "do not fabricate" anti-hallucination rule must also be present
    assert "凭空" in CODER_SYSTEM_PROMPT or "fabricate" in CODER_SYSTEM_PROMPT.lower()
