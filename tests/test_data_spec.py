"""DataSpec (P0-1, v0.6.5) tests — load / render / state-persistence /
framework-engine injection / fail-loud on bad files.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mcm.runtime.data_spec import DataFileSpec, DataSpec, DomainRules
from mcm.runtime.framework import Framework, FrameworkEngine, StepSpec
from mcm.runtime.models import Budget, LLMRequest, LLMResponse, PaperState


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------


def _write(tmp: Path, name: str, payload: dict | str) -> Path:
    p = tmp / name
    if isinstance(payload, str):
        p.write_text(payload, encoding="utf-8")
    else:
        p.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return p


def test_load_minimal_yaml(tmp_path: Path) -> None:
    """Trivial empty-but-valid yaml ⇒ empty DataSpec, has_content() False."""
    p = _write(tmp_path, "spec.yaml", {})
    spec = DataSpec.load(p)
    assert spec.data_files == []
    assert spec.domain.domain == ""
    assert spec.has_content() is False
    assert spec.to_prompt_markdown() == ""


def test_load_with_files_and_rules(tmp_path: Path) -> None:
    p = _write(tmp_path, "spec.yaml", {
        "data_files": [
            {
                "path": "/abs/path/to/foo.parquet",
                "role": "A 股全样本日线",
                "columns": {
                    "stock_code": "形如 000001.SZ",
                    "pct_change": "当日涨跌幅,单位 %(不是小数!)",
                },
                "notes": "仅含主板 + 创业板",
            },
        ],
        "domain": {
            "domain": "A_share",
            "rules": {
                "涨停阈值": {"main": 9.9, "gem": 19.9},
                "板块前缀": {
                    "main": ["000", "001", "600"],
                    "gem": ["300"],
                },
                "剔除规则": ["ST", "退市", "上市不足一年"],
            },
        },
    })
    spec = DataSpec.load(p)
    assert spec.has_content() is True
    assert len(spec.data_files) == 1
    assert spec.data_files[0].path == "/abs/path/to/foo.parquet"
    assert "stock_code" in spec.data_files[0].columns
    assert spec.domain.domain == "A_share"
    assert spec.domain.rules["涨停阈值"]["main"] == 9.9


def test_load_missing_file_raises(tmp_path: Path) -> None:
    """Fail-loud: spec path doesn't exist ⇒ FileNotFoundError, not silent."""
    bad = tmp_path / "does-not-exist.yaml"
    with pytest.raises(FileNotFoundError):
        DataSpec.load(bad)


def test_load_non_mapping_yaml_raises(tmp_path: Path) -> None:
    """Top-level must be a mapping. List/scalar yaml ⇒ ValueError."""
    p = _write(tmp_path, "bad.yaml", "- foo\n- bar\n")
    with pytest.raises(ValueError, match="mapping"):
        DataSpec.load(p)


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------


def test_render_includes_absolute_path_warning() -> None:
    """The rendered markdown must explicitly tell the LLM to use absolute paths."""
    spec = DataSpec(data_files=[
        DataFileSpec(path="C:/absolute/path/data.parquet", role="日线"),
    ])
    md = spec.to_prompt_markdown()
    assert "绝对路径" in md
    assert "C:/absolute/path/data.parquet" in md


def test_render_emits_rules_block() -> None:
    spec = DataSpec(domain=DomainRules(
        domain="A_share",
        rules={"涨停阈值": {"main": 9.9, "gem": 19.9}},
    ))
    md = spec.to_prompt_markdown()
    assert "A_share" in md
    assert "涨停阈值" in md
    assert "9.9" in md


def test_render_empty_spec_returns_empty_string() -> None:
    """Empty spec ⇒ empty string ⇒ orchestrator skips injection."""
    assert DataSpec().to_prompt_markdown() == ""


# ----------------------------------------------------------------------------
# PaperState round-trip
# ----------------------------------------------------------------------------


def test_paper_state_persists_data_spec(tmp_workspace: Path) -> None:
    """Regression: state.data_spec must survive save/load so later stages see it."""
    spec = DataSpec(
        data_files=[DataFileSpec(path="C:/abs/x.parquet", role="r")],
        domain=DomainRules(domain="A_share", rules={"k": "v"}),
    )
    state = PaperState(
        paper_slug="ds-rt",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="ds-rt", budget_limit_usd=1.0),
        data_spec=spec.model_dump(),
    )
    state.save()

    reloaded = PaperState.load(tmp_workspace / "paper_state.json")
    assert reloaded.data_spec is not None
    assert reloaded.data_spec["data_files"][0]["path"] == "C:/abs/x.parquet"
    assert reloaded.data_spec["domain"]["domain"] == "A_share"


def test_paper_state_default_data_spec_is_none(tmp_workspace: Path) -> None:
    """Backward compat: existing state files without data_spec field still load."""
    state = PaperState(
        paper_slug="no-ds",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="no-ds", budget_limit_usd=1.0),
    )
    assert state.data_spec is None
    state.save()
    reloaded = PaperState.load(tmp_workspace / "paper_state.json")
    assert reloaded.data_spec is None


# ----------------------------------------------------------------------------
# FrameworkEngine injection
# ----------------------------------------------------------------------------


def _stub_capturing_caller(captured: list[str]):
    """Returns an LLM caller that records every user prompt it sees."""
    async def _call(req: LLMRequest) -> LLMResponse:
        for m in req.messages:
            if m.get("role") == "user":
                captured.append(m["content"])
        return LLMResponse(
            content='{"k": "v"}', model="deepseek-chat",
            input_tokens=1, output_tokens=1, cost_usd=0.0001, duration_sec=0.0,
        )
    return _call


@pytest.mark.asyncio
async def test_framework_engine_injects_data_spec_md_into_every_step() -> None:
    """Regression: data_spec_md must reach every step's user prompt."""
    fw = Framework(name="t", description="", steps=[
        StepSpec(id="s1", description="x", prompt_template="do x",
                 output_schema={"k": "v"}),
        StepSpec(id="s2", description="y", prompt_template="do y",
                 output_schema={"k": "v"}),
    ])
    captured: list[str] = []
    spec_md = "## 领域规则与数据说明\n领域:A_share\n请使用**绝对路径**\n"
    engine = FrameworkEngine(_stub_capturing_caller(captured), data_spec_md=spec_md)
    await engine.run(fw, inputs={"foo": "bar"})

    # Both steps must include the spec block
    assert len(captured) >= 2
    for prompt in captured:
        assert "领域规则与数据说明" in prompt
        assert "A_share" in prompt
        assert "绝对路径" in prompt


@pytest.mark.asyncio
async def test_framework_engine_no_injection_when_spec_empty() -> None:
    """Default (no data_spec_md) ⇒ legacy behavior: no '领域规则' section."""
    fw = Framework(name="t", description="", steps=[
        StepSpec(id="s1", description="x", prompt_template="do x",
                 output_schema={"k": "v"}),
    ])
    captured: list[str] = []
    engine = FrameworkEngine(_stub_capturing_caller(captured))
    await engine.run(fw, inputs={"foo": "bar"})

    assert captured
    assert "领域规则与数据说明" not in captured[0]


# ----------------------------------------------------------------------------
# Orchestrator helper _data_spec_md
# ----------------------------------------------------------------------------


def test_orchestrator_helper_handles_none(tmp_workspace: Path) -> None:
    from mcm.runtime.orchestrator import _data_spec_md

    state = PaperState(
        paper_slug="x",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="x", budget_limit_usd=1.0),
    )
    assert _data_spec_md(state) == ""


def test_orchestrator_helper_renders_dict(tmp_workspace: Path) -> None:
    from mcm.runtime.orchestrator import _data_spec_md

    state = PaperState(
        paper_slug="x",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="x", budget_limit_usd=1.0),
        data_spec={
            "data_files": [{"path": "/a/b.parquet", "role": "test"}],
            "domain": {"domain": "A_share", "rules": {"k": "v"}},
        },
    )
    md = _data_spec_md(state)
    assert "/a/b.parquet" in md
    assert "A_share" in md


def test_orchestrator_helper_degrades_on_malformed_spec(
    tmp_workspace: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression: malformed data_spec mustn't crash the pipeline; warn + degrade."""
    from mcm.runtime.orchestrator import _data_spec_md

    state = PaperState(
        paper_slug="x",
        workspace=str(tmp_workspace),
        budget=Budget(paper_slug="x", budget_limit_usd=1.0),
        # data_files entry missing required `path` field ⇒ ValidationError
        data_spec={"data_files": [{"role": "no path here"}]},
    )
    md = _data_spec_md(state)
    assert md == ""    # degraded to empty, NOT an exception


# ----------------------------------------------------------------------------
# CLI smoke
# ----------------------------------------------------------------------------


def test_cli_start_rejects_bad_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mcm start --data-spec NONEXISTENT` must exit code 2 with a clear message."""
    from typer.testing import CliRunner

    from mcm.cli import app

    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    # Provide a real problem file so typer doesn't fail on that first
    problem = tmp_path / "problem.txt"
    problem.write_text("placeholder", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(app, [
        "start", "--slug", "ds-bad",
        "--problem", str(problem),
        "--data-spec", str(tmp_path / "missing.yaml"),
    ])
    assert result.exit_code == 2
    assert "data-spec" in result.stdout.lower()


def test_cli_start_accepts_valid_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A well-formed spec passes typer parsing; later stages would handle it.

    We can't run the full pipeline (no LLM key), but we verify the parse step
    doesn't reject a valid spec. We invoke `start` knowing it'll ultimately fail
    on the preflight/LLM step, but the data-spec step must succeed first.
    """
    from typer.testing import CliRunner

    from mcm.cli import app

    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-stub-fail-later")

    problem = tmp_path / "problem.txt"
    problem.write_text("placeholder", encoding="utf-8")
    spec_path = _write(tmp_path, "spec.yaml", {
        "data_files": [{"path": str(tmp_path / "x.parquet"), "role": "r"}],
        "domain": {"domain": "A_share", "rules": {"k": "v"}},
    })

    runner = CliRunner()
    result = runner.invoke(app, [
        "start", "--slug", "ds-ok",
        "--problem", str(problem),
        "--data-spec", str(spec_path),
        "--skip-preflight",
        "--to-stage", "parse",       # short-circuit before any LLM call we care about
    ])
    # The data-spec step must have been accepted (no "data-spec parse failed").
    assert "data-spec parse failed" not in result.stdout.lower()
    # State file should contain data_spec field
    state_path = tmp_path / "ws" / "ds-ok" / "paper_state.json"
    if state_path.exists():
        import json
        s = json.loads(state_path.read_text(encoding="utf-8"))
        assert s.get("data_spec") is not None
        assert s["data_spec"]["domain"]["domain"] == "A_share"
