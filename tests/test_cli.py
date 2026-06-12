"""CLI smoke tests — typer Runner, stubs the LLM/orchestrator.

We don't run real pipelines. We verify `list`, `status`, `render` wire up
correctly and that slug validation catches bad input.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcm.cli import app
from mcm.runtime.models import Budget, PaperState, PipelineStage


runner = CliRunner()


def test_list_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0


def test_list_shows_existing_paper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_root = tmp_path / "ws"
    monkeypatch.setenv("MCM_WORKSPACE", str(ws_root))

    slug_dir = ws_root / "example-24a"
    slug_dir.mkdir(parents=True)
    state = PaperState(
        paper_slug="example-24a",
        workspace=str(slug_dir),
        current_stage=PipelineStage.MODELED,
        budget=Budget(paper_slug="example-24a", budget_limit_usd=10.0, consumed_usd=1.23),
    )
    state.save()

    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "example-24a" in result.stdout
    assert "modeled" in result.stdout


def test_status_missing_slug_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    result = runner.invoke(app, ["status", "--slug", "does-not-exist"])
    assert result.exit_code != 0


def test_status_shows_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws_root = tmp_path / "ws"
    monkeypatch.setenv("MCM_WORKSPACE", str(ws_root))
    slug_dir = ws_root / "s1"
    slug_dir.mkdir(parents=True)
    state = PaperState(paper_slug="s1", workspace=str(slug_dir),
                       current_stage=PipelineStage.WRITTEN,
                       budget=Budget(paper_slug="s1", consumed_usd=2.5,
                                     budget_limit_usd=15.0))
    state.save()

    result = runner.invoke(app, ["status", "--slug", "s1"])
    assert result.exit_code == 0
    assert "written" in result.stdout
    assert "$2.500" in result.stdout or "2.5" in result.stdout


def test_start_rejects_bad_slug(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    (tmp_path / "p.txt").write_text("hi", encoding="utf-8")
    # slug with slash
    result = runner.invoke(app, ["start", "--slug", "bad/slug",
                                 "--problem", str(tmp_path / "p.txt")])
    assert result.exit_code != 0


def test_start_rejects_missing_problem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    result = runner.invoke(app, ["start", "--slug", "ok",
                                 "--problem", str(tmp_path / "nope.pdf")])
    assert result.exit_code != 0


def test_resume_refuses_failed_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: resume must NOT silently restart from parse when state is FAILED.

    The old behavior (via idx_map.get(FAILED, -1)) would set from_stage='parse'
    and overwrite prior progress. The new behavior requires an explicit
    `mcm run --from <stage>` from the user.
    """
    ws_root = tmp_path / "ws"
    monkeypatch.setenv("MCM_WORKSPACE", str(ws_root))
    slug_dir = ws_root / "failed-t"
    slug_dir.mkdir(parents=True)
    state = PaperState(
        paper_slug="failed-t",
        workspace=str(slug_dir),
        current_stage=PipelineStage.FAILED,
        completed_stages=[PipelineStage.PROBLEM_PARSED, PipelineStage.MODELED],
        budget=Budget(paper_slug="failed-t", budget_limit_usd=5.0),
    )
    state.save()

    result = runner.invoke(app, ["resume", "--slug", "failed-t"])
    assert result.exit_code == 4
    assert "FAILED" in result.stdout
    assert "mcm run" in result.stdout
    assert "modeled" in result.stdout     # tells user the last good stage


def test_resume_refuses_failed_state_with_no_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws_root = tmp_path / "ws"
    monkeypatch.setenv("MCM_WORKSPACE", str(ws_root))
    slug_dir = ws_root / "failed-t2"
    slug_dir.mkdir(parents=True)
    state = PaperState(
        paper_slug="failed-t2",
        workspace=str(slug_dir),
        current_stage=PipelineStage.FAILED,
        completed_stages=[],    # failed before anything completed
        budget=Budget(paper_slug="failed-t2", budget_limit_usd=5.0),
    )
    state.save()

    result = runner.invoke(app, ["resume", "--slug", "failed-t2"])
    assert result.exit_code == 4
    assert "Cannot resume" in result.stdout


# ============================================================================
# Smoke tests — every subcommand's --help must load without import errors
# ============================================================================


_EXPECTED_COMMANDS = [
    "start", "resume", "run", "status", "render", "list",
    "rewrite-section", "doctor", "review", "audit-citations", "improve",
    "find-references",
]


@pytest.mark.parametrize("cmd", _EXPECTED_COMMANDS)
def test_subcommand_help_loads(cmd: str) -> None:
    """Every subcommand's --help must succeed; catches missing-import regressions."""
    result = runner.invoke(app, [cmd, "--help"])
    assert result.exit_code == 0, (
        f"`mcm {cmd} --help` failed with exit {result.exit_code}:\n{result.stdout}"
    )
    # Each subcommand's help page mentions its own name
    assert cmd.replace("-", " ") in result.stdout.lower() or cmd in result.stdout.lower()


def test_top_level_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in _EXPECTED_COMMANDS:
        assert cmd in result.stdout, f"`{cmd}` missing from top-level --help"


def test_rewrite_section_rejects_bad_section_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown --section value must error before any LLM call."""
    ws_root = tmp_path / "ws"
    monkeypatch.setenv("MCM_WORKSPACE", str(ws_root))
    slug_dir = ws_root / "rw-t"
    slug_dir.mkdir(parents=True)
    PaperState(
        paper_slug="rw-t",
        workspace=str(slug_dir),
        budget=Budget(paper_slug="rw-t", budget_limit_usd=5.0),
    ).save()

    result = runner.invoke(app, [
        "rewrite-section", "--slug", "rw-t",
        "--section", "not_a_real_section",
        "--skip-preflight",
    ])
    assert result.exit_code == 2
    assert "Unknown section" in result.stdout


def test_rewrite_section_missing_state_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    result = runner.invoke(app, [
        "rewrite-section", "--slug", "does-not-exist",
        "--section", "abstract", "--skip-preflight",
    ])
    assert result.exit_code != 0
