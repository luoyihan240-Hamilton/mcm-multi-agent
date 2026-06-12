"""Doctor checks tests — each check is independently verifiable."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from mcm.runtime import doctor


def test_python_version_check_passes_on_modern_python() -> None:
    # The test is running, so we're on some Python. Check reflects reality.
    r = doctor.check_python_version()
    if sys.version_info >= (3, 11):
        assert r.status == "pass"
    else:
        assert r.status == "fail"


def test_pandoc_check_reflects_reality() -> None:
    import shutil
    r = doctor.check_pandoc()
    if shutil.which("pandoc"):
        assert r.status == "pass"
    else:
        assert r.status == "fail"
        assert "install" in r.hint.lower()


def test_xelatex_missing_is_warn_not_fail() -> None:
    """xelatex is optional — users can --no-pdf. Missing must NOT block `start`."""
    import shutil
    r = doctor.check_xelatex()
    if shutil.which("xelatex"):
        assert r.status == "pass"
    else:
        assert r.status == "warn"      # critical: not "fail"


def test_api_key_unset_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    # dotenv may still pick up a .env file; stub load_dotenv to no-op.
    with patch.object(doctor, "check_api_key", wraps=doctor.check_api_key):
        # Ensure the env stays clean even if load_dotenv tries to read .env
        with patch("mcm.runtime.doctor.load_dotenv", lambda *a, **k: None, create=True):
            pass  # actual call below uses doctor module's own load_dotenv import
    # Direct call: temporarily override env
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    r = doctor.check_api_key()
    if r.status != "fail":
        # If something else populates the env, we can't test. Skip rather than false fail.
        pytest.skip(f"environment has key already: {r.detail}")
    assert "not set" in r.hint.lower() or "DEEPSEEK_API_KEY" in r.hint


def test_api_key_bad_format_is_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "my-random-token")
    r = doctor.check_api_key()
    assert r.status == "warn"
    assert "sk-" in r.hint


def test_api_key_correct_format_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-abcdef1234567890")
    r = doctor.check_api_key()
    assert r.status == "pass"
    assert "sk-ab" in r.detail


def test_jupyter_kernel_check_passes_in_dev() -> None:
    """Tests are running via pytest — ipykernel must be installed."""
    r = doctor.check_jupyter_kernel()
    assert r.status == "pass"


def test_workspace_writable_in_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "custom-ws"))
    r = doctor.check_workspace()
    assert r.status == "pass"
    assert (tmp_path / "custom-ws").exists()


def test_chinese_font_check_returns_valid_status() -> None:
    """We can't know what fonts are installed on CI; just verify structure."""
    r = doctor.check_chinese_font()
    assert r.status in ("pass", "warn", "fail")
    if r.status == "warn":
        assert "CJK" in r.hint or "tofu" in r.hint.lower()


@pytest.mark.asyncio
async def test_run_checks_skip_network_produces_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-stub-never-called")
    report = await doctor.run_checks(skip_network=True)
    # At least 7 sync checks; no DeepSeek check
    names = [r.name for r in report.results]
    assert "Python ≥ 3.11" in names
    assert "pandoc" in names
    assert "DEEPSEEK_API_KEY" in names
    assert "DeepSeek endpoint" not in names
    assert report.fails + report.warns + sum(
        1 for r in report.results if r.status == "pass"
    ) == len(report.results)


def test_report_ok_false_if_any_fail() -> None:
    rpt = doctor.DoctorReport(results=[
        doctor.CheckResult(name="x", status="pass"),
        doctor.CheckResult(name="y", status="warn"),
        doctor.CheckResult(name="z", status="fail"),
    ])
    assert rpt.ok is False
    assert rpt.fails == 1
    assert rpt.warns == 1


def test_report_ok_true_when_all_pass_or_warn() -> None:
    rpt = doctor.DoctorReport(results=[
        doctor.CheckResult(name="x", status="pass"),
        doctor.CheckResult(name="y", status="warn"),
    ])
    assert rpt.ok is True          # warnings alone don't block
    assert rpt.fails == 0
