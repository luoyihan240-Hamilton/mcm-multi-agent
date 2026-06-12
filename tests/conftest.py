"""Pytest fixtures shared across all tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure MCM_WORKSPACE points to a tmp dir so no test touches user state."""
    monkeypatch.setenv("MCM_WORKSPACE", str(tmp_path / ".mcm-ws"))
    # Never let a test hit a real DeepSeek endpoint by default
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key-do-not-use")


@pytest.fixture
def tmp_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "paper-ws"
    ws.mkdir()
    return ws
