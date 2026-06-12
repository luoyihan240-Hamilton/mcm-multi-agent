"""Environment doctor — upfront checks so users fail before spending money.

Most `mcm start` failures are environmental, not logical:
  - DEEPSEEK_API_KEY not set, wrong, or out of balance
  - pandoc missing (render step will fail)
  - xelatex missing (PDF compile will fail — can still produce .tex)
  - No Chinese font (figures with Chinese labels render as tofu boxes)
  - Python too old

`mcm doctor` runs every check in parallel where possible and prints a
pass/warn/fail table. Exit code:
  0  every check passed or only warnings
  1  at least one fatal check failed

Warnings don't block — users might legitimately skip PDF (--no-pdf) or
accept tofu (English-only labels).
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Literal


Status = Literal["pass", "warn", "fail"]


@dataclass
class CheckResult:
    name: str
    status: Status
    detail: str = ""
    hint: str = ""

    def mark(self) -> str:
        # ASCII-only — Unicode ✓/✗ crash on Windows legacy codepages (gbk etc.)
        return {"pass": "ok", "warn": "!!", "fail": "XX"}[self.status]


# ============================================================================
# Individual checks
# ============================================================================


def check_python_version() -> CheckResult:
    v = sys.version_info
    if v < (3, 11):
        return CheckResult(
            name="Python ≥ 3.11",
            status="fail",
            detail=f"found {v.major}.{v.minor}.{v.micro}",
            hint="Upgrade to Python 3.11+ (pydantic v2 + typer + async features need it).",
        )
    return CheckResult(
        name="Python ≥ 3.11",
        status="pass",
        detail=f"{v.major}.{v.minor}.{v.micro}",
    )


def check_pandoc() -> CheckResult:
    path = shutil.which("pandoc")
    if not path:
        return CheckResult(
            name="pandoc",
            status="fail",
            hint="Install pandoc ≥ 2.0. https://pandoc.org/installing.html\n"
                 "    Windows: `choco install pandoc`\n"
                 "    macOS:   `brew install pandoc`\n"
                 "    Linux:   `apt install pandoc`",
        )
    try:
        out = subprocess.run([path, "--version"], capture_output=True,
                             text=True, timeout=10)
        ver = out.stdout.splitlines()[0] if out.stdout else "unknown"
        return CheckResult(name="pandoc", status="pass", detail=ver)
    except Exception as e:  # noqa: BLE001
        return CheckResult(
            name="pandoc", status="warn",
            detail=f"found at {path} but --version failed: {e}",
        )


def check_xelatex() -> CheckResult:
    path = shutil.which("xelatex")
    if not path:
        return CheckResult(
            name="xelatex",
            status="warn",
            hint=(
                "Install TeX Live / MiKTeX if you want PDF output. Without it, "
                "`mcm start` still produces paper.tex. Compile elsewhere or pass "
                "`--no-pdf`."
            ),
        )
    try:
        out = subprocess.run([path, "--version"], capture_output=True,
                             text=True, timeout=10)
        ver = out.stdout.splitlines()[0] if out.stdout else "unknown"
        return CheckResult(name="xelatex", status="pass", detail=ver)
    except Exception as e:  # noqa: BLE001
        return CheckResult(
            name="xelatex", status="warn",
            detail=f"found at {path} but --version failed: {e}",
        )


def check_chinese_font() -> CheckResult:
    """Ask matplotlib which CJK-capable fonts are installed."""
    try:
        import matplotlib.font_manager as fm
    except ImportError:
        return CheckResult(
            name="Chinese font",
            status="fail",
            hint="matplotlib not installed. Run `pip install -e .` in the repo root.",
        )

    candidates = [
        "SimHei", "Microsoft YaHei", "WenQuanYi Zen Hei",
        "Noto Sans CJK SC", "Source Han Sans SC",
        "Arial Unicode MS", "PingFang SC", "Heiti SC",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    found = [c for c in candidates if c in available]
    if not found:
        return CheckResult(
            name="Chinese font",
            status="warn",
            hint=(
                "No CJK-capable font found. Figures with Chinese labels will "
                "render as tofu boxes. Install one of: SimHei (Win), "
                "PingFang SC (macOS), Noto Sans CJK SC (Linux)."
            ),
        )
    return CheckResult(
        name="Chinese font",
        status="pass",
        detail=f"{len(found)} available (using: {found[0]})",
    )


def check_api_key() -> CheckResult:
    from dotenv import load_dotenv
    load_dotenv()
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return CheckResult(
            name="DEEPSEEK_API_KEY",
            status="fail",
            hint=(
                "Not set. Create .env in the project root with:\n"
                "    DEEPSEEK_API_KEY=sk-...\n"
                "Or export it in your shell. Get a key at "
                "https://platform.deepseek.com."
            ),
        )
    if not key.startswith("sk-"):
        return CheckResult(
            name="DEEPSEEK_API_KEY",
            status="warn",
            detail=f"present but unusual format (len={len(key)})",
            hint="DeepSeek keys normally start with 'sk-'. Verify it's a real key.",
        )
    return CheckResult(
        name="DEEPSEEK_API_KEY",
        status="pass",
        detail=f"set (len={len(key)}, starts with {key[:5]}...)",
    )


async def check_api_reachable() -> CheckResult:
    """Actual network round-trip — only runs if key looks set."""
    from dotenv import load_dotenv
    load_dotenv()
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return CheckResult(
            name="DeepSeek endpoint",
            status="warn",
            detail="skipped (no API key)",
        )
    try:
        from .llm import DeepSeekClient, PreflightFailed, preflight_check
    except Exception as e:  # noqa: BLE001
        return CheckResult(name="DeepSeek endpoint", status="fail", detail=str(e))
    try:
        client = DeepSeekClient()
    except RuntimeError as e:
        return CheckResult(name="DeepSeek endpoint", status="fail", detail=str(e))
    try:
        await preflight_check(client, timeout_sec=15.0)
    except PreflightFailed as e:
        return CheckResult(
            name="DeepSeek endpoint",
            status="fail",
            hint=str(e),
        )
    except Exception as e:  # noqa: BLE001
        return CheckResult(
            name="DeepSeek endpoint",
            status="fail",
            detail=f"unexpected: {e}",
        )
    return CheckResult(name="DeepSeek endpoint", status="pass", detail="reachable, key accepted")


def check_jupyter_kernel() -> CheckResult:
    try:
        import ipykernel  # noqa: F401
        import jupyter_client  # noqa: F401
    except ImportError as e:
        return CheckResult(
            name="Jupyter kernel",
            status="fail",
            detail=str(e),
            hint="Run `pip install -e .` to install jupyter-client + ipykernel.",
        )
    return CheckResult(name="Jupyter kernel", status="pass", detail="ipykernel + jupyter-client installed")


def check_workspace() -> CheckResult:
    from pathlib import Path
    root = Path(os.environ.get("MCM_WORKSPACE", "~/.mcm/workspace")).expanduser()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return CheckResult(
            name="Workspace",
            status="fail",
            detail=f"cannot create {root}: {e}",
            hint="Set MCM_WORKSPACE to a writable path in .env.",
        )
    if not os.access(root, os.W_OK):
        return CheckResult(
            name="Workspace",
            status="fail",
            detail=f"{root} exists but not writable",
        )
    return CheckResult(name="Workspace", status="pass", detail=str(root))


# ============================================================================
# Orchestrator
# ============================================================================


@dataclass
class DoctorReport:
    results: list[CheckResult]

    @property
    def ok(self) -> bool:
        return not any(r.status == "fail" for r in self.results)

    @property
    def fails(self) -> int:
        return sum(1 for r in self.results if r.status == "fail")

    @property
    def warns(self) -> int:
        return sum(1 for r in self.results if r.status == "warn")


async def run_checks(*, skip_network: bool = False) -> DoctorReport:
    """Run every check and return a DoctorReport.

    skip_network: don't hit DeepSeek (for unit tests).
    """
    sync_checks = [
        check_python_version,
        check_workspace,
        check_pandoc,
        check_xelatex,
        check_chinese_font,
        check_jupyter_kernel,
        check_api_key,
    ]
    results = [c() for c in sync_checks]
    if not skip_network:
        results.append(await check_api_reachable())
    return DoctorReport(results=results)
