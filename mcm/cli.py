"""mcm CLI — start / resume / run / status / render.

Usage:
  mcm start --slug 2024A --problem problems/2024A.pdf --data data/2024A/
  mcm resume --slug 2024A
  mcm run --slug 2024A --from parse --to render
  mcm status --slug 2024A
  mcm render --slug 2024A
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

# On Windows, zmq + asyncio + ProactorEventLoop don't play nicely. Switch to
# SelectorEventLoop before any kernel work to silence noisy add_reader warnings.
if sys.platform == "win32":
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

from .runtime.llm import DeepSeekClient, PreflightFailed, preflight_check
from .runtime.models import Budget, PaperState, PipelineStage, SectionName
from .runtime.orchestrator import STAGE_ORDER, run_pipeline

app = typer.Typer(help="mcm-multi-agent: automated CUMCM paper generation.")
console = Console()


def _setup_logging(verbose: bool) -> None:
    load_dotenv()
    level = logging.DEBUG if verbose else logging.INFO
    # MCM_NO_RICH_LOG=1 fallback: Rich's RichHandler uses the Win32 Console API
    # directly and crashes with UnicodeEncodeError when stdout is redirected to
    # a file or piped through a non-UTF-8 console. Set this when running
    # non-interactively on Windows.
    # P3: Also auto-activate no-rich mode on Windows when terminal encoding is not UTF-8
    # (e.g. GBK/CP936), to avoid crashes from special Unicode chars in task names.
    import locale
    _is_non_utf8_windows = (
        sys.platform == "win32"
        and (locale.getpreferredencoding(False) or "").lower() not in ("utf-8", "utf8")
    )
    if os.environ.get("MCM_NO_RICH_LOG") == "1" or _is_non_utf8_windows:
        handler: logging.Handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    else:
        handler = RichHandler(console=console, rich_tracebacks=True, show_path=False)
    logging.basicConfig(level=level, format="%(message)s", handlers=[handler])


def _workspace_root() -> Path:
    root = os.environ.get("MCM_WORKSPACE", "~/.mcm/workspace")
    return Path(root).expanduser().resolve()


_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")


def _validate_slug(slug: str) -> str:
    if not _SLUG_RE.match(slug):
        raise typer.BadParameter(
            f"Invalid slug {slug!r}: use letters/digits/_- only, start with alnum, ≤64 chars."
        )
    return slug


def _workspace_for(slug: str) -> Path:
    slug = _validate_slug(slug)
    ws = _workspace_root() / slug
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _load_state(slug: str) -> PaperState:
    ws = _workspace_for(slug)
    state_path = ws / "paper_state.json"
    if not state_path.exists():
        raise typer.BadParameter(f"No state found for slug {slug!r}. Run `mcm start` first.")
    return PaperState.load(state_path)


# P6: slug → contest_slug 推断（用于 --apply-feedback）
# 支持格式：
#   cumcm2021a-v14   → CUMCM-2021-A
#   mcm2023b-v2      → MCM-2023-B
#   tongjian2024-v1  → TONGJIAN-2024
_CONTEST_SLUG_RE = re.compile(
    r"^(cumcm|mcm|tongjian|icm)"  # 赛制
    r"(\d{4})"                     # 年份
    r"([a-f])?"                    # 题目字母（可选）
    r"[-_]",                       # 分隔符
    re.IGNORECASE,
)


def _infer_contest_slug(slug: str) -> str | None:
    """从 paper slug 推断 contest_slug（如 'CUMCM-2021-A'）。

    用于 --apply-feedback 时确定本次 run 属于哪场比赛。
    无法识别时返回 None。
    """
    m = _CONTEST_SLUG_RE.match(slug)
    if not m:
        return None
    contest = m.group(1).upper()
    year = m.group(2)
    letter = (m.group(3) or "").upper()
    if letter:
        return f"{contest}-{year}-{letter}"
    return f"{contest}-{year}"


def _collect_data_paths(data_arg: Path | None) -> list[Path]:
    if data_arg is None:
        return []
    p = data_arg.expanduser().resolve()
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(
            f for f in p.iterdir()
            if f.is_file() and f.suffix.lower() in {".csv", ".xlsx", ".txt", ".json", ".parquet"}
        )
    raise typer.BadParameter(f"Data path does not exist: {p}")


@app.command()
def start(
    slug: str = typer.Option(..., help="Paper slug (unique identifier)."),
    problem: Path = typer.Option(..., exists=True, help="Problem PDF/TXT path."),
    data: Path | None = typer.Option(None, help="Data file or directory."),
    data_spec: Path | None = typer.Option(
        None, "--data-spec",
        help="YAML file with domain rules + absolute file paths + column meanings (P0-1).",
    ),
    contest: str = typer.Option(
        "cumcm", "--contest",
        help="Contest type: cumcm (国赛,中文) or meisai (MCM/ICM,英文).",
    ),
    budget: float = typer.Option(
        float(os.environ.get("MCM_BUDGET_USD", "15")),
        help="Budget limit in USD.",
    ),
    to_stage: str = typer.Option("render", help=f"Run through stage. Valid: {STAGE_ORDER}"),
    no_pdf: bool = typer.Option(False, help="Skip PDF compile (only produce .tex)."),
    no_docx: bool = typer.Option(False, help="Skip docx generation (default: produce .docx)."),
    force: bool = typer.Option(False, help="Bypass content quality guard at render."),
    no_reconcile: bool = typer.Option(
        False, "--no-reconcile",
        help="Skip the reconcile stage (P0-3, default: enabled). Use only "
             "when you want to preserve hand-edited section text exactly.",
    ),
    no_critique: bool = typer.Option(
        False, "--no-critique",
        help="Skip the DeepSeek heterogeneous critic stage (P2-4, default: enabled).",
    ),
    skip_preflight: bool = typer.Option(
        False, "--skip-preflight",
        help="Skip the API-key sanity ping (not recommended).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Start a new paper project from a problem file + data."""
    _setup_logging(verbose)

    from .skills.registry import available_contests
    if contest not in available_contests():
        console.print(
            f"[red]Unknown contest {contest!r}.[/red] "
            f"Available: {available_contests()}"
        )
        raise typer.Exit(code=2)

    # P0-1: load --data-spec if given. fail-loud on parse errors.
    data_spec_payload: dict | None = None
    if data_spec is not None:
        from .runtime.data_spec import DataSpec
        try:
            spec_obj = DataSpec.load(data_spec)
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]--data-spec parse failed:[/red] {e}")
            raise typer.Exit(code=2)
        data_spec_payload = spec_obj.model_dump(exclude_none=False)
        console.print(
            f"[dim]Loaded data-spec from {data_spec}: "
            f"{len(spec_obj.data_files)} file(s), "
            f"{len(spec_obj.domain.rules)} rule group(s)[/dim]"
        )

    ws = _workspace_for(slug)
    # P3-A: 若 workspace 已有 paper_state.json 且含 seeded_coder_plan，保留 seed
    existing_seeded_plan: dict = {}
    _existing_state_path = ws / "paper_state.json"
    if _existing_state_path.exists():
        try:
            import json as _json
            _raw = _json.loads(_existing_state_path.read_text(encoding="utf-8"))
            existing_seeded_plan = _raw.get("seeded_coder_plan", {})
            if existing_seeded_plan:
                console.print(
                    f"[dim]Found seeded_coder_plan with {sum(len(v) for v in existing_seeded_plan.values())} tasks "
                    f"({', '.join(f'{k}:{len(v)}' for k, v in existing_seeded_plan.items())})[/dim]"
                )
        except Exception:
            pass

    state = PaperState(
        paper_slug=slug,
        workspace=str(ws),
        contest=contest,  # type: ignore[arg-type]
        budget=Budget(paper_slug=slug, budget_limit_usd=budget),
        data_spec=data_spec_payload,
        seeded_coder_plan=existing_seeded_plan,  # P3-A: 保留 seed
    )
    state.save()

    data_paths = _collect_data_paths(data)
    console.print(
        f"[bold green]Starting paper[/bold green] [cyan]{slug}[/cyan] "
        f"([magenta]{contest}[/magenta]) in {ws} with budget ${budget:.2f}"
    )
    console.print(f"Problem: {problem}")
    console.print(f"Data files: {len(data_paths)}")

    try:
        client = DeepSeekClient()
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]. Set DEEPSEEK_API_KEY in .env and retry.")
        raise typer.Exit(code=2)

    # Preflight: one tiny call to verify auth + network before we burn time.
    # The failure-fast mode — 3 seconds to discover a bad key vs 10 minutes of
    # pipeline work that dies halfway.
    if not skip_preflight:
        console.print("[dim]Preflight: verifying DeepSeek endpoint...[/dim]")
        try:
            asyncio.run(preflight_check(client))
        except PreflightFailed as e:
            console.print(f"[red]Preflight failed:[/red] {e}")
            raise typer.Exit(code=2)
        console.print("[dim green]  ok[/dim green]")

    asyncio.run(
        run_pipeline(
            state,
            problem_path=problem,
            data_paths=data_paths,
            client=client,
            from_stage="parse",
            to_stage=to_stage,
            produce_pdf=not no_pdf,
            produce_docx=not no_docx,
            force_render=force,
            skip_reconcile=no_reconcile,
            skip_critique=no_critique,
        )
    )

    _print_status(state)


@app.command()
def resume(
    slug: str = typer.Option(..., help="Paper slug."),
    to_stage: str = typer.Option("render", help=f"Run through stage. Valid: {STAGE_ORDER}"),
    no_pdf: bool = typer.Option(False, help="Skip PDF compile."),
    no_docx: bool = typer.Option(False, help="Skip docx generation."),
    force: bool = typer.Option(False, help="Bypass content quality guard at render."),
    extend_budget: float = typer.Option(
        0.0, "--extend-budget",
        help=(
            "Add this many USD to the budget before resuming. "
            "Use after a BudgetExceeded failure to give the pipeline more headroom. "
            "Example: --extend-budget 5.0 adds $5 to the current limit."
        ),
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Resume a paused paper project from its last persisted stage."""
    _setup_logging(verbose)
    state = _load_state(slug)
    console.print(f"Resuming [cyan]{slug}[/cyan] at stage [yellow]{state.current_stage}[/yellow]")

    # Determine next stage. Map each "completed" stage → its index in STAGE_ORDER.
    # FAILED is special: we cannot silently restart from parse (that would
    # overwrite all prior progress). The user must explicitly choose via
    # `mcm run --from <stage>`.
    idx_map = {PipelineStage.INIT: -1,
               PipelineStage.PROBLEM_PARSED: 0,
               PipelineStage.MODELED: 1,
               PipelineStage.CODED: 2,
               PipelineStage.PLOTTED: 3,
               PipelineStage.WRITTEN: 4,
               PipelineStage.RENDERED: 5}

    if state.current_stage == PipelineStage.FAILED:
        last_good = state.completed_stages[-1] if state.completed_stages else None
        if last_good is None:
            console.print(
                "[red]Cannot resume: state is FAILED with no completed stages.[/red]\n"
                "Use `mcm start` to restart, or inspect paper_state.json."
            )
            raise typer.Exit(code=4)
        console.print(
            f"[yellow]State is FAILED. Last completed stage: {last_good.value}.[/yellow]\n"
            f"Use `mcm run --slug {slug} --from <stage> --to <stage>` to retry explicitly."
        )
        raise typer.Exit(code=4)

    completed_idx = idx_map.get(state.current_stage, -1)
    next_idx = completed_idx + 1
    if next_idx >= len(STAGE_ORDER):
        console.print("[green]Nothing to do — all stages already completed.[/green]")
        return
    from_stage = STAGE_ORDER[next_idx]

    # P8-C: explicit budget extension before run_pipeline's auto-guard kicks in
    if extend_budget > 0:
        state.budget.extend(extend_budget)
        console.print(
            f"[yellow]Budget extended +${extend_budget:.2f} → "
            f"new limit ${state.budget.budget_limit_usd:.2f} "
            f"(consumed ${state.budget.consumed_usd:.2f})[/yellow]"
        )

    client = DeepSeekClient()
    asyncio.run(
        run_pipeline(
            state, client=client, from_stage=from_stage, to_stage=to_stage,
            produce_pdf=not no_pdf, produce_docx=not no_docx, force_render=force,
        )
    )
    _print_status(state)


@app.command()
def run(
    slug: str = typer.Option(...),
    from_stage: str = typer.Option(..., "--from", help=f"Valid: {STAGE_ORDER}"),
    to_stage: str = typer.Option(..., "--to", help=f"Valid: {STAGE_ORDER}"),
    no_pdf: bool = typer.Option(False),
    no_docx: bool = typer.Option(False),
    force: bool = typer.Option(False, help="Bypass content quality guard at render."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Re-run a specific range of stages."""
    _setup_logging(verbose)
    state = _load_state(slug)
    client = DeepSeekClient()
    asyncio.run(
        run_pipeline(
            state, client=client, from_stage=from_stage, to_stage=to_stage,
            produce_pdf=not no_pdf, produce_docx=not no_docx, force_render=force,
        )
    )
    _print_status(state)


@app.command()
def status(slug: str = typer.Option(...)) -> None:
    """Show current paper state + budget + artifacts."""
    state = _load_state(slug)
    _print_status(state)


@app.command()
def doctor(
    skip_network: bool = typer.Option(
        False, "--skip-network",
        help="Don't hit the DeepSeek endpoint (useful offline).",
    ),
) -> None:
    """Pre-flight all environmental dependencies and exit 1 on fatal gaps.

    Run this once after install (or whenever `mcm start` fails with obscure
    errors). Covers: Python version, pandoc, xelatex, Chinese font,
    Jupyter kernel, workspace permissions, API key, DeepSeek reachability.
    """
    import asyncio as _asyncio

    from .runtime.doctor import run_checks

    load_dotenv()
    report = _asyncio.run(run_checks(skip_network=skip_network))

    table = Table(title="mcm doctor")
    table.add_column("", width=2)
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    for r in report.results:
        color = {"pass": "green", "warn": "yellow", "fail": "red"}[r.status]
        table.add_row(
            f"[{color}]{r.mark()}[/{color}]",
            r.name,
            f"[{color}]{r.status}[/{color}]",
            r.detail,
        )
    console.print(table)

    # Hints for anything that didn't pass
    for r in report.results:
        if r.status == "pass":
            continue
        if r.hint:
            console.print(
                f"\n[bold]{r.name}:[/bold] {r.hint}"
            )

    console.print(
        f"\n[bold]Summary:[/bold] {report.fails} fail(s), {report.warns} warn(s)"
    )
    if not report.ok:
        raise typer.Exit(code=1)


@app.command(name="rewrite-section")
def rewrite_section_cmd(
    slug: str = typer.Option(..., help="Paper slug."),
    section: str = typer.Option(
        ..., help=f"Section name. One of: {[s.value for s in SectionName]}",
    ),
    sub_id: str = typer.Option(
        "", "--sub-id",
        help="Sub-problem id (required for model_build / model_solve).",
    ),
    skip_preflight: bool = typer.Option(False, "--skip-preflight"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Regenerate one section in place without re-running the full pipeline.

    Useful when the Abstract or Problem Analysis came out wrong — rewrite just
    that section, then re-render.
    """
    _setup_logging(verbose)
    import asyncio as _asyncio

    from .agents.section_rewrite import SectionRewriteError, rewrite_section
    from .runtime.llm import tracked_caller

    state = _load_state(slug)
    try:
        sec = SectionName(section)
    except ValueError:
        console.print(
            f"[red]Unknown section {section!r}[/red]. "
            f"Valid: {[s.value for s in SectionName]}"
        )
        raise typer.Exit(code=2)

    client = DeepSeekClient()
    if not skip_preflight:
        try:
            _asyncio.run(preflight_check(client))
        except PreflightFailed as e:
            console.print(f"[red]Preflight failed:[/red] {e}")
            raise typer.Exit(code=2)

    caller = tracked_caller(client, state.budget, agent_name=f"rewrite:{section}")
    try:
        draft = _asyncio.run(
            rewrite_section(state, sec, llm=caller, sub_problem_id=sub_id)
        )
    except SectionRewriteError as e:
        console.print(f"[red]Rewrite failed:[/red] {e}")
        raise typer.Exit(code=3)

    state.save()
    console.print(
        f"[green]Rewrote[/green] {section}"
        f"{'/' + sub_id if sub_id else ''}: "
        f"{draft.word_count} chars, ${state.budget.consumed_usd:.3f} total."
    )
    console.print(
        "[dim]Run `mcm render --slug {slug}` to rebuild the PDF.[/dim]".format(slug=slug)
    )


@app.command()
def improve(
    slug: str = typer.Option(..., help="Paper slug."),
    max_rounds: int = typer.Option(
        3, "--max-rounds", min=1, max=10,
        help="Max review→rewrite cycles (default 3).",
    ),
    skip_preflight: bool = typer.Option(False, "--skip-preflight"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Iterative review → targeted rewrite → re-review until APPROVE or plateau.

    Each round: groups the latest review's CRITICAL/HIGH issues by section,
    runs `rewrite-section` with reviewer guidance for each flagged section,
    then re-reviews. Stops on APPROVE, plateau (no severity reduction), or
    `--max-rounds`. Every ReviewCard is appended to state — `mcm review`
    afterwards shows the final card.
    """
    _setup_logging(verbose)
    import asyncio as _asyncio

    from .runtime.improve import improve_loop

    state = _load_state(slug)
    if not state.sections:
        console.print(
            "[red]No sections drafted yet.[/red] Run `mcm start` / "
            "`mcm run` through at least the `write` stage first."
        )
        raise typer.Exit(code=2)

    client = DeepSeekClient()
    if not skip_preflight:
        try:
            _asyncio.run(preflight_check(client))
        except PreflightFailed as e:
            console.print(f"[red]Preflight failed:[/red] {e}")
            raise typer.Exit(code=2)

    cost_before = state.budget.consumed_usd
    report = _asyncio.run(
        improve_loop(state, client=client, max_rounds=max_rounds)
    )
    cost_total = state.budget.consumed_usd - cost_before

    console.rule(f"[bold]improve · {slug}[/bold]")
    verdict_color = {
        "approve": "green", "revise": "yellow", "reject": "red",
    }.get(report.final_verdict.value, "white")
    console.print(
        f"Final verdict: [{verdict_color}]{report.final_verdict.value.upper()}[/]"
    )
    console.print(
        f"Readiness:     {report.initial_readiness:.2f} → {report.final_readiness:.2f}"
    )
    console.print(f"Stopped:       {report.stopped_reason}")
    console.print(f"Total cost:    ${cost_total:.3f}")

    table = Table(title=f"{len(report.rounds)} round(s)")
    table.add_column("Round")
    table.add_column("Rewrites")
    table.add_column("Verdict")
    table.add_column("Readiness")
    table.add_column("Cost")
    for r in report.rounds:
        rewrite_str = (
            ", ".join(f"{s.value}{'/' + sid if sid else ''}" for s, sid in r.rewrites)
            or "—"
        )
        if r.post_card is not None:
            v_color = {"approve": "green", "revise": "yellow", "reject": "red"}.get(
                r.post_card.verdict.value, "white",
            )
            verdict_str = f"[{v_color}]{r.post_card.verdict.value}[/]"
            readiness_str = f"{r.post_card.estimated_readiness:.2f}"
        else:
            verdict_str = "—"
            readiness_str = "—"
        table.add_row(
            str(r.round_num),
            rewrite_str,
            verdict_str,
            readiness_str,
            f"${r.cost_delta_usd:.3f}",
        )
        for f in r.rewrite_failures:
            table.add_row("", f"[red]✗ {f[:60]}[/red]", "", "", "")
    console.print(table)

    console.print(
        f"\n[dim]Run `mcm render --slug {slug}` to rebuild PDF, or `mcm "
        f"review --slug {slug}` to view full card details.[/dim]"
    )

    # Exit code: 0 if final verdict APPROVE, 1 otherwise. Lets CI scripts gate.
    if report.final_verdict != _final_approve_value():
        raise typer.Exit(code=1)


def _final_approve_value():
    """Lazy import to avoid circular and keep cli.py self-contained at top."""
    from .runtime.models import ReviewVerdict
    return ReviewVerdict.APPROVE


@app.command(name="find-references")
def find_references_cmd(
    slug: str = typer.Option(..., help="Paper slug."),
    top_k: int = typer.Option(15, "--top-k", min=1, max=50,
                              help="Keep this many citations after dedup."),
    skip_preflight: bool = typer.Option(False, "--skip-preflight"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Extract keywords from the problem and pull real references from Semantic Scholar.

    Populates `state.citations` with entries that carry provenance hashes, so
    a subsequent `mcm audit-citations` has real data to verify. Safe to run
    multiple times — new results dedupe against existing citations.
    """
    _setup_logging(verbose)
    import asyncio as _asyncio

    from .agents.literature import find_literature, merge_citations
    from .runtime.llm import tracked_caller

    state = _load_state(slug)
    if state.problem is None:
        console.print(
            "[red]No parsed problem yet.[/red] Run `mcm start` (at least "
            "through the parse stage) first."
        )
        raise typer.Exit(code=2)

    client = DeepSeekClient()
    if not skip_preflight:
        try:
            _asyncio.run(preflight_check(client))
        except PreflightFailed as e:
            console.print(f"[red]Preflight failed:[/red] {e}")
            raise typer.Exit(code=2)

    caller = tracked_caller(client, state.budget, agent_name="literature")
    before_count = len(state.citations)
    citations, report = _asyncio.run(
        find_literature(state.problem, llm=caller, top_k=top_k)
    )
    state.citations = merge_citations(state.citations, citations)
    state.save()

    console.rule(f"[bold]find-references · {slug}[/bold]")
    console.print(report.summary())
    console.print(
        f"state.citations: {before_count} → {len(state.citations)} "
        f"(net new: {len(state.citations) - before_count})"
    )
    if state.citations:
        table = Table(title="Top citations")
        table.add_column("ID")
        table.add_column("Year")
        table.add_column("Title")
        table.add_column("Venue")
        for c in state.citations[-min(top_k, 10):]:
            table.add_row(
                c.id, str(c.year) if c.year else "—",
                c.title[:60], c.venue[:30],
            )
        console.print(table)
    console.print(
        f"\n[dim]Next: `mcm audit-citations --slug {slug}` to verify these "
        "against Crossref + Semantic Scholar.[/dim]"
    )


@app.command(name="find-references")
def find_references_cmd(
    slug: str = typer.Option(..., help="Paper slug."),
    max_queries: int = typer.Option(
        6, "--max-queries", min=1, max=12,
        help="Maximum number of search queries to issue.",
    ),
    top_k: int = typer.Option(
        15, "--top-k", min=1, max=50,
        help="Maximum number of citations to retain after dedup.",
    ),
    skip_preflight: bool = typer.Option(False, "--skip-preflight"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Mine references via Semantic Scholar based on the parsed ProblemSpec.

    Each citation carries a provenance hash so `mcm audit-citations` can
    later confirm it was sourced from a real search result, not invented.
    Cheap: one chat-tier LLM call to design queries, then connector calls.
    """
    _setup_logging(verbose)
    import asyncio as _asyncio

    from .agents.literature import find_literature, merge_citations
    from .runtime.llm import tracked_caller

    state = _load_state(slug)
    if state.problem is None:
        console.print(
            "[red]No problem parsed yet.[/red] Run `mcm start ... --to-stage parse` "
            "or full pipeline first."
        )
        raise typer.Exit(code=2)

    client = DeepSeekClient()
    if not skip_preflight:
        try:
            _asyncio.run(preflight_check(client))
        except PreflightFailed as e:
            console.print(f"[red]Preflight failed:[/red] {e}")
            raise typer.Exit(code=2)

    caller = tracked_caller(client, state.budget, agent_name="literature")
    citations, report = _asyncio.run(
        find_literature(
            state.problem, llm=caller,
            max_queries=max_queries, top_k=top_k,
        )
    )

    before_count = len(state.citations)
    state.citations = merge_citations(list(state.citations), citations)
    state.save()
    added = len(state.citations) - before_count

    console.rule(f"[bold]find-references · {slug}[/bold]")
    console.print(report.summary())
    console.print(f"\nTotal citations in state: [bold]{len(state.citations)}[/bold] "
                  f"({added} new this run)")

    if citations:
        table = Table(title="Top citations added")
        table.add_column("ID")
        table.add_column("Year")
        table.add_column("Title")
        table.add_column("Venue")
        for c in citations[:10]:
            table.add_row(
                c.id,
                str(c.year) if c.year else "—",
                c.title[:60],
                c.venue[:30] or "—",
            )
        console.print(table)

    if report.query_errors:
        console.print("[yellow]Query errors (non-fatal):[/yellow]")
        for err in report.query_errors[:5]:
            console.print(f"  - {err[:120]}")

    console.print(
        f"\n[dim]Run `mcm audit-citations --slug {slug}` to verify each "
        "citation against Crossref + Semantic Scholar.[/dim]"
    )


@app.command(name="audit-citations")
def audit_citations_cmd(
    slug: str = typer.Option(..., help="Paper slug."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Verify every citation in state.citations against Semantic Scholar + Crossref.

    No DeepSeek calls — purely connector-driven, so it does not touch the budget.
    Reports VERIFIED / METADATA_MISMATCH / NOT_FOUND / UNVERIFIABLE per citation.
    """
    _setup_logging(verbose)
    import asyncio as _asyncio

    from .agents.citation_auditor import CitationAuditor, CitationStatus

    state = _load_state(slug)
    if not state.citations:
        console.print(
            "[yellow]No citations to audit yet.[/yellow] Once Writer / "
            "future literature agents start populating state.citations, "
            "this command will check each one."
        )
        return

    auditor = CitationAuditor()
    report = _asyncio.run(auditor.audit(list(state.citations)))

    table = Table(title=f"Citation audit · {slug}")
    table.add_column("Citation")
    table.add_column("Status")
    table.add_column("Notes")

    color = {
        CitationStatus.VERIFIED.value: "green",
        CitationStatus.METADATA_MISMATCH.value: "yellow",
        CitationStatus.UNVERIFIABLE.value: "yellow",
        CitationStatus.NOT_FOUND.value: "red",
    }
    for c in report.checks:
        col = color.get(c.status.value, "white")
        table.add_row(
            c.citation_id,
            f"[{col}]{c.status.value}[/{col}]",
            c.notes[:80],
        )
    console.print(table)
    console.print("\n" + report.summary())

    if report.fabrication_count > 0:
        console.print(
            f"\n[red bold]WARNING:[/red bold] {report.fabrication_count} "
            "fabrication suspect(s). Do NOT submit until investigated."
        )
        raise typer.Exit(code=1)


@app.command()
def review(
    slug: str = typer.Option(..., help="Paper slug."),
    skip_preflight: bool = typer.Option(False, "--skip-preflight"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the Reviewer agent and append a new ReviewCard to state.

    Safe to call multiple times — each run appends a new card so you can see
    how the paper evolved over revisions.
    """
    _setup_logging(verbose)
    import asyncio as _asyncio

    from .runtime.orchestrator import stage_review

    state = _load_state(slug)
    if not state.sections:
        console.print(
            "[red]No sections drafted yet.[/red] Run `mcm start` / `mcm run` "
            "through at least the `write` stage first."
        )
        raise typer.Exit(code=2)

    client = DeepSeekClient()
    if not skip_preflight:
        try:
            _asyncio.run(preflight_check(client))
        except PreflightFailed as e:
            console.print(f"[red]Preflight failed:[/red] {e}")
            raise typer.Exit(code=2)

    _asyncio.run(stage_review(state, client=client))
    card = state.review_cards[-1]

    # Pretty-print the card
    verdict_color = {
        "approve": "green", "revise": "yellow", "reject": "red",
    }.get(card.verdict.value, "white")
    console.rule(f"[bold]Review card {card.run_id}[/bold]")
    console.print(
        f"Verdict:   [{verdict_color}]{card.verdict.value.upper()}[/{verdict_color}]"
    )
    console.print(f"Readiness: {card.estimated_readiness:.2f}")
    console.print(f"Model:     {card.model_used}")
    console.print(f"Comment:   {card.overall_comment}")

    if card.issues:
        table = Table(title=f"{len(card.issues)} issue(s)")
        table.add_column("Severity")
        table.add_column("Section")
        table.add_column("Issue")
        table.add_column("Suggestion")
        severity_color = {
            "critical": "red", "high": "yellow",
            "medium": "blue", "low": "dim",
        }
        for iss in card.issues:
            sec = iss.section.value + (f"/{iss.sub_problem_id}" if iss.sub_problem_id else "")
            table.add_row(
                f"[{severity_color.get(iss.severity.value, 'white')}]"
                f"{iss.severity.value}[/]",
                sec,
                iss.issue[:80],
                iss.suggestion[:80],
            )
        console.print(table)

    console.print(
        f"\n[dim]Budget so far: ${state.budget.consumed_usd:.3f}. "
        f"Rewrite a flagged section with `mcm rewrite-section --slug {slug} "
        f"--section <name>`.[/dim]"
    )


@app.command()
def render(
    slug: str = typer.Option(...),
    no_pdf: bool = typer.Option(False),
    no_docx: bool = typer.Option(False),
    force: bool = typer.Option(False, help="Bypass content quality guard."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Render the current state to LaTeX + PDF without re-running other stages."""
    _setup_logging(verbose)
    state = _load_state(slug)
    from .render.latex import render as _do_render
    from .runtime.quality import ContentTooThin, guard

    try:
        q = guard(state, force=force)
        if not q.ok:
            console.print(f"[yellow]Rendering with --force despite issues:[/yellow]\n{q.summary()}")
    except ContentTooThin as e:
        console.print(f"[red]Quality guard blocked render:[/red]\n{e}")
        raise typer.Exit(code=3)

    report = _do_render(state, produce_pdf=not no_pdf, produce_docx=not no_docx)
    if report.ok:
        state.current_stage = PipelineStage.RENDERED
        if PipelineStage.RENDERED not in state.completed_stages:
            state.completed_stages.append(PipelineStage.RENDERED)
        state.save()
        console.print(f"[green]Rendered[/green]: {report.tex_path}")
        if report.docx_path:
            console.print(f"[green]DOCX[/green]:     {report.docx_path}")
        if report.pdf_path:
            console.print(f"[green]PDF[/green]:      {report.pdf_path}")
        for w in report.docx_warnings:
            console.print(f"[yellow]docx warn:[/yellow] {w[:500]}")
    else:
        console.print(f"[red]Render failed[/red]: {report.message}")
        console.print(f"TeX saved at: {report.tex_path}")
        for w in report.xelatex_warnings:
            console.print(w[:2000])
        for w in report.docx_warnings:
            console.print(f"[yellow]docx warn:[/yellow] {w[:500]}")
        raise typer.Exit(code=1)


@app.command()
def list() -> None:
    """List all paper projects in the workspace."""
    root = _workspace_root()
    if not root.exists():
        console.print(f"[yellow]No workspace yet at {root}[/yellow]")
        return
    table = Table(title=f"Papers in {root}")
    table.add_column("Slug")
    table.add_column("Stage")
    table.add_column("Budget")
    table.add_column("Sections")
    table.add_column("Figures")
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        sp = sub / "paper_state.json"
        if not sp.exists():
            continue
        try:
            s = PaperState.load(sp)
            table.add_row(
                s.paper_slug,
                s.current_stage.value,
                f"${s.budget.consumed_usd:.2f}/${s.budget.budget_limit_usd:.2f}",
                str(len(s.sections)),
                str(len(s.figures)),
            )
        except Exception as e:  # noqa: BLE001
            table.add_row(sub.name, f"[red]corrupt: {e}[/red]", "-", "-", "-")
    console.print(table)


@app.command()
def blame(
    slug: str = typer.Option(..., help="Paper slug."),
    output: str = typer.Option(
        "", "--output", "-o",
        help="Write markdown report to this file (default: <workspace>/blame_report.md).",
    ),
    apply_feedback: bool = typer.Option(
        False, "--apply-feedback",
        help=(
            "After generating the blame report, collect instinct signals from this run "
            "and write back to knowledge/*.yaml (updates confidence / validated_by / "
            "counter_examples / status). Requires --slug to match a known contest "
            "(e.g. cumcm2021a-v14 → CUMCM-2021-A). Use with caution: modifies files "
            "under ~/.claude/skills/auto-mcm/knowledge/."
        ),
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Generate accountability report — trace every failure to its root cause.

    Analyzes trace/*.jsonl + paper_state.json and produces a structured report:
      1. 失败 task 归因 (root cause classification)
      2. Plan vs Actual 对比 (hint constraints vs code implementation)
      3. Critique 命中率 (predicted issues vs actual failures)

    With --apply-feedback: automatically updates instinct YAML files based on
    the L3验证 task outcomes in this run (confidence / validated_by / status).
    """
    _setup_logging(verbose)
    state_path = _workspace_root() / slug / "paper_state.json"
    if not state_path.exists():
        console.print(f"[red]Paper '{slug}' not found at {state_path}[/red]")
        raise typer.Exit(1)

    from .runtime.blame import generate_blame_report
    from .runtime.models import PaperState as _PS

    state = _PS.load(state_path)
    report = generate_blame_report(state)
    md = report.to_markdown()

    # Save to file
    report_path = Path(output) if output else Path(state.workspace) / "blame_report.md"
    report_path.write_text(md, encoding="utf-8")

    # Rich summary to console
    console.rule(f"[bold]blame · {slug}[/bold]")
    console.print(
        f"Tasks: [cyan]{report.total_tasks}[/cyan] total | "
        f"[red]{report.failed_tasks}[/red] failed | "
        f"[yellow]{report.skipped_tasks}[/yellow] skipped"
    )
    if report.plan_actual_gaps:
        n_absent  = sum(1 for g in report.plan_actual_gaps if g.gap_type == "constraint_absent")
        n_skipped = sum(1 for g in report.plan_actual_gaps if g.gap_type == "task_skipped")
        console.print(
            f"Plan vs Actual: [red]{n_absent}[/red] constraint gap(s), "
            f"[yellow]{n_skipped}[/yellow] skipped task(s)"
        )
    if report.critique_hits:
        hit_n = sum(1 for c in report.critique_hits if c.observed)
        console.print(
            f"Critique hit rate: [green]{hit_n}[/green]/{len(report.critique_hits)}"
        )
    # P3-D: 分层指标摘要
    if report.layered_metrics is not None:
        m = report.layered_metrics
        n = max(1, m.total_tasks)
        console.print(
            f"Layered eff: L1=[cyan]{100*m.l1_execution//n}%[/cyan]"
            f" L2=[cyan]{100*m.l2_data//n}%[/cyan]"
            f" L3=[yellow]{100*m.l3_physical//n}%[/yellow]"
            f" L4=[{'green' if m.l4_consistent/n > 0.7 else 'red'}]{100*m.l4_consistent//n}%[/{'green' if m.l4_consistent/n > 0.7 else 'red'}]"
        )
    console.print(f"\n[dim]{report.summary}[/dim]")
    console.print(f"\n[green]Full report → {report_path}[/green]")

    # --apply-feedback: collect signals and write back to YAML
    if apply_feedback:
        contest_slug = _infer_contest_slug(slug)
        if not contest_slug:
            console.print(
                "[yellow]--apply-feedback: cannot infer contest slug from "
                f"'{slug}' (expected pattern like cumcm2021a-v14 or mcm2023b-v2). "
                "Skipping feedback.[/yellow]"
            )
        else:
            from .runtime.instinct_feedback import apply_signals_to_yaml, collect_run_signals
            signals = collect_run_signals(state, contest_slug)
            if not signals:
                console.print(
                    "[dim]--apply-feedback: no [L3验证] tasks found in this run — "
                    "nothing to feed back.[/dim]"
                )
            else:
                console.rule("[bold]instinct feedback[/bold]")
                console.print(
                    f"Collected [cyan]{len(signals)}[/cyan] signal(s) for "
                    f"[magenta]{contest_slug}[/magenta]"
                )
                results = apply_signals_to_yaml(signals)
                changed = [r for r in results if r.changed()]
                unchanged = [r for r in results if not r.changed()]
                for r in changed:
                    status_part = (
                        f" [bold]{r.old_status}→{r.new_status}[/bold]"
                        if r.old_status != r.new_status else ""
                    )
                    conf_color = "green" if r.new_confidence > r.old_confidence else "red"
                    console.print(
                        f"  [cyan]{r.instinct_id}[/cyan]{status_part} "
                        f"conf [{conf_color}]{r.old_confidence:.2f}→{r.new_confidence:.2f}[/{conf_color}]"
                        + (" +validated_by" if r.validated_by_added else "")
                        + (" +counter_example" if r.counter_added else "")
                    )
                if unchanged:
                    console.print(
                        f"  [dim]{len(unchanged)} instinct(s) unchanged[/dim]"
                    )
                console.print(
                    f"[green]Feedback applied: {len(changed)} updated, "
                    f"{len(unchanged)} unchanged.[/green]"
                )


@app.command(name="plan-seed")
def plan_seed(
    source_slug: str = typer.Option(..., "--from", help="Source paper slug to extract plan from."),
    target_slug: str = typer.Option(..., "--to", help="Target paper slug to seed plan into."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """P3-A: 受控重跑 — 从已有 run 提取 coder plan，注入到新 slug。

    用法：
      mcm plan-seed --from cumcm2021a-v5 --to cumcm2021a-v6c

    效果：v6c 的 stage_code 跳过 LLM plan，直接复用 v5 的 task 结构，
    唯一变量是框架修复（instinct 注入等），而非 plan 随机性。
    """
    _setup_logging(verbose)
    from .runtime.models import PaperState as _PS

    # 读 source 的 paper_state
    src_path = _workspace_root() / source_slug / "paper_state.json"
    if not src_path.exists():
        console.print(f"[red]Source '{source_slug}' not found at {src_path}[/red]")
        raise typer.Exit(1)

    src_state = _PS.load(src_path)

    # 从 source coder_outcomes 提取 plan（task 元数据）
    seeded_plan: dict[str, list[dict]] = {}
    for sub_id, outcomes in src_state.coder_outcomes.items():
        tasks = []
        for o in outcomes:
            purpose = o.get("purpose", o.get("task_purpose", ""))
            if not purpose or "[SKIPPED:" in o.get("stdout_tail", ""):
                continue
            tasks.append({
                "purpose": purpose,
                "hint": o.get("task_hint", o.get("hint", "")),
                "task_type": o.get("task_type", "other"),
                "produces": o.get("produces", []),
                "critical": o.get("critical", False),
            })
        if tasks:
            seeded_plan[sub_id] = tasks

    if not seeded_plan:
        console.print(f"[red]No coder tasks found in '{source_slug}'[/red]")
        raise typer.Exit(1)

    # 读或创建 target 的 paper_state
    tgt_path = _workspace_root() / target_slug / "paper_state.json"
    if not tgt_path.exists():
        console.print(f"[yellow]Target '{target_slug}' not found — creating from source[/yellow]")
        import shutil
        tgt_ws = _workspace_root() / target_slug
        tgt_ws.mkdir(parents=True, exist_ok=True)
        import json
        src_data = json.loads(src_path.read_text(encoding="utf-8"))
        src_data["paper_slug"] = target_slug
        src_data["workspace"] = str(tgt_ws)
        src_data["current_stage"] = "modeled"  # 从 model 阶段开始，跳过 parse+model
        src_data["completed_stages"] = ["problem_parsed", "critiqued", "modeled"]
        src_data["coder_outcomes"] = {}
        src_data["code_cells"] = []
        src_data["figures"] = []
        src_data["tables"] = []
        src_data["sections"] = []
        tgt_path.write_text(json.dumps(src_data, ensure_ascii=False, indent=2), encoding="utf-8")

    tgt_state = _PS.load(tgt_path)
    tgt_state.seeded_coder_plan = seeded_plan
    tgt_state.save()

    console.rule(f"[bold]plan-seed: {source_slug} → {target_slug}[/bold]")
    for sub_id, tasks in seeded_plan.items():
        console.print(f"  {sub_id}: {len(tasks)} tasks seeded")
    console.print(f"\n[green]Plan seed saved to {tgt_path}[/green]")
    console.print(f"Now run: [cyan]mcm start --slug {target_slug} --resume[/cyan]")


def _print_status(state: PaperState) -> None:
    console.rule(f"[bold]{state.paper_slug}[/bold]")
    console.print(f"Workspace: {state.workspace}")
    console.print(f"Contest:   [magenta]{state.contest}[/magenta]")
    console.print(f"Stage:     [yellow]{state.current_stage.value}[/yellow]")
    console.print(
        f"Budget:    ${state.budget.consumed_usd:.3f} / ${state.budget.budget_limit_usd:.2f}"
    )
    if state.problem:
        console.print(
            f"Problem:   {state.problem.title} "
            f"({len(state.problem.sub_problems)} sub-problems, "
            f"{len(state.problem.data_files)} data files)"
        )
    console.print(f"Models:    {len(state.models)}")
    console.print(f"Code cells: {len(state.code_cells)} "
                  f"({sum(1 for c in state.code_cells if c.status.value == 'ok')} ok)")
    console.print(f"Figures:   {len(state.figures)}")
    console.print(f"Tables:    {len(state.tables)}")
    console.print(f"Sections:  {len(state.sections)}")
    console.print(f"Citations: {len(state.citations)}")

    # Surface latest review card — most actionable signal for users
    if state.review_cards:
        latest = state.review_cards[-1]
        verdict_color = {
            "approve": "green", "revise": "yellow", "reject": "red",
        }.get(latest.verdict.value, "white")
        crit = sum(1 for i in latest.issues if i.severity.value == "critical")
        high = sum(1 for i in latest.issues if i.severity.value == "high")
        console.print(
            f"Review:    [{verdict_color}]{latest.verdict.value.upper()}[/] "
            f"readiness={latest.estimated_readiness:.2f} "
            f"issues={len(latest.issues)} ([red]crit={crit}[/red], "
            f"[yellow]high={high}[/yellow]) — "
            f"run `mcm review --slug {state.paper_slug}` for details"
        )
    else:
        console.print(
            "Review:    [dim]no review card yet — run `mcm review --slug "
            f"{state.paper_slug}`[/dim]"
        )

    pdf = Path(state.workspace) / "outputs" / "paper.pdf"
    tex = Path(state.workspace) / "outputs" / "paper.tex"
    if pdf.exists():
        console.print(f"[green]PDF ready:[/green] {pdf}")
    elif tex.exists():
        console.print(f"[yellow]TeX ready:[/yellow] {tex}")


if __name__ == "__main__":
    app()
