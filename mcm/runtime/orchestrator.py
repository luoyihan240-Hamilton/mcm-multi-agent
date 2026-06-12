"""DAG Orchestrator — top-level pipeline that ties together all agents.

Stages (CUMCM v0.1):
  1. parse     — ProblemParser → ProblemSpec
  2. model     — Modeler × N sub-problems (parallel) → ModelSpec[]
  3. code      — Coder × N (sequential inside sub-problem, parallel across? no — shared kernel)
  4. plot      — Plotter extracts headline figures for each sub-problem
  5. write     — Writer × M sections (some parallel, some sequential)
  6. render    — LaTeX → PDF

Kernel: one per paper_slug. Since it's stateful, we execute all Coder work
sequentially across sub-problems — parallel kernel sharing is unsafe.

Persistence: paper_state.json is rewritten after every stage so users can
interrupt and resume with `mcm resume`.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from ..agents import coder, modeler, plotter, problem_parser, reconciler, reviewer, tablizer, writer
from ..agents import critic as critic_agent
from ..agents.coder import CoderOutcome, CoderTask
from ..runtime.kernel import JupyterRuntime
from ..runtime.llm import BudgetExceeded, DeepSeekClient, tracked_caller
from ..runtime.models import (
    Assumption,
    Budget,
    Figure,
    ModelSpec,
    PaperState,
    PipelineStage,
    ProblemSpec,
    SectionDraft,
    SectionName,
    SubProblem,
    Symbol,
)

log = logging.getLogger("mcm.orchestrator")


def _trace_dir(state: PaperState) -> str:
    """Return the trace log directory for this paper. All LLM calls are logged
    here as JSONL files for post-hoc accountability."""
    return str(Path(state.workspace) / "trace")


def _contest_source_slug(problem: ProblemSpec) -> str | None:
    """Build the canonical source slug for the current run, e.g. CUMCM-2018-A.

    Used by Phase 1.4 modeler instinct injection to detect cross-domain
    experiments: candidate L1 instincts only enter the prompt when this slug
    differs from the instinct's own .source field.
    """
    if not problem.year or not problem.problem_letter:
        return None
    contest = (problem.contest or "cumcm").upper()
    return f"{contest}-{problem.year}-{problem.problem_letter}"


# ============================================================================
# DataSpec helper (P0-1, v0.6.5)
# ============================================================================


def _data_spec_md(state: PaperState) -> str:
    """Render state.data_spec → markdown for prompt injection.

    Returns "" when no spec was supplied (legacy behavior preserved).
    Failures during rendering are warned-and-degraded to "" rather than fatal,
    because data-spec is a hint to the LLM, not a hard contract; a malformed
    spec shouldn't kill the pipeline.
    """
    if not state.data_spec:
        return ""
    try:
        from .data_spec import DataSpec

        spec = DataSpec.model_validate(state.data_spec)
        return spec.to_prompt_markdown()
    except Exception as e:  # noqa: BLE001
        log.warning("data_spec render failed (%s) — proceeding without injection", e)
        return ""


# ============================================================================
# Stage runners — each takes PaperState and mutates it in place
# ============================================================================


async def stage_parse(
    state: PaperState,
    *,
    problem_path: Path,
    data_paths: list[Path],
    client: DeepSeekClient,
) -> None:
    caller = tracked_caller(client, state.budget, agent_name="problem_parser", trace_dir=_trace_dir(state))
    spec = await problem_parser.parse_problem(
        problem_path, data_paths, llm=caller, data_spec_md=_data_spec_md(state),
    )
    state.problem = spec
    state.raw_data_warnings = _check_raw_vs_derived(state)
    for w in state.raw_data_warnings:
        log.warning("raw-data: %s", w)
    state.current_stage = PipelineStage.PROBLEM_PARSED
    state.completed_stages.append(PipelineStage.PROBLEM_PARSED)
    state.save()
    log.info(
        "parse: %d sub-problems, %d data files. $%.3f used.",
        len(spec.sub_problems), len(spec.data_files), state.budget.consumed_usd,
    )


# P1-6 (v0.6.6): heuristic flag — when sub-problem statements call for raw data
# types (分时/分钟数据/tick/逐笔/盘口) and DataSpec only provides those types via
# `origin: derived`, raise a warning. The paper would otherwise silently claim
# "we used minute data" when it actually consumed a pre-aggregated table.
#
# 关键词必须明确指向 "数据" 上下文,不能匹配题目里"工作 60 分钟"这种时间描述
# (v0.7.3 fix: 之前裸的 '分钟' 把 2018A "工作 60 分钟" 误判为分钟数据需求)。
_RAW_DATA_KEYWORDS = {
    "minute":  ["分时数据", "分钟数据", "分钟级数据", "分钟bar", "分钟线",
                "1分钟数据", "5分钟数据", "tick数据", "tick级", "逐笔数据",
                "盘口数据", "高频数据", "high[- ]?frequency\\s+data",
                "minute[- ]?bar", "minute[- ]?level", "intraday\\s+bar",
                "intraday\\s+data", "tick[- ]?level"],
    "intraday": ["盘中数据", "盘内数据", "intraday data"],
}


def _check_raw_vs_derived(state: PaperState) -> list[str]:
    """Return human-readable warnings when题面 demands raw data the spec only
    supplies as derived. No DataSpec → no warnings (legacy behavior)."""
    if not state.data_spec or not state.problem:
        return []
    try:
        from .data_spec import DataSpec
        ds = DataSpec.model_validate(state.data_spec)
    except Exception as e:
        log.warning("DataSpec re-validate failed in _check_raw_vs_derived: %s", e)
        return []
    if not ds.data_files:
        return []

    warnings: list[str] = []
    for sub in state.problem.sub_problems:
        text = (sub.statement or "").lower()
        for kind, keywords in _RAW_DATA_KEYWORDS.items():
            if not any(kw.lower() in text for kw in keywords):
                continue
            raw_match = [
                f for f in ds.raw_files()
                if any(kw.lower() in (f.role + " " + f.notes + " " + f.path).lower()
                       for kw in keywords)
            ]
            derived_match = [
                f for f in ds.derived_files()
                if any(kw.lower() in (f.role + " " + f.notes + " " + " ".join(f.derived_from) + " " + f.derive_recipe).lower()
                       for kw in keywords)
            ]
            if not raw_match and derived_match:
                paths = ", ".join(d.path for d in derived_match)
                warnings.append(
                    f"{sub.id} 题面要求{kind}原始数据,但 DataSpec 仅提供派生表 ({paths});"
                    f"论文应说明所用数据为派生而非原始,避免误导。"
                )
            elif not raw_match and not derived_match:
                warnings.append(
                    f"{sub.id} 题面要求{kind}原始数据,但 DataSpec 未提供任何相关文件。"
                )
    return warnings


async def stage_model(state: PaperState, *, client: DeepSeekClient) -> None:
    if not state.problem:
        raise RuntimeError("stage_model called before problem parsed")
    caller = tracked_caller(client, state.budget, agent_name="modeler", trace_dir=_trace_dir(state))
    spec_md = _data_spec_md(state)

    # v3 (Phase 1.4): build a source slug for the current run so candidate L1
    # instincts can identify "is this a cross-domain experiment?" — we treat
    # any run whose slug differs from the instinct's source as cross-domain.
    contest_slug = _contest_source_slug(state.problem)

    # P2-4: inject DeepSeek critique block into every modeler prompt
    critique_md = ""
    if state.critique_result and state.critique_result.get("critiques"):
        critique_md = critic_agent.format_critique_for_modeler(state.critique_result)

    # Parallel across sub-problems (pure LLM, no shared state)
    async def _one(sub: SubProblem) -> tuple[ModelSpec, list[Assumption], list[Symbol]]:
        return await modeler.model_sub_problem(
            state.problem, sub, llm=caller, data_spec_md=spec_md,
            contest_source_slug=contest_slug,
            critique_md=critique_md,
        )

    results = await asyncio.gather(
        *(_one(sub) for sub in state.problem.sub_problems),
        return_exceptions=True,
    )

    models: list[ModelSpec] = []
    assumptions_all: list[Assumption] = []
    symbols_all: list[Symbol] = []
    failures: list[tuple[str, str]] = []
    for sub, r in zip(state.problem.sub_problems, results):
        if isinstance(r, Exception):
            log.error("Modeler failed for %s: %s", sub.id, r)
            failures.append((sub.id, repr(r)))
            continue
        ms, a, s = r
        models.append(ms)
        assumptions_all.extend(a)
        symbols_all.extend(s)

    # Fail-loud guard: if EVERY sub-problem's modeler raised, there's no
    # point continuing — downstream stages would all operate on empty inputs
    # and produce a ghost paper. Mark state FAILED and raise.
    if state.problem.sub_problems and not models:
        state.current_stage = PipelineStage.FAILED
        state.save()
        raise RuntimeError(
            "All Modeler runs failed — no models produced. "
            f"Per-sub-problem errors: {failures}"
        )

    # Dedup symbols by symbol string; dedup assumptions by id
    seen_sym: set[str] = set()
    symbols_dedup: list[Symbol] = []
    for s in symbols_all:
        if s.symbol not in seen_sym:
            symbols_dedup.append(s)
            seen_sym.add(s.symbol)

    state.models = models
    state.assumptions = assumptions_all
    state.symbols = symbols_dedup

    state.current_stage = PipelineStage.MODELED
    state.completed_stages.append(PipelineStage.MODELED)
    state.save()
    log.info("model: %d models built. $%.3f used.", len(models), state.budget.consumed_usd)


# P0-2 (v0.6.5): minimum total rows loaded per sub-problem before we trust
# stage_code's output. Below this we suspect "Coder hallucinated mock data".
# P14: lowered from 1000 to 10 — the old threshold was calibrated for
# time-series/statistics problems (SWUFE stock, population) but incorrectly
# rejected mechanism/physics problems (FAST 2022A wave-energy, 炉温 2020A)
# where the data IS just a few parameter rows.
# DataSpec override: domain.rules["min_loaded_rows_per_sub"]  (still works)
# Heuristic override: prediction/classification subs get a higher floor (100).
MIN_LOADED_ROWS_PER_SUB_DEFAULT = 10
MIN_LOADED_ROWS_STATS_PROBLEMS = 100  # for prediction/classification sub-problems


def _min_loaded_rows_threshold(state: PaperState) -> int:
    """P0-2 / P14: Return the minimum rows-loaded threshold for this run.

    Priority:
      1. DataSpec explicit override (domain.rules.min_loaded_rows_per_sub)
      2. Heuristic based on dominant sub-problem type:
         - prediction/classification → 100 (expect real time-series data)
         - everything else → 10 (mechanism/physics params tables are tiny)
    """
    if state.data_spec:
        rules = (state.data_spec.get("domain") or {}).get("rules") or {}
        v = rules.get("min_loaded_rows_per_sub")
        if isinstance(v, int) and v > 0:
            return v

    # Heuristic: if any sub-problem is prediction/classification, use higher floor
    if state.problem:
        from ..runtime.models import ProblemType
        stats_types = {ProblemType.PREDICTION, ProblemType.CLASSIFICATION}
        for sub in state.problem.sub_problems:
            if any(pt in stats_types for pt in sub.problem_types):
                return MIN_LOADED_ROWS_STATS_PROBLEMS

    return MIN_LOADED_ROWS_PER_SUB_DEFAULT

    return MIN_LOADED_ROWS_PER_SUB_DEFAULT


def _baseline_overrides_from_spec(state: PaperState) -> dict[str, bool]:
    """P1-2: extract per-sub-problem requires_baseline overrides from DataSpec.

    DataSpec path: domain.rules.sub_problem_constraints.{Q}.requires_baseline.
    Returns {} when nothing's configured — coder falls back to its heuristic
    (prediction/classification → True)."""
    if not state.data_spec:
        return {}
    rules = (state.data_spec.get("domain") or {}).get("rules") or {}
    constraints = rules.get("sub_problem_constraints")
    if not isinstance(constraints, dict):
        return {}
    out: dict[str, bool] = {}
    for sub_id, cfg in constraints.items():
        if not isinstance(cfg, dict):
            continue
        v = cfg.get("requires_baseline")
        if isinstance(v, bool):
            out[str(sub_id)] = v
    return out


class StageCodeFailed(RuntimeError):
    """Raised when stage_code post-validation rejects the run.

    Carries enough detail for the operator to know which subs failed and why
    (e.g. ['Q2: 0 rows loaded', 'Q3: only 200 rows < 1000 threshold']).
    """


def _collect_coder_figures(state: PaperState) -> None:
    """v0.7.3: glob workspace for .png files produced by Coder (via explicit
    plt.savefig()) that aren't yet tracked in state.figures. Assigns each
    figure to a sub_problem by matching the filename against coder_outcomes'
    task_purpose / saved_figures. Falls back to the first sub_problem if
    no match is found.

    Also copies any root-level .png into outputs/figures/ so xelatex can
    find them via a consistent relative path.
    """
    import shutil
    ws = Path(state.workspace)
    figures_dir = ws / "outputs" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    known_ids = {f.figure_id for f in state.figures}

    # Collect pngs from workspace root + outputs/figures/
    candidates: list[Path] = list(ws.glob("*.png")) + list(figures_dir.glob("*.png"))

    sub_ids = list(state.coder_outcomes.keys())
    default_sub = sub_ids[0] if sub_ids else ""

    for png in candidates:
        stem = png.stem  # e.g. "Q1_skin_temperature" or "fig_q1_headline"
        if stem in known_ids:
            continue

        # Copy to outputs/figures/ if it's in workspace root
        if png.parent == ws:
            dest = figures_dir / png.name
            if not dest.exists():
                shutil.copy2(png, dest)
            # Also copy matching PDF if it exists
            pdf_src = png.with_suffix(".pdf")
            if pdf_src.exists():
                pdf_dest = figures_dir / pdf_src.name
                if not pdf_dest.exists():
                    shutil.copy2(pdf_src, pdf_dest)

        # Determine sub_problem_id by filename prefix heuristic
        fname_lower = stem.lower()
        matched_sub = default_sub
        for sid in sub_ids:
            if sid.lower() in fname_lower:
                matched_sub = sid
                break

        # Build relative paths from workspace root
        rel_png = f"outputs/figures/{png.name}"
        rel_pdf_path = ""
        pdf_in_figures = figures_dir / f"{stem}.pdf"
        if pdf_in_figures.exists():
            rel_pdf_path = f"outputs/figures/{stem}.pdf"

        state.figures.append(Figure(
            figure_id=stem,
            caption=stem.replace("_", " ").title(),
            png_path=rel_png,
            pdf_path=rel_pdf_path,
            source_cell_id=f"coder_{stem}",
            sub_problem_id=matched_sub,
        ))
        known_ids.add(stem)

    if state.figures:
        log.info(
            "collect_coder_figures: %d total figures (incl coder-produced)",
            len(state.figures),
        )


def _merge_notebooks(
    per_sub_cells: list[list[Any]],
    target: Path,
) -> None:
    """P7: Merge per-sub-problem cell histories into one combined notebook.ipynb.

    Previously stage_code called kernel.save_notebook() on the single shared
    kernel, which already had all cells.  With per-sub isolation each kernel
    only has its own sub's cells, so we merge them here.

    Each element of per_sub_cells is the _cells_history list from one kernel.
    Cells are appended in sub-problem order.  An empty or unavailable nbformat
    import degrades gracefully (notebook just won't be written).
    """
    try:
        import nbformat
    except ImportError:
        log.warning("nbformat not available — skipping notebook merge")
        return

    nb = nbformat.v4.new_notebook()
    for cells in per_sub_cells:
        nb.cells.extend(cells)

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, str(target))
        log.info("notebook merged: %d cells → %s", len(nb.cells), target)
    except Exception as e:
        log.warning("notebook merge failed: %s", e)


async def stage_code(
    state: PaperState,
    *,
    client: DeepSeekClient,
    data_dir: Path | None = None,
) -> None:
    """Run Coder tasks per sub-problem, each in its own isolated kernel.

    P7: Each sub-problem gets a fresh kernel (start → tasks → stop).
    Benefits:
      - Q2 crash / OOM cannot cascade into Q3 (was: shared kernel, 480s
        timeout chain per dead task × all remaining sub-problems)
      - Variables from Q2 cannot silently pollute Q3 namespace
      - Cross-sub data flow uses the filesystem (result.xlsx etc.), which is
        the correct contract already: Q3 calls load_attachment('result.xlsx')

    Cost: ~3-5s extra kernel start per sub-problem (negligible vs 15-min run).

    data_dir (P0-2, v0.6.5): kernel's cwd. If given, relative paths in
    LLM-written code resolve against the user's data folder.
    """
    if not state.problem or not state.models:
        raise RuntimeError("stage_code called before model stage complete")

    caller = tracked_caller(client, state.budget, agent_name="coder", trace_dir=_trace_dir(state))
    models_by_sub = {m.sub_problem_id: m for m in state.models}
    spec_md = _data_spec_md(state)
    baseline_overrides = _baseline_overrides_from_spec(state)

    all_notebooks: list[Any] = []   # collect per-sub cells for merged notebook

    for sub in state.problem.sub_problems:
        model = models_by_sub.get(sub.id)
        if model is None:
            log.warning("Skipping coder for %s: no model", sub.id)
            continue

        # P3-A: 受控重跑 — 若 state 有固定 plan seed，直接复用，跳过 LLM plan
        if state.seeded_coder_plan and sub.id in state.seeded_coder_plan:
            seeded = state.seeded_coder_plan[sub.id]
            tasks = [
                coder.CoderTask(
                    sub_problem_id=sub.id,
                    purpose=t.get("purpose", ""),
                    hint=t.get("hint", ""),
                    task_type=t.get("task_type", "other"),
                    produces=t.get("produces", []),
                    critical=t.get("critical", False),
                )
                for t in seeded
            ]
            tasks = coder._augment_with_l3(
                tasks, sub.id,
                domain=getattr(sub, "domain", None),
            )
            log.info("coder %s: using seeded plan (%d tasks)", sub.id, len(tasks))
        else:
            tasks = await coder.plan_tasks_for_sub_problem(
                state.problem, sub, model, llm=caller, data_spec_md=spec_md,
                requires_baseline_override=baseline_overrides.get(sub.id),
            )
        if not tasks:
            log.warning("No coder tasks planned for %s", sub.id)
            continue

        # P7: fresh kernel per sub-problem
        kernel = JupyterRuntime(workspace=state.workspace, cwd=data_dir)
        await kernel.start()
        try:
            outcomes_for_sub: list[CoderOutcome] = []
            critical_failed = False

            for task in tasks:
                # P2-6: skip remaining tasks if a critical task already failed
                if critical_failed:
                    _sp = task.purpose[:40].encode("utf-8", errors="replace").decode("utf-8")
                    log.warning(
                        "coder %s/%s: SKIPPED (critical task failed upstream)",
                        sub.id, _sp,
                    )
                    outcomes_for_sub.append(CoderOutcome(
                        task=task,
                        cells=[],
                        success=False,
                        final_result_summary="[SKIPPED: upstream critical task failed]",
                        saved_figures=[],
                        errors_encountered=["skipped: upstream critical task failed"],
                    ))
                    continue

                outcome = await coder.run_task(
                    task, state.problem, sub, model, llm=caller, kernel=kernel,
                    data_spec_md=spec_md,
                )
                state.code_cells.extend(outcome.cells)
                outcomes_for_sub.append(outcome)
                if outcome.load_log:
                    state.data_loaded_evidence.setdefault(sub.id, []).extend(
                        outcome.load_log
                    )
                _safe_purpose = task.purpose[:40].encode("utf-8", errors="replace").decode("utf-8")
                _safe_summary = outcome.final_result_summary[:80].replace("\n", " ").encode("utf-8", errors="replace").decode("utf-8")
                log.info(
                    "coder %s/%s: %s (%d cells, %d files loaded, restarts=%d, %s)",
                    sub.id, _safe_purpose,
                    "ok" if outcome.success else "fail",
                    len(outcome.cells),
                    len(outcome.load_log),
                    kernel.restart_count,
                    _safe_summary,
                )
                if task.critical and not outcome.success:
                    _cp = task.purpose[:40].encode("utf-8", errors="replace").decode("utf-8")
                    log.warning(
                        "coder %s/%s: critical task FAILED — skipping remaining tasks for this sub-problem",
                        sub.id, _cp,
                    )
                    critical_failed = True

            # Persist structured summary
            state.coder_outcomes[sub.id] = [
                {
                    "task_purpose": o.task.purpose,
                    "task_hint": o.task.hint,
                    "task_type": o.task.task_type,
                    "success": o.success,
                    "stdout_tail": o.final_result_summary[-2000:],
                    "errors": o.errors_encountered,
                    "cell_ids": [c.cell_id for c in o.cells],
                    "saved_figures": o.saved_figures,
                    "load_log": o.load_log,
                    "structured_metrics": o.structured_metrics,
                }
                for o in outcomes_for_sub
            ]
            all_notebooks.append(kernel._cells_history)

        finally:
            await kernel.stop()

    # Merge per-sub notebooks into one combined notebook.ipynb
    _merge_notebooks(all_notebooks, Path(state.workspace) / "notebook.ipynb")

    # P0-2: post-validation. Each sub-problem must have loaded ≥ threshold
    # rows total across its Coder tasks; else raise StageCodeFailed.
    threshold = _min_loaded_rows_threshold(state)
    failures: list[str] = []
    for sub in state.problem.sub_problems:
        total_rows = sum(
            n for _, n in state.data_loaded_evidence.get(sub.id, [])
        )
        if total_rows < threshold:
            failures.append(
                f"{sub.id}: loaded {total_rows} rows < {threshold} threshold"
                f" (files: {[p for p, _ in state.data_loaded_evidence.get(sub.id, [])]})"
            )
    if failures:
        state.current_stage = PipelineStage.FAILED
        state.save()
        raise StageCodeFailed(
            "stage_code post-validation: insufficient real data loaded "
            "(possible LLM hallucination of sample size). Details:\n  - "
            + "\n  - ".join(failures)
            + f"\n\nHint: pass --data-spec with `data_files: [{{path: ABSOLUTE_PATH, ...}}]`"
            f" so the Coder uses absolute paths; OR pass --data DATA_DIR so the kernel"
            f" cwd resolves relative paths correctly."
        )

    # v0.7.3: collect figures saved by Coder into outputs/figures/ (or workspace
    # root as fallback). The kernel's saved_figures mechanism only captures
    # display_data images; explicit plt.savefig() calls produce files the
    # kernel never sees. We glob for .png files that aren't already tracked in
    # state.figures and add them — so Writer/Render can reference ALL plots
    # the Coder produced, not just the Plotter's headline figures.
    _collect_coder_figures(state)

    state.current_stage = PipelineStage.CODED
    state.completed_stages.append(PipelineStage.CODED)
    state.save()
    log.info(
        "code: %d cells recorded, %d sub-problems verified loaded data, "
        "%d coder figures collected. $%.3f used.",
        len(state.code_cells), len(state.data_loaded_evidence),
        len(state.figures), state.budget.consumed_usd,
    )


async def stage_plot(
    state: PaperState,
    *,
    client: DeepSeekClient,
    data_dir: Path | None = None,
) -> None:
    """For each sub-problem, ask the LLM to pick 1-2 key figures to (re)plot
    with publication quality, tied to concrete kernel variables.

    data_dir (P0-2, v0.6.5): kernel cwd must match stage_code's cwd so that
    the notebook replay (which uses relative paths from stage_code) still
    finds the parquet files.
    """
    if not state.problem or not state.models:
        raise RuntimeError("stage_plot called before model stage")

    caller = tracked_caller(client, state.budget, agent_name="plotter", trace_dir=_trace_dir(state))
    kernel = JupyterRuntime(workspace=state.workspace, cwd=data_dir)
    await kernel.start()

    # Re-run the notebook so variables are back in scope.
    # Some cells might fail on replay (e.g. reading a temp file that no longer
    # exists). Skip failures rather than aborting — plotting can still work
    # with whatever variables successfully defined.
    #
    # v0.7.6 (Phase 2.1): replay was hanging stage_plot for 50+ min when
    # stage_code produced 60-80+ cells. Default timeout was 120s/cell, so a
    # paper with one slow PDE cell × 80 cells = up to 160 min worst case.
    # Cap replay timeout to 30s (variables already computed once, replay
    # should be a re-computation hot path) and log per-cell progress so we
    # can see exactly where it stalls.
    notebook_path = Path(state.workspace) / "notebook.ipynb"
    if notebook_path.exists():
        import nbformat
        import time
        nb = nbformat.read(notebook_path, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        replay_ok = 0
        replay_fail = 0
        replay_start = time.monotonic()
        for i, cell in enumerate(code_cells, start=1):
            cell_start = time.monotonic()
            r = await kernel.execute(
                cell.source, record=False, save_figures=False, timeout_sec=30.0,
            )
            cell_dur = time.monotonic() - cell_start
            if r.ok:
                replay_ok += 1
            else:
                replay_fail += 1
            if cell_dur > 5.0 or i % 20 == 0:
                log.info(
                    "stage_plot replay [%d/%d] %.1fs %s",
                    i, len(code_cells), cell_dur, "ok" if r.ok else "fail",
                )
        log.info(
            "stage_plot notebook replay: %d ok, %d failed in %.1fs",
            replay_ok, replay_fail, time.monotonic() - replay_start,
        )

    # Build per-agent callers ONCE — if we constructed tab_caller per sub-problem,
    # a budget-exceeded notification would fire multiple times instead of once.
    plotter_caller = caller
    tab_caller = tracked_caller(client, state.budget, agent_name="tablizer", trace_dir=_trace_dir(state))

    try:
        for sub in state.problem.sub_problems:
            outcomes = state.coder_outcomes.get(sub.id, [])
            if not outcomes:
                continue
            # Collect kernel variables from code_cells belonging to this sub-problem.
            # cell_ids for each outcome were persisted; cross-reference with state.code_cells.
            owned_cell_ids: set[str] = set()
            for o in outcomes:
                owned_cell_ids.update(o.get("cell_ids") or [])
            var_names: set[str] = set()
            for c in state.code_cells:
                if c.cell_id not in owned_cell_ids:
                    continue
                for line in c.source.splitlines():
                    stripped = line.strip()
                    if "=" in stripped and not stripped.startswith("#"):
                        lhs = stripped.split("=", 1)[0].strip()
                        if lhs.isidentifier():
                            var_names.add(lhs)
            if not var_names:
                continue

            # P19: filter out single-letter temps and underscore privates;
            # prefer semantically meaningful variables (length ≥ 2, no leading _).
            # Alphabetical sort still applies within each tier so the selection
            # is deterministic across runs.
            meaningful_vars = sorted(
                v for v in var_names
                if not v.startswith("_") and len(v) >= 2
            )
            # fallback to all vars if the filter leaves nothing
            sorted_vars = (meaningful_vars or sorted(var_names))[:8]

            # Headline figure
            fig_req = plotter.PlotRequest(
                figure_id=f"fig_{sub.id.lower()}_headline",
                sub_problem_id=sub.id,
                description=f"{sub.id} 主要结果可视化",
                kernel_vars=sorted_vars,
                plot_hint="展示该子问题的核心定量结论(如收敛曲线/分布/对比)。",
            )
            fig = await plotter.make_figure(
                fig_req, llm=plotter_caller, kernel=kernel, workspace=Path(state.workspace),
            )
            if fig is not None:
                state.figures.append(fig)
                log.info("plot %s: %s", sub.id, fig.figure_id)

            # Tables: pick up to 2 DataFrame-valued variables and tabulate them
            table_count = 0
            for vname in sorted_vars:
                if table_count >= 2:
                    break
                tab_req = tablizer.TableRequest(
                    table_id=f"tab_{sub.id.lower()}_{vname.lower()}",
                    sub_problem_id=sub.id,
                    kernel_var=vname,
                    description=f"{sub.id} 中 {vname} 的结果表",
                )
                tab = await tablizer.make_table(
                    tab_req, llm=tab_caller, kernel=kernel,
                    workspace=Path(state.workspace),
                )
                if tab is not None:
                    state.tables.append(tab)
                    table_count += 1
                    log.info("table %s: %s", sub.id, tab.table_id)
    finally:
        await kernel.stop()

    state.current_stage = PipelineStage.PLOTTED
    state.completed_stages.append(PipelineStage.PLOTTED)
    state.save()


async def stage_write(state: PaperState, *, client: DeepSeekClient) -> None:
    if not state.problem or not state.models:
        raise RuntimeError("stage_write called before model stage")

    from ..skills.registry import get_skill
    skill = get_skill(state.contest or "cumcm")
    lang = skill.language

    caller = tracked_caller(client, state.budget, agent_name="writer", trace_dir=_trace_dir(state))
    outcomes_map: dict[str, list[dict[str, Any]]] = state.coder_outcomes
    assumptions = state.assumptions
    symbols = state.symbols

    # Parallel write for independent sections
    raw_warn_guidance = ""
    if state.raw_data_warnings:
        warn_block = "\n".join(f"- {w}" for w in state.raw_data_warnings)
        raw_warn_guidance = (
            "\n\n【数据诚实度要求】以下子问题使用了派生数据而非原始数据,论文中必须如实说明:\n"
            + warn_block
            + "\n在数据来源描述中,请写明「基于派生表 X(由原始表 Y 通过 Z 方法生成)」,不要写「使用分时数据」等含糊表述。"
        )

    async def _body_sections() -> list[SectionDraft]:
        tasks = [
            writer.write_problem_restate(
                state.problem, llm=caller, language=lang,
                extra_guidance=raw_warn_guidance,
            ),
            writer.write_problem_analysis(state.problem, state.models, llm=caller, language=lang),
            writer.write_assumptions(assumptions, llm=caller, language=lang),
            writer.write_symbols(symbols, llm=caller, language=lang),
            writer.write_strengths_weaknesses(state.problem, state.models, llm=caller, language=lang),
        ]
        # v0.7.3: tolerate per-section failures so DeepSeek hiccups on one
        # section don't kill the whole stage. Failed sections produce a stub
        # draft the user can rewrite later via `mcm rewrite-section`.
        results = await asyncio.gather(*tasks, return_exceptions=True)
        out: list[SectionDraft] = []
        sec_names = [
            SectionName.PROBLEM_RESTATE, SectionName.PROBLEM_ANALYSIS,
            SectionName.ASSUMPTIONS, SectionName.SYMBOLS,
            SectionName.STRENGTHS_WEAKNESSES,
        ]
        for sec, r in zip(sec_names, results):
            if isinstance(r, Exception):
                log.error("Writer failed for %s: %s — using stub", sec.value, r)
                out.append(SectionDraft(
                    section=sec, markdown=f"(本节生成失败:{r}。请运行 `mcm rewrite-section --slug ... --section {sec.value}` 重试。)",
                    word_count=0, generated_by="Writer.stub",
                ))
            else:
                out.append(r)
        return out

    async def _per_sub_sections() -> list[SectionDraft]:
        coros: list[Any] = []
        for sub in state.problem.sub_problems:
            model = next((m for m in state.models if m.sub_problem_id == sub.id), None)
            if model is None:
                continue
            outcomes = outcomes_map.get(sub.id, [])
            figs = [f for f in state.figures if f.sub_problem_id == sub.id]
            tabs = [t for t in state.tables if t.sub_problem_id == sub.id]
            coros.append(writer.write_model_build(sub, model, llm=caller, language=lang))
            coros.append(
                writer.write_model_solve(
                    sub, model, outcomes, figs, tabs, llm=caller, language=lang,
                )
            )
        return await asyncio.gather(*coros)

    body_drafts, sub_drafts = await asyncio.gather(_body_sections(), _per_sub_sections())
    state.sections.extend(body_drafts)
    state.sections.extend(sub_drafts)

    # Sensitivity (tries to use robustness outcomes if present; otherwise writes a caveat)
    all_outcomes: list[dict[str, Any]] = []
    for outs in outcomes_map.values():
        all_outcomes.extend(outs)
    sens = await writer.write_sensitivity(
        all_outcomes, state.figures, state.tables, llm=caller, language=lang,
    )
    state.sections.append(sens)

    # Abstract LAST — needs conclusions from all sub-problems
    conclusions_per_sub: dict[str, str] = {}
    for sub in state.problem.sub_problems:
        outs = outcomes_map.get(sub.id, [])
        if outs:
            # P2-7: 提高截断上限(500→1500),过滤 SKIPPED task,保留 failed task 的失败说明
            # P10: 追加 structured_metrics 精确数值，abstract 能引用真实计算结果
            parts = []
            for o in outs:
                tail = str(o.get("stdout_tail", ""))
                if "[SKIPPED:" in tail:
                    continue
                status = "成功" if o.get("success") else "失败"
                entry = f"[{status}] {o.get('task_purpose', '')}\n{tail[-1500:]}"
                # Inject structured_metrics if available
                from ..agents.writer import _format_structured_metrics
                sm_text = _format_structured_metrics(o.get("structured_metrics"), "zh")
                if sm_text:
                    entry += f"\n结构化数值:\n{sm_text}"
                parts.append(entry)
            conclusions_per_sub[sub.id] = "\n\n".join(parts)
    abstract = await writer.write_abstract(
        state.problem, state.models, conclusions_per_sub, llm=caller, language=lang,
    )
    state.sections.append(abstract)

    state.current_stage = PipelineStage.WRITTEN
    state.completed_stages.append(PipelineStage.WRITTEN)
    state.save()
    log.info("write: %d sections. $%.3f used.", len(state.sections), state.budget.consumed_usd)


async def stage_reconcile(
    state: PaperState,
    *,
    client: DeepSeekClient,
) -> None:
    """P0-3 (v0.6.5): align numbers in finished sections with real ground truth.

    Runs after `write` and before `render`. Single LLM call (chat tier) per
    section, ~$0.02 / paper. Cheap insurance against the "Writer wrote 51.3%
    while csv says 56.0%" failure mode that hand-patching with regex is fragile
    against. Diff guard rolls back any LLM revision that changed prose
    instead of just numbers.

    No-op when no sections exist or no ground truth is available.
    """
    if not state.sections:
        log.info("reconcile: no sections — skipping")
        return

    cost_before = state.budget.consumed_usd
    caller = tracked_caller(client, state.budget, agent_name="reconciler", trace_dir=_trace_dir(state))
    report = await reconciler.reconcile_all_sections(state, llm=caller)
    report.cost_usd = state.budget.consumed_usd - cost_before
    state.save()
    log.info("reconcile result:\n%s", report.summary())


async def stage_render(
    state: PaperState,
    *,
    produce_pdf: bool = True,
    produce_docx: bool = True,
    force: bool = False,
) -> None:
    from ..render.latex import render
    from .quality import ContentTooThin, guard

    # Content quality guard — refuse to render ghost output
    try:
        report = guard(state, force=force)
        if not report.ok:
            log.warning("Rendering despite quality issues (force=True):\n%s", report.summary())
        else:
            log.info("Quality check passed:\n%s", report.summary())
    except ContentTooThin as e:
        log.error("Quality guard blocked render:\n%s", e)
        state.save()
        raise

    report_result = render(state, produce_pdf=produce_pdf, produce_docx=produce_docx)
    if report_result.ok:
        state.current_stage = PipelineStage.RENDERED
        state.completed_stages.append(PipelineStage.RENDERED)
    else:
        log.error("render failed: %s", report_result.message)
        # don't mark RENDERED; leave tex_path for inspection
    state.save()
    log.info(
        "render: tex=%s docx=%s pdf=%s ok=%s",
        report_result.tex_path,
        report_result.docx_path,
        report_result.pdf_path,
        report_result.ok,
    )


async def stage_critique(
    state: PaperState,
    *,
    client: DeepSeekClient,
    skip: bool = False,
) -> None:
    """P2-4: Run DeepSeek heterogeneous critic on parsed problem understanding.

    Runs AFTER stage_parse, BEFORE stage_model. Non-blocking — if DeepSeek
    call fails, logs a warning and continues. The critique result is stored in
    state.critique_result and injected into every modeler prompt.

    skip=True disables the stage (e.g. --no-critique CLI flag).
    """
    if skip:
        log.info("critique: skipped via --no-critique")
        return

    if state.problem is None:
        log.warning("critique: no problem parsed yet, skipping")
        return

    log.info("critique: running DeepSeek heterogeneous critic...")
    try:
        result = await critic_agent.critique_problem_understanding(
            state, client=client, n_samples=2,
        )
        state.critique_result = result
        state.current_stage = PipelineStage.CRITIQUED
        state.completed_stages.append(PipelineStage.CRITIQUED)
        state.save()
        log.info(
            "critique: %d issues (critical=%d, high=%d), cost=$%.4f",
            len(result.get("critiques", [])),
            result.get("n_critical", 0),
            result.get("n_high", 0),
            result.get("cost_usd", 0.0),
        )
    except Exception as e:
        log.warning("critique: failed (%s) — continuing without critique", e)
        state.critique_result = {"critiques": [], "cost_usd": 0.0, "runs": 0,
                                  "error": str(e)}
        state.save()



    """Run Reviewer agent and persist a ReviewCard.

    Independent of render — review can be re-run any number of times. The
    `--review-gate` flag (handled by run_pipeline) decides whether a CRITICAL
    issue blocks the subsequent render.
    """
    from ..skills.registry import get_skill
    skill = get_skill(state.contest or "cumcm")
    caller = tracked_caller(client, state.budget, agent_name="reviewer", trace_dir=_trace_dir(state))
    card = await reviewer.review_paper(state, llm=caller, language=skill.language)
    state.review_cards.append(card)
    state.save()
    log.info(
        "review: verdict=%s readiness=%.2f issues=%d (critical=%d, high=%d) cost=$%.3f",
        card.verdict.value,
        card.estimated_readiness,
        len(card.issues),
        sum(1 for i in card.issues if i.severity.value == "critical"),
        sum(1 for i in card.issues if i.severity.value == "high"),
        state.budget.consumed_usd,
    )


# ============================================================================
# Top-level runner
# ============================================================================


STAGE_ORDER: list[str] = ["parse", "critique", "model", "code", "plot", "write", "reconcile", "render"]


async def run_pipeline(
    state: PaperState,
    *,
    problem_path: Path | None = None,
    data_paths: list[Path] | None = None,
    client: DeepSeekClient | None = None,
    from_stage: str = "parse",
    to_stage: str = "render",
    produce_pdf: bool = True,
    produce_docx: bool = True,
    force_render: bool = False,
    skip_reconcile: bool = False,
    skip_critique: bool = False,
) -> PaperState:
    """Run stages from `from_stage` through `to_stage` (inclusive).

    force_render: bypass the content quality guard (use only if you really want
    to render a known-thin draft for inspection).

    skip_reconcile (P0-3, v0.6.5): if True, the `reconcile` stage is a no-op.
    Useful when the user explicitly doesn't want LLM-driven number alignment
    (cost reasons, or the sections were hand-edited and shouldn't be touched).

    skip_critique (P2-4): if True, the `critique` stage is a no-op.
    Use --no-critique to skip the DeepSeek heterogeneous critic.
    """
    if client is None:
        client = DeepSeekClient()
    if from_stage not in STAGE_ORDER or to_stage not in STAGE_ORDER:
        raise ValueError(f"Unknown stage. Valid: {STAGE_ORDER}")

    # P8-C: resume guard — if consumed already >= limit (prior BudgetExceeded run),
    # auto-extend so the first LLM call doesn't immediately fail again.
    # Formula: consumed * 1.2 + 1.0 gives ~20% headroom above the watermark.
    if state.budget.consumed_usd >= state.budget.budget_limit_usd:
        old_limit = state.budget.budget_limit_usd
        new_limit = round(state.budget.consumed_usd * 1.2 + 1.0, 3)
        state.budget.budget_limit_usd = new_limit
        log.warning(
            "P8-C budget resume guard: consumed=%.3f >= limit=%.3f; "
            "auto-extending limit to %.3f (+%.3f). "
            "Use `mcm resume --extend-budget N` to set explicitly.",
            state.budget.consumed_usd, old_limit,
            new_limit, new_limit - old_limit,
        )

    start_i = STAGE_ORDER.index(from_stage)
    end_i = STAGE_ORDER.index(to_stage)

    # P0-2: derive a "data_dir" from data_paths so the kernel's cwd resolves
    # relative paths in LLM-written code against real data files. We pick the
    # nearest common parent of all data_paths; if none, fall back to None
    # (meaning kernel cwd = workspace, the legacy behavior).
    data_dir: Path | None = None
    if data_paths:
        try:
            import os
            data_dir = Path(os.path.commonpath([str(p) for p in data_paths]))
            if data_dir.is_file():
                data_dir = data_dir.parent
        except (ValueError, OSError):
            data_dir = None

    for i in range(start_i, end_i + 1):
        stage = STAGE_ORDER[i]
        log.info("=== stage %s ===", stage)
        try:
            if stage == "parse":
                if problem_path is None:
                    raise RuntimeError("stage parse requires problem_path")
                await stage_parse(
                    state,
                    problem_path=problem_path,
                    data_paths=data_paths or [],
                    client=client,
                )
            elif stage == "critique":
                await stage_critique(state, client=client, skip=skip_critique)
            elif stage == "model":
                await stage_model(state, client=client)
            elif stage == "code":
                await stage_code(state, client=client, data_dir=data_dir)
            elif stage == "plot":
                await stage_plot(state, client=client, data_dir=data_dir)
            elif stage == "write":
                await stage_write(state, client=client)
            elif stage == "reconcile":
                if skip_reconcile:
                    log.info("reconcile: skipped via --no-reconcile")
                else:
                    await stage_reconcile(state, client=client)
            elif stage == "render":
                await stage_render(
                    state,
                    produce_pdf=produce_pdf,
                    produce_docx=produce_docx,
                    force=force_render,
                )
        except BudgetExceeded as e:
            log.error("BUDGET EXCEEDED at stage %s: %s", stage, e)
            state.current_stage = PipelineStage.FAILED
            state.save()
            break
        except Exception as e:
            log.exception("stage %s failed: %s", stage, e)
            state.current_stage = PipelineStage.FAILED
            state.save()
            raise

    return state
