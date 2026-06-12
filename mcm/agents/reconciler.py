"""Reconciler agent (P0-3, v0.6.5) — fix numbers in finished sections so they
match real ground truth (csv tables + Coder stdout) instead of LLM-fabricated
placeholders.

Why this exists
---------------
The SWUFE 2026 run produced an abstract that said "53.5%~54.7%" for Q2's CI
while the truth (from the real csv) was "60.15%~62.85%". Writer wrote the
abstract before the user's compute_q*.py patches replaced the csv values, so
the prose was stale by the time the paper compiled. Hand-patching with regex
worked but is fragile.

Reconciler runs *after* stage_write and *before* stage_render. It:
  1. Builds a `ground_truth` view from outputs/*.csv (per-cell values) +
     stdout snippets of every successful Coder cell.
  2. Sends Writer-style sections to the LLM with a strict instruction:
     "your only allowed change is to replace numbers; do not touch other text".
  3. Diffs the response against the original sections — any non-number-
     touching change rolls the section back (defense in depth).
  4. Persists revised sections directly into state.

Cost:
  Single LLM call (chat tier), ~3-5k tokens in / ~3-5k out, ≈ $0.02 / paper.

Failure modes & guards:
  - LLM returns invalid JSON → keep originals, log warning, don't crash.
  - LLM tries to rewrite paragraphs → diff guard rolls back that section.
  - Empty ground truth → no-op (returns immediately, logs at INFO).
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

from ..runtime.llm import LLMCaller, extract_json
from ..runtime.models import LLMRequest, PaperState, SectionDraft

log = logging.getLogger("mcm.reconciler")


# Numbers that look "interesting" — percentages, decimals with 3+ digits,
# integers ≥ 100, and "x.xxxx" precision values often emitted by csv tables.
# We DO NOT touch single-digit ints / years (loose heuristic).
_NUMBER_RE = re.compile(
    r"""
    (?:
        \d{1,3}(?:,\d{3})+(?:\.\d+)?  # 1,234.56 — comma-separated thousands
      | \d+\.\d+\s*%                  # 12.34%
      | \d+\s*%                       # 12%
      | \d+\.\d{2,}                   # 12.345 (decimal with 2+ digits)
      | \d{3,}                        # 123, 1234, ...
    )
    """,
    re.VERBOSE,
)


@dataclass
class ReconcileReport:
    """Persisted summary of what reconcile did, for the operator's logs."""

    sections_inspected: int = 0
    sections_revised: int = 0
    sections_rolled_back: int = 0      # LLM tried to rewrite, we reverted
    ground_truth_rows: int = 0
    llm_calls: int = 0
    cost_usd: float = 0.0
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"  inspected:    {self.sections_inspected}",
            f"  revised:      {self.sections_revised}",
            f"  rolled back:  {self.sections_rolled_back}",
            f"  ground truth: {self.ground_truth_rows} rows",
            f"  LLM calls:    {self.llm_calls}",
            f"  cost:         ${self.cost_usd:.4f}",
        ]
        if self.errors:
            lines.append(f"  errors:       {len(self.errors)}")
            for e in self.errors[:3]:
                lines.append(f"    - {e}")
        return "\n".join(lines)


# ============================================================================
# Ground truth assembly
# ============================================================================


def _csv_rows_as_text(csv_path: Path, max_rows: int = 60) -> str:
    """Render a CSV as a compact text block the LLM can consume.

    Limits to max_rows to bound prompt size. Returns "" on read error.
    """
    try:
        text = csv_path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""
    reader = csv.reader(StringIO(text))
    rows = list(reader)
    if not rows:
        return ""
    head = rows[:max_rows]
    return "\n".join(",".join(c.strip() for c in row) for row in head)


def collect_ground_truth(state: PaperState) -> str:
    """Aggregate authoritative numbers from csv outputs + Coder stdout tails.

    Format is a single markdown block the LLM can scan. Stable enough that
    a small change in state doesn't break reconcile across runs.
    """
    parts: list[str] = []
    workspace = Path(state.workspace).expanduser().resolve()

    # 1. CSVs in workspace and its outputs/tables/ subfolder
    csv_paths: list[Path] = []
    for root in (workspace, workspace / "outputs" / "tables", workspace / "outputs"):
        if root.exists() and root.is_dir():
            csv_paths.extend(sorted(root.glob("*.csv")))
    seen_csvs: set[Path] = set()
    for p in csv_paths:
        rp = p.resolve()
        if rp in seen_csvs:
            continue
        seen_csvs.add(rp)
        body = _csv_rows_as_text(p)
        if not body:
            continue
        parts.append(f"### CSV: {p.name}")
        parts.append("```csv")
        parts.append(body)
        parts.append("```")

    # 2. Coder stdout tails (where p-values, sample sizes, etc. live)
    for sub_id, outcomes in state.coder_outcomes.items():
        for o in outcomes:
            tail = (o.get("stdout_tail") or "").strip()
            if not tail:
                continue
            # Heuristic: only include lines that look like "key: value" or
            # contain a number — keeps prompt focused.
            relevant = "\n".join(
                ln for ln in tail.splitlines()
                if _NUMBER_RE.search(ln) or ":" in ln
            )
            if not relevant:
                continue
            parts.append(
                f"### Coder stdout — {sub_id} / {o.get('task_purpose', '')[:60]}"
            )
            parts.append("```")
            parts.append(relevant[-1500:])
            parts.append("```")

    # 3. P5 structured_metrics — [AUTHORITATIVE] 权威数值块
    # 这些数值由框架直接从 kernel 变量提取（不经 LLM），是 ground_truth 里
    # 最可信的来源。reconciler 在数字有歧义时应优先用这里的值。
    sm_parts: list[str] = []
    for sub_id, outcomes in state.coder_outcomes.items():
        for o in outcomes:
            sm: dict | None = o.get("structured_metrics")
            if not sm or sm.get("_error"):
                continue
            task_type = sm.get("task_type", "other")
            purpose = o.get("task_purpose", "")[:60]

            lines: list[str] = []
            # optimization
            if task_type == "optimization":
                for key in ("f_improvement_pct", "x_opt_max_abs", "bounds_violations"):
                    v = sm.get(key)
                    if v is not None:
                        lines.append(f"  {key} = {v}")
                eq = sm.get("x_opt_eq_x0")
                if eq is not None:
                    lines.append(f"  x_opt_eq_x0 = {eq}")
            # simulation
            elif task_type == "simulation":
                for key in ("ratio_adj", "ratio_base", "valid_panels"):
                    v = sm.get(key)
                    if v is not None:
                        lines.append(f"  {key} = {v}")
            # hypothesis-test
            elif task_type == "hypothesis-test":
                for key in ("p_value", "p_hat"):
                    v = sm.get(key)
                    if v is not None:
                        lines.append(f"  {key} = {v}")
                nan_flag = sm.get("stat_is_nan")
                if nan_flag is not None:
                    lines.append(f"  stat_is_nan = {nan_flag}")
            # pde-solve
            elif task_type == "pde-solve":
                for key in ("sol_min", "sol_max", "sol_has_nan"):
                    v = sm.get(key)
                    if v is not None:
                        lines.append(f"  {key} = {v}")
            # fitting
            elif task_type == "fitting":
                for key in ("rmse", "r2", "mse"):
                    v = sm.get(key)
                    if v is not None:
                        lines.append(f"  {key} = {v}")

            # 通用：empty_dataframes 不是数值，不注入 reconciler

            if lines:
                sm_parts.append(
                    f"### [AUTHORITATIVE] structured_metrics — {sub_id} / {purpose}"
                )
                sm_parts.append("```")
                sm_parts.extend(lines)
                sm_parts.append("```")

    if sm_parts:
        parts.append(
            "## ⚑ 以下数值由框架直接从 kernel 变量提取，是最可信来源\n"
            "## 当 sections 里的数字与此处不一致时，**以此处为准**"
        )
        parts.extend(sm_parts)

    return "\n\n".join(parts)


def count_ground_truth_rows(text: str) -> int:
    """Cheap proxy for "how much real data did we have to anchor on"."""
    return sum(1 for ln in text.splitlines() if "," in ln or ":" in ln)


# ============================================================================
# Reconcile logic
# ============================================================================


_RECONCILE_SYSTEM_PROMPT = """你是论文数字一致性校对员。给你一段已写好的章节 markdown,
和一份从代码与 csv 抽出来的真实数据(ground truth)。你的任务**只有一件**:
**找出章节中与 ground truth 不一致的数字,替换为真实数字。**

严格规则:
1. **只能改数字**(百分比、整数、置信区间 [a, b]、p-value)。
2. **禁止改任何文字、句式、段落结构**。如果章节里说"上涨概率 51.3%",ground truth 是 56.0%,
   只把 51.3% → 56.0,**句子其余部分一字不变**。
3. **只在你 100% 确定时才改**。如果章节里某个数字在 ground truth 里找不到对应物,**保持不变**。
4. 输出 JSON: {"revised_markdown": "...", "changes": [{"old": "51.3%", "new": "56.0%", "reason": "..."}, ...]}
   - 没有任何改动时 changes 为空数组。
5. **不要给"建议"、"说明"、"评价"** — 你只是个数字替换器。
"""


def _llm_request(section_md: str, ground_truth: str) -> LLMRequest:
    return LLMRequest(
        messages=[
            {"role": "system", "content": _RECONCILE_SYSTEM_PROMPT},
            {"role": "user", "content": (
                "## Ground truth (真实数据)\n"
                f"{ground_truth or '(空 — 没有可参考的 csv 或 stdout)'}\n\n"
                "## 待校对的章节\n"
                f"```markdown\n{section_md}\n```\n"
            )},
        ],
        model="chat",
        temperature=0.0,
        max_tokens=6000,   # P12: raised from 4500 — historical runs showed truncation at 4500
        response_format="json_object",
    )


def _strip_numbers(s: str) -> str:
    """Remove all numeric tokens. If two strings have identical _strip_numbers,
    they differ only in numbers — which is exactly what reconcile is allowed to do."""
    s = _NUMBER_RE.sub("", s)
    # Also remove standalone digits to be safe
    s = re.sub(r"\d+", "", s)
    # Collapse residual whitespace/punctuation noise so trivial spacing
    # differences from number removal don't cause false rollbacks.
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _safe_diff(original: str, revised: str) -> bool:
    """Return True if `revised` differs from `original` ONLY in numbers.

    Defense in depth: even if our prompt told the LLM to only change numbers,
    we don't trust it. If the LLM rewrote paragraphs, this catches it and the
    caller rolls back.
    """
    return _strip_numbers(original) == _strip_numbers(revised)


async def reconcile_section(
    section: SectionDraft,
    ground_truth: str,
    *,
    llm: LLMCaller,
) -> tuple[str, list[dict], bool, str | None]:
    """Reconcile one section's markdown.

    Returns (new_markdown, changes_list, rolled_back_flag, error_str).
      - changes_list: [{"old": ..., "new": ..., "reason": ...}], may be empty.
      - rolled_back_flag: True iff diff guard reverted to original.
      - error_str: None on success; LLM/JSON failure description otherwise.
    """
    if not section.markdown.strip():
        return section.markdown, [], False, None

    req = _llm_request(section.markdown, ground_truth)
    try:
        resp = await llm(req)
    except Exception as e:  # noqa: BLE001
        return section.markdown, [], False, f"LLM call failed: {e}"

    try:
        parsed = extract_json(resp.content)
    except ValueError as e:
        return section.markdown, [], False, f"parse failed: {e}"

    revised = str(parsed.get("revised_markdown") or "").strip()
    changes_raw = parsed.get("changes") or []
    changes: list[dict] = [c for c in changes_raw if isinstance(c, dict)]

    if not revised:
        return section.markdown, [], False, "LLM returned empty revised_markdown"

    if revised == section.markdown:
        return section.markdown, changes, False, None

    if not _safe_diff(section.markdown, revised):
        # LLM tried to rewrite prose, not just numbers → reject the revision.
        return section.markdown, changes, True, None

    return revised, changes, False, None


async def reconcile_all_sections(
    state: PaperState,
    *,
    llm: LLMCaller,
) -> ReconcileReport:
    """Walk every section, reconcile in place. Returns a report (also useful
    for tests). Caller is responsible for state.save() after."""
    report = ReconcileReport()
    ground_truth = collect_ground_truth(state)
    report.ground_truth_rows = count_ground_truth_rows(ground_truth)

    # If ground truth is empty there's nothing to reconcile against —
    # bail out cheaply rather than waste an LLM call per section.
    if not ground_truth:
        log.info("reconcile: no ground truth (no csv outputs / no Coder stdout)")
        return report

    new_sections: list[SectionDraft] = []
    for sec in state.sections:
        report.sections_inspected += 1
        if not sec.markdown.strip():
            new_sections.append(sec)
            continue

        # P18: early-skip — sections with no "interesting numbers"
        # (percentages, 3+ digit integers, multi-decimal values) cannot have
        # number mismatches worth fixing. Skipping them saves ~1000 tokens per
        # empty call; historically 72% of all reconciler LLM calls produce
        # zero changes, and most are on number-free sections like SYMBOLS /
        # STRENGTHS_WEAKNESSES / ASSUMPTIONS.
        section_numbers = _NUMBER_RE.findall(sec.markdown)
        if len(section_numbers) < 1:
            log.debug("reconcile: skip %s — no interesting numbers",
                      sec.section.value)
            new_sections.append(sec)
            continue

        revised, changes, rolled_back, err = await reconcile_section(
            sec, ground_truth, llm=llm,
        )
        report.llm_calls += 1
        if err:
            report.errors.append(f"{sec.section.value}: {err}")
            new_sections.append(sec)
            continue
        if rolled_back:
            report.sections_rolled_back += 1
            new_sections.append(sec)
            continue
        if changes and revised != sec.markdown:
            report.sections_revised += 1
            new_sec = sec.model_copy(update={
                "markdown": revised,
                "word_count": len(revised),
                "generated_by": sec.generated_by + ".reconciled",
            })
            new_sections.append(new_sec)
        else:
            new_sections.append(sec)

    state.sections = new_sections
    return report
