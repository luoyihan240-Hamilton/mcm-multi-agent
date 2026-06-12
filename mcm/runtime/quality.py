"""Content quality guard — refuse to render suspiciously empty output.

Analog of polymarket's "all-default guard" (v4.3.1 Q16):
LLM pipelines can silently produce shells — sections present but near-empty,
models picked but with no formulation, code cells all failed. If we render
that into a PDF, the user sees a professional-looking but useless artifact.

The guard runs pre-render and raises ContentTooThin when any of these hold:
- Fewer than N sections
- Any required section is missing
- Total markdown body is below a byte threshold
- All coder outcomes failed (no real computation happened)
- Writer's word_count is zero across > half the sections

Non-fatal warnings (recorded in report.warnings, don't block render):
- Writer references {{fig:id}} / {{tab:id}} that don't exist in state
- A figure/table exists but is never referenced in any section

Bypass with `force=True` if the user genuinely wants a partial render.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .models import PaperState, SectionName


# Required sections before render is considered safe
_REQUIRED_SECTIONS: set[SectionName] = {
    SectionName.ABSTRACT,
    SectionName.PROBLEM_RESTATE,
    SectionName.PROBLEM_ANALYSIS,
    SectionName.ASSUMPTIONS,
}


# Heuristics — tune based on real-world runs
_MIN_TOTAL_BODY_CHARS = 1500      # CUMCM minimum viable paper is ~3000, floor at half
_MIN_SECTIONS = 6
_MAX_EMPTY_SECTION_RATIO = 0.5    # >50% empty sections = broken


_FIG_REF = re.compile(r"\{\{fig:([A-Za-z0-9_\-]+)\}\}")
_TAB_REF = re.compile(r"\{\{tab:([A-Za-z0-9_\-]+)\}\}")


class ContentTooThin(Exception):
    """Raised pre-render when output is judged too thin to be useful."""


@dataclass
class QualityReport:
    ok: bool
    total_body_chars: int = 0
    section_count: int = 0
    empty_section_count: int = 0
    missing_required: list[SectionName] = field(default_factory=list)
    code_success_rate: float = 0.0
    issues: list[str] = field(default_factory=list)           # fatal
    warnings: list[str] = field(default_factory=list)         # non-fatal

    def summary(self) -> str:
        lines = [
            f"  sections:        {self.section_count} (empty: {self.empty_section_count})",
            f"  total body:      {self.total_body_chars} chars",
            f"  code success:    {self.code_success_rate:.0%}",
        ]
        if self.missing_required:
            lines.append(
                "  missing:         "
                + ", ".join(s.value for s in self.missing_required)
            )
        if self.issues:
            lines.append("  issues:")
            for i in self.issues:
                lines.append(f"    - {i}")
        if self.warnings:
            lines.append("  warnings:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


def evaluate(state: PaperState) -> QualityReport:
    """Inspect the state and return a QualityReport.

    This is non-destructive — it reads PaperState without mutating it.
    """
    report = QualityReport(ok=True)
    report.section_count = len(state.sections)
    report.total_body_chars = sum(len(s.markdown or "") for s in state.sections)
    report.empty_section_count = sum(
        1 for s in state.sections if not (s.markdown or "").strip()
    )

    present = {s.section for s in state.sections if (s.markdown or "").strip()}
    report.missing_required = sorted(
        _REQUIRED_SECTIONS - present, key=lambda s: s.value
    )

    # Coder success rate — across all recorded outcomes.
    # P12: SKIPPED tasks (upstream critical failure propagation) are excluded
    # from both numerator and denominator — they're not "failed" in the
    # meaningful sense; they just never ran.
    total = 0
    ok = 0
    for outs in state.coder_outcomes.values():
        for o in outs:
            tail = o.get("stdout_tail", "") or ""
            errors = o.get("errors", []) or []
            is_skipped = (
                "[SKIPPED:" in tail
                or any("skipped" in str(e).lower() for e in errors)
            )
            if is_skipped:
                continue
            total += 1
            if o.get("success"):
                ok += 1
    report.code_success_rate = (ok / total) if total > 0 else 0.0

    # Fatal checks
    if report.section_count < _MIN_SECTIONS:
        report.issues.append(
            f"section count {report.section_count} < required {_MIN_SECTIONS}"
        )
    if report.total_body_chars < _MIN_TOTAL_BODY_CHARS:
        report.issues.append(
            f"total body {report.total_body_chars} chars < minimum "
            f"{_MIN_TOTAL_BODY_CHARS}"
        )
    if report.missing_required:
        report.issues.append(
            "missing required sections: "
            + ", ".join(s.value for s in report.missing_required)
        )
    if report.section_count > 0:
        empty_ratio = report.empty_section_count / report.section_count
        if empty_ratio > _MAX_EMPTY_SECTION_RATIO:
            report.issues.append(
                f"{empty_ratio:.0%} of sections are empty (>{_MAX_EMPTY_SECTION_RATIO:.0%})"
            )
    if total > 0 and report.code_success_rate == 0.0:
        report.issues.append("all coder tasks failed — no real computation in paper")

    # Non-fatal: figure/table reference integrity
    available_figs = {f.figure_id for f in state.figures}
    available_tabs = {t.table_id for t in state.tables}
    referenced_figs: set[str] = set()
    referenced_tabs: set[str] = set()
    dangling_fig: set[str] = set()
    dangling_tab: set[str] = set()

    for s in state.sections:
        md = s.markdown or ""
        for fid in _FIG_REF.findall(md):
            referenced_figs.add(fid)
            if fid not in available_figs:
                dangling_fig.add(fid)
        for tid in _TAB_REF.findall(md):
            referenced_tabs.add(tid)
            if tid not in available_tabs:
                dangling_tab.add(tid)

    if dangling_fig:
        report.warnings.append(
            "dangling figure references (will render as '图??'): "
            + ", ".join(sorted(dangling_fig)[:8])
        )
    if dangling_tab:
        report.warnings.append(
            "dangling table references (will render as '表??'): "
            + ", ".join(sorted(dangling_tab)[:8])
        )
    orphan_figs = available_figs - referenced_figs
    orphan_tabs = available_tabs - referenced_tabs
    if orphan_figs:
        report.warnings.append(
            f"{len(orphan_figs)} figure(s) never referenced — won't appear in PDF"
        )
    if orphan_tabs:
        report.warnings.append(
            f"{len(orphan_tabs)} table(s) never referenced — won't appear in PDF"
        )

    # P0-4 (v0.6.5): hypothesis-testing 5-tuple presence check.
    # Each model_solve subsection must contain enough hypothesis-test signal
    # for an evaluator to judge "是否有效". If the LLM skipped it (Q1/Q2/Q4
    # SWUFE failure mode), produce WARN per missing sub.
    ht_signal_re = re.compile(
        r"(?:p\s*[-‑]?\s*value|p\s*[<≤=>]\s*0\.\d|H[01]\b|"
        r"拒绝\s*H0|不能拒绝|reject\s+H0|fail\s+to\s+reject|"
        r"binomtest|ttest|χ²|chi-?squared|wilson)",
        re.IGNORECASE,
    )
    ht_missing: list[str] = []
    for d in state.sections:
        if d.section != SectionName.MODEL_SOLVE:
            continue
        body = d.markdown or ""
        if not body.strip():
            continue
        if not ht_signal_re.search(body):
            label = d.section.value + (
                f"/{d.sub_problem_id}" if d.sub_problem_id else ""
            )
            ht_missing.append(label)
    if ht_missing:
        report.warnings.append(
            "hypothesis-testing five-tuple absent in: "
            + ", ".join(ht_missing[:6])
            + " — evaluators cannot judge '是否有效' without H0/H1/p-value/decision"
        )

    # P1-1 (v0.7): business-semantics gate. Targets the SWUFE 2026 校赛
    # failure modes that slipped past P0-1~4: Q3 N=100 (truncated sample) and
    # Q4 p_hat=1.0 (Y=N logic bug). Defaults catch p_hat ∈ [0,0.02]∪[0.98,1];
    # min_n violations are opt-in via DataSpec sub_problem_constraints.
    bs_issues, bs_warnings = _check_business_semantics(state)
    report.issues.extend(bs_issues)
    report.warnings.extend(bs_warnings)

    # P1-2 (v0.7): baseline-presence soft check. The coder is *prompted* to
    # produce a baseline task (strong); here we only verify the rendered
    # MODEL_SOLVE markdown actually mentions one (soft warning).
    bl_warnings = _check_baseline_presence(state)
    report.warnings.extend(bl_warnings)

    # P1-3 (v0.7): multi-CI presence soft check. Sub-problems flagged as
    # needing baseline (same heuristic) should have ≥3 distinct CI methods
    # printed in MODEL_SOLVE markdown (Wilson / Clopper-Pearson / Bootstrap /
    # t-CI / etc.). Single-method CI → warning, not fatal.
    ci_warnings = _check_multi_ci_presence(state)
    report.warnings.extend(ci_warnings)

    # P1-4 (v0.7): sensitivity-analysis presence soft check. When any
    # sub-problem in this paper would benefit from baseline (P1-2 heuristic),
    # the SENSITIVITY section must mention parameter perturbation; missing
    # → warning. Catches the "Writer wrote a generic caveat instead of real
    # sensitivity" failure mode.
    sa_warnings = _check_sensitivity_presence(state)
    report.warnings.extend(sa_warnings)

    # P1-5 (v0.7): cross-task data-consistency soft check. When the same
    # named quantity appears in multiple coder_outcomes for one sub-problem
    # with different values, surface a warning. Catches "task A: N=63109,
    # task B: N=58000" silent drift bugs.
    cc_warnings = _check_cross_task_consistency(state)
    report.warnings.extend(cc_warnings)

    # P1-7 (v0.7.3): degenerate-solution soft check. If a numerical solver
    # printed "T range: [37.00, 37.00]" or similar (min == max where the
    # physical setup demands change), surface a warning so reviewer/writer
    # can flag the bug. Catches the 2018A Crank-Nicolson failure mode where
    # the LLM "solved" the PDE but boundary conditions never propagated.
    dg_warnings = _check_degenerate_solution(state)
    report.warnings.extend(dg_warnings)

    report.ok = not report.issues     # warnings don't fail the gate
    return report


def guard(state: PaperState, *, force: bool = False) -> QualityReport:
    """Check quality; raise if thin unless force=True. Returns the report either way."""
    report = evaluate(state)
    if not report.ok and not force:
        raise ContentTooThin(
            "Paper content failed quality guard.\n" + report.summary()
            + "\n\nIf you want to render anyway, pass force=True "
            "(e.g. `mcm render --force`)."
        )
    return report


# ============================================================================
# P1-1 (v0.7): business-semantics quality gate
# ============================================================================
#
# Targets two general failure modes that P0-1~4 cannot catch:
#   1. Sample-size truncation — code accidentally `.head(N)` truncates a set
#      that should have thousands of rows, but every printed number is
#      internally consistent, so reconcile passes. Detected via per-sub-problem
#      `min_n` declared in DataSpec.
#      (Concrete instance from SWUFE 2026: Q3 N=100 from accidental `.head(100)`)
#   2. Boundary-probability bug — hypothesis-test code computes a degenerate
#      proportion (numerator equals denominator, or zero events), producing
#      `p_hat = 1.0000` or `p_hat = 0.0000`. Logically impossible for any real
#      population-level estimate; default p_hat suspect range [0, 0.02] ∪
#      [0.98, 1.0] flags it.
#      (Concrete instance from SWUFE 2026: Q4 P(次日涨)=1.0000 from up_count=total_count)
#
# Both patterns are domain-agnostic: the same logic applies whether the
# proportion is a stock signal, a medical positive rate, a manufacturing
# pass rate, or a classifier accuracy.
#
# Design choices:
#   - p_hat boundary: fatal (issues) — almost always a real bug
#   - min_n violation: warning — small N is a judgment call, not a guarantee
#   - Numbers are scraped from MODEL_SOLVE markdown via regex anchored on
#     generic stats vocabulary (P(...), p_hat, 概率, 比例, rate, accuracy,
#     prevalence, ...) rather than domain-specific outcome words.


# Default p_hat suspicion range — outside this is suspect.
_P_HAT_SAFE_LOW = 0.02
_P_HAT_SAFE_HIGH = 0.98

# Sample-size patterns. Order matters — longer matches first.
_N_PATTERNS = [
    # "N = 63109"  / "n=100" — explicit math notation
    re.compile(r"\b[Nn]\s*=\s*(\d{1,9})\b"),
    # "样本量 100" / "样本数 = 1000" / "样本大小: 4045"
    re.compile(r"样本(?:量|数|大小)\s*[=:]?\s*(\d{1,9})"),
    # "共 12345 个事件 / 个样本" — generic count phrase
    re.compile(r"共\s*(\d{2,9})\s*个"),
    # "信号数 = 4045" / "信号个数: 100"
    re.compile(r"信号(?:数|个数)\s*[=:]?\s*(\d{1,9})"),
    # "总样本 X" / "观测数 X"
    re.compile(r"(?:总样本|观测(?:数|样本))\s*[=:]?\s*(\d{2,9})"),
]

# Proportion patterns: pull a number that's claimed to be a probability.
_P_PATTERNS_DECIMAL = [
    # "P(event) = 0.4729" / "P(X) = 1.0000" — generic probability notation
    re.compile(r"P\s*\([^)]+\)\s*=\s*(1\.0+|0\.\d+)"),
    # "p_hat = 1.0000" / "p_hat=0.4729" — standard stats shorthand
    re.compile(r"\bp[_\-]?hat\s*=\s*(1\.0+|0\.\d+)"),
    # "估计概率 0.4729" / "概率 = 1.0000" — avoid catching "p-value"
    re.compile(r"(?<!p[-_])概率\s*[=:]?\s*(1\.0+|0\.\d+)"),
    # "比例 = 0.4729" / "频率 = 0.05" / "占比 = 0.12"
    re.compile(r"(?:比例|频率|占比)\s*[=:]?\s*(1\.0+|0\.\d+)"),
    # English: "rate = 0.4729" / "accuracy = 0.987" / "recall: 0.5"
    re.compile(
        r"\b(?:rate|accuracy|precision|recall|prevalence|incidence|sensitivity|specificity)"
        r"\s*[=:]\s*(1\.0+|0\.\d+)",
        re.IGNORECASE,
    ),
]
_P_PATTERNS_PERCENT = [
    # "P(X) = 47.29%" / "比例 = 99.99%" / "accuracy = 87.5%"
    re.compile(
        r"(?:P\s*\([^)]+\)|p[_\-]?hat|概率|比例|频率|占比|"
        r"rate|accuracy|precision|recall|prevalence|incidence|sensitivity|specificity)"
        r"\s*[=:]?\s*(\d{1,3}(?:\.\d+)?)\s*%",
        re.IGNORECASE,
    ),
    # Bare "47.29%" preceded by generic outcome/event/positive-rate phrases
    # (NOT domain-specific terms — covers stock, medical, physics, etc.)
    re.compile(
        r"(?:阳性|阴性|有效|准确|通过|失败|"
        r"positive|negative|success|failure|hit|correct)"
        r"\s*[^0-9\n]{0,8}(\d{1,3}(?:\.\d+)?)\s*%",
        re.IGNORECASE,
    ),
]


@dataclass(frozen=True)
class BusinessNumbers:
    """Numbers scraped from a single MODEL_SOLVE section.

    sample_sizes: integers that look like N / 样本量 / 共 X 个.
    proportions:  floats in [0,1] that look like P(...) / p_hat / 概率.
    """
    sample_sizes: list[int] = field(default_factory=list)
    proportions: list[float] = field(default_factory=list)


def _extract_business_numbers(md: str) -> BusinessNumbers:
    """Best-effort extraction. Tuned to favor recall over precision for the
    SWUFE-class of bugs; downstream checks tolerate a few false positives
    because they only act on extreme values."""
    sizes: list[int] = []
    props: list[float] = []
    if not md:
        return BusinessNumbers(sample_sizes=sizes, proportions=props)

    for pat in _N_PATTERNS:
        for m in pat.finditer(md):
            try:
                v = int(m.group(1))
            except (ValueError, IndexError):
                continue
            if v >= 1:
                sizes.append(v)

    for pat in _P_PATTERNS_DECIMAL:
        for m in pat.finditer(md):
            try:
                v = float(m.group(1))
            except (ValueError, IndexError):
                continue
            if 0.0 <= v <= 1.0:
                props.append(v)

    for pat in _P_PATTERNS_PERCENT:
        for m in pat.finditer(md):
            try:
                v = float(m.group(1)) / 100.0
            except (ValueError, IndexError):
                continue
            if 0.0 <= v <= 1.0:
                props.append(v)

    return BusinessNumbers(sample_sizes=sizes, proportions=props)


def _sub_constraints(state: PaperState) -> dict[str, dict[str, Any]]:
    """Read DataSpec → domain.rules.sub_problem_constraints, defensively.

    Returns {} when no DataSpec / no constraints / malformed shape. Constraint
    keys we know about: min_n (int), p_hat_range ([low, high])."""
    if not state.data_spec:
        return {}
    rules = (state.data_spec.get("domain") or {}).get("rules") or {}
    c = rules.get("sub_problem_constraints")
    if not isinstance(c, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in c.items():
        if isinstance(v, dict):
            out[str(k)] = v
    return out


def _check_business_semantics(
    state: PaperState,
) -> tuple[list[str], list[str]]:
    """Inspect every MODEL_SOLVE section's numbers and return (issues, warnings).

    - p_hat in [0, _P_HAT_SAFE_LOW] ∪ [_P_HAT_SAFE_HIGH, 1] → fatal issue,
      unless the sub_problem_constraints widen the range.
    - min_n violation → warning (sample-size adequacy is a judgment call).
    """
    constraints = _sub_constraints(state)
    issues: list[str] = []
    warnings: list[str] = []

    for s in state.sections:
        if s.section != SectionName.MODEL_SOLVE:
            continue
        body = s.markdown or ""
        if not body.strip():
            continue
        sub_id = s.sub_problem_id or s.section.value
        nums = _extract_business_numbers(body)
        sub_c = constraints.get(sub_id, {})

        # p_hat boundary check — default range unless overridden.
        lo, hi = _P_HAT_SAFE_LOW, _P_HAT_SAFE_HIGH
        if isinstance(sub_c.get("p_hat_range"), (list, tuple)) and len(sub_c["p_hat_range"]) == 2:
            try:
                lo = float(sub_c["p_hat_range"][0])
                hi = float(sub_c["p_hat_range"][1])
            except (TypeError, ValueError):
                pass
        suspect_props = sorted({
            p for p in nums.proportions
            if p <= lo or p >= hi
        })
        if suspect_props:
            issues.append(
                f"{sub_id} 业务语义:概率 p_hat ∈ "
                + "{" + ", ".join(f"{p:.4f}" for p in suspect_props[:4]) + "}"
                + f" 落在可疑边界 [0,{lo:.2f}]∪[{hi:.2f},1];"
                "通常意味着假设检验代码逻辑错误(如 上涨次数=总次数)或样本退化。"
            )

        # min_n check — opt-in via DataSpec.
        min_n = sub_c.get("min_n")
        if isinstance(min_n, int) and min_n > 0 and nums.sample_sizes:
            n_max = max(nums.sample_sizes)
            if n_max < min_n:
                warnings.append(
                    f"{sub_id} 样本量 N={n_max} 低于阈值 {min_n};"
                    "可能是 .head(N) 截断或上游过滤过严,请核对数据加载证据。"
                )

    return issues, warnings


# ============================================================================
# P1-2 (v0.7): baseline-comparison presence check (soft warning)
# ============================================================================
#
# Strategy/prediction/classification papers without a baseline comparison
# read as "策略 P(涨)=0.5234" with no anchor — evaluators can't tell whether
# 0.5234 is meaningful. The coder is prompted to produce a baseline task
# (P1-2 strong constraint in coder.plan_tasks_for_sub_problem); this soft
# check catches the case where the LLM produced the task but Writer dropped
# the comparison from the final markdown.
#
# We only warn (never block) because the Writer might use synonyms we don't
# recognize, and a baseline-less paper is suboptimal but renderable.


_BASELINE_KEYWORDS_RE = re.compile(
    r"(?:基线|对照(?:组|实验|方法)?|benchmark|baseline|naive\s*(?:model|预测|baseline)?|"
    r"buy[-\s]?and[-\s]?hold|随机策略|历史频率|朴素预测|多数类|majority\s*class|"
    r"persistence|历史均值|平均预测|"
    r"\bvs\.?\s*(?:基线|baseline|随机|朴素|naive|benchmark))",
    re.IGNORECASE,
)


def _resolve_baseline_requirement(
    sub_id: str,
    problem_types: list[Any],
    constraints: dict[str, dict[str, Any]],
) -> bool:
    """Same logic as coder._sub_needs_baseline, kept here so quality.py
    doesn't import from agents/. Heuristic: prediction/classification need
    baseline; DataSpec sub_problem_constraints.{Q}.requires_baseline overrides."""
    sub_c = constraints.get(sub_id, {})
    override = sub_c.get("requires_baseline")
    if isinstance(override, bool):
        return override
    type_values = {
        getattr(t, "value", t) if not isinstance(t, str) else t
        for t in problem_types
    }
    return bool(type_values & {"prediction", "classification"})


def _check_baseline_presence(state: PaperState) -> list[str]:
    """Soft check: every sub-problem flagged as needing a baseline must have
    baseline-related keywords in its MODEL_SOLVE markdown.

    No-op when no problem is parsed yet (resume edge case)."""
    if not state.problem:
        return []
    constraints = _sub_constraints(state)
    type_by_sub = {
        sub.id: list(sub.problem_types) for sub in state.problem.sub_problems
    }

    warnings: list[str] = []
    seen_subs: set[str] = set()
    for s in state.sections:
        if s.section != SectionName.MODEL_SOLVE:
            continue
        sub_id = s.sub_problem_id
        if not sub_id or sub_id in seen_subs:
            continue
        seen_subs.add(sub_id)
        if not _resolve_baseline_requirement(
            sub_id, type_by_sub.get(sub_id, []), constraints,
        ):
            continue
        body = s.markdown or ""
        if not body.strip():
            continue
        if not _BASELINE_KEYWORDS_RE.search(body):
            warnings.append(
                f"{sub_id} 是预测/分类/策略类问题但 model_solve 未提及基线对照;"
                "评委难以判断结果是否优于朴素方法。建议加入对照基线(历史均值/随机/多数类/persistence/buy-and-hold 等,按题目领域选择)。"
            )
    return warnings


# ============================================================================
# P1-3 (v0.7): multi-CI presence check (soft warning)
# ============================================================================
#
# AutoMCM-Pro reports Wilson + Clopper-Pearson + Bootstrap simultaneously for
# every proportion estimate. This makes the result robust to method choice and
# impresses evaluators. We check that MODEL_SOLVE sections for applicable
# sub-problems mention ≥3 distinct CI method keywords. If fewer are found,
# emit a warning (never fatal — the paper is still renderable).

# Each tuple: (canonical_name, regex pattern that detects it in markdown)
_CI_METHODS: list[tuple[str, re.Pattern[str]]] = [
    ("Wilson", re.compile(r"wilson", re.IGNORECASE)),
    ("Clopper-Pearson", re.compile(
        r"clopper[-\s]?pearson|exact\s*(?:binomial\s*)?ci|method\s*[=:]\s*['\"]?beta",
        re.IGNORECASE,
    )),
    ("Bootstrap", re.compile(r"bootstrap", re.IGNORECASE)),
    ("t-CI", re.compile(
        r"t\s*(?:分布|distribution)?\s*(?:置信区间|CI|confidence)|"
        r"t\.interval|tconfint|sem\s*\*\s*t",
        re.IGNORECASE,
    )),
    ("Normal-approx", re.compile(
        r"(?:正态|normal)\s*(?:近似|approx)|wald\s*(?:ci|区间|interval)",
        re.IGNORECASE,
    )),
    ("Percentile", re.compile(
        r"percentile\s*(?:ci|区间|method|bootstrap)|百分位(?:法|区间)",
        re.IGNORECASE,
    )),
    ("BCa", re.compile(r"bc[_\s]?a|bias[- ]corrected", re.IGNORECASE)),
    ("Agresti-Coull", re.compile(r"agresti[-\s]?coull", re.IGNORECASE)),
    ("Jeffreys", re.compile(r"jeffreys", re.IGNORECASE)),
]

_MIN_CI_METHODS_REQUIRED = 3


def _count_ci_methods(md: str) -> list[str]:
    """Return canonical names of CI methods found in markdown text."""
    found: list[str] = []
    for name, pat in _CI_METHODS:
        if pat.search(md):
            found.append(name)
    return found


def _check_multi_ci_presence(state: PaperState) -> list[str]:
    """Soft check: sub-problems that need baseline (same P1-2 heuristic) should
    report ≥3 distinct CI methods in MODEL_SOLVE. Fewer → warning."""
    if not state.problem:
        return []
    constraints = _sub_constraints(state)
    type_by_sub = {
        sub.id: list(sub.problem_types) for sub in state.problem.sub_problems
    }

    warnings: list[str] = []
    seen_subs: set[str] = set()
    for s in state.sections:
        if s.section != SectionName.MODEL_SOLVE:
            continue
        sub_id = s.sub_problem_id
        if not sub_id or sub_id in seen_subs:
            continue
        seen_subs.add(sub_id)
        if not _resolve_baseline_requirement(
            sub_id, type_by_sub.get(sub_id, []), constraints,
        ):
            continue
        body = s.markdown or ""
        if not body.strip():
            continue
        found = _count_ci_methods(body)
        if len(found) < _MIN_CI_METHODS_REQUIRED:
            missing_n = _MIN_CI_METHODS_REQUIRED - len(found)
            found_str = ", ".join(found) if found else "无"
            warnings.append(
                f"{sub_id} 仅检测到 {len(found)} 种 CI 方法({found_str}),"
                f"建议至少 {_MIN_CI_METHODS_REQUIRED} 种(如 Wilson + Clopper-Pearson + Bootstrap);"
                f"多重 CI 可展示结果对方法的稳健性。"
            )
    return warnings


# ============================================================================
# P1-5 (v0.7): cross-task data-consistency check (soft warning)
# ============================================================================
#
# When the same named quantity (e.g. `N_signals`, `total_limitup`) appears in
# multiple Coder task stdouts for one sub-problem with materially different
# values, that's almost always a silent re-filtering / truncation bug:
#   task A: prints `N_signals=63109`
#   task B: re-applies a filter, prints `N_signals=58000`
#   task C: cites task A's number in the hypothesis test
# All three cells run cleanly, so P0-2 / reconcile / P1-1 don't catch it.
#
# We extract `<NAME>=<INT>` patterns from stdout_tail per task and flag any
# name whose values disagree across tasks for the same sub-problem.


# Match `NAME = 1234` / `NAME=1234` / `NAME: 1234` where NAME starts with
# `N_` / `n_` / `len_` / `total_` / contains `count` (case-insensitive). The
# leading anchor reduces false positives from e.g. ages, prices, dates.
_NAMED_INT_RE = re.compile(
    r"\b(?P<name>(?:N_|n_|len_|total_|num_|count_|num)\w*|"
    r"\w*(?:_count|_n|Count|_total|_size))"
    r"\s*[=:]\s*(?P<value>\d{2,12})\b"
)

# At most this many distinct values for one name across tasks before we
# warn. We use 1 (any disagreement → warn) but allow easy tuning here.
_CONSISTENCY_MAX_DISTINCT = 1


def _extract_named_ints(text: str) -> dict[str, set[int]]:
    """Return {name: {values_seen}} from one block of stdout text."""
    out: dict[str, set[int]] = {}
    if not text:
        return out
    for m in _NAMED_INT_RE.finditer(text):
        name = m.group("name")
        try:
            v = int(m.group("value"))
        except (TypeError, ValueError):
            continue
        out.setdefault(name, set()).add(v)
    return out


def _check_cross_task_consistency(state: PaperState) -> list[str]:
    """Soft check: per sub-problem, the same named integer (N_*, total_*,
    *_count, etc.) printed by multiple tasks should agree.

    Only inspects sub-problems that need baseline (same P1-2 gate) — for
    pure-optimization problems cross-task drift is less of a concern."""
    if not state.problem:
        return []
    constraints = _sub_constraints(state)
    type_by_sub = {
        sub.id: list(sub.problem_types) for sub in state.problem.sub_problems
    }

    warnings: list[str] = []
    for sub_id, outcomes in state.coder_outcomes.items():
        if not _resolve_baseline_requirement(
            sub_id, type_by_sub.get(sub_id, []), constraints,
        ):
            continue
        if not outcomes or len(outcomes) < 2:
            continue

        # Aggregate {name: {value: [task_purpose, ...]}} across this sub's tasks
        name_to_value_tasks: dict[str, dict[int, list[str]]] = {}
        for o in outcomes:
            stdout = str(o.get("stdout_tail", "") or "")
            purpose = str(o.get("task_purpose", "") or "")[:60]
            named = _extract_named_ints(stdout)
            for name, values in named.items():
                bucket = name_to_value_tasks.setdefault(name, {})
                for v in values:
                    bucket.setdefault(v, []).append(purpose)

        for name, vmap in name_to_value_tasks.items():
            if len(vmap) <= _CONSISTENCY_MAX_DISTINCT:
                continue
            details = "; ".join(
                f"{v}({tasks[0] or 'task'})"
                for v, tasks in sorted(vmap.items())[:4]
            )
            warnings.append(
                f"{sub_id} 跨 task 数据不一致:`{name}` 出现 {len(vmap)} 个不同值 "
                f"({details});可能是中途 .head()/筛选漂移,论文中引用的 N 可能矛盾。"
            )
    return warnings


# ============================================================================
# P1-4 (v0.7): sensitivity-analysis presence check (soft warning)
# ============================================================================
#
# When a paper has any sub-problem that needs baseline / multi-CI (P1-2 gate),
# it should also discuss parameter sensitivity — same class of evaluator
# expectations. Writer has a `write_sensitivity` function but routinely falls
# back to "(no sensitivity analysis was performed)" when the coder never
# produced perturbation results.
#
# We check the SENSITIVITY section markdown for keywords signaling real
# perturbation work, not a generic caveat.


_SENSITIVITY_KEYWORDS_RE = re.compile(
    r"(?:扰动|敏感(?:性|度)|灵敏(?:性|度)|sensitivity|"
    r"perturbation|perturb|参数变化|参数扰动|"
    r"±\s*\d|±\s*\d|"   # ±10%, ±0.05
    r"\+/?-\s*\d|"            # +/-10, +-0.05
    r"网格搜索|grid\s*search|robustness)",
    re.IGNORECASE,
)

_SENSITIVITY_CAVEAT_RE = re.compile(
    r"(?:未(?:执行|进行|做)|no\s+sensitivity|not\s+performed|"
    r"未进行(?:灵敏度|敏感性)分析|待补充)",
    re.IGNORECASE,
)


def _paper_needs_sensitivity(state: PaperState) -> bool:
    """True iff any sub-problem in this paper needs baseline (same P1-2 gate).

    No problem yet → False (resume edge case). No data spec → falls back to
    heuristic over problem_types."""
    if not state.problem:
        return False
    constraints = _sub_constraints(state)
    for sub in state.problem.sub_problems:
        if _resolve_baseline_requirement(
            sub.id, list(sub.problem_types), constraints,
        ):
            return True
    return False


def _check_sensitivity_presence(state: PaperState) -> list[str]:
    """Soft check: when paper needs sensitivity, SENSITIVITY section must
    contain perturbation-related keywords (not a generic caveat)."""
    if not _paper_needs_sensitivity(state):
        return []

    sens_sections = [
        s for s in state.sections if s.section == SectionName.SENSITIVITY
    ]
    if not sens_sections:
        return [
            "灵敏度分析章节缺失;本论文存在预测/分类/策略类子问题,"
            "应有独立的参数扰动 / 敏感度分析章节(建议 ±10%、±20% 或离散网格扰动)。"
        ]

    warnings: list[str] = []
    for s in sens_sections:
        body = (s.markdown or "").strip()
        if not body:
            warnings.append(
                "灵敏度分析章节存在但内容为空;请补充参数扰动结果。"
            )
            continue
        has_real = bool(_SENSITIVITY_KEYWORDS_RE.search(body))
        has_caveat = bool(_SENSITIVITY_CAVEAT_RE.search(body))
        if not has_real or has_caveat:
            warnings.append(
                "灵敏度分析章节未提供实质性扰动结果(未检测到 ±%/参数扰动/sensitivity "
                "等关键词,或包含 '未执行/待补充' 字样);"
                "评委会扣分,建议补充 1-3 个关键参数的 ±10%/±20% 扰动对照。"
            )
    return warnings


# ============================================================================
# P1-7 (v0.7.3): degenerate-solution check (soft warning)
# ============================================================================
#
# Numerical solvers (PDE/ODE/optimization) sometimes "succeed" while producing
# trivial output: temperatures stuck at initial value, optimizer x_opt == x0,
# loss never decreased. P1-1 catches degenerate proportions; this catches
# degenerate scalars / arrays printed in coder_outcomes stdout.
#
# Concrete trigger from the 2018A run: stdout contained
#   "T range: [37.00, 37.00]"   (min == max, but physical setup says it MUST change)
#   "Final skin temperature: 37.00 °C"  (initial body temp = final = no transfer happened)
# The LLM saw these as success and never self-repaired.


# Catch "X range: [a, a]" or "min=37.0, max=37.0" patterns where the two
# numbers in the same line are equal — a strong signal of degenerate output.
_RANGE_PATTERNS = [
    # "T range: [37.00, 37.00]" or "range: (1.5, 1.5)"
    re.compile(r"\brange[:\s]*[\[\(]\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*[\]\)]"),
    # "min=37.00, max=37.00" / "min: 37, max: 37"
    re.compile(r"\bmin\s*[=:]\s*(-?\d+\.?\d*).{1,15}max\s*[=:]\s*(-?\d+\.?\d*)"),
    # "[37.00, 37.00]" prefixed by 范围/区间/分布
    re.compile(r"(?:范围|区间|分布)[^[\(]{0,15}[\[\(]\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)"),
]


def _check_degenerate_solution(state: PaperState) -> list[str]:
    """Soft check: scan coder_outcomes stdout for "min == max" range prints
    that indicate a numerical solver returned trivial output."""
    warnings: list[str] = []
    for sub_id, outcomes in state.coder_outcomes.items():
        for o in outcomes:
            stdout = str(o.get("stdout_tail", "") or "")
            if not stdout:
                continue
            purpose = str(o.get("task_purpose", "") or "")[:50]
            for pat in _RANGE_PATTERNS:
                for m in pat.finditer(stdout):
                    try:
                        a = float(m.group(1))
                        b = float(m.group(2))
                    except (TypeError, ValueError):
                        continue
                    # Both equal AND not zero (zero often = uninitialised array).
                    if abs(a - b) < 1e-9 and abs(a) > 1e-9:
                        warnings.append(
                            f"{sub_id}/{purpose}: 数值解疑似退化(min==max=={a});"
                            f"边界条件/源项/迭代循环可能未生效,建议检查 solver 实现。"
                        )
                        break  # one warning per outcome is enough
                else:
                    continue
                break
    return warnings
