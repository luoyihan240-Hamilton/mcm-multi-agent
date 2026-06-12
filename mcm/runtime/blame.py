"""Post-run accountability report generator.

Reads trace/*.jsonl + paper_state.json, identifies failed tasks, classifies
root causes, and produces a structured blame report for 复盘.

v2 (P2-blame): 新增三个分析维度:
  1. plan vs actual — LLM plan_tasks hint 里的约束 vs 代码实际实现
  2. critique 命中率 — critique 预测的问题 vs 实际失败的对应关系
  3. SKIPPED task 追踪 — P2-6 传播控制产生的跳过链路

Usage (CLI):
    mcm blame --slug <paper_slug>
    mcm blame --slug <paper_slug> --output blame_report.md

Or programmatically:
    from mcm.runtime.blame import generate_blame_report
    report = generate_blame_report(state)
    print(report.to_markdown())
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import PaperState


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BlameEntry:
    """One accountability finding."""
    sub_problem: str
    task_purpose: str
    agent: str
    severity: str           # "critical" | "high" | "medium" | "low"
    root_cause_type: str    # "prompt_deficiency" | "llm_capability" | "data_issue"
                            # | "framework_bug" | "constraint_ignored" | "critique_miss"
    description: str
    evidence: str           # relevant excerpt from trace
    suggestion: str         # what to fix


@dataclass
class PlanActualGap:
    """One gap between what LLM planned and what was actually executed."""
    sub_problem: str
    task_purpose: str
    task_type: str
    planned_constraint: str   # constraint mentioned in hint
    actual_code_excerpt: str  # relevant code snippet (or empty if task failed)
    gap_type: str             # "constraint_absent" | "constraint_violated" | "task_skipped"
    severity: str             # "critical" | "high" | "medium"


@dataclass
class CritiqueHit:
    """One critique issue and whether it was actually observed in execution."""
    issue_summary: str
    severity: str
    predicted: bool = True
    observed: bool = False    # did the corresponding task actually fail?
    observed_task: str = ""   # which task showed this failure


@dataclass
class LayeredMetrics:
    """P3-D: 分层有效成功率指标。

    四层递进，每层在上一层基础上加约束：
      L1 execution:  task 执行不报错 (success=True，含 skipped)
      L2 data:       L1 且无 mock 数据 (无 MockDataDetected 错误)
      L3 physical:   L2 且输出在合理物理范围 (无 nan，无虚假比率)
      L4 consistent: L3 且结果有实质差异 (调节前后不完全相同)
    """
    paper_slug: str
    total_tasks: int = 0
    # per-layer: 通过该层的 task 数
    l1_execution: int = 0   # success=True (not counting skipped)
    l2_data: int = 0        # L1 AND no MockDataDetected
    l3_physical: int = 0    # L2 AND physical sanity passes
    l4_consistent: int = 0  # L3 AND results are non-trivial

    # per-sub breakdown
    by_sub: dict[str, dict[str, int]] = field(default_factory=dict)

    # flagged tasks with explanations
    mock_tasks: list[str] = field(default_factory=list)
    physical_fails: list[str] = field(default_factory=list)
    consistency_fails: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        n = max(1, self.total_tasks)
        lines = [
            f"## 分层有效成功率: {self.paper_slug}",
            "",
            f"| 层次 | 定义 | 通过 task | 有效率 |",
            f"|------|------|-----------|--------|",
            f"| L1 执行层 | success=True (不含 SKIP) | {self.l1_execution}/{n} | {100*self.l1_execution//n}% |",
            f"| L2 数据层 | L1 + 无 mock 数据 | {self.l2_data}/{n} | {100*self.l2_data//n}% |",
            f"| L3 物理层 | L2 + 结果物理合理 (无 nan/伪零/单位混淆) | {self.l3_physical}/{n} | {100*self.l3_physical//n}% |",
            f"| L4 一致性层 | L3 + 调节前后有实质差异 | {self.l4_consistent}/{n} | {100*self.l4_consistent//n}% |",
            "",
        ]
        if self.by_sub:
            lines.append("### 各子问题分层")
            lines.append("")
            lines.append("| 子问题 | total | L1 | L2 | L3 | L4 |")
            lines.append("|--------|-------|----|----|----|----|")
            for sub, m in sorted(self.by_sub.items()):
                t = max(1, m.get('total', 1))
                lines.append(f"| {sub} | {t} | {m.get('l1',0)} | {m.get('l2',0)} | {m.get('l3',0)} | {m.get('l4',0)} |")
            lines.append("")
        if self.mock_tasks:
            lines.append(f"### L2 失败：mock 数据 ({len(self.mock_tasks)} 个)")
            for t in self.mock_tasks:
                lines.append(f"- {t}")
            lines.append("")
        if self.physical_fails:
            lines.append(f"### L3 失败：物理合理性 ({len(self.physical_fails)} 个)")
            for t in self.physical_fails:
                lines.append(f"- {t}")
            lines.append("")
        if self.consistency_fails:
            lines.append(f"### L4 失败：一致性 ({len(self.consistency_fails)} 个)")
            for t in self.consistency_fails:
                lines.append(f"- {t}")
            lines.append("")
        return "\n".join(lines)


# P3-B: 物理合理性检测模式
# 每个模式: (描述, stdout 里的危险信号正则, 例外正则)
_PHYSICAL_FAIL_PATTERNS: list[tuple[str, str, str]] = [
    # nan 值
    ("结果含 nan", r"\bnan\b", ""),
    # 接收比/效率为 0，且不是「没有满足条件的结果」的合理提示
    ("接收比/效率为零", r"(?:接收比|效率|ratio_adj|ratio_base|eta)[^\n]*0\.0{4,}", r"0\.219|没有|未找到"),
    # 物理参数误算为无量纲比率（如 0.5米馈源半径被当成0.5接收比）
    # 这种情况特征：接收比在 0.4~0.6 之间，且代码里有 feed_radius/eff_radius 变量
    # 无法纯靠 stdout 检测，靠 consistency 检测（调节前后相同）来覆盖
    # 统计量为 nan（假设检验失效）
    ("统计量为 nan", r"(?:t统计量|Z统计量|p值|p-value)[^\n]*nan", ""),
    # 目标函数异常大（优化未收敛）
    ("优化目标函数异常大", r"f\(x\w*\)\s*=\s*\d{7,}", ""),
    # 伸缩量超出 ±0.6m 约束（FAST 2021A）
    ("伸缩量违反 ±0.6m 约束", r"Max\s*\|t\|\s*=\s*0\.[7-9]|Max\s*\|t\|\s*=[1-9]", ""),
]

_PHYSICAL_FAIL_RE = [
    (desc, re.compile(pat, re.IGNORECASE), re.compile(exc, re.IGNORECASE) if exc else None)
    for desc, pat, exc in _PHYSICAL_FAIL_PATTERNS
]

# P3-B: 一致性检测（调节前后结果相同）
_CONSISTENCY_PATTERNS: list[tuple[str, str]] = [
    # 调节后=基准（接收比）
    ("调节后与基准接收比完全相同",
     r"调节后接收比[:：]\s*([\d.]+).*\n.*基准(?:球面)?接收比[:：]\s*([\d.]+)"),
    # 改进量为0
    ("接收比改善量为零",
     r"(?:接收比变化|改善|提升|improvement)[:：\s]*[+\-]?0\.0{4,}"),
    # 两个统计量完全一样（复制粘贴错误）
    ("调节前后均值相同",
     r"样本均值[:：]\s*([\d.]+).*\n.*样本均值[:：]\s*([\d.]+)"),
]

_CONSISTENCY_RE = [
    (desc, re.compile(pat, re.IGNORECASE | re.MULTILINE))
    for desc, pat in _CONSISTENCY_PATTERNS
]


def _check_physical_sanity(stdout: str) -> list[str]:
    """P3-B: 检查 stdout 是否有物理合理性问题，返回问题描述列表。"""
    issues = []
    for desc, pat, exc in _PHYSICAL_FAIL_RE:
        if pat.search(stdout):
            if exc and exc.search(stdout):
                continue
            issues.append(desc)
    return issues


def _check_consistency(stdout: str) -> list[str]:
    """P3-D L4: 检查调节前后是否有实质差异，返回问题描述列表（stdout 正则路径）。"""
    issues = []
    for desc, pat in _CONSISTENCY_RE:
        m = pat.search(stdout)
        if m:
            if m.lastindex and m.lastindex >= 2:
                try:
                    v1, v2 = float(m.group(1)), float(m.group(2))
                    if abs(v1 - v2) < 1e-6:
                        issues.append(f"{desc} ({v1:.4f} == {v2:.4f})")
                except (ValueError, IndexError):
                    issues.append(desc)
            else:
                issues.append(desc)
    return issues


# ---------------------------------------------------------------------------
# P5: 结构化路径 — 读 structured_metrics dict 而非 stdout 字符串
# ---------------------------------------------------------------------------

def _check_physical_sanity_structured(metrics: dict, task_type: str) -> list[str]:
    """P5-L3: 从 structured_metrics dict 检测物理合理性问题。

    返回问题描述列表。
    规则：
    - metrics 含 '_error' 键 → 提取失败，返回 [] (unknown，不降级)
    - optimization: x_opt == x0；f 未改善；bounds 违反
    - pde-solve: sol_has_nan；sol_range ≈ 0（恒等初始条件）
    - simulation: ratio_adj == 0.0；valid_panels == 0
    - hypothesis-test: stat_is_nan；p_hat 超边界
    - fitting: rmse < 0（不可能）；r2 超 [-1,1]
    - 所有类型: empty_dataframes 存在
    """
    if not metrics:
        return []
    if metrics.get("_error"):
        return []   # 提取失败 → unknown，保守不降级

    issues: list[str] = []

    # 通用：空 DataFrame 输入
    empty_dfs = metrics.get("empty_dataframes")
    if empty_dfs:
        issues.append(f"空 DataFrame 被用作输入: {empty_dfs}")

    if task_type == "optimization":
        if metrics.get("x_opt_eq_x0") is True:
            issues.append("优化退化：x_opt == x0（最优解等于初值，优化未生效）")
        fi = metrics.get("f_improvement_pct")
        if fi is not None and fi < -1.0:   # 允许极小数值误差
            issues.append(f"目标函数未改善（improvement={fi:.1f}%）")
        bv = metrics.get("bounds_violations")
        if bv is not None and bv > 0:
            issues.append(f"优化结果违反 {bv} 个 bounds 约束")

    elif task_type == "pde-solve":
        if metrics.get("sol_has_nan") is True:
            issues.append("PDE 解含 nan")
        sol_range = metrics.get("sol_range")
        if sol_range is not None and sol_range < 1e-6:
            issues.append(f"PDE 解恒定（range={sol_range:.2e}），边界条件未生效")

    elif task_type == "simulation":
        ratio_adj  = metrics.get("ratio_adj")
        ratio_base = metrics.get("ratio_base")
        vp = metrics.get("valid_panels")
        if vp is not None and vp == 0:
            issues.append("valid_panels=0，无有效面板参与计算")
        if ratio_adj is not None and ratio_adj == 0.0:
            issues.append("接收比为零（ratio_adj=0.0）")

    elif task_type == "hypothesis-test":
        if metrics.get("stat_is_nan") is True:
            issues.append("统计量为 nan（假设检验失效）")
        p_hat = metrics.get("p_hat")
        if p_hat is not None and (p_hat <= 0.02 or p_hat >= 0.98):
            issues.append(f"p_hat={p_hat:.4f} 超出合理范围（疑似 Y=N 逻辑错误）")

    elif task_type == "fitting":
        rmse = metrics.get("rmse")
        if rmse is not None and rmse < 0:
            issues.append(f"rmse={rmse:.4f} 为负（不可能值）")
        r2 = metrics.get("r2") or metrics.get("r_squared")
        if r2 is not None and (r2 < -1.0 or r2 > 1.0 + 1e-6):
            issues.append(f"R²={r2:.4f} 超出 [-1,1] 范围")

    return issues


def _check_consistency_structured(metrics: dict, task_type: str) -> list[str]:
    """P5-L4: 从 structured_metrics 检测调节前后是否有实质差异。

    只检测 simulation 类型（接收比对比）。其他类型返回 []，交给 stdout 正则兜底。
    """
    if not metrics or metrics.get("_error"):
        return []
    issues: list[str] = []
    if task_type == "simulation":
        ratio_adj  = metrics.get("ratio_adj")
        ratio_base = metrics.get("ratio_base")
        if ratio_adj is not None and ratio_base is not None:
            if abs(ratio_adj - ratio_base) < 1e-6:
                issues.append(
                    f"调节前后接收比完全相同（ratio_adj={ratio_adj:.6f} == ratio_base={ratio_base:.6f}）"
                )
    return issues


def compute_layered_metrics(state: "PaperState") -> LayeredMetrics:
    """P3-D / P5: 计算四层有效成功率指标。

    L1 execution:  success=True（排除 SKIPPED）
    L2 data:       L1 + 无 MockDataDetected 错误
    L3 physical:   L2 + 物理合理性通过（P5 优先读 structured_metrics，fallback 旧正则）
    L4 consistent: L3 + 调节前后有实质差异（P5 同上）

    P5 路径（structured_metrics 非 None）：
    - 使用 _check_physical_sanity_structured / _check_consistency_structured
    - 比旧正则更精确：直接读变量值，不受 stdout 编码/格式影响
    - structured_metrics={} 或含 '_error' → 提取失败，fallback 旧正则

    旧正则 fallback（structured_metrics is None）：
    - 保留全部旧行为，老版 paper_state.json 无需迁移
    """
    metrics = LayeredMetrics(paper_slug=state.paper_slug)

    for sub_id, outcomes in state.coder_outcomes.items():
        sub_m = {"total": 0, "l1": 0, "l2": 0, "l3": 0, "l4": 0}
        for o in outcomes:
            stdout    = o.get("stdout_tail", "")
            errors    = o.get("errors", [])
            success   = o.get("success", False)
            task_type = o.get("task_type", "other")
            # P5: structured_metrics — None 表示旧版 run 没有此字段
            sm: dict | None = o.get("structured_metrics")

            # SKIPPED task 不计入任何层
            if "[SKIPPED:" in stdout or any("skipped" in str(e).lower() for e in errors):
                continue

            metrics.total_tasks += 1
            sub_m["total"] += 1

            # L1: 执行不报错
            if not success:
                continue
            metrics.l1_execution += 1
            sub_m["l1"] += 1

            # L2: 无 mock 数据
            has_mock = any("MockDataDetected" in str(e) for e in errors)
            if has_mock:
                label = f"[{sub_id}] {o.get('task_purpose', o.get('purpose', ''))[:50]}"
                metrics.mock_tasks.append(label)
                continue
            metrics.l2_data += 1
            sub_m["l2"] += 1

            # L3: 物理合理性
            # P5: structured 路径优先；sm={} 或含 _error 时 fallback 旧正则
            if sm is not None and sm and not sm.get("_error"):
                phys_issues = _check_physical_sanity_structured(sm, task_type)
            else:
                phys_issues = _check_physical_sanity(stdout)
            if phys_issues:
                label = f"[{sub_id}] {o.get('task_purpose', o.get('purpose', ''))[:50]}: {'; '.join(phys_issues[:2])}"
                metrics.physical_fails.append(label)
                continue
            metrics.l3_physical += 1
            sub_m["l3"] += 1

            # L4: 一致性（调节前后有实质差异）
            # P5: structured 路径优先（仅 simulation）；其余 fallback 旧正则
            if sm is not None and sm and not sm.get("_error"):
                cons_issues = _check_consistency_structured(sm, task_type)
                if not cons_issues:
                    # structured 路径无问题 → 同时跑旧正则补充检测
                    cons_issues = _check_consistency(stdout)
            else:
                cons_issues = _check_consistency(stdout)
            if cons_issues:
                label = f"[{sub_id}] {o.get('task_purpose', o.get('purpose', ''))[:50]}: {'; '.join(cons_issues[:2])}"
                metrics.consistency_fails.append(label)
                continue
            metrics.l4_consistent += 1
            sub_m["l4"] += 1

        if sub_m["total"] > 0:
            metrics.by_sub[sub_id] = sub_m

    return metrics


@dataclass
class BlameReport:
    """Full accountability report for one pipeline run."""
    paper_slug: str
    total_tasks: int = 0
    failed_tasks: int = 0
    skipped_tasks: int = 0
    entries: list[BlameEntry] = field(default_factory=list)
    plan_actual_gaps: list[PlanActualGap] = field(default_factory=list)
    critique_hits: list[CritiqueHit] = field(default_factory=list)
    layered_metrics: "LayeredMetrics | None" = None   # P3-D
    summary: str = ""

    def to_markdown(self) -> str:
        succeeded = max(0, self.total_tasks - self.failed_tasks - self.skipped_tasks)
        success_pct = succeeded / max(1, self.total_tasks) * 100
        lines = [
            f"# 责任归因报告: {self.paper_slug}",
            "",
            f"> 总 task: {self.total_tasks} | 失败: {self.failed_tasks} | "
            f"跳过: {self.skipped_tasks} | 成功率: {success_pct:.0f}%",
            "",
        ]
        if self.summary:
            lines.append(f"## 总结\n\n{self.summary}\n")

        # --- Section 1: 失败 task 归因 ---
        if self.entries:
            lines.append("## 一、失败 Task 归因\n")
            type_labels = {
                "prompt_deficiency":  "Prompt 缺陷(可通过改 prompt/经验注入修复)",
                "llm_capability":     "LLM 能力不足(需要模板库或换模型)",
                "data_issue":         "数据问题(输入数据缺失/格式错误)",
                "framework_bug":      "框架 Bug(mcm 代码本身的问题)",
                "constraint_ignored": "约束被忽略(LLM 知道约束但代码未实现)",
                "critique_miss":      "Critique 预测命中但未修复",
            }
            by_type: dict[str, list[BlameEntry]] = {}
            for e in self.entries:
                by_type.setdefault(e.root_cause_type, []).append(e)
            for t, label in type_labels.items():
                entries = by_type.get(t, [])
                if not entries:
                    continue
                lines.append(f"### {label} ({len(entries)} 条)\n")
                for e in entries:
                    lines.append(f"#### [{e.severity.upper()}] {e.sub_problem} / {e.task_purpose}")
                    lines.append(f"- **Agent**: {e.agent}")
                    lines.append(f"- **描述**: {e.description}")
                    lines.append(f"- **证据**: `{e.evidence[:300]}`")
                    lines.append(f"- **建议**: {e.suggestion}")
                    lines.append("")

        # --- Section 2: Plan vs Actual 对比 ---
        if self.plan_actual_gaps:
            n_absent  = sum(1 for g in self.plan_actual_gaps if g.gap_type == "constraint_absent")
            n_failed  = sum(1 for g in self.plan_actual_gaps if g.gap_type == "task_failed_no_code")
            n_skipped = sum(1 for g in self.plan_actual_gaps if g.gap_type == "task_skipped")
            lines.append("## 二、Plan vs Actual 对比\n")
            if n_absent:
                lines.append(f"**{n_absent} 处 constraint_absent** — task 成功但代码未实现 hint 里的约束(silent failure)\n")
            if n_failed:
                lines.append(f"**{n_failed} 处 task_failed_no_code** — task 失败,hint 里的约束从未被执行\n")
            if n_skipped:
                lines.append(f"**{n_skipped} 处 task_skipped** — P2-6 传播控制跳过的 task\n")
            gap_type_labels = {
                "constraint_absent":   "🔴 约束在 hint 里但代码未实现(silent failure)",
                "task_failed_no_code": "🟠 Task 失败,约束从未执行",
                "task_skipped":        "🟡 Task 被跳过(P2-6 传播控制)",
            }
            by_gap: dict[str, list[PlanActualGap]] = {}
            for g in self.plan_actual_gaps:
                by_gap.setdefault(g.gap_type, []).append(g)
            for gap_type, label in gap_type_labels.items():
                glist = by_gap.get(gap_type, [])
                if not glist:
                    continue
                lines.append(f"### {label} ({len(glist)} 条)\n")
                for g in glist:
                    lines.append(f"#### [{g.severity.upper()}] {g.sub_problem} / {g.task_purpose}")
                    lines.append(f"- **Task 类型**: {g.task_type}")
                    lines.append(f"- **Hint 中的约束**: `{g.planned_constraint[:300]}`")
                    if g.actual_code_excerpt:
                        lines.append(f"- **实际代码片段**: `{g.actual_code_excerpt[:300]}`")
                    else:
                        lines.append("- **实际代码**: (无代码执行)")
                    lines.append("")

        # --- Section 3: Critique 命中率 ---
        if self.critique_hits:
            hit_count = sum(1 for c in self.critique_hits if c.observed)
            lines.append(f"## 三、Critique 命中率: {hit_count}/{len(self.critique_hits)}\n")
            for c in self.critique_hits:
                icon = "✅" if c.observed else "⚪"
                lines.append(f"- {icon} [{c.severity}] {c.issue_summary}")
                if c.observed and c.observed_task:
                    lines.append(f"  → 对应失败 task: `{c.observed_task}`")
            lines.append("")

        # --- Section 4 (P3-D): 分层有效成功率 ---
        if self.layered_metrics is not None:
            lines.append(self.layered_metrics.to_markdown())

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Trace loading
# ---------------------------------------------------------------------------

def _load_traces(workspace: Path) -> dict[str, list[dict[str, Any]]]:
    """Load all trace JSONL files, keyed by agent name."""
    trace_dir = workspace / "trace"
    traces: dict[str, list[dict[str, Any]]] = {}
    if not trace_dir.exists():
        return traces
    for f in trace_dir.glob("*.jsonl"):
        agent = f.stem
        entries = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        traces[agent] = entries
    return traces


def _extract_plan_tasks(traces: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """从 coder trace 里提取所有 plan_tasks 的 response(含 tasks 数组)。"""
    plans: list[dict[str, Any]] = []
    for entry in traces.get("coder", []):
        resp = entry.get("response", "")
        if isinstance(resp, str) and '"tasks"' in resp:
            try:
                parsed = json.loads(resp)
                if "tasks" in parsed:
                    plans.append(parsed)
            except json.JSONDecodeError:
                pass
        elif isinstance(resp, dict) and "tasks" in resp:
            plans.append(resp)
    return plans


def _extract_code_responses(traces: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """从 coder trace 里提取所有代码生成的 response(含 code 字段)。"""
    codes: list[dict[str, Any]] = []
    for entry in traces.get("coder", []):
        resp = entry.get("response", "")
        if isinstance(resp, str) and '"code"' in resp:
            try:
                parsed = json.loads(resp)
                if "code" in parsed:
                    codes.append(parsed)
            except json.JSONDecodeError:
                pass
        elif isinstance(resp, dict) and "code" in resp:
            codes.append(resp)
    return codes


# ---------------------------------------------------------------------------
# Failure classification
# ---------------------------------------------------------------------------

def _classify_failure(
    outcome: dict[str, Any],
    traces: dict[str, list[dict[str, Any]]],
    sub_id: str,
) -> BlameEntry | None:
    """Analyze one failed coder outcome and classify root cause."""
    purpose = outcome.get("task_purpose", "")
    errors = outcome.get("errors", [])
    stdout = outcome.get("stdout_tail", "")

    # SKIPPED tasks — handled separately
    if "[SKIPPED:" in stdout:
        return None

    # Find corresponding trace entries (match by purpose in prompt)
    coder_traces = traces.get("coder", [])
    relevant_traces = [
        t for t in coder_traces
        if purpose[:20] in json.dumps(t.get("prompt", []), ensure_ascii=False)
    ]

    all_errors = " ".join(str(e) for e in errors)
    last_response = relevant_traces[-1].get("response", "") if relevant_traces else ""

    # Pattern 1: LLM returned empty / JSON parse failed
    if "Empty LLM content" in all_errors or "JSON parse failed" in all_errors:
        return BlameEntry(
            sub_problem=sub_id, task_purpose=purpose, agent="coder",
            severity="high", root_cause_type="llm_capability",
            description="LLM 返回空内容或无法解析的 JSON,多次重试仍失败",
            evidence=all_errors[:200],
            suggestion="提高温度重试次数;或简化 prompt 减少 JSON 格式要求",
        )

    # Pattern 2: Code execution error (NameError, TypeError, etc.)
    code_errors = [e for e in errors if any(
        t in str(e) for t in ("NameError", "TypeError", "ValueError", "IndexError",
                               "AttributeError", "KeyError", "ImportError")
    )]
    if code_errors:
        return BlameEntry(
            sub_problem=sub_id, task_purpose=purpose, agent="coder",
            severity="high", root_cause_type="llm_capability",
            description=f"LLM 生成的代码有运行时错误,3 次 self-repair 未修复: {str(code_errors[0])[:100]}",
            evidence=all_errors[:200],
            suggestion="注入对应 L3 pre 模板;或在 hint 里加更具体的 API 用法示例",
        )

    # Pattern 3: PDE degenerate (temperature constant)
    if "温度" in stdout and ("恒等" in stdout or stdout.count("300") > 5):
        return BlameEntry(
            sub_problem=sub_id, task_purpose=purpose, agent="coder",
            severity="critical", root_cause_type="prompt_deficiency",
            description="PDE 求解器输出退化(温度恒等于初始值),边界条件未生效",
            evidence=stdout[:200],
            suggestion="在 coder prompt 加 sanity check 约束;或注入 PDE solver 模板",
        )

    # Pattern 4: File not found / data loading failed
    file_errors = [e for e in errors if "FileNotFoundError" in str(e) or "No such file" in str(e)]
    if file_errors:
        return BlameEntry(
            sub_problem=sub_id, task_purpose=purpose, agent="coder",
            severity="medium", root_cause_type="data_issue",
            description=f"数据文件找不到: {str(file_errors[0])[:100]}",
            evidence=all_errors[:200],
            suggestion="检查 data_spec.yaml 中的绝对路径是否正确",
        )

    # Pattern 5: Optimization constraint violated (P2-5 新增)
    if outcome.get("task_type") == "optimization" and not outcome.get("success"):
        return BlameEntry(
            sub_problem=sub_id, task_purpose=purpose, agent="coder",
            severity="critical", root_cause_type="constraint_ignored",
            description="优化 task 失败 — 可能是约束未传给 solver 或 solver 未收敛",
            evidence=all_errors[:200] or stdout[:200],
            suggestion="检查 bounds 参数是否传给 minimize();查看 trace/coder.jsonl 中该 task 的代码",
        )

    # Pattern 6: Generic failure
    if not outcome.get("success"):
        return BlameEntry(
            sub_problem=sub_id, task_purpose=purpose, agent="coder",
            severity="medium", root_cause_type="llm_capability",
            description=f"Task 失败,错误: {all_errors[:100] or '(无错误信息)'}",
            evidence=last_response[:200] if last_response else stdout[:200],
            suggestion="查看 trace/coder.jsonl 中该 task 的完整 prompt 和 response",
        )

    return None


# ---------------------------------------------------------------------------
# Plan vs Actual analysis
# ---------------------------------------------------------------------------

# 约束关键词 → 对应的代码检查模式
_CONSTRAINT_PATTERNS: list[tuple[str, str, str]] = [
    # (hint 关键词, 代码应包含的模式, gap 描述)
    (r"[-−]\s*0\.6.*0\.6|bounds.*0\.6|0\.6.*bounds",
     r"bounds|clip\(-0\.6|clip\(.*-0\.6",
     "±0.6m 伸缩量约束未传给 solver bounds"),
    (r"0\.07%|0\.0007",
     r"0\.0007|0\.07",
     "0.07% 相邻节点间距约束未在代码中体现"),
    (r"encoding.*gbk|gbk.*encoding|read_csv.*gbk",
     r"encoding.*gbk|gbk",
     "GBK 编码约束未在 read_csv 中指定"),
    (r"scipy\.optimize|minimize|slsqp",
     r"minimize|scipy\.optimize",
     "scipy.optimize 求解器未被调用"),
    (r"径向|radial|沿基准球面",
     r"radial|径向|norm.*node|node.*norm",
     "径向投影约束未在代码中体现"),
]


def _strip_l3_prefix(hint: str) -> str:
    """剥离 _augment_with_l3 注入的 L3/L2 模板前缀,只保留原始 hint 部分。

    注入格式(每块之间用 \\n\\n 分隔,原始 hint 在最后):
      [L3模板 <id>] <trigger>\\n<action>\\n\\n[L2领域规则 <id>] ...\\n\\n<original_hint>

    策略:找到 hint 中最后一个注入标记,然后从该标记所在的整个注入块末尾
    (即下一个 \\n\\n 之后)提取原始 hint。若原始 hint 仍含注入标记则返回空。
    """
    marker_pattern = re.compile(r'\[(?:L3模板|L2领域规则|L3验证)\s+[^\]]+\]')
    if not marker_pattern.search(hint):
        return hint  # 没有注入标记,全是原始 hint

    # 按 \\n\\n 分割成段落,找第一个不含注入标记的段落
    # 注入块可能跨多个段落(action 内容很长),所以从后往前找
    segments = hint.split("\n\n")
    # 从后往前找第一个不含注入标记的段落
    for i in range(len(segments) - 1, -1, -1):
        seg = segments[i].strip()
        if seg and not marker_pattern.search(seg):
            # 确认该段落之前有注入标记(即它确实是原始 hint 而非注入内容中间段)
            prefix = "\n\n".join(segments[:i])
            if marker_pattern.search(prefix):
                return seg
    return ""


def _analyze_plan_vs_actual(
    outcomes: list[dict[str, Any]],
    traces: dict[str, list[dict[str, Any]]],
    sub_id: str,
) -> list[PlanActualGap]:
    """对比 plan_tasks hint 里的约束 vs 实际代码实现。

    只检查原始 hint(剥离 L3/L2 注入前缀),避免把注入模板本身当成"约束声明"。
    """
    gaps: list[PlanActualGap] = []
    code_responses = _extract_code_responses(traces)

    for outcome in outcomes:
        purpose = outcome.get("task_purpose", "")
        hint = outcome.get("task_hint", "")
        task_type = outcome.get("task_type", "other")
        stdout = outcome.get("stdout_tail", "")

        # SKIPPED task — 记录为 task_skipped gap
        if "[SKIPPED:" in stdout:
            gaps.append(PlanActualGap(
                sub_problem=sub_id,
                task_purpose=purpose,
                task_type=task_type,
                planned_constraint=hint[:200],
                actual_code_excerpt="",
                gap_type="task_skipped",
                severity="high" if task_type in ("optimization", "pde-solve", "fitting") else "medium",
            ))
            continue

        if not hint:
            continue

        # 剥离 L3/L2 注入前缀,只检查原始 hint
        raw_hint = _strip_l3_prefix(hint)
        # 原始 hint 为空 → 约束全来自 L3 模板注入,不做 plan vs actual 检查
        # (L3 模板里的约束是框架注入的,不是 LLM plan 的声明)
        if not raw_hint:
            continue

        # 找对应的代码 response(按 purpose 匹配)
        matching_codes = [
            c for c in code_responses
            if purpose[:15] in c.get("purpose", "")
        ]
        actual_code = matching_codes[-1].get("code", "") if matching_codes else ""
        task_failed = not outcome.get("success", True)

        # 检查每个约束模式
        for hint_pattern, code_pattern, gap_desc in _CONSTRAINT_PATTERNS:
            if not re.search(hint_pattern, raw_hint, re.IGNORECASE):
                continue
            # hint 里有这个约束
            if actual_code and re.search(code_pattern, actual_code, re.IGNORECASE):
                continue
            # 代码里没有对应实现 — 区分两种情况
            severity = "critical" if task_type in ("optimization", "pde-solve") else "high"
            if task_failed:
                # task 失败 → 代码从未执行,约束无从验证
                gap_type = "task_failed_no_code"
                severity = "critical"  # 失败本身就是 critical
            else:
                # task 成功但代码未实现约束 — 更严重的 silent failure
                gap_type = "constraint_absent"
            gaps.append(PlanActualGap(
                sub_problem=sub_id,
                task_purpose=purpose,
                task_type=task_type,
                planned_constraint=f"[{gap_desc}] hint: {raw_hint[:200]}",
                actual_code_excerpt=actual_code[:300] if actual_code else "",
                gap_type=gap_type,
                severity=severity,
            ))

    return gaps


# ---------------------------------------------------------------------------
# Critique hit rate analysis
# ---------------------------------------------------------------------------

def _analyze_critique_hits(
    state: PaperState,
    outcomes_all: dict[str, list[dict[str, Any]]],
) -> list[CritiqueHit]:
    """对比 critique 预测的问题 vs 实际失败的 task。"""
    critique_result = getattr(state, "critique_result", None) or {}
    critiques = critique_result.get("critiques", [])
    if not critiques:
        return []

    # 收集所有失败 task 的 purpose + errors
    failed_purposes: list[str] = []
    for sub_outcomes in outcomes_all.values():
        for o in sub_outcomes:
            if not o.get("success") and "[SKIPPED:" not in o.get("stdout_tail", ""):
                failed_purposes.append(o.get("task_purpose", "").lower())

    hits: list[CritiqueHit] = []
    for c in critiques:
        issue = c.get("issue", "")
        severity = c.get("severity", "medium")
        fix = c.get("suggested_fix", "")
        summary = f"{issue[:80]} | 建议: {fix[:60]}"

        # 启发式匹配:critique issue 关键词 vs 失败 task purpose
        keywords = _extract_keywords(issue)
        observed = False
        observed_task = ""
        for fp in failed_purposes:
            if any(kw in fp for kw in keywords):
                observed = True
                observed_task = fp[:60]
                break

        hits.append(CritiqueHit(
            issue_summary=summary,
            severity=severity,
            predicted=True,
            observed=observed,
            observed_task=observed_task,
        ))

    return hits


def _extract_keywords(text: str) -> list[str]:
    """从 critique issue 文本提取匹配关键词。"""
    # 常见技术关键词
    patterns = [
        "优化", "伸缩", "促动器", "抛物面", "接收比", "径向",
        "坐标", "旋转", "焦距", "焦点", "口径", "节点",
        "编码", "gbk", "csv", "加载", "数据",
        "约束", "bounds", "范围",
    ]
    text_lower = text.lower()
    return [p for p in patterns if p in text_lower]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_blame_report(state: PaperState) -> BlameReport:
    """Generate full accountability report from pipeline state + traces."""
    workspace = Path(state.workspace)
    traces = _load_traces(workspace)

    report = BlameReport(paper_slug=state.paper_slug)

    # --- 1. 失败 task 归因 ---
    for sub_id, outcomes in state.coder_outcomes.items():
        for o in outcomes:
            report.total_tasks += 1
            stdout = o.get("stdout_tail", "")
            if "[SKIPPED:" in stdout:
                report.skipped_tasks += 1
                continue
            if not o.get("success"):
                report.failed_tasks += 1
                entry = _classify_failure(o, traces, sub_id)
                if entry:
                    report.entries.append(entry)

    # --- 2. Plan vs Actual 对比 ---
    for sub_id, outcomes in state.coder_outcomes.items():
        gaps = _analyze_plan_vs_actual(outcomes, traces, sub_id)
        report.plan_actual_gaps.extend(gaps)

    # --- 3. Critique 命中率 ---
    report.critique_hits = _analyze_critique_hits(state, state.coder_outcomes)

    # --- 4. P3-D 分层有效成功率 ---
    report.layered_metrics = compute_layered_metrics(state)

    # --- 总结 ---
    parts: list[str] = []
    if report.failed_tasks:
        by_type: dict[str, int] = {}
        for e in report.entries:
            by_type[e.root_cause_type] = by_type.get(e.root_cause_type, 0) + 1
        parts.append(f"失败 {report.failed_tasks} 个 task({'; '.join(f'{t}:{n}' for t,n in by_type.items())})")
    if report.skipped_tasks:
        parts.append(f"跳过 {report.skipped_tasks} 个 task(P2-6 传播控制)")
    if report.plan_actual_gaps:
        n_absent = sum(1 for g in report.plan_actual_gaps if g.gap_type == "constraint_absent")
        n_skipped = sum(1 for g in report.plan_actual_gaps if g.gap_type == "task_skipped")
        if n_absent:
            parts.append(f"plan vs actual 差距 {n_absent} 处(约束在 hint 里但代码未实现)")
        if n_skipped:
            parts.append(f"SKIPPED gap {n_skipped} 处")
    if report.critique_hits:
        hit_n = sum(1 for c in report.critique_hits if c.observed)
        parts.append(f"critique 命中率 {hit_n}/{len(report.critique_hits)}")

    report.summary = "；".join(parts) if parts else "所有 task 成功,无需归因。"
    return report


# ---------------------------------------------------------------------------
# CLI entry point (python -m mcm.runtime.blame)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Generate blame report for a paper run.")
    parser.add_argument("--slug", required=True, help="Paper slug")
    parser.add_argument("--output", default=None, help="Output markdown file (default: stdout)")
    args = parser.parse_args()

    from pathlib import Path as _Path
    workspace_root = _Path.home() / ".mcm" / "workspace" / args.slug
    state_path = workspace_root / "paper_state.json"
    if not state_path.exists():
        print(f"ERROR: {state_path} not found", file=sys.stderr)
        sys.exit(1)

    _state = PaperState.load(state_path)
    _report = generate_blame_report(_state)
    md = _report.to_markdown()

    if args.output:
        _Path(args.output).write_text(md, encoding="utf-8")
        print(f"Blame report written to {args.output}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(md)
