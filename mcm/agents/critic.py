"""P2-4: Heterogeneous critic agent — DeepSeek reviews Claude's problem understanding.

Design:
- Runs AFTER stage_parse, BEFORE stage_model
- Sends problem text + parsed ProblemSpec to DeepSeek with a "find-fault" prompt
- Returns structured critique list (severity / category / issue / suggested_fix)
- Critique is stored in state.critique_result and injected into modeler prompt
- Cost: ~$0.01-0.03 per run (deepseek-reasoner, ~1k input tokens)
- Failure mode: if DeepSeek call fails, log warning and continue (non-blocking)

Rationale: 2021A retrospective showed DeepSeek pre-grill hit rate = 89% at $0.027.
Heterogeneous model (DeepSeek vs Claude) catches blind spots that same-model
self-review misses.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..runtime.llm import DeepSeekClient, LLMRequest
from ..runtime.models import PaperState

log = logging.getLogger("mcm.critic")

# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM_JUDGE = (
    "你是严苛的数学建模竞赛评委。"
    "你的任务是找出建模团队对题目理解的错误和遗漏。"
    "只输出 JSON 数组,不要任何前后文字。"
)

# P8-B: 第二视角 — 隐含约束猎手
# 与 _SYSTEM_JUDGE 的差异：JUDGE 找显式错误，HUNTER 找隐含约束和依赖关系漏洞。
# 两个视角覆盖的盲点不同，合并后比同一视角跑两次有实质差异。
_SYSTEM_HUNTER = (
    "你是数学建模竞赛的资深选手，专门寻找建模团队最容易忽视的隐含约束和边界条件。"
    "你的任务是：找出题目中那些没有显式标注但在计算中必须满足的约束，"
    "以及建模团队在子问题依赖关系上最常犯的理解错误（如：Q3 依赖 Q2 的输出但团队没意识到，"
    "或某个物理量的取值范围被忽略导致后续计算溢出）。"
    "只输出 JSON 数组，不要任何前后文字。"
)

# 保留旧名称作为向后兼容别名（部分测试可能直接 import _SYSTEM）
_SYSTEM = _SYSTEM_JUDGE

_USER_TMPL = """\
你正在审查一个建模团队对以下竞赛题目的初步理解。

【题目原文】
{problem_text}

【团队的初步理解(ProblemSpec 解析结果)】
子问题数量: {n_subs}
{sub_summaries}
题目领域关键词: {domain_keywords}
数据文件: {data_files}

【审查要求】
1. 找出 5-8 条具体的错误、遗漏或风险
2. 特别关注:
   - 物理/几何约束是否完整(单位、方向、范围)
   - 决策变量是否正确识别
   - 目标函数定义是否清晰
   - 数据文件用途是否理解正确
   - 子问题之间的依赖关系
3. 每条必须有具体依据(引用题目原文或数值)
4. 至少 1 条 critical 级

输出 JSON 数组,每条格式:
{{
  "severity": "critical|high|medium|low",
  "category": "physics|math|data|method|dependency",
  "issue": "具体问题(50字内)",
  "evidence": "题目原文依据",
  "suggested_fix": "建议修正方向"
}}
"""

# ── Core function ─────────────────────────────────────────────────────────────


async def critique_problem_understanding(
    state: PaperState,
    *,
    client: DeepSeekClient,
    n_samples: int = 2,
) -> dict[str, Any]:
    """Run two-perspective critic on the parsed problem spec.

    Two perspectives (P8-B):
      - JUDGE: strict competition judge — finds explicit errors and omissions
        in the team's understanding (physics/math/data/method categories).
      - HUNTER: experienced contestant — finds implicit constraints and
        sub-problem dependency bugs the team is likely to miss.

    Both run concurrently via asyncio.gather. Results are deduped and merged.

    Args:
        state: PaperState after stage_parse (must have state.problem set)
        client: DeepSeekClient instance
        n_samples: kept for API compatibility; currently fixed at 2 (one per perspective)

    Returns:
        dict with keys:
          - critiques: list of critique dicts (deduped, sorted by severity)
          - cost_usd: total cost
          - runs: number of successful perspective runs (0, 1, or 2)
    """
    if state.problem is None:
        log.warning("critique: state.problem is None, skipping")
        return {"critiques": [], "cost_usd": 0.0, "runs": 0}

    problem = state.problem

    # Build sub-problem summary
    sub_summaries = "\n".join(
        f"  Q{i+1}: {sp.statement[:200]}"
        for i, sp in enumerate(problem.sub_problems)
    )

    # Build data file list
    data_files = ", ".join(
        f.name for f in (state.data_spec or {}).get("data_files", [])
    ) if state.data_spec else "未指定"

    # Problem text: use background + sub-problem statements
    problem_text = (
        f"{problem.background or ''}\n\n"
        + "\n".join(
            f"问题{i+1}: {sp.statement}"
            for i, sp in enumerate(problem.sub_problems)
        )
    )[:3000]  # cap at 3k chars to control cost

    user_msg = _USER_TMPL.format(
        problem_text=problem_text,
        n_subs=len(problem.sub_problems),
        sub_summaries=sub_summaries,
        domain_keywords=", ".join(
            {sub.domain for sub in problem.sub_problems if sub.domain}
        ) or "未识别",
        data_files=data_files,
    )

    req_judge = LLMRequest(
        messages=[
            {"role": "system", "content": _SYSTEM_JUDGE},
            {"role": "user", "content": user_msg},
        ],
        model="pro",
        temperature=0.7,
        max_tokens=4000,
        response_format="json_object",
    )
    req_hunter = LLMRequest(
        messages=[
            {"role": "system", "content": _SYSTEM_HUNTER},
            {"role": "user", "content": user_msg},
        ],
        model="pro",
        temperature=0.7,
        max_tokens=4000,
        response_format="json_object",
    )

    import asyncio as _asyncio

    def _parse_response(resp_content: str) -> list[dict]:
        text = resp_content.strip()
        if text.startswith("```"):
            text = text.split("```", 2)[1]
            if text.startswith("json"):
                text = text[4:].strip()
            text = text.rsplit("```", 1)[0].strip()
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            for key in ("critiques", "issues", "items", "data", "results"):
                if key in parsed and isinstance(parsed[key], list):
                    return parsed[key]
        if isinstance(parsed, list):
            return parsed
        return []

    async def _run_perspective(req: LLMRequest, label: str) -> tuple[list[dict], float]:
        try:
            resp = await client.complete(req)
            items = _parse_response(resp.content)
            log.info("critique %s: %d items, cost=$%.4f", label, len(items), resp.cost_usd)
            return items, resp.cost_usd
        except Exception as e:
            log.warning("critique %s failed: %s", label, e)
            return [], 0.0

    results = await _asyncio.gather(
        _run_perspective(req_judge, "judge"),
        _run_perspective(req_hunter, "hunter"),
    )

    all_critiques: list[dict] = []
    total_cost = 0.0
    successful_runs = 0
    for items, cost in results:
        total_cost += cost
        if items:
            all_critiques.extend(items)
            successful_runs += 1

    # Dedup by (issue text similarity) — simple: keep unique issue strings
    seen: set[str] = set()
    deduped: list[dict] = []
    for c in all_critiques:
        key = c.get("issue", "")[:40].lower()
        if key not in seen:
            seen.add(key)
            deduped.append(c)

    # Sort: critical first, then high, medium, low
    _sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    deduped.sort(key=lambda c: _sev_order.get(c.get("severity", "low"), 3))

    result = {
        "critiques": deduped,
        "cost_usd": total_cost,
        "runs": successful_runs,
        "n_critical": sum(1 for c in deduped if c.get("severity") == "critical"),
        "n_high": sum(1 for c in deduped if c.get("severity") == "high"),
    }

    log.info(
        "critique complete: %d unique issues (critical=%d, high=%d), cost=$%.4f",
        len(deduped), result["n_critical"], result["n_high"], total_cost,
    )
    return result


def format_critique_for_modeler(critique_result: dict[str, Any]) -> str:
    """Format critique result as a prompt injection block for the Modeler.

    This is injected at the top of every modeler prompt so the LLM knows
    what physical/mathematical pitfalls to avoid.
    """
    critiques = critique_result.get("critiques", [])
    if not critiques:
        return ""

    lines = [
        "## ⚠️ 题目理解质疑清单(DeepSeek 异构审查,请逐条核实)",
        "",
    ]
    for i, c in enumerate(critiques, 1):
        sev = c.get("severity", "?").upper()
        cat = c.get("category", "?")
        issue = c.get("issue", "")
        evidence = c.get("evidence", "")
        fix = c.get("suggested_fix", "")
        lines.append(f"**[{sev}/{cat}] #{i}**: {issue}")
        if evidence:
            lines.append(f"  - 依据: {evidence}")
        if fix:
            lines.append(f"  - 建议: {fix}")
        lines.append("")

    lines.append(
        "**建模时必须逐条回应上述质疑,在模型假设或求解思路中明确说明如何处理。**"
    )
    return "\n".join(lines)
