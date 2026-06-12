"""Modeler agent — per sub-problem: assumptions, symbols, candidate models, formulation.

The Modeler is invoked **once per sub-problem**. It runs a 4-step framework:
  1. state_assumptions     — what modeling assumptions are needed
  2. define_symbols        — variable/parameter notation
  3. enumerate_candidates  — 2-3 candidate models with pros/cons
  4. formulate             — chosen model + LaTeX formulation

No kernel or data access here — pure reasoning. Data-dependent work happens
in Coder agent.
"""

from __future__ import annotations

from typing import Any

from ..runtime.framework import Framework, FrameworkEngine, StepSpec
from ..runtime.llm import LLMCaller
from ..runtime.models import (
    Assumption,
    CandidateModel,
    ModelSpec,
    ProblemSpec,
    SubProblem,
    Symbol,
)


def _render_instincts_block(
    *,
    domain: str | None,
    contest_source_slug: str | None,
) -> str:
    """Load instincts and render the three-layer markdown block for the modeler.

    Phase 1.4 (v3): glue between instincts.py and the framework engine. Tolerates
    missing knowledge dir / yaml errors by returning "" — instinct injection is
    enhancement, not a hard requirement; never block the modeler on it.
    """
    try:
        from ..runtime.instincts import (
            load_instincts,
            render_for_modeler_prompt,
            select_for_modeler,
        )

        instincts = load_instincts()
        if not instincts:
            return ""
        picked = select_for_modeler(
            instincts,
            domain=domain,
            source_for_cross_domain=contest_source_slug,
        )
        return render_for_modeler_prompt(
            picked["promoted_l1"],
            picked["candidate_l1"],
            picked["l2"],
            domain=domain,
        )
    except Exception:
        return ""


MODELER_FRAMEWORK = Framework(
    name="modeler",
    description="Build a mathematical model for one sub-problem",
    system_prompt=(
        "你是国赛建模专家。为单个子问题设计数学模型。"
        "要求:假设要可辩护;候选模型至少 2 个;最终选择要说明理由;"
        "公式用 LaTeX 源码。严格输出 JSON。"
    ),
    steps=[
        StepSpec(
            id="state_assumptions",
            description="列出建模假设",
            prompt_template=(
                "为当前子问题列出 3-6 条核心建模假设。每条假设必须:\n"
                "  - 具体(不能是'数据是真实可靠的'这种空话)\n"
                "  - 给出依据(为何合理)\n"
                "  - 指出若假设不成立会如何"
            ),
            output_schema={
                "assumptions": (
                    "数组。每项: {id: 'A1', statement: 假设内容, "
                    "justification: 合理性依据, potential_violation: 不成立的情形}"
                ),
            },
            model_tier="chat",
            temperature=0.2,
            max_tokens=2000,
        ),
        StepSpec(
            id="define_symbols",
            description="定义符号",
            prompt_template=(
                "列出本子问题建模需要的所有符号(决策变量、参数、中间变量)。"
                "每个符号给 LaTeX 源码、含义、单位。"
            ),
            output_schema={
                "symbols": (
                    "数组。每项: {symbol: LaTeX如 'x_i', meaning: 含义, unit: 单位(可为空)}"
                ),
            },
            model_tier="chat",
            temperature=0.1,
            max_tokens=2000,
        ),
        StepSpec(
            id="enumerate_candidates",
            description="枚举候选模型",
            prompt_template=(
                "基于子问题类型标签,枚举 2-3 个候选模型或方法。每个给出:\n"
                "  - 名称(例:线性规划 / AHP / LSTM / K-means)\n"
                "  - 优点(2-3 条)\n"
                "  - 缺点(2-3 条)\n"
                "  - 适用条件\n"
                "候选要体现不同思路(例:精确方法 + 启发式 + 机器学习)。"
            ),
            output_schema={
                "candidates": (
                    "数组。每项: {name: str, pros: 优点列表, cons: 缺点列表, "
                    "applicable_when: 适用条件}"
                ),
            },
            model_tier="pro",
            temperature=0.3,
            max_tokens=3000,
        ),
        StepSpec(
            id="formulate",
            description="选定模型并给出数学 formulation",
            prompt_template=(
                "从候选中选一个作为本子问题的主模型,给出:\n"
                "  - 选择理由(2-3 句,对比其他候选的权衡)\n"
                "  - 目标函数(LaTeX)\n"
                "  - 约束条件列表(每个一行 LaTeX)\n"
                "  - 公式说明段落(解释符号含义,说明模型结构)\n"
                "若是纯预测/分类模型(无目标函数),目标函数留空字符串。"
            ),
            output_schema={
                "chosen": "从候选中选定的 name",
                "rationale": "选择理由",
                "objective_latex": "目标函数 LaTeX 源码(或空字符串)",
                "constraints_latex": "约束条件 LaTeX 源码列表",
                "formulation_explanation": "模型说明段落,200-400 字",
            },
            model_tier="pro",
            temperature=0.2,
            max_tokens=3000,
        ),
    ],
)


def _coerce_candidates(raw: Any) -> list[CandidateModel]:
    if not isinstance(raw, list):
        return []
    out: list[CandidateModel] = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        out.append(
            CandidateModel(
                name=str(item["name"]),
                pros=[str(x) for x in (item.get("pros") or [])],
                cons=[str(x) for x in (item.get("cons") or [])],
                applicable_when=str(item.get("applicable_when", "")),
            )
        )
    return out


def _coerce_assumptions(raw: Any) -> list[Assumption]:
    if not isinstance(raw, list):
        return []
    out: list[Assumption] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        out.append(
            Assumption(
                id=str(item.get("id") or f"A{i + 1}"),
                statement=str(item.get("statement", "")),
                justification=str(item.get("justification", "")),
                potential_violation=str(item.get("potential_violation", "")),
            )
        )
    return out


def _coerce_symbols(raw: Any) -> list[Symbol]:
    if not isinstance(raw, list):
        return []
    out: list[Symbol] = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("symbol"):
            continue
        out.append(
            Symbol(
                symbol=str(item["symbol"]),
                meaning=str(item.get("meaning", "")),
                unit=str(item.get("unit", "")),
            )
        )
    return out


async def model_sub_problem(
    problem: ProblemSpec,
    sub: SubProblem,
    *,
    llm: LLMCaller,
    data_spec_md: str = "",
    contest_source_slug: str | None = None,
    critique_md: str = "",
) -> tuple[ModelSpec, list[Assumption], list[Symbol]]:
    """Run the Modeler framework for one sub-problem.

    Returns (ModelSpec, assumptions, symbols). Assumptions and symbols are
    returned separately so the orchestrator can aggregate across sub-problems.

    data_spec_md (P0-1, v0.6.5): pre-rendered DataSpec markdown to inject into
    every framework step prompt. Empty string ⇒ no injection.

    contest_source_slug (Phase 1.4, v3): the slug of the current run (e.g.
    "CUMCM-2018-A"). Used to decide whether candidate L1 instincts count as
    cross-domain experiments — when slug differs from the instinct's source,
    candidate L1s are injected with an experimental marker.

    critique_md (P2-4): pre-formatted DeepSeek critique block to inject at the
    top of every modeler prompt. Empty string ⇒ no injection.
    """
    inputs: dict[str, Any] = {
        "problem_title": problem.title,
        "sub_problem_id": sub.id,
        "sub_problem_statement": sub.statement,
        "problem_types": [pt.value for pt in sub.problem_types],
        "known_quantities": sub.known_quantities,
        "unknown_quantities": sub.unknown_quantities,
        "deliverables": sub.deliverables,
        "background_excerpt": problem.background[:1500],
    }

    # v3 (Phase 1.4): three-layer instinct injection.
    # promoted L1 always in; candidate L1 in when this run's source ≠ instinct's source;
    # L2 only when sub.domain matches the instinct's tags.domain.
    # Failure-tolerant: if knowledge dir is missing or yaml is bad, skip injection
    # rather than blocking the modeler.
    instinct_md = _render_instincts_block(
        domain=sub.domain,
        contest_source_slug=contest_source_slug,
    )
    full_data_spec_md = data_spec_md
    if instinct_md:
        full_data_spec_md = (
            (data_spec_md.rstrip() + "\n\n" + instinct_md) if data_spec_md else instinct_md
        )
    # P2-4: prepend critique block (highest priority — must be seen first)
    if critique_md:
        full_data_spec_md = (
            (critique_md.rstrip() + "\n\n" + full_data_spec_md)
            if full_data_spec_md
            else critique_md
        )

    engine = FrameworkEngine(llm=llm, data_spec_md=full_data_spec_md)
    result = await engine.run(MODELER_FRAMEWORK, inputs)

    # Fail loud when the entire framework failed — otherwise we'd quietly
    # return a shell ModelSpec (chosen="未指定", no formulation) that looks
    # modeled from the outside. stage_model's all-failed guard relies on
    # this propagating.
    if result.status == "failed":
        errs = [s.error for s in result.steps if s.error]
        raise RuntimeError(
            f"Modeler framework fully failed for {sub.id}: "
            + ("; ".join(e for e in errs if e)[:500] or "no steps succeeded")
        )

    assumptions = _coerce_assumptions(
        result.final_output.get("state_assumptions", {}).get("assumptions", [])
    )
    symbols = _coerce_symbols(
        result.final_output.get("define_symbols", {}).get("symbols", [])
    )
    candidates = _coerce_candidates(
        result.final_output.get("enumerate_candidates", {}).get("candidates", [])
    )
    formulate = result.final_output.get("formulate", {})

    chosen = str(formulate.get("chosen") or (candidates[0].name if candidates else "未指定"))

    model_spec = ModelSpec(
        sub_problem_id=sub.id,
        candidates=candidates,
        chosen=chosen,
        rationale=str(formulate.get("rationale", "")),
        objective_latex=str(formulate.get("objective_latex", "")),
        constraints_latex=[str(x) for x in (formulate.get("constraints_latex") or [])],
        formulation_explanation=str(formulate.get("formulation_explanation", "")),
    )

    return model_spec, assumptions, symbols
