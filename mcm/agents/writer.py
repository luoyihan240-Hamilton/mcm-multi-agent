"""Writer agent — generate Markdown drafts for each CUMCM paper section.

One Writer call per section. Sections reference each other via paper_state:
e.g. MODEL_SOLVE reads the preceding MODEL_BUILD, which reads assumptions/symbols.

Design:
- One function per section (clarity > DRY for prompt-heavy code).
- Markdown uses LaTeX-compatible math ($...$ and $$...$$).
- Figure references: {{fig:figure_id}} placeholder; LaTeX renderer replaces
  these with \ref{fig:id} when rendering.
- Table references: {{tab:table_id}} same pattern.
- Chinese output; English variant deferred to v0.2.
"""

from __future__ import annotations

from typing import Any

from ..runtime.llm import LLMCaller, extract_json
from ..runtime.models import (
    Assumption,
    Figure,
    LLMRequest,
    ModelSpec,
    ProblemSpec,
    ResultTable,
    SectionDraft,
    SectionName,
    SubProblem,
    Symbol,
)


# Coder outcomes passed in as plain dicts (persisted structure), not live objects.
# Expected shape: {"task_purpose": str, "success": bool, "stdout_tail": str, ...}
CoderOutcomeDict = dict[str, Any]


def _format_structured_metrics(sm: dict | None, language: str = "zh") -> str:
    """P8-A: 把 structured_metrics dict 格式化为 exec_block 追加文本。

    返回空字符串表示无可用数值（None / 空 dict / _error）。
    Writer 把这段文本追加在 stdout_tail 块之后，
    让 LLM 拿到精确数值而不是从 stdout 字符串里猜。
    """
    if not sm:
        return ""
    if sm.get("_error"):
        label = "[Structured extraction failed]" if language == "en" else "[结构化提取失败]"
        return f"  {label}"

    lines: list[str] = []
    task_type = sm.get("task_type", "")

    # 通用：空 DataFrame 警告（优先级最高，任何 task_type 都输出）
    empty_dfs = sm.get("empty_dataframes")
    if empty_dfs:
        warn = "[WARNING] Empty DataFrames" if language == "en" else "[警告] 空DataFrame"
        lines.append(f"  {warn}: {empty_dfs}")

    if task_type == "optimization":
        for key, fmt in [
            ("f_improvement_pct", ".2f"),
            ("x_opt_max_abs",     ".4f"),
            ("bounds_violations", "d"),
        ]:
            v = sm.get(key)
            if v is not None:
                try:
                    lines.append(f"  {key} = {v:{fmt}}")
                except (ValueError, TypeError):
                    lines.append(f"  {key} = {v}")
        eq = sm.get("x_opt_eq_x0")
        if eq is not None:
            lines.append(f"  x_opt_eq_x0 = {eq}")

    elif task_type == "pde-solve":
        for key, fmt in [("sol_min", ".4f"), ("sol_max", ".4f")]:
            v = sm.get(key)
            if v is not None:
                try:
                    lines.append(f"  {key} = {v:{fmt}}")
                except (ValueError, TypeError):
                    lines.append(f"  {key} = {v}")
        nan_flag = sm.get("sol_has_nan")
        if nan_flag is not None:
            lines.append(f"  sol_has_nan = {nan_flag}")

    elif task_type == "simulation":
        for key in ("ratio_adj", "ratio_base"):
            v = sm.get(key)
            if v is not None:
                try:
                    lines.append(f"  {key} = {v:.6f}")
                except (ValueError, TypeError):
                    lines.append(f"  {key} = {v}")
        vp = sm.get("valid_panels")
        if vp is not None:
            lines.append(f"  valid_panels = {vp}")

    elif task_type == "hypothesis-test":
        for key, fmt in [("p_value", ".4f"), ("p_hat", ".4f")]:
            v = sm.get(key)
            if v is not None:
                try:
                    lines.append(f"  {key} = {v:{fmt}}")
                except (ValueError, TypeError):
                    lines.append(f"  {key} = {v}")
        nan_flag = sm.get("stat_is_nan")
        if nan_flag is not None:
            lines.append(f"  stat_is_nan = {nan_flag}")

    elif task_type == "fitting":
        for key, fmt in [("rmse", ".4f"), ("r2", ".4f"), ("mse", ".4f")]:
            v = sm.get(key)
            if v is not None:
                try:
                    lines.append(f"  {key} = {v:{fmt}}")
                except (ValueError, TypeError):
                    lines.append(f"  {key} = {v}")

    return "\n".join(lines)


WRITER_SYSTEM_PROMPT = """你是国赛(CUMCM)论文写作 agent。生成中文 Markdown 正文。

要求:
1. 数学公式用 $...$(行内)和 $$...$$(行间),LaTeX 源码。
2. **章节标题**:**不要**在 markdown 第一行写 `## 标题` 或 `# 标题`(渲染器会自动加 \\section/\\subsection)。直接从正文写起。需要次级标题用 `### 子标题`(三级及以下)。
3. **图表引用**:用占位符 `{{fig:figure_id}}` 或 `{{tab:table_id}}` — 渲染器会**在该位置原地嵌入图表**(而不是后置)。因此:
   - 一句话引图即可,**不要用文字重复描述图表内容**(例:不要写"图1展示了温度从 37 升到 48,呈先快后慢的规律",直接写"温度变化见 {{fig:fig_q1_headline}}"足矣)。
   - 段落里的"如图所示"必须搭配占位符,例:`如{{fig:xxx}}所示, ...`。
   - 同一图/表在同节内**只用一次占位符**(后续引用会自动转 \\ref{...})。
4. 不用"我们"/"我"作为主语,用"本文" / 被动语态。
5. 不编造数据。数值必须来自提供的 kernel 执行结果。
6. 不写"由于篇幅所限" / "略" / "待补充"之类占位。
7. 段落结构:每节 3-8 段,每段 80-250 字;有图表时段落可更短(图表本身承载信息)。
8. 输出 JSON: {"markdown": "正文...", "word_count": int, "figures_used": [...], "tables_used": [...]}
"""

WRITER_SYSTEM_PROMPT_EN = """You are a writer agent for MCM/ICM (美赛) papers. Produce English Markdown body text.

Rules:
1. Math uses $...$ (inline) and $$...$$ (display), LaTeX source.
2. **Section headings**: do NOT start the markdown with `## Title` or `# Title` — the renderer auto-emits \\section/\\subsection. Begin with body text. Use `### Subheading` only for level-3 and below.
3. **Figure/table refs**: `{{fig:figure_id}}` and `{{tab:table_id}}` placeholders — the renderer **inlines the figure/table block at that exact position** (not at the end of the section). Therefore:
   - One short sentence to introduce the figure is enough; do NOT verbally re-describe what the figure shows. (Bad: "Figure 1 shows the temperature rising from 37 to 48, fast then slow." Good: "The temperature trajectory is shown in {{fig:fig_q1_headline}}.")
   - Within the same section, use the placeholder only on first mention (subsequent references become \\ref{...} automatically).
4. Prefer third-person and passive voice; avoid "I" / casual "we are going to ...". "This paper ..." / "Our model ..." are fine.
5. Never fabricate numerical results — every number must come from the provided kernel output.
6. Never use placeholders like "TBD" / "see appendix (not included)" / "due to space constraints".
7. Paragraphing: 3-8 paragraphs per section, 40-120 words per paragraph; shorter when figures/tables are doing the explaining.
8. Output JSON: {"markdown": "...", "word_count": int, "figures_used": [...], "tables_used": [...]}.
"""


def _section_word_budget(section: SectionName, language: str = "zh") -> tuple[int, int]:
    """Return (min_words, target_words). English counts words; Chinese counts chars."""
    zh_budgets = {
        SectionName.ABSTRACT: (500, 700),
        SectionName.PROBLEM_RESTATE: (300, 500),
        SectionName.PROBLEM_ANALYSIS: (600, 1000),
        SectionName.ASSUMPTIONS: (200, 400),
        SectionName.SYMBOLS: (100, 300),
        SectionName.MODEL_BUILD: (800, 1500),
        SectionName.MODEL_SOLVE: (800, 1500),
        SectionName.VALIDATION: (500, 900),
        SectionName.SENSITIVITY: (400, 700),
        SectionName.STRENGTHS_WEAKNESSES: (400, 700),
        SectionName.EXTENSIONS: (300, 500),
        SectionName.REFERENCES: (0, 0),
        SectionName.APPENDIX: (0, 0),
    }
    en_budgets = {
        # English word counts run ~half of Chinese char counts for the same content
        SectionName.ABSTRACT: (250, 400),        # MCM Summary Sheet ≤ 1 page
        SectionName.PROBLEM_RESTATE: (150, 300),
        SectionName.PROBLEM_ANALYSIS: (300, 600),
        SectionName.ASSUMPTIONS: (120, 250),
        SectionName.SYMBOLS: (50, 200),
        SectionName.MODEL_BUILD: (500, 900),
        SectionName.MODEL_SOLVE: (500, 900),
        SectionName.VALIDATION: (300, 550),
        SectionName.SENSITIVITY: (250, 450),
        SectionName.STRENGTHS_WEAKNESSES: (250, 450),
        SectionName.EXTENSIONS: (150, 300),
        SectionName.REFERENCES: (0, 0),
        SectionName.APPENDIX: (0, 0),
    }
    table = en_budgets if language == "en" else zh_budgets
    return table.get(section, (300, 600))


async def _call_writer(
    llm: LLMCaller,
    section: SectionName,
    user_prompt: str,
    *,
    sub_problem_id: str = "",
    language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    min_w, target_w = _section_word_budget(section, language=language)
    guidance_block = f"\n\n{extra_guidance}" if extra_guidance else ""
    if language == "en":
        sys_prompt = WRITER_SYSTEM_PROMPT_EN
        instruction = (
            f"{user_prompt}\n\n"
            f"**Target length**: {target_w} words (minimum {min_w} words)."
            f"{guidance_block}"
        )
    else:
        sys_prompt = WRITER_SYSTEM_PROMPT
        instruction = (
            f"{user_prompt}\n\n"
            f"**目标字数**: {target_w} 字 (最低 {min_w} 字)。"
            f"{guidance_block}"
        )
    req = LLMRequest(
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": instruction},
        ],
        model="chat",
        temperature=0.3,
        max_tokens=5000,
        response_format="json_object",
    )
    resp = await llm(req)
    try:
        parsed = extract_json(resp.content)
    except ValueError:
        # DeepSeek occasionally returns raw markdown instead of JSON in
        # json_object mode. Salvage the content rather than crashing the stage.
        parsed = {"markdown": resp.content.strip(), "figures_used": [], "tables_used": []}
    md = str(parsed.get("markdown", "")).strip()
    generated_by = f"Writer.{section.value}.{language}"
    if extra_guidance:
        generated_by += ".guided"
    return SectionDraft(
        section=section,
        sub_problem_id=sub_problem_id,
        markdown=md,
        word_count=len(md),
        figures_referenced=[str(x) for x in (parsed.get("figures_used") or [])],
        tables_referenced=[str(x) for x in (parsed.get("tables_used") or [])],
        generated_by=generated_by,
    )


# ============================================================================
# Individual section writers
# ============================================================================


async def write_problem_restate(
    problem: ProblemSpec, *, llm: LLMCaller, language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    sub_block = "\n".join(
        f"- {sp.id}: {sp.statement[:400]}" for sp in problem.sub_problems
    )
    if language == "en":
        prompt = f"""# Task: write the Introduction / Problem Restatement section

# Problem background (original)
{problem.background[:2000]}

# Sub-problems (original)
{sub_block}

# Requirements
Three to five paragraphs restating the background and research goals in your own
words, followed by a numbered list of the sub-problems (paraphrased; do not
verbatim-copy the prompt). Do not add facts absent from the prompt.
"""
    else:
        prompt = f"""# 任务:写《问题重述》章节

# 赛题背景(原文)
{problem.background[:2000]}

# 子问题(原文)
{sub_block}

# 要求
用 3-5 段概括赛题背景与目标,然后用编号列表列出各子问题(用自己的话复述,不要抄原题)。
不要添加未在原题中的信息。
"""
    return await _call_writer(
        llm, SectionName.PROBLEM_RESTATE, prompt, language=language,
        extra_guidance=extra_guidance,
    )


async def write_problem_analysis(
    problem: ProblemSpec,
    models: list[ModelSpec],
    *,
    llm: LLMCaller,
    language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    if language == "en":
        model_block = "\n".join(
            f"- {m.sub_problem_id}: chose {m.chosen}. Rationale: {m.rationale[:200]}"
            for m in models
        )
        prompt = f"""# Task: write the Analysis of the Problem section

# Overview
{problem.title}
{problem.background[:1200]}

# Sub-problem model selections
{model_block}

# Requirements
For each sub-problem write 1-2 paragraphs covering:
- What mathematical class it falls into (optimization / prediction / evaluation / ...)
- Why the chosen method fits
- Trade-offs vs the alternatives considered
End with one paragraph describing how the sub-problems relate to each other
(if they do).
"""
    else:
        model_block = "\n".join(
            f"- {m.sub_problem_id}: 选用 {m.chosen}. 理由: {m.rationale[:200]}"
            for m in models
        )
        prompt = f"""# 任务:写《问题分析》章节

# 赛题概览
{problem.title}
{problem.background[:1200]}

# 各子问题选用模型
{model_block}

# 要求
对每个子问题,写 1-2 段分析:
- 该子问题的本质是什么类型的数学问题(优化/预测/评价/…)
- 为什么选这个方法
- 与其他候选方法相比的权衡
结尾用 1 段说明各子问题之间的逻辑关联(若有)。
"""
    return await _call_writer(
        llm, SectionName.PROBLEM_ANALYSIS, prompt, language=language,
        extra_guidance=extra_guidance,
    )


async def write_assumptions(
    assumptions: list[Assumption], *, llm: LLMCaller, language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    if language == "en":
        block = "\n".join(
            f"- {a.id}: {a.statement}\n  Justification: {a.justification}\n"
            f"  If violated: {a.potential_violation}"
            for a in assumptions
        )
        prompt = f"""# Task: write the Assumptions and Justifications section

# Assumption list
{block}

# Requirements
Numbered list. Each item:
  - Label (A1, A2, ...)
  - Assumption (bold)
  - Justification (1-2 sentences)
Start the section with 1-2 lead sentences ("To simplify the problem we make
the following assumptions:").
"""
    else:
        block = "\n".join(
            f"- {a.id}: {a.statement}\n  依据: {a.justification}\n"
            f"  违反情形: {a.potential_violation}"
            for a in assumptions
        )
        prompt = f"""# 任务:写《模型假设》章节

# 已有假设清单
{block}

# 要求
用编号列表形式呈现,每个假设:
  - 标号(A1, A2, ...)
  - 假设内容(加粗)
  - 合理性依据(1-2 句)
段落首有 1-2 句开场("为简化问题,本文作如下假设:")。
"""
    return await _call_writer(
        llm, SectionName.ASSUMPTIONS, prompt, language=language,
        extra_guidance=extra_guidance,
    )


async def write_symbols(
    symbols: list[Symbol], *, llm: LLMCaller, language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    block = "\n".join(
        f"- ${s.symbol}$: {s.meaning} ({s.unit or ('dimensionless' if language == 'en' else '无量纲')})"
        for s in symbols
    )
    if language == "en":
        prompt = f"""# Task: write the Notations section

# Symbol list
{block}

# Requirements
Markdown table with three columns: Symbol / Meaning / Unit.
Precede the table with one sentence: "The notation used throughout is
summarised in the table below."
"""
    else:
        prompt = f"""# 任务:写《符号说明》章节

# 符号清单
{block}

# 要求
用 Markdown 表格输出,三列:符号 / 含义 / 单位。
表格之前一句话说明:"本文所用符号如下表所示。"
"""
    return await _call_writer(
        llm, SectionName.SYMBOLS, prompt, language=language,
        extra_guidance=extra_guidance,
    )


async def write_model_build(
    sub: SubProblem,
    model: ModelSpec,
    *,
    llm: LLMCaller,
    language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    constraints_block = "\n".join(f"- {c}" for c in model.constraints_latex[:10])
    if language == "en":
        candidates_block = "\n".join(
            f"- {c.name}: pros {'; '.join(c.pros[:3])}; cons {'; '.join(c.cons[:3])}"
            for c in model.candidates
        )
        prompt = f"""# Task: write the "{sub.id} Model Development" section

# Sub-problem
{sub.statement[:500]}

# Candidate models considered
{candidates_block}

# Chosen: {model.chosen}
# Rationale
{model.rationale}

# Objective function (LaTeX)
{model.objective_latex or '(no objective — predictive / classification / evaluation model)'}

# Constraints (LaTeX)
{constraints_block or '(none)'}

# Formulation notes
{model.formulation_explanation}

# Requirements
Structure:
  1. One paragraph comparing candidate methods (brief, under 120 words).
  2. One paragraph justifying the choice.
  3. If there is an objective, a subsection with a $$...$$ display block + prose.
  4. If there are constraints, a subsection listing each + prose.
  5. Introduce any symbol the first time it appears.
"""
    else:
        candidates_block = "\n".join(
            f"- {c.name}: 优 {'; '.join(c.pros[:3])}; 缺 {'; '.join(c.cons[:3])}"
            for c in model.candidates
        )
        prompt = f"""# 任务:写《{sub.id} 模型建立》章节

# 子问题
{sub.statement[:500]}

# 候选模型
{candidates_block}

# 选定: {model.chosen}
# 选择理由
{model.rationale}

# 目标函数(LaTeX 源码)
{model.objective_latex or '(无目标函数,此为预测/分类/评价模型)'}

# 约束(LaTeX)
{constraints_block or '(无约束)'}

# 说明段
{model.formulation_explanation}

# 要求
结构:
  1. 一段候选方法比较(简短,不超 200 字)
  2. 一段选择理由
  3. 若有目标函数,单独一小节:含 $$...$$ 公式块 + 说明
  4. 若有约束,单独一小节:逐条列出公式 + 说明
  5. 符号/变量在首次出现时说明
"""
    return await _call_writer(
        llm, SectionName.MODEL_BUILD, prompt,
        sub_problem_id=sub.id, language=language,
        extra_guidance=extra_guidance,
    )


# P0-4 (v0.6.5): hypothesis-testing 5-tuple required in every model_solve section.
# Without this the LLM tends to write "我们的策略是有效的" without any test —
# evaluators have no way to assess "是否有效", and the paper looks unrigorous.
# Q1/Q2/Q4 in the SWUFE 2026 run all skipped p-values; this is the patch.
_HT_REQUIREMENT_ZH = """
**[假设检验强约束 / P0-4]** 本节求解后必须包含以下五件套(缺一项即视为不合格):
  1. **H0 / H1**:零假设与备择假设的明确陈述(用文字 + 必要时的符号)。
  2. **检验统计量**:统计量名称(单侧/双侧 Z 检验、单样本 t 检验、Wilson 比例区间、Welch t、卡方等)+ 自由度(若适用)。
  3. **统计量取值 + p-value**:具体数值,数值必须来自代码执行的 stdout 不可编造。
  4. **结论**:在 α=0.05 显著性水平下"拒绝 H0"或"不能拒绝 H0",二选一明确表态。
  5. **效应量 / 95% 置信区间**:除显著性外,给出效应大小或区间;若效应小但显著,要明确指出"统计显著但经济意义弱"。
若 stdout 中没有 p-value 或检验统计量,**不要凭空给出**;改写为:"本节代码未做正式假设检验,建议补做 stats.binomtest / ttest_1samp"。
"""

_HT_REQUIREMENT_EN = """
**[Hypothesis-testing 5-tuple — required / P0-4]** The solution section must include:
  1. **H0 / H1**: explicit null and alternative hypotheses.
  2. **Test statistic**: name (one/two-sided Z, single-sample t, Wilson interval, Welch t, χ², …) + degrees of freedom if applicable.
  3. **Test value + p-value**: specific numbers, ALL sourced from the code stdout (never fabricated).
  4. **Decision**: at α=0.05, state explicitly "reject H0" or "fail to reject H0".
  5. **Effect size / 95% CI**: in addition to significance, report effect size; if statistically significant but small, say so explicitly.
If the stdout did not produce a p-value, do NOT invent one; instead write: "this section's code did not perform a formal hypothesis test; recommend adding stats.binomtest / ttest_1samp".
"""


async def write_model_solve(
    sub: SubProblem,
    model: ModelSpec,
    outcomes: list[CoderOutcomeDict],
    figures: list[Figure],
    tables: list[ResultTable],
    *,
    llm: LLMCaller,
    language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    """Write the solution section, grounded in real kernel execution results."""
    if language == "en":
        exec_block = "\n\n".join(
            (
                f"### Task: {o.get('task_purpose', '')}\n"
                f"Status: {'ok' if o.get('success') else 'failed'}\n"
                f"Main output (stdout tail):\n```\n{str(o.get('stdout_tail', ''))[-1500:]}\n```"
            ) + (
                ("\nStructured metrics:\n" + _format_structured_metrics(o.get("structured_metrics"), "en"))
                if _format_structured_metrics(o.get("structured_metrics"), "en") else ""
            )
            for o in outcomes
        )
        fig_block = "\n".join(
            f"- figure id={{fig:{f.figure_id}}}: {f.caption}" for f in figures
        ) or "(no figures)"
        tab_block = "\n".join(
            f"- table id={{tab:{t.table_id}}}: {t.caption}" for t in tables
        ) or "(no tables)"
        prompt = f"""# Task: write the "{sub.id} Model Results" section

# Sub-problem
{sub.statement[:400]}

# Chosen model: {model.chosen}

# Execution trace (real results — do not deviate)
{exec_block}

# Available figures
{fig_block}

# Available tables
{tab_block}

# Requirements
Structure:
  1. One paragraph on solution strategy (3-5 sentences matching the code path).
  2. One paragraph on key implementation detail (algorithm choice / params /
     convergence; 2-4 sentences).
  3. A "Results" subsection:
     - Cite {{fig:..}} and {{tab:..}} to present the main outputs.
     - Every number must come from the stdout above — do not fabricate.
  4. If any task failed, be honest about the limitation.
{_HT_REQUIREMENT_EN}
"""
    else:
        exec_block = "\n\n".join(
            (
                f"### 任务: {o.get('task_purpose', '')}\n"
                f"状态: {'成功' if o.get('success') else '失败'}\n"
                f"主要输出 (stdout 尾部):\n```\n{str(o.get('stdout_tail', ''))[-1500:]}\n```"
            ) + (
                ("\n结构化数值:\n" + _format_structured_metrics(o.get("structured_metrics"), "zh"))
                if _format_structured_metrics(o.get("structured_metrics"), "zh") else ""
            )
            for o in outcomes
        )
        fig_block = "\n".join(
            f"- 图 id={{fig:{f.figure_id}}}: {f.caption}" for f in figures
        ) or "(无图)"
        tab_block = "\n".join(
            f"- 表 id={{tab:{t.table_id}}}: {t.caption}" for t in tables
        ) or "(无表)"
        prompt = f"""# 任务:写《{sub.id} 模型求解与结果》章节

# 子问题
{sub.statement[:400]}

# 选定模型: {model.chosen}

# 代码执行实况(真实结果,不要偏离)
{exec_block}

# 可引用的图
{fig_block}

# 可引用的表
{tab_block}

# 要求
结构:
  1. 一段"求解思路"(对应代码主要步骤,3-5 句)
  2. 一段"关键实现细节"(算法选型、参数、收敛性之类,2-4 句)
  3. "结果"一节:
     - 引用 {{fig:..}} 和 {{tab:..}} 呈现关键输出
     - 所有数值必须来自上面的 stdout,不得编造
  4. 若任务失败或有异常,诚实说明限制
{_HT_REQUIREMENT_ZH}
"""
    return await _call_writer(
        llm, SectionName.MODEL_SOLVE, prompt,
        sub_problem_id=sub.id, language=language,
        extra_guidance=extra_guidance,
    )


async def write_sensitivity(
    outcomes: list[CoderOutcomeDict],
    figures: list[Figure],
    tables: list[ResultTable],
    *,
    llm: LLMCaller,
    language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    if language == "en":
        exec_block = "\n\n".join(
            (
                f"### {o.get('task_purpose', '')}\n```\n{str(o.get('stdout_tail', ''))[-1000:]}\n```"
            ) + (
                ("\nStructured metrics:\n" + _format_structured_metrics(o.get("structured_metrics"), "en"))
                if _format_structured_metrics(o.get("structured_metrics"), "en") else ""
            )
            for o in outcomes
        ) or "(no sensitivity analysis was performed — state this explicitly)"
        fig_block = "\n".join(f"- {{fig:{f.figure_id}}}: {f.caption}"
                              for f in figures) or "(none)"
        tab_block = "\n".join(f"- {{tab:{t.table_id}}}: {t.caption}"
                              for t in tables) or "(none)"
        prompt = f"""# Task: write the Sensitivity Analysis section

# Execution trace
{exec_block}

# Available figures / tables
Figures: {fig_block}
Tables:  {tab_block}

# Requirements
- Opening paragraph on overall approach (which parameters were perturbed and why).
- Per-parameter discussion of direction and magnitude of effect.
- Conclusion: is the model over-sensitive to any parameter? What, if anything,
  would you adjust?
- If no sensitivity analysis was done, state so honestly and recommend one.
"""
    else:
        exec_block = "\n\n".join(
            (
                f"### {o.get('task_purpose', '')}\n```\n{str(o.get('stdout_tail', ''))[-1000:]}\n```"
            ) + (
                ("\n结构化数值:\n" + _format_structured_metrics(o.get("structured_metrics"), "zh"))
                if _format_structured_metrics(o.get("structured_metrics"), "zh") else ""
            )
            for o in outcomes
        ) or "(无灵敏度分析执行记录,请说明未做)"
        fig_block = "\n".join(f"- {{fig:{f.figure_id}}}: {f.caption}"
                              for f in figures) or "(无)"
        tab_block = "\n".join(f"- {{tab:{t.table_id}}}: {t.caption}"
                              for t in tables) or "(无)"
        prompt = f"""# 任务:写《灵敏度分析》章节

# 执行记录
{exec_block}

# 可引用的图/表
图: {fig_block}
表: {tab_block}

# 要求
- 一段总体思路(扰动哪些参数,为何)
- 分参数讨论每个的影响方向和敏感程度
- 结论:模型是否对某参数过度敏感,是否需要进一步调整
- 若未执行灵敏度分析,明确说明并给出建议
"""
    return await _call_writer(
        llm, SectionName.SENSITIVITY, prompt, language=language,
        extra_guidance=extra_guidance,
    )


async def write_strengths_weaknesses(
    problem: ProblemSpec,
    models: list[ModelSpec],
    *,
    llm: LLMCaller,
    language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    model_names = [m.chosen for m in models]
    if language == "en":
        prompt = f"""# Task: write the Strengths and Weaknesses section

# Problem: {problem.title}
# Models used: {', '.join(model_names)}

# Requirements
Three subsections:
  1. Strengths (3-5 concrete points; avoid vacuous claims like "mature method").
  2. Weaknesses (2-4 honest points; don't gloss over limitations).
  3. Extensions (one paragraph — where else could this method be applied?).
"""
    else:
        prompt = f"""# 任务:写《模型优缺点与推广》章节

# 赛题: {problem.title}
# 用到的模型: {', '.join(model_names)}

# 要求
两小节:
  1. 优点(3-5 点,具体到本文用法,不要写"模型成熟"这种空话)
  2. 缺点(2-4 点,诚实,不要包装)
  3. 推广方向(1 段,讨论模型/方法可扩展到的其他场景)
"""
    return await _call_writer(
        llm, SectionName.STRENGTHS_WEAKNESSES, prompt, language=language,
        extra_guidance=extra_guidance,
    )


async def write_abstract(
    problem: ProblemSpec,
    models: list[ModelSpec],
    conclusions_per_sub: dict[str, str],
    *,
    llm: LLMCaller,
    language: str = "zh",
    extra_guidance: str = "",
) -> SectionDraft:
    """Abstract writes last. Must summarize what/how/result for each sub-problem."""
    if language == "en":
        per_sub = "\n".join(
            f"- {m.sub_problem_id}:\n"
            f"  Method: {m.chosen}\n"
            f"  Result summary: {conclusions_per_sub.get(m.sub_problem_id, '')[:300]}"
            for m in models
        )
        prompt = f"""# Task: write the Summary Sheet (the MCM/ICM abstract — highest-weighted section)

# Problem: {problem.title}
# Background summary: {problem.background[:600]}

# Per-sub method → result
{per_sub}

# Requirements
Structure (MCM/ICM standard):
  Opening paragraph: problem context + overall approach (80-120 words)
  Middle paragraphs: for each sub-problem use the pattern
    "For problem X, we built a Y model, solved it via Z, and found ..."
    (60-100 words per sub-problem)
  Closing paragraph: contributions, model strengths, broader value (60-100 words)

End with a line:
  **Keywords**: 5-8 keywords separated by commas. Plain text, no markdown, no quotes.

Target total length 250-400 words.
"""
    else:
        per_sub = "\n".join(
            f"- {m.sub_problem_id}:\n"
            f"  方法: {m.chosen}\n"
            f"  结果概要: {conclusions_per_sub.get(m.sub_problem_id, '')[:800]}"  # P2-7: 300→800
            for m in models
        )
        prompt = f"""# 任务:写《摘要》(国赛摘要权重极高,第一印象)

# 赛题: {problem.title}
# 赛题背景摘要: {problem.background[:600]}

# 各子问题 方法-结果(来自真实 kernel 执行,不得偏离)
{per_sub}

# 要求
结构(国赛标准):
  第一段: 问题背景 + 本文研究思路总览(150-200 字)
  中间段: 对每个子问题,用"针对 X 问题,本文建立了 Y 模型,通过 Z 方法求解,得到 ..."格式
         (每个子问题 100-200 字)
  最后段: 总结本文创新点、模型优势、推广价值(100-150 字)

**[P2-7 数值诚实约束]**
- 所有具体数值(接收比、RMSE、p 值、伸缩量等)必须来自上面"结果概要"中的 stdout 输出
- 若某子问题的结果概要为空或标注"失败",则该子问题只描述方法,不写具体数值
- 禁止编造任何数值,禁止用"约"/"大约"掩盖编造

末尾加一行 **关键词**:5-8 个中文关键词,用分号分隔,不加引号不加 markdown。
目标总字数 500-700 字。
"""
    return await _call_writer(
        llm, SectionName.ABSTRACT, prompt, language=language,
        extra_guidance=extra_guidance,
    )
