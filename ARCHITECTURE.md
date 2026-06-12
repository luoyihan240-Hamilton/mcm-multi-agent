ARCHITECTURE.md
===============

面向贡献者 / 定制者的系统内部文档。当前版本 v0.5。读完这篇,你应该能:
- 在一个新阶段里加一位 agent
- 给 CUMCM 章节顺序开一个 Skill(例如美赛 / 统建赛)
- 自己定义一条 Framework step,不改 engine
- 按照质量护栏的设计新增检查

架构总览
--------

  ┌─────────────────────────────────────────────────────────────────┐
  │                          CLI (Typer)                             │
  │          start / resume / run / status / render / list           │
  └────────────────────────┬────────────────────────────────────────┘
                           │
  ┌────────────────────────▼────────────────────────────────────────┐
  │               Orchestrator  (runtime/orchestrator.py)            │
  │     parse → model → code → plot → write → render (6 stages)      │
  │  每个 stage 结束立刻 state.save()   FAILED 状态阻止静默重来     │
  └────────────────────────┬────────────────────────────────────────┘
                           │ 读/写
  ┌────────────────────────▼────────────────────────────────────────┐
  │              PaperState (Pydantic v2, models.py)                 │
  │   paper_state.json 是唯一真实来源,跨会话恢复靠这一个文件        │
  │   绝不往 __dict__ 塞瞬时状态 — polymarket Q11/Q16 同款陷阱       │
  └────┬────────────┬────────────┬────────────┬─────────────────────┘
       │            │            │            │
  ┌────▼────┐ ┌────▼──────┐ ┌───▼──────┐ ┌───▼─────────┐ ┌─────────┐
  │ Framework│ │ LLM Client│ │ Jupyter  │ │ Connectors  │ │ Quality │
  │  Engine  │ │  DeepSeek │ │  Runtime │ │   (future)  │ │  Guard  │
  │  framework│ │   llm.py  │ │ kernel.py│ │             │ │ quality │
  └──────────┘ └───────────┘ └──────────┘ └─────────────┘ └─────────┘
       ▲
       │
  ┌────┴──────────────────────────────────────────────────────────┐
  │  Agents (agents/)                                              │
  │   ProblemParser  Modeler  Coder  Plotter  Tablizer  Writer     │
  │   每个 agent 是"framework + 薄包装",不做 orchestration        │
  └────────────────────────────────────────────────────────────────┘
       ▲
       │
  ┌────┴──────────────────────────────────────────────────────────┐
  │  Skills (skills/cumcm/ ...)                                    │
  │  - 章节顺序                                                    │
  │  - LaTeX 模板                                                  │
  │  未来:skills/meisai/, skills/tongjian/                        │
  └────────────────────────────────────────────────────────────────┘
       ▲
       │
  ┌────┴──────────────────────────────────────────────────────────┐
  │  Renderer (render/latex.py)                                    │
  │  Markdown (Writer) → pandoc → LaTeX → xelatex → PDF            │
  └────────────────────────────────────────────────────────────────┘


数据流(一次完整运行)
----------------------

  stage_parse:
     (problem.pdf, data/*.csv)
        → ProblemParser.parse_problem(..., llm=tracked_caller(...))
        → PaperState.problem = ProblemSpec

  stage_model:
     for sub in state.problem.sub_problems (并行):
        → Modeler.model_sub_problem → (ModelSpec, Assumption[], Symbol[])
     PaperState.models, .assumptions, .symbols

  stage_code:
     kernel = JupyterRuntime(workspace).start()     # 全流程单 kernel
     for sub in sub_problems (串行,保证变量持久):
        tasks = Coder.plan_tasks_for_sub_problem(sub, model, llm=...)
        for task in tasks:
           outcome = Coder.run_task(task, ..., kernel=kernel)
              # 内含自修复循环,最多 MAX_REPAIR_ATTEMPTS 次
           state.code_cells.extend(outcome.cells)
        state.coder_outcomes[sub.id] = [结构化 dict]
     kernel.save_notebook("notebook.ipynb")

  stage_plot:
     kernel = JupyterRuntime(workspace).start()
     for cell in notebook.cells: kernel.execute(cell, record=False)  # replay
     for sub in sub_problems:
        - 从 state.code_cells 推变量名
        - Plotter.make_figure → 一张 headline 图
        - Tablizer.make_table × 2 → ResultTable

  stage_write:
     并行:
        Writer.write_problem_restate / analysis / assumptions / symbols / ...
     每子问题并行:
        Writer.write_model_build / write_model_solve
     串行最后:
        Writer.write_sensitivity
        Writer.write_abstract             # 摘要必须最后写

  stage_render:
     quality.guard(state)                 # 不过 guard,不进 render
     render.latex.render(state, produce_pdf=True)
        → outputs/paper.tex
        → xelatex × 2 passes
        → outputs/paper.pdf


核心设计原则
-----------

1. **paper_state.json 是唯一真实来源**
   agent 临时结果永远持久化到 PaperState 的正经字段。
   不用 __dict__ 塞中间态 — 跨会话 resume 会丢。
   保存时机:**每个 stage 结束立刻 .save()**。

2. **LLM 用预算熔断包,不裸调**
   除单元测试外,所有 LLM 请求都过 tracked_caller:
   - 调用前估算上限,超 budget 直接 raise BudgetExceeded
   - 调用后记录真实成本到 Budget.records
   - on_exceed 回调只触发一次(避免批量任务刷屏)

3. **LLM 输出一律走 JSON 模式**
   - Framework engine 的每个 step 强制 response_format=json_object
   - extract_json 带 bracket-matching 解析器,容错 markdown fence / 前后文
   - 解析失败自动重试 + "请只输出 JSON" 提醒

4. **Failure is loud**
   静默失败是死罪。polymarket v4.3.1 审计里反复踩的坑,我们这边都转成显式异常:
   - stage_model:所有子问题 modeler 都失败 → 状态 FAILED + raise
   - modeler:framework 整体 failed → raise(避免返回 chosen="未指定" 的空壳)
   - stage_render:quality.guard 失败 → raise ContentTooThin(除非 force=True)
   - resume:state=FAILED 时拒绝从 parse 重来,要求用户显式 --from
   - FrameworkEngine:每步都失败时 status="failed",不是 "partial"

5. **Jupyter kernel 是 stateful 的,整篇论文共用一个**
   - 一次 start,全 stage_code 共用
   - stage_plot 重来时通过 replay notebook 复原变量
   - Figures 自动保存为 PNG(base64 解码自 display_data)

6. **章节顺序从 Skill 读,Writer 不决策**
   - `skills/registry.py` 按 `state.contest` 返回 Skill(section_order + headings
     + language + latex_template)。Writer/renderer/orchestrator 全部读 Skill,
     不自己拍板。
   - 加一个新比赛 = 加 `skills/<name>/skill.py` + LaTeX 模板 + registry 一行注册。
   - Writer 按 `skill.language` 走 zh/en 两套 prompt,不混排。

7. **Reviewer + Citation Auditor 是独立闸口**(v0.4 / v0.5)
   - `stage_review` 每次生成一张 ReviewCard 追加到 `state.review_cards`,不
     覆盖历史。verdict 必须 APPROVE / REVISE / REJECT;`reject` 无 critical
     issue 时自动降级为 `revise`(防止 LLM 不负责任地 reject)。
   - `mcm audit-citations` 纯 connector 调用(crossref + semantic_scholar),
     **不烧 DeepSeek 预算**。fabrication 命中非空 → CLI 退出码 1,提示用户别交稿。


扩展点
------

### 加一位 agent

位置:`mcm/agents/<name>.py`

契约:接收 LLMCaller + 领域输入,返回一个或多个 PaperState 里已有的数据模型
(SectionDraft / ModelSpec / Figure / ResultTable / ReviewCard / CitationCheck),
不自己持久化。

模板:

```python
from ..runtime.framework import Framework, FrameworkEngine, StepSpec
from ..runtime.llm import LLMCaller

FRAMEWORK = Framework(
    name="my_agent",
    description="...",
    steps=[
        StepSpec(id="step1", description="...", prompt_template="...",
                 output_schema={"key": "hint"}, model_tier="chat"),
        # ...
    ],
)

async def run(inputs, *, llm: LLMCaller):
    engine = FrameworkEngine(llm=llm)
    result = await engine.run(FRAMEWORK, inputs=inputs)
    if result.status == "failed":
        raise RuntimeError(...)    # 显式失败,不静默返回空
    # 把 result.final_output 转成领域模型
    return ...
```

然后在 orchestrator 里找合适的 stage 接入。

### 加一条 Framework step

只需往现有 Framework 的 steps 列表里加一个 StepSpec。prompt 里可以引用:
- `{input.field}`:从 inputs dict 读(engine 自动注入)
- 前序 step 的 parsed_output(engine 会塞进 "先前步骤输出" 块)
- `data_needed`:会先解析 DataResolver 的返回值再拼入 prompt
- `available_tools`:允许 LLM 在 JSON 里声明 requested_tools

### 加一个 Skill(例:美赛)

1. `mcm/skills/meisai/__init__.py`
2. `mcm/skills/meisai/skill.py` 定义 MEISAI_SECTION_ORDER 等
3. `mcm/skills/meisai/templates/meisai.tex`(英文 sell-side 风格)
4. 在 Writer 里按 Skill.contest 分支,或加一套 write_meisai_* 函数
5. 在 orchestrator 启动时根据 state.contest 选模板

### 加一个数据源 connector(为未来)

v0.1 不接外部数据源(用户给数据文件)。将来要接时:
- `mcm/runtime/connectors/<name>.py`:async fetch(params) → dict | "unavailable"
- `mcm/runtime/connectors/registry.py`:data_needed_key → resolver
- FrameworkEngine 通过 DataResolver 回调触发


质量护栏(不要动!)
---------------------

以下几条是从 polymarket v4.3.1 的 20 条审计里直接搬来的血泪教训。
删掉任何一条都等于给未来的自己刨坑。

| 护栏位置                          | 防什么                              | 来自 polymarket |
|----------------------------------|-----------------------------------|----------------|
| tracked_caller 预算预检            | LLM 超支                            | v4.3 cost      |
| extract_json bracket-match        | 字符串里的花括号吞掉解析            | 早期解析 bug   |
| FrameworkEngine status="failed"   | 所有步骤都失败时假装 "partial"       | Q16 all-default|
| Modeler framework status guard    | 返回空壳 ModelSpec 假装建模         | Q16            |
| stage_model all-modeler-fail guard| 静默进入下游,产出 ghost 论文       | Q16            |
| quality.guard 在 render 前卡关    | 渲染一篇只有骨架的 PDF              | Q16            |
| resume 拒绝 FAILED 状态静默重来   | 覆盖已有进度                        | Q11 污染相邻   |
| 所有 __dict__ 野字段都变正经字段  | 跨会话 resume 丢状态                | Q11 隔离       |
| completed_stages append-only       | 重跑时累积                          | Q11            |
| on_exceed 只触发一次               | 批量通知刷屏                        | v4.3           |
| Coder task 数上限                  | LLM 过度规划烧预算                  | v4.3 cost      |
| 测试不污染生产 paper_state         | conftest.py 的 MCM_WORKSPACE 隔离   | Q11 测试污染   |
| FrameworkEngine status="failed"    | 每步都失败时不假装 partial          | v0.2 E2E 发现   |
| Modeler framework fail → raise     | 不返回 chosen="未指定" 的空壳       | v0.2           |
| Render 强依赖 Skill,不硬编码模板  | 多比赛共存,状态驱动语言            | v0.2           |
| ReviewCard 的 reject 必须挂 critical| LLM 不负责任的 reject 自动降级      | v0.4           |
| Citation Auditor 连接 Crossref+SS  | 抓捕文献伪造(最致命的学术失信)    | v0.5           |
| METADATA_MISMATCH ≠ fabrication    | 真论文引用错了不等于编造论文        | v0.5           |
| AsyncTTLCache single-flight        | N 并发同键请求 → 1 次上游调用       | v0.5           |
| audit-citations 不消耗 LLM 预算    | 合规检查应该是零边际成本            | v0.5           |


测试分层
--------

  tests/test_models.py              数据模型 + 保存/加载 roundtrip
  tests/test_llm.py                  LLM 客户端 + extract_json + tracked_caller
  tests/test_framework.py            FrameworkEngine stub LLM + 失败状态语义
  tests/test_kernel.py               真 Jupyter kernel(ipykernel 必须装)
  tests/test_renderer.py             Markdown → LaTeX 单元 + dangling ref + 双语
  tests/test_quality.py              quality guard 各种场景
  tests/test_coder.py                planner cap + 自修复循环(真 kernel)
  tests/test_cli.py                  Typer runner + 所有子命令 smoke
  tests/test_orchestrator.py         stage_parse / stage_model stub LLM
  tests/test_resume.py               跨会话持久化回归
  tests/test_e2e.py                  CUMCM 端到端 parse → model → write → render
  tests/test_meisai.py               美赛 Skill 注册 + 英文渲染单元 (v0.2)
  tests/test_meisai_e2e.py           美赛完整 pipeline,防语言混排 (v0.2)
  tests/test_tongjian.py             统建赛 Skill 路由 + 统计风格标题 (v0.3)
  tests/test_reviewer.py             Reviewer agent 解析 + verdict 不变性 (v0.4)
  tests/test_citation_auditor.py     引用审计 + TTL 缓存 single-flight (v0.5)
  tests/test_preflight.py            API key 预检各种错误分支
  tests/test_doctor.py               环境体检各检查项
  tests/test_section_rewrite.py      单节重写 + 依赖校验
                                     (pandoc 没装自动 skip xelatex 部分)

跑全套:

```bash
cd mcm-multi-agent
pytest                  # 约 30 秒,约 157 个 case(pandoc 缺失时 2 个 skip)
pytest tests/test_kernel.py tests/test_coder.py   # 单跑 kernel 相关
```


目录地图
--------

```
mcm-multi-agent/
├── mcm/
│   ├── __init__.py
│   ├── cli.py                  # Typer 入口 — 10 个子命令
│   ├── agents/
│   │   ├── problem_parser.py   # 读 PDF / CSV 预览 → ProblemSpec
│   │   ├── modeler.py          # 每子问题一条:假设 + 符号 + 候选 + formulate
│   │   ├── coder.py            # LLM 出码 → 跑 kernel → 修 → 再跑
│   │   ├── plotter.py          # matplotlib 规范图
│   │   ├── tablizer.py         # DataFrame → LaTeX tabular + caption
│   │   ├── writer.py           # 按章节类型写 Markdown (zh/en 两套 prompt)
│   │   ├── reviewer.py         # v0.4: 章节级 ReviewCard + 四级严重度
│   │   ├── citation_auditor.py # v0.5: Crossref + Semantic Scholar 反伪造
│   │   └── section_rewrite.py  # 单节重写调度
│   ├── runtime/
│   │   ├── models.py           # Pydantic v2,paper_state.json 单一真相
│   │   ├── llm.py              # DeepSeek client + JSON + budget + preflight
│   │   ├── kernel.py           # Jupyter 管理 + 出错捕获 + CJK 字体自检
│   │   ├── framework.py        # 多步 pipeline 引擎
│   │   ├── quality.py          # 全 default 护栏 + 引用完整性
│   │   ├── doctor.py           # 环境体检(Python/pandoc/xelatex/字体/key/网络)
│   │   ├── connectors/         # v0.5
│   │   │   ├── cache.py        # AsyncTTLCache + single-flight
│   │   │   └── scholarly.py    # Semantic Scholar + Crossref
│   │   └── orchestrator.py     # 6 主 stage + review + 跨会话 resume
│   ├── render/
│   │   └── latex.py            # Markdown → pandoc → xelatex,按 Skill 语言分支
│   └── skills/
│       ├── registry.py         # contest → Skill(section_order/headings/模板)
│       ├── cumcm/              # 国赛(中文)
│       ├── meisai/             # 美赛 (v0.2)
│       └── tongjian/           # 统建赛 (v0.3)
├── tests/                      # pytest,约 157 个 case
├── examples/toy_logistics/     # 端到端 demo 赛题
├── pyproject.toml
├── .env.example
├── README.md
└── ARCHITECTURE.md             # 本文件
```


版本演进记录
-----------

v0.1:CUMCM(国赛)+ Markdown+LaTeX 全流程落地
v0.2:美赛(英文 + sell-side 排版)+ Skill 抽象层 + 双语 Writer + framework status 修复
v0.3:统建赛 Skill(统计报告风格中文标题)
v0.4:Reviewer agent + ReviewCard 四级严重度 + `mcm review` 命令
v0.5:Literature connector(semantic_scholar + crossref + AsyncTTLCache 单飞)
      + Citation Auditor(反伪造三档分级) + `mcm audit-citations` 命令

v0.6+ 候选方向(未承诺):
  - 理工实验 / CS 论文 Skill(LaTeX bib + algorithm 环境)
  - Reviewer 评审迭代循环(REVISE → rewrite 某节 → 再 review,最多 N 轮)
  - SciHub / 国内 CNKI 的本地 PDF 索引 connector

每步扩展都要遵守:
- 不删 paper_state 字段,只追加(保证旧 slug 能 resume)
- 新 agent 必须有"全部失败 → raise"护栏,不能静默返回空壳
- 新 stage 必须 `state.save()` 收尾
- 新 Skill 必须在 `skills/registry.py` 一行注册,并提供独立模板 + headings
- 新连接器必须默认走 AsyncTTLCache,不能裸调外网

