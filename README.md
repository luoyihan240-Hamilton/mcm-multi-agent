mcm-multi-agent (v0.6)
======================

自动化建模竞赛论文生成系统。上传赛题 + 数据,系统自动完成:
读题 → 建模 → 写代码 → 跑图 → 写论文 → 评审 → 迭代修订 → 引用挖掘 + 验真 → 编译 LaTeX/PDF。

支持的比赛(v0.6):
  - **cumcm**    全国大学生数学建模竞赛(国赛,中文)
  - **meisai**   MCM/ICM 美赛(英文,sell-side 报告风格)
  - **tongjian** 全国大学生统计建模大赛(中文,统计报告风格)

架构
----

  ProblemParser ─┐
                  ├→ Modeler → Coder (Jupyter, 有状态) ┬→ Plotter  ┐
                  │                                     └→ Tablizer ┤
                  │                                                  │
                  └──────────────────────────────────────────────┬──┘
                                                                 │
                                                       Writer → Reviewer ⇄ Improve loop ┐
                                                                                          ├→ LaTeX/PDF
                                       Literature → Citation Auditor ─────────────────────┘

  关键组件:
    runtime/orchestrator.py     DAG 编排器,6 主 stage + review,跨会话恢复
    runtime/improve.py          v0.6.1 迭代修订循环(REVISE → 定向重写 → 再 review)
    runtime/kernel.py           Jupyter kernel 管理,变量跨 cell 持久
    runtime/framework.py        多步 framework 引擎,LLM 在步骤内填空
    runtime/llm.py              DeepSeek 调用 + 分层路由 + 预算熔断 + preflight
    runtime/models.py           Pydantic v2,paper_state.json 单一真相
    runtime/quality.py          Render 前全 default 护栏 + 引用完整性预警
    runtime/doctor.py           环境体检(Python/pandoc/xelatex/字体/key/网络)
    runtime/connectors/         semantic_scholar + crossref + async TTL cache
    agents/                     9 位 agent:
                                  ProblemParser / Modeler / Coder / Plotter
                                  Tablizer / Writer / Reviewer
                                  CitationAuditor / Literature
    skills/registry.py          按 state.contest 路由 section order / headings / 模板
    skills/cumcm|meisai|tongjian/
    render/latex.py             Markdown → pandoc → xelatex → PDF
                                (按 skill.language 输出中 / 英)

快速开始
--------

1. 安装

     pip install -e .

2. 配置 API key(.env 或环境变量)

     cp .env.example .env
     # 填入 DEEPSEEK_API_KEY=sk-xxxxx

3. 体检(强烈推荐先跑这个)

     mcm doctor
     # 检查 Python/pandoc/xelatex/中文字体/API key/网络
     # 有 fail 不要继续跑 start,会烧钱在环境问题上

4. 用自带 demo 试跑

     mcm start --slug demo \
               --problem examples/toy_logistics/problem.md \
               --data examples/toy_logistics/ \
               --budget 3 --verbose
     # 产物:~/.mcm/workspace/demo/outputs/paper.pdf

5. 用真实赛题跑

     问题文件:problems/2024A.pdf   (支持 .pdf/.txt/.md)
     数据目录:data/2024A/*.csv     (支持 csv/xlsx/txt/json)

     mcm start --slug 2024A --problem problems/2024A.pdf --data data/2024A/


命令参考
--------

  ┌───────────────────┬───────────────────────────────────────────────────┐
  │ mcm doctor        │ 环境体检:Python/pandoc/xelatex/字体/API key/网络 │
  │                   │ 跑 start 之前先跑这个                             │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm start         │ 从零开始跑全流程(parse→model→code→plot→write     │
  │                   │ →render)。用 --contest cumcm|meisai|tongjian     │
  │                   │ 切换比赛,--to-stage 只跑到某一步。                │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm resume        │ 从上次中断处继续。若状态是 FAILED 会拒绝继续,     │
  │                   │ 要求用 `mcm run --from` 显式指定起点。            │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm run           │ 手动重跑某段 stages:                              │
  │                   │   mcm run --slug X --from write --to render       │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm rewrite-section│ 单节重写。只重生成一节,不动其它、不重跑代码。   │
  │                   │   mcm rewrite-section --slug X --section abstract │
  │                   │   mcm rewrite-section --slug X --section          │
  │                   │                 model_solve --sub-id Q1           │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm review        │ 跑 Reviewer agent 产出评审卡(critical/high/      │
  │                   │ medium/low 分级)。可重复跑,每次追加一张新卡。    │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm improve       │ v0.6.1 迭代闭环:REVISE → 按 review 指引定向重写  │
  │                   │ critical/high 章节 → 再 review,直到 APPROVE 或   │
  │                   │ plateau,默认 max-rounds=3。                       │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm find-references│ v0.6.2 Literature Agent:从赛题设计 query →    │
  │                   │ semantic_scholar 拉论文 → 去重 → 写入 citations,  │
  │                   │ 带 provenance hash 防伪造。                        │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm audit-citations│ 对每条引用跑 Crossref + Semantic Scholar 验真。  │
  │                   │ 不烧 DeepSeek 预算,纯 connector 调用。            │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm render        │ 只把当前 state 渲成 LaTeX + PDF,不跑 agent。      │
  │                   │ 碰到空/坏内容会拒绝;加 --force 强渲。             │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm status        │ 看当前状态、成本、各 stage 的产出数量。            │
  ├───────────────────┼───────────────────────────────────────────────────┤
  │ mcm list          │ 列出 workspace 下所有论文项目。                    │
  └───────────────────┴───────────────────────────────────────────────────┘

  常用开关:
    --contest cumcm|meisai|tongjian   比赛类型(默认 cumcm)
    --budget 15                         单篇论文美元预算(超了会熔断)
    --no-pdf                            只渲 .tex,不调 xelatex
    --force                             绕过 quality guard(debug 用)
    --skip-preflight                    跳过启动前的 API key 探活(不推荐)
    -v / --verbose                      输出 DEBUG 级日志

  Section 名列表(给 rewrite-section 用):
    abstract, problem_restate, problem_analysis, assumptions, symbols,
    model_build, model_solve, validation, sensitivity,
    strengths_weaknesses, extensions, references, appendix

5. 查看状态

     mcm status --slug 2024A
     mcm list

6. 分阶段跑(调试或省钱)

     mcm start --slug 2024A --problem ... --to-stage model   # 只跑到建模阶段
     mcm run --slug 2024A --from write --to render          # 只重跑写作 + 编译
     mcm resume --slug 2024A                                 # 从上次中断处继续

前置依赖
--------

  运行时:
    Python 3.11+
    pandoc(Markdown → LaTeX 转换)
    xelatex(TeX Live 或 MiKTeX,用于中文 PDF 编译)

  验证:
    pandoc --version
    xelatex --version

  无 pandoc/xelatex 时可用 --no-pdf 跳过编译,只产出 paper.tex。

存储约定
--------

  ~/.mcm/workspace/{slug}/
    ├── paper_state.json          单一来源的状态文件
    ├── notebook.ipynb            完整建模代码(可在 Jupyter 打开验证)
    └── outputs/
        ├── figures/*.png *.pdf   所有产出图
        ├── tables/*.csv           所有产出表
        ├── paper.tex              最终 LaTeX
        └── paper.pdf              最终 PDF

  MCM_WORKSPACE 环境变量可改默认路径。

成本
----

  默认预算 $15/paper,可 --budget 调整。
  分层路由:建模/选择决策用 deepseek-reasoner(pro),段落填空/代码/绘图用 deepseek-chat。
  超预算时 pipeline 自动停在安全点,状态不丢。

覆盖范围(v0.1)
---------------

  ✅ 国赛全流程(选题 → 答辩前的论文终稿)
  ✅ 中文 LaTeX(ctex)排版
  ✅ 一题多问的并行建模 + 串行代码
  ✅ 跨会话恢复
  ✅ 预算熔断

  未覆盖,待后续版本:
  ❌ 美赛(英文 + ICM 风格)  — v0.2
  ❌ 论文图的自动美化/统一风格 — v0.2
  ❌ 参考文献自动拉取         — v0.3
  ❌ 答辩演示稿生成          — v0.3

开发
----

  pip install -e ".[dev]"
  pytest               # 43 个单元测试
  mcm --help

已知限制
--------

  - Coder 自修复循环上限 3 次,超过就在该 task 上留下失败记录继续向后走。
  - Plotter 的 headline 图选取是启发式(基于变量名),复杂场景建议人工补图。
  - LaTeX 参考文献当前是占位符,需要手动在 outputs/paper.tex 中填充。
  - Windows 下 zmq asyncio 会有告警(无害),可在 CLI 启动时强制 WindowsSelectorEventLoopPolicy。
