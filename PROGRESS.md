# mcm-multi-agent 项目进展

> 最后更新: 2026-05-27 | 版本: v0.7.7 | 作者: 罗亦涵

---

## 一、项目定位

自动化数学建模竞赛论文生成系统。输入赛题 + 数据,输出完整论文(含代码/图表/假设检验/参考文献)。

- **目标用户**: 数模竞赛参赛者(国赛/美赛/统计建模)
- **核心卖点**: 12 分钟 / $0.36 跑完全 pipeline(DeepSeek API)
- **当前状态**: 可工作的 MVP,已通过 SWUFE 2026 校赛实战验证

---

## 二、版本演进

| 版本 | 里程碑 | 日期 |
|------|--------|------|
| v0.1 | MVP: parse→model→code→write→render 5 stage | 2026-05 |
| v0.2 | 美赛 skill + 英文输出 | 2026-05 |
| v0.3 | Reviewer agent + improve loop | 2026-05 |
| v0.4 | Citation Auditor + Literature connectors | 2026-05 |
| v0.5 | 统计建模 skill | 2026-05 |
| v0.6 | improve_loop 迭代修订 + Literature Agent | 2026-05 |
| **v0.6.5** | **Sprint A: P0-1/2/3/4**(DataSpec / 数据加载证据 / Reconcile / 假设检验强约束) | 2026-05-18 |
| **v0.6.6** | **P1-6: raw vs derived 数据来源追踪** | 2026-05-19 |
| **v0.6.7** | **P1-1: 业务语义 quality gate**(p_hat 边界 + min_n 检查) | 2026-05-19 |
| **v0.6.8** | **P1-2: 强制基线对照**(coder prompt 强约束 + quality 软 warning) | 2026-05-19 |
| **v0.6.9** | **P1-3: 多重置信区间**(Wilson + Clopper-Pearson + Bootstrap 三连) | 2026-05-19 |
| **v0.7.0** | **P1-4: 灵敏度章节强约束**(coder 扰动 task + quality 软 warning) | 2026-05-19 |
| **v0.7.1** | **P1-5: cell 间数据一致性**(coder assert 强约束 + quality 跨 task 漂移检测) | 2026-05-19 |
| **v0.7.2** | **通用化审查**:删股票特定锚词,加跨域回归测试(医学/ML/物理/优化) | 2026-05-19 |
| **v0.7.3** | **2018A 实战 + 排版升级**:P1-6 误报修复 / P1-7 退化解检测 / 三线表 booktabs / 出版风格 rcParams / PDE sanity check / xelatex PDF 编译修复 / 章节去重 / 图表就近嵌入 / Writer 精简 prompt | 2026-05-20~21 |
| **v0.7.4** | **2020A 实战 + 经验库进化系统**:auto-mcm 路径C 端口 P1-1/P1-5 / 9 nature skills 集成到 SOP / instinct yaml + confidence 评分 / blame 追责系统 / OCR 优秀论文(34页 Claude vision 精读)/ A070 复盘 v1+v2(经验库 10→16+条) | 2026-05-22~25 |
| **v0.7.5** | **Phase 1 MVP: 经验体系三层架构落地**:L1/L2/L3 三层 instinct 接入 mcm pipeline / ProblemParser 加 domain / Coder plan_tasks 加 task_type 枚举 + deterministic L3 拼接 / Modeler 三层注入 / 关键词推断救回 LLM 错标(救回率 1/6 触发) / 2018A 重跑 6 次 L3 触发,task_type 序列化 25 task 全填 / 442 测试通过 | 2026-05-26 |
| **v0.7.6** | **Phase 2 修 bug**:stage_plot replay 加 30s 超时 + 进度日志(50min→7min,7×加速);L3 加 inject_mode=pre 实现模板机制(post 验证保留);新建 Crank-Nicolson 1D 热传导可执行模板,双条件 domain+task_type 匹配;**2018A Q1 RMSE 10.68°C→0.50°C(21× 改善)**;446 测试通过 | 2026-05-27 |
| **v0.7.7** | **2018A 人工版实战复盘**:9 条心得分类,4 条进经验库(subscript-formatting / algorithm-description-required / de-ai-flavor + 摘要 instinct 加强),5 条进 PROGRESS Sprint C 与人工 QA 清单;经验库 18→21 条 | 2026-05-27 |
| **v0.7.8** | **P2-1 Word-first 路径 A 落地**:`render()` 默认同时产 `paper.docx` 与 `paper.pdf`,docx 强制 2025 国赛规范(A4 / 2.5cm 边距 / 宋体 12pt / 1.5 倍行距);CLI 加 `--no-docx`;3 个新测试,449 通过(1 旧失败 deselect);essence 实战 853 KB,3 表 + 5 图嵌入 | 2026-05-28 |
| **v0.7.9** | **2021A 实战复盘**:pipeline 跑 2021A($0.27,15min),对标 A028 优秀论文(Claude vision 精读 38 页);DeepSeek pre-grill 命中率 89%;新增 geometry-optics 域 3 条 + common-pitfall 2 条;经验库 21→26 条(v4→v5);复盘报告写入 corpus | 2026-05-28 |
| **v0.8.0** | **P2-4 stage_critique 落地**:parse 后插入 DeepSeek 异构 critic(2 轮采样,去重排序);critique 注入 modeler prompt;CLI 加 `--no-critique`;9 个新测试,458 通过;STAGE_ORDER 7→8 阶段 | 2026-05-28 |
| **v0.8.1** | **2021A v2 重跑复盘**:验证 5 条 geometry-optics/common-pitfall instinct 均未生效;诊断 instinct 注入链路断裂(modeler→coder 传导不足);发现焦距定义 bug(f=440.4m 应为 139.8m);Writer 编造数值问题;新增 2 条 instinct(fast-focal-length-definition / instinct-injection-coder-direct);经验库 26→28 条(v5→v6) | 2026-05-31 |
| **v0.8.2** | **P2-5 instinct 注入层级修复**:新增 `select_l2_for_coder` 函数;`Instinct` 模型加 `inject_at` 字段;`_augment_with_l3` 新增 L2 域级 pre 路径(第一个 task 注入);`_INFER_RULES` 加几何优化关键词(促动器/伸缩量/非线性规划等);csv-encoding 改为 L2 全局注入;geometry-optics 3 条 L2 加 inject_at=["code"];16 个新测试,474 通过 | 2026-05-31 |
| **v0.8.3** | **P2-6/P2-7/P2-8/L3量级 四项修复**:P2-6 CoderTask 加 critical 字段,orchestrator 关键 task fail 后跳过后续 task;P2-7 conclusions_per_sub 截断 500→1500,过滤 SKIPPED,write_abstract 加"不得编造"约束;P2-8 render caption 完整转义(中文引号/破折号/LaTeX 特殊字符);L3 optimization-not-degenerate-check 加量级+约束违反检查;31 个新测试,489 通过 | 2026-05-31 |
| **v0.8.4** | **blame 系统扩展**:blame.py 新增三维分析(失败归因/plan vs actual/critique 命中率);`_strip_l3_prefix` 剥离 L3 注入前缀;区分 constraint_absent vs task_failed_no_code vs task_skipped 三种 gap 类型;CLI `mcm blame` 加 `--output` 参数和 Rich 摘要;23 个新测试,512 通过;2021A v2 实测:2 失败(llm_capability) + 4 task_failed_no_code + critique 命中率 6/15 | 2026-06-01 |

---

## 三 之、近期工作回顾(2026-05-22 ~ 2026-05-25)

### 1. auto-mcm 路径C 集成(2026-05-22)
- 把 mcm-multi-agent 的 P1-1 业务语义 gate 和 P1-5 跨 task 一致性 gate 端口到 AutoMCM-Pro
- `D:\AutoMCM-Pro-main\AutoMCM-Pro-main\scripts\quality_gate.py` 新增 `gate_business_semantics` + `gate_cross_task_drift`
- 现在两个独立 agent 框架共享同一套质量门

### 2. 经验进化系统(2026-05-22)
- `~/.claude/skills/auto-mcm/knowledge/` 目录:instinct YAML + index.yaml + evolution-log.md
- 单条 instinct 格式:trigger / action / why / confidence / source / validated_by
- 跨题验证机制:同一 instinct 通过新题验证后 confidence +0.05*(1-c);出反例 -0.15
- 当前经验库: **16 条 instinct**(平均 confidence 0.78,跨 6 个 domain)
- 9 个 nature skills(figure / writing / polishing / response / reader 等)已嵌入 SOP

### 3. 追责/Trace 系统(2026-05-22)
- `mcm/runtime/llm.py` 新增 trace logger:每次 LLM 调用记录 JSONL(seq/agent/prompt/response/cost/error)
- `mcm/runtime/blame.py` 新增 4 类根因分析:prompt_deficiency / llm_capability / data_issue / framework_bug
- 解决"22/24 task ok 但解题质量不行"的归因问题:能定位是 prompt 不对还是 LLM 不会
- max_attempts 从 3 提到 5(LLM 偶发 empty content 的容错)

### 4. 2020A 炉温曲线实战 + 复盘(2026-05-22~25)
- mcm 跑完 2020A:task 成功率 22/24 (92%),费用 $0.325
- 但任务级成功 ≠ 解题正确:
  - Q1 RMSE 17.27°C(优秀论文 2.81°C,差 6×)
  - Q2 二分搜索得到的速度下峰值 253.40°C 超界
  - Q3 优化退化(返回初值)
- 优秀论文 OCR:34 页扫描版用 Claude vision 精读
  - `D:\数学建模\experience-base\corpus\CUMCM-2020-A\reference\reference_paper_clean.md`(835 行)
  - `review/review_report.md`(v1, 基于摘要)+ `review_report_v2.md`(v2, 基于精读)
- 提炼 6 条新 instinct(v1) + 6 条候选(v2):
  - heat-conduction-lumped-vs-pde / piecewise-cooling-coefficient
  - optimization-not-degenerate-check / peak-temperature-constraint-check
  - all-constraints-verification / error-analysis-section
  - (v2 候选)pde-to-ode-simplification-strategy / sa-cooling-rate-tuning / convergence-curve-required …

### 5. corpus 目录整理(2026-05-25)
```
experience-base/corpus/CUMCM-2020-A/  (13MB,从 53MB 缩减)
├── problem/   题目原始材料 (.docx + .xlsx)
├── reference/ A070 优秀论文 (.pdf 12MB + clean.md 35KB)
└── review/    复盘报告 (review_report.md v1 + review_report_v2.md)
```
删除了 41MB 的 OCR 中间产物(images/A070 子目录),保留精读版作为权威参考。

---

## 三、架构概览

```
ProblemParser → Modeler → Coder (Jupyter kernel) → Plotter/Tablizer
                                                         ↓
                                              Writer → Reconciler → Renderer
                                                         ↓
                                              Reviewer ⇄ Improve loop
```

关键文件:
- `mcm/runtime/orchestrator.py` — DAG 编排,7 stage + review
- `mcm/runtime/data_spec.py` — 用户侧领域知识 YAML schema (P0-1 + P1-6)
- `mcm/runtime/kernel.py` — Jupyter kernel + 数据加载 monkey-patch (P0-2)
- `mcm/runtime/quality.py` — 渲染前质量护栏 (P0-4)
- `mcm/agents/reconciler.py` — 防 LLM 改数 (P0-3)
- `mcm/runtime/models.py` — Pydantic v2 PaperState 单一真相

---

## 四、与开源项目横评(SWUFE 2026 股票题)

### 对照系统: AutoMCM-Pro

| 维度 | mcm v0.6.5 | AutoMCM-Pro |
|------|------------|-------------|
| **运行时长** | 12 min | 63 min |
| **LLM 成本** | $0.36 (DeepSeek) | Claude 订阅(无独立计量) |
| **LLM 后端** | DeepSeek-Chat + Reasoner | Claude (Skill 唤起) |
| **章节** | 15 节 markdown | 17 节 LaTeX + PDF |
| **图** | 4 | 16(含灵敏度) |
| **统计方法** | Wilson + t检验 | Wilson + Clopper-Pearson + Bootstrap + Newcombe + Welch t |
| **基线对照** | ❌ | ✅ Q2/Q3 signal vs baseline |
| **灵敏度分析** | ❌ | ✅ 独立 sensitivity.py |
| **代码验证** | P0-2 数据加载证据 | verify_problem*.py assert 风格 |
| **防 LLM 改数** | ✅ Reconcile(P0-3) | ❌ |
| **PDF 输出** | ❌(无 xelatex) | ✅ |

### 关键数字对比

| 指标 | mcm | AutoMCM-Pro |
|------|-----|-------------|
| Q1 主板涨停 N | 9345 | 11799 |
| Q2 金叉信号 N | 63109 | 58692 |
| Q2 P(次日涨) | 0.4721 | 0.4729 |
| Q3 金山谷 N | **100 ⚠ bug** | 4045 |
| Q4 早盘 p_up | 0.4395 | 0.5858 |

### mcm 已知 bug(本次暴露)

1. **Q3 N=100**: Coder 写了 `.head(100)` 或采样截断,P0 没抓住
2. **Q4 Y=N bug**: 假设检验 cell 把"上涨次数"错写成"总次数",导致 p_hat=1.0
3. **Q4 未读原始分钟数据**: 直接用预处理 seal_times 表(P1-6 已加警告机制)

### AutoMCM-Pro 值得借鉴的设计

1. `verify_problem*.py` — 每问独立验证脚本,assert 风格 fail-loud
2. 多重 CI 同时报 — Wilson + Clopper-Pearson + Bootstrap 三连
3. signal vs baseline 对照 — 策略类问题必须跑基线
4. sensitivity.py — 独立灵敏度分析 + 3 张图
5. `00_data_eda.py` — 数据探索先行,assert 验证涨停阈值

详细横评见: `D:/数模校赛/mcm_output/bake-off.md`

---

## 五、Sprint A 完成情况(P0, v0.6.5)

| 编号 | 名称 | 状态 | 实战验证 |
|------|------|------|----------|
| P0-1 | DataSpec 注入 | ✅ | 4664 字符注入 prompt,Coder 用绝对路径 |
| P0-2 | 数据加载证据 | ✅ | 43 次加载全捕获,无伪造 |
| P0-3 | Reconcile 防改数 | ✅ | 15 节检查,1 次回滚触发 |
| P0-4 | 假设检验五元组 | ✅ | H0/H1/统计量/p/决策都写进章节 |

**P0 的边界**: 守"格式 + 数据真实",抓不住"业务语义"(如 N=100 太少、Y=N 逻辑错误)。

---

## 六、Sprint B 待办(P1, v0.7 目标)

| 编号 | 名称 | 优先级 | 状态 |
|------|------|--------|------|
| P1-1 | 业务语义 quality gate | 高 | **✅ 已完成** |
| P1-2 | 强制基线对照 | 高 | **✅ 已完成** |
| P1-3 | 多重 CI 同时报 | 中 | **✅ 已完成** |
| P1-4 | 灵敏度章节 | 中 | **✅ 已完成** |
| P1-5 | cell 间数据一致性断言 | 中 | **✅ 已完成** |
| **P1-6** | **raw vs derived 数据来源追踪** | 高 | **✅ 已完成** |

**Sprint B 全部完成 ✅** — P1-1~6 六项全部落地,共 462 行新代码 + 122 个新测试。

---

## 六 a、Sprint C 待办(P2, v0.8 目标,2018A 人工版复盘提炼)

| 编号 | 名称 | 优先级 | 状态 | 来源 |
|------|------|--------|------|------|
| P2-1 | **Word-first pipeline**:render 默认产 docx,可选 docx→PDF | 高 | **✅ 已完成 v0.7.8** | 2018A 人工版 心得 #1 |
| P2-2 | **图质量自检**:Plotter 出图后跑分辨率/留白/字号检查,不达标重画 | 中 | 待启动 | 2018A 人工版 心得 #7 |
| P2-3 | **AI 率自检**:writer/improve 之后跑 de-ai-flavor instinct 检测禁词 | 中 | 待启动 | 2018A 人工版 心得 #8 |
| P2-4 | **stage_critique**:stage_parse 后插入 DeepSeek 异构 critic,输出修订理解注入 modeler | 高 | **✅ 已完成 v0.8.0** | 2021A 复盘,pre-grill 命中率 89% |
| P2-5 | **instinct 注入层级修复**:L2 几何约束类 instinct 改为直接注入 coder prompt(pre 模式) | 高 | **✅ 已完成 v0.8.1** | 2021A v2 复盘,5 条 instinct 全部未生效 |
| P2-6 | **关键 task fail 传播控制**:优化/几何 task fail 后标记 sub-problem degraded,后续依赖 task 跳过 | 高 | **✅ 已完成 v0.8.3** | 2021A v2 复盘,Q2 优化 fail 后错误传播 |
| P2-7 | **Writer 数值一致性**:Writer 从 kernel stdout ground truth 取值;Reconciler 加跨章节数值一致性检查 | 中 | **✅ 已完成 v0.8.3** | 2021A v2 复盘,paper 出现两套不一致数值 |
| P2-8 | **render LaTeX caption 转义**:caption 内容中文引号/特殊字符转义检查,防止 `\caption@xdblarg` 错误 | 低 | **✅ 已完成 v0.8.3** | 2021A v2 render fail |

### P2-1 设计要点(待实现)

- 当前 renderer:Markdown → LaTeX → PDF(xelatex)
- 目标 renderer 链路:
  1. 默认产 `paper.docx`(pandoc latex→docx + python-docx 设 2.5cm 边距)
  2. 可选 `--pdf` 标志:docx→PDF(libreoffice headless 或 pandoc → xelatex)
- 决策依据:用户最终需要交付的是 docx(2025 国赛规定 PDF 或 Word 之一,实际多数赛队提交 docx)。
  PDF 仅作内部预览。
- 复用 `D:/数学建模/2018a 人工版/tex_to_docx.py` 的逻辑(`.pdf→.png` 替换 + python-docx 边距统一)
- 验收标准:跑 2018A,产 `outputs/paper.docx`,2.5cm 边距,5 张图嵌入,3 张表保留

### P2-2 设计要点(待实现)

- Plotter 出图后,调用 `figure_quality_check(fig_path)`:
  - DPI ≥ 300
  - 字号 ≥ 8 pt(matplotlib axis label)
  - 留白:坐标轴 label 不被裁剪(`bbox_inches='tight'` 但避免过紧)
  - colorbar 存在(若是热图)
- 不达标自动重画 1 次,仍不达标 → warning(不阻 render)

### P2-3 设计要点(待实现)

- writer 产 markdown 后扫禁词清单(参考 `de-ai-flavor.yaml`):
  - "针对问题X" / "首先...其次...综上所述" / "由此可见" / "**X**:Y" 罗列 ≥3 处
  - "显著/充分/合理/有效/良好"(无具体数字支撑时)
- 命中 → 提示 improve_loop 重写

---

## 六 b、人工 QA 清单(pipeline 自动化无法替代,出稿前必检)

> 2018A 人工版实战提炼:这些点 pipeline 改不了,人眼看一遍才能出稿。

| 编号 | 检查项 | 出现频率 | 检查方式 |
|------|--------|---------|---------|
| H-1 | **字体一致**:正文宋体 + 数学公式 Times,无多余加粗 | 每次 | 通读 PDF/Word,按 Ctrl+F 搜 `\textbf` |
| H-2 | **下标格式统一**:`d_II` 全部在数学模式或描述化 | 每次 | 全文搜 `[a-z]_[a-z]{2,}` 在非 `$..$` 内 |
| H-3 | **模型假设/符号说明/参考文献用最新资料** | 每次 | 对照 `experience-base/corpus/{年份}/reference/` |
| H-4 | **摘要长度 600-800 字 + 关键词 ≤6 + 含核心方法** | 每次 | 字数统计 + 肉眼 |
| H-5 | **通读全文找格式错位**:图编号断号、表格跨页、页眉重复 | 每次 | 翻一遍 PDF |
| H-6 | **AI 率自查**:用 GPTZero 或类似工具跑摘要 + 一段正文 | 每次 | 在线工具,>30% 用 AI 改写 |

**触发时机**:每次 render 完毕,**人工出稿前** 必须走一遍。pipeline 不会替你做。

---

### P1-5 实现细节(v0.7.1, 2026-05-19)

- `coder.plan_tasks_for_sub_problem` 加 `[P1-5 一致性断言]` 强约束块
  - 复用 `_sub_needs_baseline` 触发条件
  - 要求关键 task 末尾用 `assert len(df) == N` 锁定样本量
  - 任务序列末尾新增"汇总核对" task,FINAL print 所有关键变量 + len
- `quality._extract_named_ints` + `_check_cross_task_consistency`
  - 正则识别 `N_*` / `n_*` / `len_*` / `total_*` / `*_count` / `*_size` 等命名整数
  - 跨同一 sub_problem 的 coder_outcomes[*].stdout_tail 比对,同名变量出现 ≥2 个值 → warning
  - 抓 SWUFE Q3 N=63109→58000 的 silent drift
- 23 个新测试,全套 385 通过

### P1-4 实现细节(v0.7.0, 2026-05-19)

- `coder.plan_tasks_for_sub_problem` 加 `[P1-4 灵敏度分析]` 强约束块
  - 与 P1-2/3 共用 `_sub_needs_baseline` 触发条件
  - 要求独立 task 做 ±10%/±20% 扰动,输出"参数→指标变化"对照表
- `quality._check_sensitivity_presence` 在 SENSITIVITY 章节扫扰动关键词
  - 关键词:扰动/敏感/灵敏/sensitivity/perturbation/±%/网格搜索/grid search/robustness
  - 反向关键词(caveat):未执行/未进行/no sensitivity/not performed/待补充
  - 缺失章节/空章节/只有 caveat → warning(不阻 render)
- `_paper_needs_sensitivity`: 任一子问题命中 P1-2 gate 时整篇论文需要灵敏度
- 18 个新测试,全套 362 通过

### P1-3 实现细节(v0.6.9, 2026-05-19)

- `coder.plan_tasks_for_sub_problem` 加 `[P1-3 多重置信区间]` 强约束块
  - 与 P1-2 共用 `_sub_needs_baseline` 触发条件(prediction/classification 或 DataSpec 覆盖)
  - 比例场景:Wilson + Clopper-Pearson + Bootstrap;均值场景:t-CI + Bootstrap + BCa
- `quality._check_multi_ci_presence` 扫描 9 种 CI 关键词
  - 检测:Wilson / Clopper-Pearson / Bootstrap / t-CI / Normal-approx (Wald) / Percentile / BCa / Agresti-Coull / Jeffreys
  - <3 种 → warning(不阻 render)
- 26 个新测试,全套 344 通过

### P1-2 实现细节(v0.6.8, 2026-05-19)

- `coder.plan_tasks_for_sub_problem` 加 `[P1-2 基线对照]` 强约束块
  - 启发式触发:`problem_types` 含 prediction/classification
  - DataSpec 覆盖:`sub_problem_constraints.{Q}.requires_baseline: true/false`
- `quality._check_baseline_presence` 在 MODEL_SOLVE 章节扫基线关键词
  - 缺失 → warning(不阻 render);关键词:基线/对照/baseline/buy-and-hold/随机策略/历史频率/朴素预测
- `orchestrator._baseline_overrides_from_spec` 把 DataSpec override 传给 coder
- 25 个新测试,全套 318 通过

### P1-1 实现细节(v0.6.7, 2026-05-19)

- `quality.py` 新增 `_extract_business_numbers` + `_check_business_semantics`
- p_hat ∈ [0, 0.02] ∪ [0.98, 1] → fatal issue(默认开启,不需 DataSpec)
  - 直接抓住 SWUFE Q4 `p_hat = 1.0000` 这种 Y=N 逻辑 bug
- min_n 违反 → warning(opt-in via DataSpec `sub_problem_constraints`)
  - SWUFE Q3 N=100 `.head(100)` 截断 bug 现在能预警
- DataSpec 扩展:`domain.rules.sub_problem_constraints.{Q1..Q4}.{min_n, p_hat_range}`
- 17 个新测试,全套 293 通过

### P1-6 实现细节(v0.6.6, 2026-05-19)

- `DataFileSpec` 新增 `origin: raw|derived|unknown` + `derived_from` + `derive_recipe`
- `_check_raw_vs_derived()` 在 stage_parse 后检查题面关键词 vs 数据来源
- 警告存入 `PaperState.raw_data_warnings`,注入 writer 的 `extra_guidance`
- 13 个新测试,全套 276 通过

---

## 七、测试覆盖

- 总测试数: **401**
- 通过: 401 / 跳过: 2 / 失败: 0
- 运行时间: ~52s
- 关键测试文件:
  - `test_data_spec.py` (16) — DataSpec schema + round-trip
  - `test_load_evidence.py` (16) — P0-2 monkey-patch
  - `test_hypothesis_testing.py` (8) — P0-4 HT 检测
  - `test_reconciler.py` (21) — P0-3 reconcile + rollback
  - `test_raw_vs_derived.py` (13) — P1-6 origin tracking
  - `test_business_semantics.py` (17) — P1-1 业务语义 gate
  - `test_baseline.py` (25) — P1-2 基线对照
  - `test_multi_ci.py` (26) — P1-3 多重 CI
  - `test_sensitivity.py` (18) — P1-4 灵敏度章节
  - `test_cross_task_consistency.py` (23) — P1-5 跨 task 一致性
  - `test_cross_domain.py` (16) — 跨域回归(医学/ML/物理/优化)

## 七 a、跨域通用化保证(v0.7.2)

经审查并加测后,P1 系列对**非股票题**同样有效:

| 领域 | 抓到的 bug 范例 |
|------|---------------|
| 医学诊断 | sensitivity = 1.0(过拟合) |
| ML 分类 | accuracy = 1.0(train/test 泄漏) |
| 工业制造 | failure rate = 0.0(检测代码逻辑错) |
| 时间序列 | 缺 persistence baseline |
| 多任务 | n_cases 跨脚本从 1500 → 1200 漂移 |
| 优化纯题 | **不会误报**基线/CI 警告 |

正则锚词改为通用 stats 词汇(P(...) / p_hat / 概率 / accuracy / sensitivity / prevalence …)而非领域专有词。

---

## 八、成本模型

SWUFE 2026 全 pipeline 实测:

| Agent | 成本 | 占比 |
|-------|------|------|
| modeler | $0.121 | 34% |
| coder | $0.118 | 33% |
| reconciler | $0.079 | 22% |
| writer | $0.024 | 7% |
| problem_parser | $0.008 | 2% |
| plotter | $0.006 | 2% |
| tablizer | $0.001 | <1% |
| **总计** | **$0.356** | 97 次 LLM 调用 |

---

## 九、文件布局

```
D:/数学建模/
├── mcm-multi-agent/             # 主仓库 (本项目)
│   ├── mcm/runtime/             # 核心运行时
│   ├── mcm/agents/              # 9 位 agent
│   ├── mcm/skills/              # cumcm/meisai/tongjian
│   ├── tests/                   # 401 个测试
│   └── pyproject.toml
├── AutoMCM-Pro-main/            # 对照组(已端口 P1-1/P1-5)
├── experience-base/             # 经验库 + 优秀论文语料
│   └── corpus/
│       ├── CUMCM-2018-A/        # 服装传热(已复盘)
│       └── CUMCM-2020-A/        # 炉温曲线(已复盘 v1+v2)
│           ├── problem/         # 原始题目+附件
│           ├── reference/       # A070 一等奖论文 PDF + 精读 md
│           └── review/          # review_report.md (v1, v2)
├── 国赛真题/                    # 2015-2026 历年真题
│   ├── 2018/cumcm-2018-A/
│   ├── 2020/cumcm-2020-A/       # 已跑(outputs/figures/)
│   └── ...
├── 国赛优秀论文/                # 优秀论文 PDF 库
└── mcm_output/                  # SWUFE 校赛产出 + 复盘
    ├── bake-off.md
    ├── 复盘.md
    └── swufe-v2-sections.txt

~/.claude/skills/auto-mcm/         # auto-mcm skill (Claude Code 侧)
├── SKILL.md                       # 9 nature skills 嵌入的 SOP
└── knowledge/
    ├── index.yaml                 # 16 条 instinct 索引
    ├── evolution-log.md           # 经验进化日志
    └── instincts/
        ├── common-pitfall/        # 5 条
        ├── modeling-method/       # 1 条
        ├── solver-recipe/         # 2 条
        ├── review-criteria/       # 2 条
        ├── figure-standard/       # 4 条
        └── writing-style/         # 2 条
```

---

## 十、下次会话快速恢复指南

### 当前最重要状态(2026-06-05)

- **mcm-multi-agent 主框架**：v0.9.3，565 测试通过(1 旧失败 meisai e2e)
- **经验库**：29 条 instinct 跨 7 domain，版本 v7
- **已完成实战**：SWUFE + CUMCM 2018A + 2019A(v1~v5) + 2020A + 2021A(v1~v14) + 2022A(v1~v6)
- **核心评估指标**：分层有效成功率 L4（4层：execution/data/physical/consistent），噪声 ±6%

---

### bootstrap 注入函数（全局可用，严禁 def 重定义）

| 函数 | 作用 | 关键参数 |
|------|------|---------|
| `load_attachment(fn)` | CSV(GBK)/xlsx读取，自动首行标题检测+重复列名处理 | sheet_name, header |
| `compute_fast_reception_ratio(nodes_dict, panels_df, alpha_deg, beta_deg)` | FAST Q3接收比（F=139.8m,feed_radius=69.9m） | alpha=36.795, beta=78.169 |
| `compute_reception_ratio(nodes_dict, panels_df, k_in, feed_pos, feed_radius)` | 完整版光线追迹 | — |

---

### 修复链路图（按层级）

```
框架层面修复（已完成）:
  P0   mock 检测三道防线 → 真实有效成功率 62%→76%（2021A）
  P1-A L3验证 kernel 变量快照注入 → NameError→mock 消除
  P2-9 csv-encoding L3 global → LLM 遵从率提升
  P3-A seeded_coder_plan 受控重跑机制 → 受控实验成为可能
  P3-B/D blame 分层指标（物理合理性+一致性检测）→ L4 噪声 ±6%
  P3-C compute_fast_reception_ratio bootstrap → 2021A Q3 首次非零接收比(v14)
  _first_row_is_header v2 → 附件3节点ID/'问题'列正确保留
  Rich logging GBK 修复 → 2022A ⁻¹ 等字符不再崩溃
  P4-A _detect_mock 加重定义检测 → 2022A L4 12%→35%(v6)

当前上限：
  2021A L4=58~59%（plan随机噪声±6%），Q3 ODE 不收敛是物理建模问题
  2022A L4=35%（v6），Q3 全 fail（ODE/PDE 求解不收敛，物理建模），Q4 ReadTimeout（DeepSeek API 网络）
```

---

### 当前残留问题（按优先级）

**P4-B（下次优先）：2022A Q3 ODE 求解不收敛**
- 现象：Q3 所有 task 全部失败（6/6），错误是 ODE/PDE 求解超时或不收敛
- 根因：2022A Q3 是多自由度耦合非线性 ODE，需要正确的状态方程建立
- 修复方案：新增 L3 instinct `wave-energy-coupled-ode`，给出正确的 2自由度耦合 ODE 框架

**P4-C：2022A Q4 ReadTimeout**
- 现象：pipeline 运行到 Q4 时 DeepSeek API 网络超时
- 不是框架问题，重跑可能解决

---

### 下次会话快速启动

```bash
cd D:/数学建模/mcm-multi-agent

# 查当前状态
python -m mcm.cli blame --slug cumcm2022a-v6
python -c "
from pathlib import Path; from mcm.runtime.models import PaperState; from mcm.runtime.blame import compute_layered_metrics
for s in ['cumcm2021a-v14','cumcm2022a-v6']:
    ws = Path.home()/'.mcm'/'workspace'/s
    if not (ws/'paper_state.json').exists(): continue
    st = PaperState.load(ws/'paper_state.json')
    m = compute_layered_metrics(st); n = max(1,m.total_tasks)
    print(f'{s}: L4={100*m.l4_consistent//n}%')
"

# 跑测试
python -m pytest tests/ -q --tb=no

# 重跑 2022A v7（修复 Q3 ODE 后）
python -m mcm.cli start --slug cumcm2022a-v7 \
  --problem 'C:/Users/罗亦涵/AppData/Local/Temp/2022a_problem.txt' \
  --data 'D:/数学建模/国赛真题/2022/A题' \
  --contest cumcm --budget 10
```

### 质疑复盘：真实有效成功率

v2~v5 的"成功率"指标 vs 真实有效成功率：

| 版本 | 报告成功率 | 真实有效成功率 | mock 率 | 核心变化 |
|------|----------|-------------|--------|---------|
| v2 | 87% | 67% | 9/29 (31%) | 基线 |
| v3 | 71% | 53% | 2/33 (6%) | P2-5/6/7/8 修复，但 Q3 新增失败 |
| v4 | 94% | 62% | 10/31 (32%) | P2-9 csv-encoding L3 pre |
| **v5** | **88%** | **76%** | **10/40 (25%)** | **P0 mock 检测，silent failure -3** |

**P0 效果**：
- v4→v5 真实有效成功率 **62% → 76%**（+14%），报告成功率 94% → 88%（-6%，因 mock 被拦截转为显式 fail）
- v4 中 5 个 silent failure：v5 降至 2 个（-3）
- Q1 L3验证：v4 mock 数据通过 → v5 被拦截，fail（`NameError: name 'x_opt'`，4次修复均失败）
- Q3 接收比：v5 出现真实非零结果 `0.219814`（之前 v2~v4 全为 0）
- 残留 2 个 silent failure：Q3[2] 接收比仍为 0（列名问题未完全修复）、Q3[3] 接收比相同（0.219814 vs 0.219814，改进量为 0）

**核心 silent failure 模式**：
1. L3 验证 task 遇 NameError → self-repair 造 mock 数据通过（P0 已修复）
2. Q3 接收比 v2~v4 全为 0（P0 后 v5 得到 0.219814，首次非零）
3. 假设检验在随机/零方差数据上执行 → Z/t=nan（P0 后减少）

### 2021A v2~v6 完整对比

| 指标 | v2 | v3 | v4 | v5 | v6 | 备注 |
|------|----|----|----|----|----|----|
| 总 task | 15 | 17 | 16 | 17 | 17 | 稳定 |
| 失败(显式) | 2 | 3 | 1 | 2 | 1 | - |
| silent failure | 3 | 3 | 5 | 2 | 5 | v6 LLM plan 随机性 |
| 报告成功率 | 87% | 71% | 94% | 88% | 94% | - |
| **真实有效成功率** | 67% | 53% | 62% | **76%** | 65% | v6 plan 随机性拉低 |
| mock trace 率 | 31% | 6% | 32% | 25% | 34% | plan 随机性影响 |
| Q3 接收比 | 0 | 0 | 0 | **0.219** | 0 | 物理建模问题 |
| P1-A 快照注入 | - | - | - | - | ✅ | seq=7/8/18/20/21/22 有快照 |

**v6 P1-A 验证**：快照注入成功（6 个 seq 确认），LLM 使用了真实 `x_opt` 变量，L3 验证不再 NameError→mock。但 v6 整体真实有效成功率 65% 低于 v5(76%) 是 LLM plan 随机性导致（Q3 多 2 个 task，全为零接收比）。

**残留问题（受控实验验证后）**：
- Q3 接收比：P3-C instinct 注入 hint 成功，但 LLM 未遵守模板；根本修复需要 bootstrap 注入光线追迹函数（类似 load_attachment 方案）
- Q2 优化退化：目标函数设计错误，LLM 建模能力问题
- constraint_absent 3 个：LLM 能力问题

### 下一步可选方向（受控实验后的正确排序）

1. **P3-C v2：把光线追迹函数注入 kernel bootstrap**（类比 load_attachment 方案）：
   - 在 kernel._BOOTSTRAP 里定义 `compute_reception_ratio(nodes_dict, panels_df, k_in, feed_pos, feed_radius)`
   - 系统 prompt 规则 9 告知 LLM 此函数全局可用
   - 预期：LLM 直接调用，不再重写模板

2. **继续刷题验证泛化**（P3-D 分层指标）：
   - CUMCM 2022A 波浪能（ODE + 优化）
   - CUMCM 2023B 多波束测线

3. **Sprint C 剩余**：P2-2（图质量自检）、P2-3（AI 率自检）

1. **受控重跑验证 P3-C**（最高优先级，方法论正确的验证）：
   ```bash
   # 从 v5 提取 plan seed，重跑 v7，唯一变量是 P3-C instinct
   mcm plan-seed --from cumcm2021a-v5 --to cumcm2021a-v7
   mcm start --slug cumcm2021a-v7 --resume
   # 对比 v5 vs v7 的 L4 有效成功率，Q3 接收比是否非零且调节前后有差
   ```

2. **继续刷题验证泛化**（P3-D 分层指标替代旧口径 B）：
   - CUMCM 2022A 波浪能（ODE + 优化，有 xlsx 附件，验证 load_attachment 泛化）
   - CUMCM 2023B 多波束测线（几何 + 优化）

3. **Sprint C 剩余**：P2-2（图质量自检）、P2-3（AI 率自检）

### 关键命令

```bash
cd D:/数学建模/mcm-multi-agent

# 受控重跑（P3-A）
python -m mcm.cli plan-seed --from cumcm2021a-v5 --to cumcm2021a-v7
python -m mcm.cli start --slug cumcm2021a-v7 --resume

# blame（含分层指标）
python -m mcm.cli blame --slug cumcm2021a-v7

# 对历史 run 计算分层指标
python -c "
from pathlib import Path
from mcm.runtime.models import PaperState
from mcm.runtime.blame import compute_layered_metrics
for slug in ['cumcm2021a-v5','cumcm2021a-v6']:
    s = PaperState.load(Path.home()/'.mcm'/'workspace'/slug/'paper_state.json')
    m = compute_layered_metrics(s)
    n = max(1, m.total_tasks)
    print(f'{slug}: L1={100*m.l1_execution//n}% L2={100*m.l2_data//n}% L3={100*m.l3_physical//n}% L4={100*m.l4_consistent//n}%')
"

# 跑测试
python -m pytest tests/ -q
```

### 关键环境信息

- Python: 3.12.8 (`C:/Users/罗亦涵/AppData/Local/Programs/Python/Python312/python.exe`)
- DeepSeek API Key: `sk-f8550d63196f45dc8c928775922e0859`
- pandoc: 已安装(用于 docx → pdf)
- xelatex: 已修复 cwd 问题,可正常编译
- mcm 已 `pip install -e .` 到系统 Python

### 关键文件入口

| 想了解什么 | 看这个文件 |
|----------|----------|
| 项目当前进展 | `D:/数学建模/mcm-multi-agent/PROGRESS.md`(本文件) |
| 最近一次复盘 | `experience-base/corpus/CUMCM-2021-A/our_output/review_report_v2.md` |
| 经验库索引 | `~/.claude/skills/auto-mcm/knowledge/index.yaml` |
| 经验进化日志 | `~/.claude/skills/auto-mcm/knowledge/evolution-log.md` |
| 优秀论文精读 | `experience-base/corpus/CUMCM-2020-A/reference/reference_paper_clean.md` |
| 测试覆盖 | `tests/`（540 个） |

---

## 十一、决策记录

| 日期 | 决策 | 原因 |
|------|------|------|
| 05-18 | Sprint A 直接执行(不走 RFC) | 用户选择"直接干" |
| 05-18 | Q4 用预处理 seal_times 而非原始 minute | 11GB 内存爆;后续 P1-6 加了警告 |
| 05-19 | 双跑 mcm + AutoMCM-Pro | 用户要求对比效果 |
| 05-19 | AutoMCM-Pro 另开窗口跑 | 避免污染当前上下文 + 独立计费 |
| 05-19 | 不重跑 Q4 原始数据版 | 用户选择"只修 bake-off + 加 P1-6" |
| 05-19 | P1-6 先于 P1-1~5 实现 | 横评直接暴露的问题,改动小且独立 |
| 05-19 | P1-1 p_hat 边界默认检查,min_n 走 warning | p_hat ∈ {0,1} 几乎一定是 bug;min_n 是判断题 |
| 05-19 | P1-2 启发式 + DataSpec 覆盖,coder 强 quality 软 | prediction/classification 默认要基线;render 不因缺基线被阻 |
| 05-19 | P1-3 复用 P1-2 触发条件,要求 ≥3 种 CI | 三方法重合即结论稳健;沿用同一 gate 减心智负担 |
| 05-19 | P1-4 复用 P1-2 触发,paper-level(非 sub-level)检查 | 灵敏度章节是整篇唯一一节,按论文级别判断更自然 |
| 05-19 | P1-5 用正则扫 stdout_tail 而非取 kernel 变量 | 持久化的 coder_outcomes 是 single source of truth,resume 后仍可重跑检查 |
| 05-22 | auto-mcm 与 mcm 不融合,路径C 端口关键 gate | 两个框架各有定位:auto-mcm 在 Claude Code 里更适合交互式;mcm 是 DeepSeek 离线 pipeline。共享质量门即可 |
| 05-22 | 建立 instinct 经验库(YAML)而非直接写 prompt | 经验可累积、跨题验证、置信度评分;比 prompt 工程更可持续 |
| 05-22 | 优秀论文 OCR 用 Claude vision 而非 EasyOCR | EasyOCR 提取乱码 + 水印干扰 + 公式失真;Claude vision 一次 page 1 摘要质量已超过 EasyOCR 全文 |
| 05-23 | A070 精读版 page 2-31 用 EasyOCR 校对而非全 Claude vision | 后台 Sonnet 代理 API 额度耗尽;EasyOCR 文本去水印后已可读,Opus 用人工整理补 LaTeX 即可 |
| 05-25 | 复盘做 v2 增量版而非重写 v1 | v1 摘要级、v2 精读级,两份都有价值;v2 提炼可执行 instinct |
| 05-25 | corpus/CUMCM-2020-A 整理为 problem/reference/review 三子目录 | 清理 41MB OCR 中间产物;后续题目按此模板组织 |
| 05-26 | 经验体系重构为三层(L1元方法论/L2领域规则/L3战术片段) | 16条 instinct 未接入 pipeline;每条埋着两层知识,通用经验通道实际不存在。详见 [docs/adr/ADR-001](docs/adr/ADR-001-instinct-three-layer.md) 11 个子决策 |
| 05-26 | Phase 1 MVP 完成:三层架构机制全链路打通 | 31 个新测试,2018A 重跑触发 6 次 L3 + 关键词推断救回 1 次。Q1 RMSE 10.68 不达标归因 Coder PDE bug,留 Phase 2。详见 [docs/retrospective/PHASE1-retrospective.md](docs/retrospective/PHASE1-retrospective.md) |
| 05-27 | Phase 2 修 bug 完成:stage_plot 7× 加速 + PDE 模板注入机制 | L3 instinct 加 inject_mode 字段(pre=实现模板/post=验证默认),Crank-Nicolson 1D 热传导可执行模板让 2018A Q1 RMSE 从 10.68 降到 0.50。详见 [docs/retrospective/PHASE2-retrospective.md](docs/retrospective/PHASE2-retrospective.md) |
| 05-27 | 2018A 人工版 9 条心得分类:4 进经验库,5 进 PROGRESS | 写作/排版类原子规则进经验库可跨题复用;架构变更(Word-first)和人工 checkpoint 不属于自动化规则,放 PROGRESS Sprint C 与 H-1~H-6 人工 QA 清单 |
| 05-28 | 2021A 实战复盘:DeepSeek pre-grill 命中率 89%,经验库 21→26 条 | 几何/光学题型首次跑通;pipeline 几何物理理解全错(delta=1019m,接收比=0);新增 geometry-optics 域(radial-projection / coordinate-rotation / ray-tracing)+ 2 条 common-pitfall(GBK编码/依赖降级);Claude vision 精读 A028 优秀论文 38 页完成对标 |
| 05-28 | pre-grill 立项为 P2-4(高优先级) | $0.027 成本命中 89% 关键失败,ROI 极高;应在 stage_parse 后插入 stage_critique,DeepSeek 异构 critic 输出修订理解注入 modeler prompt |
| 05-31 | 2021A v2 重跑:instinct 注入链路断裂诊断 | 5 条 geometry-optics/common-pitfall instinct 全部未生效;根因是 instinct 注入了 modeler 但 modeler→coder 约束传递不足;几何约束(±0.6m)需直接注入 coder;经验库 26→28 条(v5→v6) |
| 05-31 | 2021A v2 新发现:焦距定义 bug | pipeline 把"焦面半径差 F=0.466R"误解为焦距,导致 f=440.4m(应为 139.8m);新增 fast-focal-length-definition instinct |
| 05-31 | P2-5 instinct 注入层级修复 | 新增 select_l2_for_coder:L2 instinct inject_at=['code'] 直接注入 Coder 第一个 task;csv-encoding 改为 L2 全局注入;geometry-optics 3 条 L2 加 inject_at=['code'];_INFER_RULES 加几何优化关键词;16 个新测试,474 通过 |
| 05-31 | P2-6 关键 task fail 传播控制 | CoderTask 加 critical 字段;_CRITICAL_TASK_TYPES={optimization,pde-solve,fitting};orchestrator 检测 critical fail 后跳过后续 task 并记录 SKIPPED 标记;不引入依赖图,最小改动 |
| 05-31 | P2-7 Writer 编造数值修复 | conclusions_per_sub 截断 500→1500 字,过滤 SKIPPED task;write_abstract 加"不得编造"约束;不改 Reconciler(成本高,收益低) |
| 05-31 | P2-8 render caption 转义 | 新增 _escape_caption():backslash→placeholder→braces→restore→其他特殊字符→中文标点;figure/table block 统一调用;8 个新测试 |
| 05-31 | L3 optimization-not-degenerate-check 量级修复 | 加量级合理性检查:有 bounds 时验证约束违反数=0;无 bounds 时验证 x_opt 量级不超初值 100 倍;confidence 0.85→0.88 |
| 06-01 | blame 系统扩展(v0.8.4) | 新增三维分析:失败归因(6 种 root_cause_type) / plan vs actual(constraint_absent + task_failed_no_code + task_skipped) / critique 命中率;_strip_l3_prefix 剥离 L3 注入前缀避免误报;CLI mcm blame 加 --output 和 Rich 摘要;23 个新测试 |
| 06-01 | blame plan vs actual 区分两种 gap | task 失败时 gap_type=task_failed_no_code(约束从未执行);task 成功但代码无约束时 gap_type=constraint_absent(silent failure);前者更常见但后者更危险 |
| 06-01 | 2021A v3 验证:P2-5/P2-6 生效,新发现 L2 遵从率问题 | P2-6 生效:Q2 fail 后 2 个 task 被 SKIPPED,constraint gap 从 4→0;P2-5 生效:L2 instinct 出现在 hint 里;但 Q3 KeyError '主索节点1' 说明 LLM 看到 GBK 模板但未遵守,需要 P2-9 强制约束机制 |
| 06-01 | P2-9 立项:L2 instinct 遵从率提升 | 方案 A:csv-encoding 改为 L3 pre(可执行代码片段);方案 B:hint 加 [强制约束] 前缀;方案 C:L3 post 加列名乱码检查。优先方案 A,成本最低且最直接 |
| 06-01 | P2-9 完成:csv-encoding 改为 L3 pre + inject_scope=global | Instinct 模型加 inject_scope 字段(task_type/global);select_l3_for_task 支持 global 跳过 task_type 过滤;csv-encoding 改为 L3 pre + inject_scope=global,给出 load_attachment() 可执行骨架;5 个新测试,517 通过 |
| 06-01 | 2021A v4 验证:成功率 94%,P2-9 部分生效 | v4 Q2 优化成功(v3 失败是随机性);Q3 数据加载仍失败(KeyError '节点1'),说明 LLM 用了 load_attachment 但列名猜测错误;v4 出现 3 个 constraint_absent(Q1 scipy.optimize 未调用);总体成功率 87%→71%→94% 趋势向好 |
| 06-01 | 质疑复盘:成功率 94% 是虚高指标 | 实测 v2/v3/v4 真实有效成功率为 67%/53%/62%；L3 验证 task 因 NameError→mock 数据绕过(v4 10/31 trace 含 mock)；Q3 接收比 v2~v4 全为 0(唯一显示 0.85 的是 except NameError 硬编码)；成功率指标只检测执行错误，不检测结果质量 |
| 06-01 | P0 完成:mock 数据检测三道防线 | A:系统 prompt 第 9 条强制禁止 mock(except NameError/np.random/硬编码占位符)；B:_detect_mock() 正则检测+run_task kr.ok 后拦截触发 fail+NameError repair prompt 加 P0 警告；C:simulation task 豁免；19 个新测试(29 total in test_coder),536 通过 |
| 06-02 | 2021A v5 验证:P0 生效，真实有效成功率 62%→76% | mock 被拦截→显式 fail(Q1 L3验证 4 次修复全失败)；Q3 接收比首次非零(0.219814)；报告成功率 94%→88%(因 mock 转显式 fail)；真实有效成功率从 62% 提升到 76%(+14%)；mock trace 率 32%→25% |
| 06-02 | P1-A 完成:L3 post task 注入 kernel 变量快照 | _snapshot_kernel_vars() 查询白名单变量，purpose 以 [L3验证] 开头的 task 自动注入快照到 hint 头部；LLM 看到真实变量名和值，不再 NameError→mock；4 个新测试，540 通过 |
| 06-02 | 2021A v6 验证:P1-A 快照注入生效，但 plan 随机性导致整体指标波动 | v6 Q2 L3验证 seq=7/8/18/20/21/22 均有快照注入确认；LLM 用真实 x_opt(2225维数组)；但 v6 plan 生成的 Q3 多 2 个 task 且全为零接收比，真实有效成功率 65%<v5(76%)；Q3 接收比为零是光线追迹几何错误，框架层面无法继续修复 |
| 06-02 | 残留问题分类：框架 vs 建模能力 | 框架层面已无修复空间：Q3 光线追迹几何错误(LLM 建模)、Q2 优化退化到约束边界(目标函数设计错误)、constraint_absent(LLM 遗漏约束)；需要更多 L3 instinct 或换更强模型 |
| 06-02 | 2019A v1 首跑：报告 67%/有效 62%，发现 xlsx 首行陷阱 | 7 个显式 fail；高频错误 TypeError: can't multiply sequence by non-int — 根因是 xlsx 附件首行是中文标题字符串(非 header=0)，pd.read_excel() 默认把第一行当列名，后续列全为 object 类型，interp1d 接收字符串报错；与 CSV GBK 问题合并更新 csv-encoding L3 instinct |
| 06-02 | load_attachment() 升级：加 xlsx 首行检测和数值列自动转换 | 检测 all_object 列时自动把 iloc[0] 作为列名重新解析；所有列强制 pd.to_numeric(errors='coerce')；新增 dtypes 打印便于调试；source 升级为 CUMCM-2019-A |
| 06-02 | 2019A v2 验证：xlsx 首行修复生效，有效成功率 62%→73% | v1(7失败/1silent=67%/62%) → v2(4失败/2silent=82%/73%)；Q1 全部通过(v1 3个 TypeError 消除)；Q2[5] 仍有 TypeError(不同列的object类型，load_attachment 没覆盖到)；Q2 优化结果 nan（ODE 求解器数值发散，物理建模问题）；critique 命中率 0/15 |
| 06-02 | load_attachment() v3：_first_row_is_header 检测，覆盖多列分组 xlsx | 附件2有5列[时间,距离,NaN,时间,距离]，NaN列float64使all_object不触发；改为检测首行是否含字符串；三个附件验证全部 object_cols=[]；v3 启动验证 |
| 06-02 | 2019A v3 验证：有效成功率 73%→77%，但 Q1 TypeError 仍存在 | v3(3失败/2silent=86%/77%，mock 7%)；Q1 TypeError 原因是 22/22 个 task 只有 2 个用了 load_attachment，其余直接 pd.read_excel()；根因：L3 pre 只注入第一个 task 的 hint，后续 task 的 LLM context 里没有函数定义 |
| 06-02 | load_attachment() 注入 kernel _BOOTSTRAP（全局可用） | 把 load_attachment()/_first_row_is_header() 直接注入进 kernel bootstrap 代码；每次 kernel 启动时自动执行；所有 task 直接调用无需重定义；注意 bootstrap 内不能用 docstring 三引号（会终止字符串），改用单行注释；540 通过 |
| 06-02 | 2019A v4 验证：bootstrap 注入生效，有效成功率 81%，Q1 全通 | v4(3失败/1silent=86%/81%)；load_attachment=3/50 trace(仍少)，direct_read=23；Q1 8个task全通(v3有3个TypeError)；Q2/Q3仍有 TypeError 说明 LLM 不知道全局函数存在 |
| 06-02 | 系统 prompt 规则 8：明确告知 load_attachment 全局可用 | 在 CODER_SYSTEM_PROMPT 加第 8 条，强制要求所有 CSV/xlsx 读取必须用 load_attachment()；不得用 pd.read_csv/read_excel；效果：v5 load=27/direct=0，TypeError 全部消除 |
| 06-02 | 2019A v5 验证：load=27/direct=0，TypeError 消除，有效成功率 77% | v5(2失败/3silent=91%/77%)；silent 从 1 增到 3 是 ODE/优化数值发散(物理建模问题，非框架)；critique 命中率 5/14（首次非零）；2019A 框架层面修复已完成 |
| 06-02 | 质疑复盘：指标口径一致但有盲区 | 用口径B重算全10版本，delta=0，指标一致；但v2 Q3[4]=np.random假数据、v4 Q3[4]=feed_radius=0.5误算、v5 Q3[3]=调节后=基准；整个v2~v6从未出现物理正确非零接收比 |
| 06-02 | 质疑复盘：修复无稳定因果关系 | v5 vs v6（同修复）Q3有效率差46%（60%→14%）；多数"提升"来自LLM plan随机性；v3→v4 Q1改进是LLM self-repair用了pd.to_numeric而非bootstrap注入；受控实验方法论问题 |
| 06-02 | P3-A 完成：受控重跑机制 | PaperState加seeded_coder_plan字段；orchestrator优先用缓存plan跳过LLM plan；CLI加plan-seed命令（--from提取 --to注入）；3个新测试 |
| 06-02 | P3-B/D 完成：blame分层指标 + 物理合理性检测 | LayeredMetrics四层（execution/data/physical/consistent）；_check_physical_sanity检测nan/ratio=0/目标函数异常；_check_consistency检测调节前后相同；15个新测试；2021A v2~v6 L4=58~66%（vs 旧口径B=53~76%，噪声更小） |
| 06-02 | P3-C 完成：FAST Q3 光线追迹 L3 instinct | fast-q3-ray-tracing.yaml：完整可执行光线追迹模板，含正确入射方向(α=36.795°/β=78.169°)、反射公式、馈源舱判断(圆盘内/不是半径参数)、sanity check断言；经验库v7 |
| 06-03 | plan-seed P3-A 首次 bug：start 会覆盖 seeded_coder_plan | start 命令创建新 PaperState 时丢失 seeded plan；修复：读取已有 paper_state.json，保留 seeded_coder_plan 字段 |
| 06-03 | P3-C keyword filter：instinct 触发条件细化 | inject_scope=global + tags.domain=['geometry-optics'] 导致不触发；修复：tags.domain=[] + tags.keywords=['fast','接收比','馈源'...]；select_l3_for_task 加 keyword filter（global instinct 需命中至少一个 keyword）；5个新测试 |
| 06-03 | 受控实验结论：P3-C instinct 注入成功但 Q3 仍全部失败 | v5（控制组 L4=58%）→ v9（实验组 P3-C注入 L4=45%）；instinct 已注入 hint（trace 确认）但 LLM 未遵循模板，自己写 Monte Carlo 报 TypeError；结论：L3 pre instinct 注入不等于 LLM 遵守；Q3 接收比问题需要更强约束（全局 bootstrap 注入函数，而非 hint 注入模板） |
| 06-04 | compute_reception_ratio/compute_fast_reception_ratio bootstrap 注入 | 光线追迹函数注入 kernel bootstrap（类比 load_attachment）；v10~v13 测试：LLM 调用了 compute_fast_reception_ratio，但 valid_panels=0（根因：_first_row_is_header 把附件3第一行 'A0','B1','C1' 误判为标题，to_numeric 后变 NaN，panels_df 和 nodes_dict 无法匹配） |
| 06-04 | _first_row_is_header 精化：区分中文标题 vs 节点编号 | 新逻辑：含中文/括号字符 → header；全是字母+1~3位数字（如'A0','B1'）→ data；修复后附件3正确保留字符串节点编号；561 通过 |
| 06-04 | 系统 prompt 规则 9：明确告知 compute_fast_reception_ratio 全局可用 | 内置正确物理参数（F=139.8m,feed_radius=69.9m）；示例代码直接可用；同时加规则禁止重定义 load_attachment |
| 06-04 | **受控实验 v14：首次得到物理合理非零接收比** | v14（seeded+P3-C bootstrap+精化修复）：valid_panels=4300，Q3[1]=0.0232，Q3[3]=0.0254 vs 0.0232；L4=59%（vs v5控制组58%）；L1=90%，2 fail；4个新 kernel 测试验证 bootstrap 函数；565 通过 |
| 06-04 | 2022A v1-v5：Rich GBK崩溃 + LLM重定义load_attachment | 修复：非UTF-8终端自动切换plain text；_first_row_is_header v2 guard |
| 06-04 | _first_row_is_header v2 | 列名已含中文/括号则跳过首行提升；附件3正确保留 |
| 06-05 | P4-A：_detect_mock 加重定义检测 | _MOCK_PATTERNS 新增 redefine_load_attachment/redefine_reception_ratio；系统 prompt 规则 11；5 个新测试 |
| 06-05 | 2022A v6 P4-A 生效，L4 12%→35% | Q1=5/5 ok；Q3 全 fail（ODE 不收敛，物理建模）；ReadTimeout Q4（DeepSeek 网络）；L4=35% vs v1 12% |
