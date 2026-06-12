# ADR-001: 经验体系三层架构与注入机制

> 日期: 2026-05-26 | 状态: **Implemented (Phase 1 + 2 shipped 2026-05-27)** | 决策者: 罗亦涵
> 来源: 2026-05-26 grill-me 会话(11 个决策)
> 实施: [Phase 1 plan](../plans/PHASE1-mvp-three-layer.md) | [Phase 1 复盘](../retrospective/PHASE1-retrospective.md) | [Phase 2 复盘](../retrospective/PHASE2-retrospective.md)

**Phase 2 (2026-05-27) 扩展**: L3 instinct 加 `inject_mode: pre | post` 字段。
pre 模式把可执行模板拼到原 task hint 头部(2018A Q1 RMSE 10.68→0.50,21× 改善)。
post 模式保留原行为(验证 task)。双条件匹配 tags.domain + tags.trigger_task_type。

---

## 背景

v0.7.4 经验库有 16 条 instinct(分散在 6 个 domain),但**没有任何一条接入 mcm pipeline**。
2020A 复盘暴露:`heat-conduction-lumped-vs-pde`(confidence 0.85)只是 YAML 文件,
跑 2020A 时 Modeler 仍然选错模型(lumped 而非 PDE,RMSE 差 6 倍)。

进一步审视发现:每条 instinct **埋着两层知识**:
- 领域具体层(只在原域用)
- 元方法论层(跨域通用,藏在 why 字段当注释)

复盘没有强制把元方法论刨出来,注入又把 instinct 锁死在原领域 ——
"通用经验"通道实际上不存在。

---

## 决策

### D1. 两阶段注入
instinct 同时注入 Modeler(影响模型选择)和 Coder(影响实现)。
模型选择错误在 Coder 阶段已经无法挽回。

### D2. 三层体系

| 层 | 定义 | 例子 | 注入策略 |
|----|------|------|---------|
| **L1 元方法论** | 跨所有领域有效的通用原则 | "复杂模型不一定 RMSE 更好,先跑最简" | promoted 常驻 Modeler 系统 prompt |
| **L2 领域规则** | 某 domain 内的具体规则 | "热传导算 Biot 数选模型" | domain 严格匹配才注入 |
| **L3 战术片段** | 绑定具体动作的硬验证 | "优化后 assert x_opt != x_init" | task_type 命中后 deterministic 拼接验证 task |

### D3. L1 提取:候选 + 晃升两阶段
复盘强制写 L1 候选(低门槛 confidence=0.5),跨题验证名中后晃升 promoted,
出反例降级。在创造与验证之间加一道门,避免 L2 换名冒充 L1。

新增 instinct YAML 字段:`status: candidate | promoted | deprecated`

### D4. L1 注入边界
- **promoted L1**: 全部入 Modeler 系统 prompt 头部(常驻)
- **candidate L1**: 仅在跨 domain 试跑时作为带醒目标记的实验提示入场
  - 标记格式: "正在验证中,请考虑是否适用"
- **deprecated**: 不进 prompt,保留在档案

### D5. candidate 跨题取证
candidate 跨题跑完后:
1. LLM judge 输出 `{verdict: applicable | na | counter, evidence: str, confidence: 0-1}`
2. 人复盘时只看:
   - `verdict=counter` 的(慎重)
   - `verdict=applicable` 且 `confidence>0.7` 的(准备晃升)
3. `na` 不计入跨题计数,`applicable` 计 +1

### D6. L2 匹配机制
- Parser 输出 `domain: str`(free-text,如 "heat-transfer")
- L2 instinct YAML: `tags.domain: ["heat-transfer", "thermal-conduction"]`(多别名兼容 LLM 表述漂移)
- 严格字符串 `in` 匹配,命中才注入
- **不要 keywords fallback** —— L2 定义上就是 domain-bound,跨域是 bug
- 跨域漂移由 L1 兜底("复杂模型不一定更准"在 Modeler 选择阶段起作用)

### D7. L3 触发机制
1. Coder `plan_tasks_for_sub_problem` 阶段,LLM 为每个 task 输出 `task_type` 枚举:
   `optimization | pde-solve | hypothesis-test | fitting | simulation | other`
2. L3 instinct YAML 加 `trigger_task_type: [...]`
3. plan_tasks 后有一道 deterministic 后处理:扫描 task_type → 查 L3 → 拼接验证 task 到序列末
4. 验证 task 的 prompt 直接从 L3.action 拷贝(如 assert 代码模板)

**不依赖** LLM 自觉(2020A 已证明 system prompt 反说指导无效)。
**不依赖** 正则扫源码(优化算法形式太多,扫不全)。

### D8. 迁移策略:MVP
**先迁 3 条核心**(2020A 复盘最大收获):
1. `heat-conduction-lumped-vs-pde` → 拆 L2 + candidate L1
2. `optimization-not-degenerate-check` → L3
3. `pde-boundary-check` → L3

**接 pipeline → 跑 2018A 验证 → 机制 work 后再迁剩下 13 条**。

不一次性手动迁 16 条(错误率高)。
不写脚本助手(才 16 条,过度工程)。
不建 v2 目录(双轨权威不清,丢失 confidence 历史)。

### D9. 复盘模板:三区块 + 反例区
```markdown
# 复盘报告: {题目名}

## 段一:本次具体错了什么 (L3)
对每个错误: 现象 + 根因 + 验证手段(可拷贝代码) + 触发条件(task_type)

## 段二:错背后是哪条领域规则 (L2)
对每条 L3: 反复出现的领域 + 对的做法 + 适用域

## 段三:这条领域规则反映的通用原则 (candidate L1)
对每条 L2: 去掉领域词后是否仍成立 + 反证场景

## 段四:反例区 (主动质疑)
扫描 index.yaml 中 status=promoted 的 L1,
逐条问: 本题是否出现了该 L1 预期以外的反例?
出现 → 说明现象 + 调整 L1 本身还是其适用边界
```
最后一步手工拼 YAML 写入 `instincts/{layer}/{id}.yaml`。

### D10. counter verdict 处理
**走现有 -0.15 连续减,阈值状态跳变**:
- confidence < 0.5 且 status=promoted → 降为 candidate
- confidence < 0.3 → deprecated
- 其他不动

零额外计数状态,与现有 evolution 机制无缝接上。

### D11. MVP 验证题:2018A 同 domain 复试
**不选** 2021A(没优秀论文参考,验收会变成占占判断)。
**不选** SWUFE(库里 instinct 多从 SWUFE 提炼,容易过拟合)。
**不选** 2018A+2021A 连跑(2018A 报错未修就进 2021A 问题堆叠)。

**验收标准**: 2018A 重跑 RMSE 从 17.27°C 降到优秀论文范围(3-5°C)。

---

## 迭代路径

- **Phase 1 (MVP)**: 改 schema → 迁 3 条 → 接 pipeline → 跑 2018A → RMSE 验收
- **Phase 2 (跨域扩验)**: 跑 2021A FAST 验证 candidate L1 跨题成立
- **Phase 3**: 迁剩 13 条 instinct

---

## 不在本 ADR 范围(独立分支处理)

- Reconciler ground-truth 校验(2020A RMSE 6× 暴露的 mcm 框架问题)
- Meisai pipeline 渲染 bug(test_meisai_e2e 失败)
- ProblemParser 增加 `domain: str` 字段(D6 前置依赖,实施 Phase 1 时一起改)

---

## 修订记录

| 日期 | 决策 | 原因 |
|------|------|------|
| 2026-05-26 | 11 个决策一次性通过 grill-me 11 轮 | 用户反驳"经验要通用"暴露了 keywords fallback 是 bug,促成三层重构 |
