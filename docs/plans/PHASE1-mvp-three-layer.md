# Phase 1 MVP: 经验体系三层架构落地

> 状态: In Progress | 创建: 2026-05-26 | 依据: [ADR-001](../adr/ADR-001-instinct-three-layer.md)

---

## 目标

把 ADR-001 的 11 个决策落地到代码,让 3 条核心 instinct 真正进入 mcm pipeline,**跑 2018A 验证 RMSE 17.27°C → 3-5°C**。

3 条核心 instinct(2020A 复盘最大收获):
- `heat-conduction-lumped-vs-pde` → 拆 L2 `heat-transfer-biot-judgement` + candidate L1 `simpler-model-first`
- `optimization-not-degenerate-check` → L3
- `pde-boundary-check` → L3

---

## 风险扫描

| 风险 | 等级 | 缓解 |
|------|------|------|
| schema 改造破坏 P1-1~6 现有 411 测试 | HIGH | 新字段 Optional + 默认值,不改现有读路径 |
| LLM 输出 `task_type` 不稳定 | MEDIUM | enum 校验,落 `other` 兜底,不命中即不拼接 |
| Modeler prompt 加塞 L1 后 token 超限 | LOW | promoted L1 ≤8 条 × ≤200 字,总 <1500 字 |
| 2018A 跑出来 RMSE 仍然差 | MEDIUM | dry-run 验证 prompt 渲染;不达标进 1.6 调试 |
| 旧 PaperState JSON 反序列化失败 | MEDIUM | 字段 Optional[str] = None |
| candidate L1 污染 Modeler 选型 | LOW | 文本前缀强制 `[实验中,谨慎参考]` |

---

## 阶段拆分

### Phase 1.0: Schema 改造与 3 条核心拆迁(2-3h)

**触点**: knowledge 目录,**不动 mcm 代码**

**步骤**:
1. 新建 `~/.claude/skills/auto-mcm/knowledge/schema.md`,定义 v3 字段:
   ```yaml
   layer: L1 | L2 | L3
   status: candidate | promoted | deprecated
   tags:
     domain: [str]               # L2 必填,L1/L3 可空
     trigger_task_type: [str]    # L3 必填
   ```
2. 拆迁 3 条:
   - 新建 `instincts/L1/simpler-model-first.yaml`(candidate, confidence=0.5)
   - 改 `heat-conduction-lumped-vs-pde` → L2,id 改为 `heat-transfer-biot-judgement`,加 `tags.domain: [heat-transfer, thermal-conduction, 传热]`
   - 改 `optimization-not-degenerate-check` → 加 `layer: L3, trigger_task_type: [optimization]`
   - 改 `pde-boundary-check` → 加 `layer: L3, trigger_task_type: [pde-solve, simulation]`
3. 更新 `index.yaml`(只这 3 条 + 1 条新 L1)

**验收**: pytest 仍 411 通过(零 mcm 代码变动)

---

### Phase 1.1: instinct 加载器 + 选择器(2h)

**触点**: `mcm/runtime/instincts.py`(新建)+ `tests/test_instincts.py`(新建)

**步骤**:
1. `load_instincts(knowledge_dir: Path) -> list[Instinct]`:扫所有 yaml + Pydantic v2 校验
2. `select_for_modeler(instincts, domain: str | None) -> dict`:
   返回 `{promoted_l1: [...], candidate_l1: [...], l2: [...]}`
   L2 严格 domain `in` 匹配
3. `select_l3_for_task(instincts, task_type: str) -> list[Instinct]`:严格 trigger_task_type 命中
4. 6 个新测试:
   - test_load_3_instincts_round_trip
   - test_select_modeler_promoted_always_in
   - test_select_modeler_candidate_only_cross_domain
   - test_select_l2_strict_domain_match
   - test_select_l3_by_task_type
   - test_deprecated_never_returned

**验收**: 411 + 6 = 417 全过

---

### Phase 1.2: ProblemParser domain 字段(1h)

**触点**:
- `mcm/runtime/models.py:37` 的 `SubProblem`
- `mcm/agents/problem_parser.py:122-144` 的 `decompose_subproblems`
- `tests/test_e2e.py` 现有 fixture

**步骤**:
1. `SubProblem` 加 `domain: str | None = None`
2. `decompose_subproblems` output_schema 加 `domain: 自由文本`
3. `parse_problem` 末尾构建 `SubProblem` 时填入
4. 1-2 测试

**验收**: 419 全过

---

### Phase 1.3: Coder task_type + L3 拼接(2h)

**触点**: `mcm/agents/coder.py:68-78` (CoderTask) + `coder.py:285-455` (plan_tasks_for_sub_problem) + `tests/test_coder.py`

**步骤**:
1. `CoderTask` 加 `task_type: str = "other"`
2. `plan_tasks_for_sub_problem` prompt 模板要求 LLM 为每个 task 输出 task_type 枚举
3. **deterministic 后处理**:遍历 out 列表,查 L3,命中则在该 task 后插入验证 task,`purpose=f"[L3验证] {l3.id}"`,`hint=l3.action`
4. enum 校验:不在白名单落 `other`
5. 4 测试:
   - test_plan_tasks_emits_task_type
   - test_l3_appended_after_optimization_task
   - test_l3_not_appended_when_no_match
   - test_unknown_task_type_falls_to_other

**验收**: 422 全过

---

### Phase 1.4: Modeler 三层注入(1.5h)

**触点**: `mcm/agents/modeler.py:29-36` + `mcm/runtime/orchestrator.py` stage_model

**步骤**:
1. orchestrator stage_model 启动前 `select_for_modeler(instincts, sub.domain)`
2. 渲染 markdown 块,通过 `extra_guidance` 或新参数注入
3. 块标题:
   - `## 通用建模原则(已验证)` ← promoted L1
   - `## 实验性原则(谨慎参考,正在验证中)` ← candidate L1
   - `## 本领域规则({domain})` ← L2
4. 2 测试:
   - test_modeler_receives_promoted_l1
   - test_modeler_receives_l2_only_for_matching_domain

**验收**: 424 全过

---

### Phase 1.5: 跑 2018A 验收(1h + ~15min 跑题)

**步骤**:
1. 备份 `outputs/cumcm2018a/`
2. 跑:
   ```bash
   cd D:/数学建模/mcm-multi-agent
   python -m mcm.cli start --slug cumcm2018a-v3layer \
     --problem "D:/数学建模/国赛真题/2018/cumcm-2018-A/2018A.txt" \
     --data "D:/数学建模/国赛真题/2018/cumcm-2018-A" \
     --contest cumcm --budget 5
   ```
3. 检查 `outputs/cumcm2018a-v3layer/`:
   - Q1 RMSE 是否 ≤ 5.0°C
   - Coder cells 含 `[L3验证]` 拼接
   - trace 文件含 "通用建模原则" 块

**验收门槛(三条全过才进 Phase 2)**:
- ✅ pytest ≥ 424 通过(test_meisai_e2e 仍红 OK,与本 MVP 无关)
- ✅ 机制可见:trace + Coder cells 都看得到注入痕迹
- ✅ 业务:Q1 RMSE ≤ 5.0°C

---

### Phase 1.6: 调试 buffer(可选 2h)

未达标常见原因 + 应对:
- LLM 看到 L1 但仍选错 → 收紧 simpler-model-first 措辞
- L3 拼接但跳过 assert → hint 写得更硬,直接给可执行模板
- task_type 都被分类为 `other` → plan_tasks prompt 加枚举举例

---

## 依赖图

```
1.0 Schema (knowledge yaml)
    ↓
1.1 加载器 + 选择器 (instincts.py)
    ↓
1.2 Parser domain 字段 ──┐
1.3 Coder task_type ─────┼─→ 1.4 Modeler 注入
                         ↓
                       1.5 跑 2018A
                         ↓
                       1.6 调试(按需)
```

---

## 复杂度估计

| 阶段 | 工时 | 测试新增 | 累计测试数 |
|------|------|---------|----------|
| 1.0 | 2-3h | 0 | 411 |
| 1.1 | 2h | 6 | 417 |
| 1.2 | 1h | 2 | 419 |
| 1.3 | 2h | 4 | 423 |
| 1.4 | 1.5h | 2 | 425 |
| 1.5 | 1h + 跑题 | 0 | 425 |
| 1.6 | 2h buffer | 按需 | - |

**总计**: 9-13h + ~15min 跑题 + ~$0.4 LLM

---

## 不在本 Phase 范围

- Phase 2(2021A FAST 跨域验证 candidate L1)
- Phase 3(迁剩 13 条 instinct)
- Reconciler ground-truth 校验
- Meisai 渲染 bug
- 复盘脚本三区块模板自动化
