"""Instinct 加载器与选择器(Phase 1 MVP, v3 三层架构)。

按 [ADR-001] 和 schema v3,经验库分为三层:
  - L1 元方法论:跨域通用原则。promoted 全入 Modeler;candidate 仅跨 domain 试跑入场。
  - L2 领域规则:domain-bound。Parser 输出的 sub.domain 严格匹配才注入。
  - L3 战术片段:绑定 task_type。Coder plan_tasks 后 deterministic 拼接验证 task。

实施位置:
  - knowledge_dir 默认: ~/.claude/skills/auto-mcm/knowledge/instincts/
  - 加载器扫所有 *.yaml,Pydantic 校验,跳过 v2 旧条目(无 layer 字段)
  - 选择器纯函数,无 IO
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


# Coder task_type 枚举 — 与 D7 决策一致,L3 trigger_task_type 必须在此白名单内
TASK_TYPES = {
    "optimization",
    "pde-solve",
    "hypothesis-test",
    "fitting",
    "simulation",
    "other",
}


class InstinctTags(BaseModel):
    """v3 tags 结构。"""
    model_config = ConfigDict(frozen=True)

    domain: list[str] = Field(default_factory=list)
    trigger_task_type: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class Instinct(BaseModel):
    """一条 v3 instinct。v2 旧条目(无 layer)在 load_instincts 阶段跳过。"""
    model_config = ConfigDict(frozen=True)

    id: str
    domain: str                                   # 历史目录字段,保留
    layer: Literal["L1", "L2", "L3"]
    status: Literal["candidate", "promoted", "deprecated"]
    inject_mode: Literal["pre", "post"] = "post"  # v3.1 (Phase 2.2): L3 pre=实现模板 / post=验证(默认)
    inject_scope: Literal["task_type", "global"] = "task_type"  # P2-9: global=不走 task_type 过滤,注入所有 task
    trigger: str = ""
    action: str = ""
    why: str = ""
    confidence: float = 0.5
    source: str = ""
    validated_by: list[str] = Field(default_factory=list)
    counter_examples: list[str] = Field(default_factory=list)
    tags: InstinctTags = Field(default_factory=InstinctTags)
    inject_at: list[str] = Field(default_factory=list)  # P2-5: 注入阶段白名单(model/code/write/render/plot)


def _default_knowledge_dir() -> Path:
    return Path.home() / ".claude" / "skills" / "auto-mcm" / "knowledge" / "instincts"


def load_instincts(knowledge_dir: Path | str | None = None) -> list[Instinct]:
    """扫 knowledge_dir 下所有 *.yaml,返回 v3 instinct 列表。

    v2 旧条目(无 layer 字段)被跳过 — 它们仍存在于磁盘,但不参与三层注入。
    YAML 解析错误 fail-loud(raise),让用户知道经验库被污染。
    """
    if knowledge_dir is None:
        knowledge_dir = _default_knowledge_dir()
    knowledge_dir = Path(knowledge_dir)
    if not knowledge_dir.exists():
        return []

    out: list[Instinct] = []
    for yaml_path in sorted(knowledge_dir.rglob("*.yaml")):
        text = yaml_path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            continue
        if "layer" not in data:
            continue                              # v2 旧条目,跳过
        out.append(Instinct.model_validate(data))
    return out


def select_for_modeler(
    instincts: list[Instinct],
    domain: str | None,
    *,
    source_for_cross_domain: str | None = None,
) -> dict[str, list[Instinct]]:
    """挑 Modeler 该看到的 instinct。

    返回三组:
      - promoted_l1: 所有 L1 status=promoted 的常驻原则
      - candidate_l1: L1 status=candidate 且当前 domain ≠ instinct.source 推出的 domain
                      (跨 domain 试跑;source_for_cross_domain 给出本题 source slug,
                      与 instinct.source 不同就算跨)
      - l2: layer=L2 且 tags.domain 严格命中当前 domain

    deprecated 永不返回。
    """
    promoted_l1: list[Instinct] = []
    candidate_l1: list[Instinct] = []
    l2: list[Instinct] = []

    for inst in instincts:
        if inst.status == "deprecated":
            continue

        if inst.layer == "L1" and inst.status == "promoted":
            promoted_l1.append(inst)
            continue

        if inst.layer == "L1" and inst.status == "candidate":
            # 跨 domain 试跑判定:本题 source ≠ instinct 原 source 视为跨
            # 若调用方没给 source_for_cross_domain,默认认为是跨(保守入场)
            if source_for_cross_domain is None or source_for_cross_domain != inst.source:
                candidate_l1.append(inst)
            continue

        if inst.layer == "L2" and inst.status in ("promoted", "candidate"):
            if domain and domain in inst.tags.domain:
                l2.append(inst)
            continue

    return {
        "promoted_l1": promoted_l1,
        "candidate_l1": candidate_l1,
        "l2": l2,
    }


def select_l3_for_task(
    instincts: list[Instinct],
    task_type: str,
    *,
    purpose: str = "",
    hint: str = "",
    domain: str | None = None,
) -> list[Instinct]:
    """按 task_type 严格命中 L3 instinct。

    task_type 不在白名单或为 "other" 时,尝试从 purpose+hint 关键词推断
    真实 task_type(Phase 1.6b 护栏)。推断后仍为 "other" 则返回空列表。

    domain 参数 (Phase 2.2): 当 instinct.tags.domain 非空时,必须命中 sub.domain 才返回。
    domain=None 或 instinct.tags.domain=[] 时不参与 domain 过滤(向后兼容)。

    inject_scope 参数 (P2-9): inject_scope=global 的 instinct 不走 task_type 过滤,
    直接注入到所有 task(用于 csv-encoding 等全局 pre 模板)。
    """
    effective_type = task_type
    if effective_type not in TASK_TYPES or effective_type == "other":
        effective_type = _infer_task_type(purpose, hint)
    if effective_type == "other":
        # P2-9: inject_scope=global 的 instinct 不受 task_type=other 限制
        pass
    else:
        # 正常 task_type 匹配逻辑保持不变
        pass

    out: list[Instinct] = []
    for inst in instincts:
        if inst.layer != "L3":
            continue
        if inst.status != "promoted":
            continue
        # P2-9: inject_scope=global 跳过 task_type 过滤
        if inst.inject_scope == "global":
            # domain 过滤仍然生效
            if inst.tags.domain and (domain is None or domain not in inst.tags.domain):
                continue
            # P3-C: tags.keywords 过滤 — 若声明了 keywords，则 purpose+hint 必须命中至少一个
            if inst.tags.keywords:
                text = (purpose + " " + hint).lower()
                if not any(kw.lower() in text for kw in inst.tags.keywords):
                    continue
            out.append(inst)
            continue
        # 正常 task_type 匹配
        if effective_type == "other":
            continue
        if effective_type not in inst.tags.trigger_task_type:
            continue
        # Phase 2.2 双条件:若 L3 声明了 tags.domain,则必须命中
        if inst.tags.domain and (domain is None or domain not in inst.tags.domain):
            continue
        out.append(inst)
    return out


# Phase 1.6b: deterministic keyword inference for task_type.
# When LLM labels a task as "other" but the purpose/hint clearly mentions
# PDE/optimization keywords, we upgrade the type so L3 can fire.
_INFER_RULES: list[tuple[str, list[str]]] = [
    ("pde-solve", [
        "pde", "有限差分", "有限元", "crank-nicolson", "crank_nicolson",
        "solve_ivp", "odeint", "fdm", "fem", "热传导方程", "扩散方程",
        "温度分布", "温度场", "边界条件", "初边值", "偏微分",
    ]),
    ("simulation", [
        "ode", "常微分", "monte carlo", "蒙特卡洛", "仿真",
        "euler法", "runge-kutta", "rk4",
    ]),
    ("optimization", [
        "优化", "最优", "minimize", "maximize", "scipy.optimize",
        "differential_evolution", "遗传算法", "模拟退火",
        "粒子群", "ga", "sa", "pso", "二分搜索", "bisect",
        "线搜索", "网格搜索", "cvxpy", "pulp", "linprog",
        # P2-5: 几何/反射面优化关键词
        "促动器", "伸缩量", "节点位移", "反射面调节", "抛物面拟合",
        "最小化", "最优化", "非线性规划", "sqp", "slsqp",
        "节点到", "距离平方和", "节点坐标优化", "径向",
    ]),
    ("hypothesis-test", [
        "假设检验", "p-value", "p_value", "binomtest", "ttest",
        "chi2", "显著性", "置信区间", "hypothesis",
    ]),
    ("fitting", [
        "拟合", "回归", "curve_fit", "polyfit", "leastsq",
        "最小二乘", "标定", "calibrat",
    ]),
]


def _infer_task_type(purpose: str, hint: str) -> str:
    """从 purpose+hint 文本推断 task_type。命中第一条规则即返回。"""
    text = (purpose + " " + hint).lower()
    for task_type, keywords in _INFER_RULES:
        for kw in keywords:
            if kw in text:
                return task_type
    return "other"


def select_l2_for_coder(
    instincts: list[Instinct],
    domain: str | None,
) -> list[Instinct]:
    """选出 inject_at 包含 'code' 的 L2 instinct,用于 Coder 域级 pre 注入。(P2-5)

    与 L3 pre 不同:L2 coder instinct 注入到 sub-problem 的第一个 task 的 hint 头部,
    不按 task_type 过滤,只按 domain 过滤。

    domain=None 时:返回 tags.domain=[] 的全局 L2 instinct(无 domain 约束,全局注入)。
    domain 非空时:返回 tags.domain=[] 的全局 instinct + tags.domain 命中 domain 的 instinct。
    """
    out: list[Instinct] = []
    for inst in instincts:
        if inst.layer != "L2":
            continue
        if inst.status not in ("promoted", "candidate"):
            continue
        if "code" not in inst.inject_at:
            continue
        # domain 过滤:tags.domain=[] 视为全局(不限 domain),否则必须命中
        if inst.tags.domain and (domain is None or domain not in inst.tags.domain):
            continue
        out.append(inst)
    return out


def render_for_modeler_prompt(
    promoted_l1: list[Instinct],
    candidate_l1: list[Instinct],
    l2: list[Instinct],
    *,
    domain: str | None = None,
) -> str:
    """把选出的 instinct 渲染成 markdown 块,准备拼到 Modeler prompt 末尾。

    三块标题与 D4 决策一致。空块自动跳过,避免 prompt 出现空标题。
    """
    parts: list[str] = []

    if promoted_l1:
        parts.append("## 通用建模原则(已验证)")
        for inst in promoted_l1:
            parts.append(f"- **{inst.id}** ({inst.confidence:.2f}): {inst.trigger}")
            parts.append(f"  - 操作: {inst.action.strip()}")
        parts.append("")

    if candidate_l1:
        parts.append("## 实验性原则(谨慎参考,正在验证中)")
        for inst in candidate_l1:
            parts.append(f"- **[实验中,谨慎参考] {inst.id}** ({inst.confidence:.2f}): {inst.trigger}")
            parts.append(f"  - 操作: {inst.action.strip()}")
        parts.append("")

    if l2:
        parts.append(f"## 本领域规则({domain or '通用'})")
        for inst in l2:
            parts.append(f"- **{inst.id}** ({inst.confidence:.2f}): {inst.trigger}")
            parts.append(f"  - 操作: {inst.action.strip()}")
        parts.append("")

    return "\n".join(parts).strip()
