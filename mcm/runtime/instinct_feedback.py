"""Instinct feedback loop — automatically collect run signals and write back to YAML.

问题背景（第二次质疑）：
  经验库的 confidence / validated_by / counter_examples / status 全靠手动维护。
  每次跑完 pipeline 的成败信号没有自动流回 YAML。
  candidate 晋升没有机器可检验的条件。

本模块提供闭合的自动反馈回路：

  collect_run_signals(state, contest_slug)
    → 从 coder_outcomes 提取每条被注入 instinct 的成败信号

  apply_signals_to_yaml(signals, knowledge_dir)
    → 用 ruamel.yaml 写回 YAML 文件，保留注释，更新：
        confidence（Bayesian 衰减）
        validated_by（追加，不重复）
        counter_examples（task_fail/l3_fail 时追加）
        status（candidate→promoted / promoted→deprecated）

信号来源（自动可采集）：
  - [L3验证] 前缀的 task success/fail   → 验证代码跑通/跑不通
  - structured_metrics 无/有物理报警     → 数值合理性
  - task_fail + l3_fail                  → counter_example

不可自动采集（诚实说）：
  - writing-style 类 instinct（注入 Writer，无 kernel 结果）
  - LLM 是否真正遵从了 instinct action（只能测 task 成败，不能测 LLM 行为）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .models import PaperState

log = logging.getLogger("mcm.instinct_feedback")

# L3验证 task 的 purpose 前缀（在 coder._augment_with_l3 里写死的格式）
_L3_VERIFY_PREFIX = "[L3验证]"

# confidence 更新参数
_CONF_REWARD = 0.05   # 正向信号：+0.05 * (1 - current)，上界收敛
_CONF_PENALTY = 0.15  # 负向信号：-0.15，快速惩罚
_CONF_FLOOR = 0.10    # 最低不删除，但接近废弃

# 晋升条件（candidate → promoted）
_PROMOTE_MIN_VALIDATED = 2      # 至少跨 2 题验证
_PROMOTE_MIN_CONFIDENCE = 0.75  # 且 confidence ≥ 0.75
_PROMOTE_MAX_COUNTERS = 0       # 且无反例

# 降级条件（promoted → deprecated）
_DEPRECATE_MAX_CONFIDENCE = 0.50   # confidence < 0.5
_DEPRECATE_MIN_COUNTERS = 2        # 或 counter_examples ≥ 2


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class InstinctSignal:
    """一条从 run 里采集到的 instinct 信号。"""
    instinct_id: str
    contest_slug: str           # e.g. "CUMCM-2021-A"
    signal_type: str            # "task_success" | "task_fail" | "l3_pass" | "l3_fail"
    task_purpose: str           # 哪个 task 触发了这条 instinct
    sub_problem_id: str


@dataclass
class FeedbackResult:
    """apply_signals_to_yaml 的写回结果摘要。"""
    instinct_id: str
    yaml_path: str
    old_confidence: float
    new_confidence: float
    old_status: str
    new_status: str
    validated_by_added: bool
    counter_added: bool
    signals_applied: list[str] = field(default_factory=list)

    def changed(self) -> bool:
        return (
            abs(self.new_confidence - self.old_confidence) > 1e-6
            or self.old_status != self.new_status
            or self.validated_by_added
            or self.counter_added
        )

    def summary_line(self) -> str:
        parts = []
        if abs(self.new_confidence - self.old_confidence) > 1e-6:
            parts.append(f"conf {self.old_confidence:.2f}→{self.new_confidence:.2f}")
        if self.old_status != self.new_status:
            parts.append(f"status {self.old_status}→{self.new_status}")
        if self.validated_by_added:
            parts.append(f"validated_by +{self.contest_slug if hasattr(self, 'contest_slug') else '?'}")
        if self.counter_added:
            parts.append(f"counter_examples +{self.contest_slug if hasattr(self, 'contest_slug') else '?'}")
        if not parts:
            return "no change"
        return " | ".join(parts)

    @property
    def contest_slug(self) -> str:
        return self.signals_applied[0].split(":")[0] if self.signals_applied else ""


# ---------------------------------------------------------------------------
# Signal collection
# ---------------------------------------------------------------------------

def collect_run_signals(
    state: "PaperState",
    contest_slug: str,
    *,
    knowledge_dir: Path | str | None = None,
) -> list[InstinctSignal]:
    """从 state.coder_outcomes 里提取每条被注入的 instinct 的成败信号。

    匹配规则：
      purpose 以 "[L3验证] {instinct_id}:" 开头的 task → 该 instinct 被注入并执行了
      success=True                     → task_success 信号
      success=False                    → task_fail 信号
      structured_metrics 无物理报警     → l3_pass 信号（在 task_success 基础上）
      structured_metrics 有物理报警     → l3_fail 信号
    """
    from .blame import _check_physical_sanity_structured

    signals: list[InstinctSignal] = []

    for sub_id, outcomes in state.coder_outcomes.items():
        for o in outcomes:
            purpose: str = o.get("task_purpose", "")
            if not purpose.startswith(_L3_VERIFY_PREFIX):
                continue

            # 解析 instinct_id：格式 "[L3验证] {id}: {trigger_text}"
            after_prefix = purpose[len(_L3_VERIFY_PREFIX):].strip()
            instinct_id = after_prefix.split(":")[0].strip()
            if not instinct_id:
                continue

            success: bool = o.get("success", False)
            task_type: str = o.get("task_type", "other")
            sm: dict | None = o.get("structured_metrics")

            # 基础信号：task 执行是否成功
            sig_type = "task_success" if success else "task_fail"
            signals.append(InstinctSignal(
                instinct_id=instinct_id,
                contest_slug=contest_slug,
                signal_type=sig_type,
                task_purpose=purpose,
                sub_problem_id=sub_id,
            ))

            # 结构化检测信号（只在 task_success 时有意义）
            if success and sm is not None and sm and not sm.get("_error"):
                phys_issues = _check_physical_sanity_structured(sm, task_type)
                l3_sig = "l3_fail" if phys_issues else "l3_pass"
                signals.append(InstinctSignal(
                    instinct_id=instinct_id,
                    contest_slug=contest_slug,
                    signal_type=l3_sig,
                    task_purpose=purpose,
                    sub_problem_id=sub_id,
                ))

    return signals


# ---------------------------------------------------------------------------
# YAML write-back
# ---------------------------------------------------------------------------

def _load_yaml_roundtrip(yaml_path: Path) -> tuple[Any, Any]:
    """用 ruamel.yaml 加载，保留注释。返回 (yaml_instance, data)。"""
    from ruamel.yaml import YAML
    y = YAML()
    y.preserve_quotes = True
    y.width = 4096          # 避免自动换行破坏多行字符串
    data = y.load(yaml_path.read_text(encoding="utf-8"))
    return y, data


def _save_yaml_roundtrip(y: Any, data: Any, yaml_path: Path) -> None:
    import io
    buf = io.StringIO()
    y.dump(data, buf)
    yaml_path.write_text(buf.getvalue(), encoding="utf-8")


def apply_signals_to_yaml(
    signals: list[InstinctSignal],
    knowledge_dir: Path | str | None = None,
) -> list[FeedbackResult]:
    """把信号写回 YAML 文件，返回每条 instinct 的变更摘要。

    写回规则：
      confidence：正向 +0.05*(1-c)，负向 -0.15，上界 1.0，下界 0.10
      validated_by：task_success 或 l3_pass 时追加 contest_slug（不重复）
      counter_examples：task_fail 或 l3_fail 时追加 contest_slug（不重复）
      status：candidate→promoted 当 len(validated_by)≥2 且 conf≥0.75 且无反例
              promoted→deprecated 当 conf<0.50 或 counter_examples≥2

    YAML 格式：用 ruamel.yaml 保留注释，不破坏 action 里的代码缩进。
    """
    if knowledge_dir is None:
        knowledge_dir = Path.home() / ".claude" / "skills" / "auto-mcm" / "knowledge" / "instincts"
    knowledge_dir = Path(knowledge_dir)

    # 按 instinct_id 聚合信号
    by_id: dict[str, list[InstinctSignal]] = {}
    for sig in signals:
        by_id.setdefault(sig.instinct_id, []).append(sig)

    # 建立 id → yaml_path 映射
    id_to_path: dict[str, Path] = {}
    for yaml_path in knowledge_dir.rglob("*.yaml"):
        try:
            import yaml as _yaml
            data = _yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "id" in data and "layer" in data:
                id_to_path[data["id"]] = yaml_path
        except Exception:
            continue

    results: list[FeedbackResult] = []

    for instinct_id, sigs in by_id.items():
        yaml_path = id_to_path.get(instinct_id)
        if yaml_path is None:
            log.warning("instinct_feedback: id=%r not found in knowledge_dir", instinct_id)
            continue

        try:
            y, data = _load_yaml_roundtrip(yaml_path)
        except Exception as e:
            log.warning("instinct_feedback: failed to load %s: %s", yaml_path, e)
            continue

        old_conf = float(data.get("confidence", 0.5))
        old_status = str(data.get("status", "candidate"))
        old_validated = list(data.get("validated_by") or [])
        old_counters = list(data.get("counter_examples") or [])

        new_conf = old_conf
        new_validated = list(old_validated)
        new_counters = list(old_counters)
        applied: list[str] = []

        contest_slug = sigs[0].contest_slug  # 同一 run 里所有信号 slug 相同

        for sig in sigs:
            if sig.signal_type in ("task_success", "l3_pass"):
                new_conf = new_conf + _CONF_REWARD * (1.0 - new_conf)
                new_conf = min(new_conf, 1.0)
                if contest_slug not in new_validated:
                    new_validated.append(contest_slug)
                applied.append(f"{contest_slug}:{sig.signal_type}:+reward")

            elif sig.signal_type in ("task_fail", "l3_fail"):
                new_conf = max(new_conf - _CONF_PENALTY, _CONF_FLOOR)
                if contest_slug not in new_counters:
                    new_counters.append(contest_slug)
                applied.append(f"{contest_slug}:{sig.signal_type}:-penalty")

        # 去重（多个同类信号对同一 slug 只算一次）
        # confidence 已经逐信号累计，不需要去重；只需保证列表无重复
        new_validated = _dedup_list(new_validated)
        new_counters  = _dedup_list(new_counters)

        # 状态晋升/降级
        new_status = old_status
        if old_status == "candidate":
            if (len(new_validated) >= _PROMOTE_MIN_VALIDATED
                    and new_conf >= _PROMOTE_MIN_CONFIDENCE
                    and len(new_counters) <= _PROMOTE_MAX_COUNTERS):
                new_status = "promoted"
        elif old_status == "promoted":
            if (new_conf < _DEPRECATE_MAX_CONFIDENCE
                    or len(new_counters) >= _DEPRECATE_MIN_COUNTERS):
                new_status = "deprecated"

        # 写回（只在有变化时写文件）
        result = FeedbackResult(
            instinct_id=instinct_id,
            yaml_path=str(yaml_path),
            old_confidence=old_conf,
            new_confidence=round(new_conf, 4),
            old_status=old_status,
            new_status=new_status,
            validated_by_added=new_validated != old_validated,
            counter_added=new_counters != old_counters,
            signals_applied=applied,
        )

        if result.changed():
            data["confidence"] = round(new_conf, 4)
            data["validated_by"] = new_validated
            data["counter_examples"] = new_counters
            if new_status != old_status:
                data["status"] = new_status
            try:
                _save_yaml_roundtrip(y, data, yaml_path)
                log.info("instinct_feedback: updated %s → %s", instinct_id, result.summary_line())
            except Exception as e:
                log.warning("instinct_feedback: failed to write %s: %s", yaml_path, e)

        results.append(result)

    return results


def _dedup_list(lst: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in lst:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
