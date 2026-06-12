"""DataSpec — 用户侧领域知识的结构化交付通道(P0-1, v0.6.5)。

为什么需要这个:
  这次 SWUFE 跑 Q1 板块前缀漏 `001/301/302`、涨停阈值 9.95(参考 9.9),
  根因都是"用户侧领域知识没结构化传给 mcm,LLM 自己猜的"。
  Q2 跑成 LLM 编数,根因之一是 parquet 路径没显式作为绝对路径传入,
  Coder 只能写相对路径,kernel 在不同 cwd 下找不到文件 → fallback 编数。

DataSpec 把这两类知识固化为 YAML schema,启动时一次性注入 framework engine
的每个 step prompt,LLM 自然带上正确规则,而不是靠"prompt 里临时提一嘴"。

设计原则:
  - 所有字段都是可选的:用户给多少 mcm 用多少;不给就退化到现有行为。
  - 字段是声明式的,内容直接拼成 markdown 拼到 prompt,LLM 友好。
  - 解析时 fail-loud:格式错误立刻 raise,不静默 fallback。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class DataFileSpec(BaseModel):
    """对一份数据文件的结构化说明。"""
    model_config = ConfigDict(frozen=True)

    path: str                                  # 必填,务必绝对路径
    role: str = ""                             # 简短角色描述,如"A 股全样本日线"
    origin: Literal["raw", "derived", "unknown"] = "unknown"
    derived_from: list[str] = Field(default_factory=list)
    derive_recipe: str = ""
    columns: dict[str, str] = Field(default_factory=dict)
    """列含义。key 是列名,value 是一句话说明,例:
        pct_change: 当日涨跌幅,单位 %(不是小数!)
    """
    notes: str = ""                            # 其他需要 LLM 知道的额外说明


class DomainRules(BaseModel):
    """领域规则字典。所有字段可选,内容直接拼到 prompt。"""
    model_config = ConfigDict(extra="allow")

    domain: str = ""                           # "A_share" / "biology" / 任意标识
    rules: dict[str, Any] = Field(default_factory=dict)
    """半结构化规则集合。key 是规则类别,value 是规则内容(可嵌套 dict / list)。
    例:
        rules:
          涨停阈值:
            main: 9.9   # 主板 % 阈值
            gem: 19.9   # 创科 %
          板块前缀:
            main: ['000', '001', '002', '003', '600', '601', '603', '605']
            gem: ['300', '301', '302']
            star: ['688']
            skip_bj: ['8']
          剔除规则:
            - ST
            - 退市
            - 上市不足一年
    """


class DataSpec(BaseModel):
    """整体 data spec。"""
    model_config = ConfigDict(frozen=False)

    data_files: list[DataFileSpec] = Field(default_factory=list)
    domain: DomainRules = Field(default_factory=DomainRules)

    @classmethod
    def load(cls, path: Path) -> DataSpec:
        """从 YAML 文件加载;不存在 → raise(让用户立刻知道)。"""
        path = Path(path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"data-spec file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(
                f"data-spec must be a YAML mapping at top level, got {type(raw).__name__}"
            )
        return cls.model_validate(raw)

    def has_content(self) -> bool:
        """有任何可注入的内容时为 True。空 spec 不应注入空 prompt。"""
        return bool(self.data_files) or bool(self.domain.rules) or bool(self.domain.domain)

    def to_prompt_markdown(self) -> str:
        """渲染为可拼到 LLM prompt 的 markdown 段。空 spec 返回空字符串。

        约定:每个 step 的 user prompt 末尾追加这一段(由 framework engine 处理)。
        """
        if not self.has_content():
            return ""
        parts: list[str] = ["## 领域规则与数据说明"]
        if self.domain.domain:
            parts.append(f"领域:{self.domain.domain}")
        if self.domain.rules:
            parts.append("")
            parts.append("规则:")
            parts.append("```yaml")
            parts.append(yaml.safe_dump(
                self.domain.rules, allow_unicode=True, sort_keys=False, default_flow_style=False,
            ).rstrip())
            parts.append("```")
        if self.data_files:
            parts.append("")
            parts.append("可用数据文件(请使用下方给出的**绝对路径**,不要写相对路径):")
            for df in self.data_files:
                parts.append(f"- `{df.path}`")
                if df.role:
                    parts.append(f"  - 角色:{df.role}")
                if df.origin != "unknown":
                    origin_zh = {"raw": "原始数据", "derived": "派生数据"}[df.origin]
                    parts.append(f"  - 来源类型:{origin_zh}")
                    if df.origin == "derived" and df.derived_from:
                        parts.append(f"  - 派生自:{', '.join(df.derived_from)}")
                    if df.origin == "derived" and df.derive_recipe:
                        parts.append(f"  - 生成方式:{df.derive_recipe}")
                if df.columns:
                    parts.append(f"  - 列含义:")
                    for col, meaning in df.columns.items():
                        parts.append(f"    - `{col}`: {meaning}")
                if df.notes:
                    parts.append(f"  - 备注:{df.notes}")
        return "\n".join(parts)

    def raw_files(self) -> list[DataFileSpec]:
        return [f for f in self.data_files if f.origin == "raw"]

    def derived_files(self) -> list[DataFileSpec]:
        return [f for f in self.data_files if f.origin == "derived"]
