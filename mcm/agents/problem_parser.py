"""ProblemParser agent — turns raw problem file + data files into a ProblemSpec.

Input:
  - path to a problem statement file (.pdf / .txt / .md)
  - path(s) to data files (.csv / .xlsx / .txt)

Output:
  - ProblemSpec with structured sub-problems, data-file previews, and raw text

The parser runs a single-framework pipeline with 3 steps:
  1. extract_meta        — title / year / letter / background
  2. decompose_subproblems — split into Q1/Q2/... with type tags
  3. link_data_files     — map user's data files to sub-problems
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..runtime.framework import Framework, FrameworkEngine, StepSpec
from ..runtime.llm import LLMCaller
from ..runtime.models import DataFile, ProblemSpec, ProblemType, SubProblem


def _read_pdf(path: Path) -> str:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return "\n\n".join((p.extract_text() or "") for p in pdf.pages)


def _read_problem_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix in {".txt", ".md", ""}:
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported problem file type: {suffix}")


def _preview_data_file(path: Path, max_bytes: int = 4000) -> DataFile:
    size = path.stat().st_size
    suffix = path.suffix.lower().lstrip(".")
    fmt: str = suffix if suffix in {"csv", "xlsx", "txt", "json", "mat", "parquet"} else "other"

    preview = ""
    if fmt == "csv" or fmt == "txt":
        try:
            preview = path.read_text(encoding="utf-8", errors="replace")[:max_bytes]
        except Exception:
            preview = ""
    elif fmt == "xlsx":
        try:
            import pandas as pd

            df = pd.read_excel(path, nrows=20)
            # P15: explicit encoding='utf-8' avoids Windows GBK default.
            # Without it, pd.to_csv() on Windows uses system encoding (GBK),
            # producing garbled column names in the LLM preview → KeyError at runtime.
            preview = df.to_csv(index=False, encoding="utf-8")[:max_bytes]
        except Exception as e:  # noqa: BLE001
            preview = f"[xlsx preview failed: {e}]"
    elif fmt == "parquet":
        try:
            import pandas as pd

            # Read only the first 20 rows + columns, plus dtype info — gives the
            # LLM enough structure to plan analysis without loading 30+ MB.
            df = pd.read_parquet(path)
            # P15: explicit encoding='utf-8' — same reason as xlsx branch above.
            head_csv = df.head(20).to_csv(index=False, encoding="utf-8")
            schema_lines = [
                f"# parquet shape={df.shape}, columns={list(df.columns)[:40]}",
                f"# dtypes={ {c: str(df.dtypes[c]) for c in list(df.columns)[:40]} }",
                "# first 20 rows:",
                head_csv,
            ]
            preview = "\n".join(schema_lines)[:max_bytes]
        except Exception as e:  # noqa: BLE001
            preview = f"[parquet preview failed: {e}]"
    elif fmt == "json":
        try:
            preview = path.read_text(encoding="utf-8", errors="replace")[:max_bytes]
        except Exception:
            preview = ""

    return DataFile(
        filename=path.name,
        path=str(path.resolve()),
        format=fmt,  # type: ignore[arg-type]
        size_bytes=size,
        preview_head=preview,
    )


# ============================================================================
# Framework definition
# ============================================================================


PROBLEM_PARSER_FRAMEWORK = Framework(
    name="problem_parser",
    description="Parse a CUMCM problem statement + data files into a ProblemSpec",
    system_prompt=(
        "你是国赛(CUMCM)建模教练。用户给你赛题原文和数据文件预览,"
        "你的任务是结构化抽取赛题信息。严格输出 JSON,不要编造未给出的信息。"
    ),
    steps=[
        StepSpec(
            id="extract_meta",
            description="抽取赛题元信息",
            prompt_template=(
                "从赛题原文中抽取以下元信息。若某字段在原文中不存在,输出 null。"
            ),
            output_schema={
                "title": "赛题标题(字符串或 null)",
                "year": "年份(整数或 null,例如 2024)",
                "problem_letter": "题号字母(A/B/C 或 null)",
                "background": "问题背景摘要,200-400 字",
            },
            model_tier="chat",
            temperature=0.1,
            max_tokens=1500,
        ),
        StepSpec(
            id="decompose_subproblems",
            description="分解子问题并打类型标签",
            prompt_template=(
                "将赛题拆分为若干子问题(通常标记为 问题1 / 问题2 / ... 或 Q1/Q2)。"
                "为每个子问题识别问题类型,可多选。\n\n"
                "问题类型可选值: optimization, prediction, classification, "
                "evaluation, simulation, mechanism, other。\n\n"
                "并为每个子问题给出一个 domain 标签(自由文本),用于经验匹配。"
                "建议从这些常见值中选择(允许新值): "
                "heat-transfer, fluid-dynamics, structural-mechanics, "
                "optimization, finance, signal-processing, biology, "
                "graph-network, machine-learning, statistics, geometry, other。"
                "用英文蛇形或简短词组,不要中文。"
            ),
            output_schema={
                "sub_problems": (
                    "数组。每项: "
                    "{id: 'Q1', statement: 子问题原文, "
                    "problem_types: 类型字符串列表, "
                    "domain: 单个领域标签字符串(如 'heat-transfer'), "
                    "known_quantities: 已知量列表, "
                    "unknown_quantities: 未知量列表, "
                    "deliverables: 要求产出清单}"
                ),
            },
            model_tier="chat",
            temperature=0.1,
            max_tokens=3000,
        ),
        StepSpec(
            id="link_data_files",
            description="把用户给的数据文件映射到子问题",
            prompt_template=(
                "基于数据文件的文件名和预览内容,判断每个数据文件主要用于哪个子问题。"
                "若一个文件同时服务多个子问题,全部列出。若无法判断,返回空数组。"
            ),
            output_schema={
                "data_file_mapping": (
                    "数组。每项: "
                    "{filename: str, serves_sub_problems: ['Q1', 'Q2', ...], "
                    "content_summary: 一句话描述数据内容}"
                ),
            },
            model_tier="chat",
            temperature=0.1,
            max_tokens=2000,
        ),
    ],
)


# ============================================================================
# Public API
# ============================================================================


def _coerce_problem_types(raw: Any) -> list[ProblemType]:
    if not isinstance(raw, list):
        return [ProblemType.OTHER]
    out: list[ProblemType] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        key = item.strip().lower()
        try:
            out.append(ProblemType(key))
        except ValueError:
            out.append(ProblemType.OTHER)
    return out or [ProblemType.OTHER]


async def parse_problem(
    problem_path: Path | str,
    data_paths: list[Path | str],
    *,
    llm: LLMCaller,
    data_spec_md: str = "",
) -> ProblemSpec:
    """Run the full ProblemParser pipeline.

    data_spec_md (P0-1, v0.6.5): pre-rendered DataSpec markdown to inject into
    every framework step prompt. Empty string ⇒ no injection.
    """
    pp = Path(problem_path).expanduser().resolve()
    raw_text = _read_problem_text(pp)

    data_files = [_preview_data_file(Path(p).expanduser().resolve()) for p in data_paths]

    # The inputs the LLM sees
    inputs: dict[str, Any] = {
        "raw_text_excerpt": raw_text[:12000],
        "data_files": [
            {"filename": df.filename, "format": df.format, "preview": df.preview_head[:1500]}
            for df in data_files
        ],
    }

    engine = FrameworkEngine(llm=llm, data_spec_md=data_spec_md)
    result = await engine.run(PROBLEM_PARSER_FRAMEWORK, inputs)

    meta = result.final_output.get("extract_meta", {})
    decomp = result.final_output.get("decompose_subproblems", {})

    sub_problems_raw = decomp.get("sub_problems", []) or []
    sub_problems: list[SubProblem] = []
    for i, sp in enumerate(sub_problems_raw):
        if not isinstance(sp, dict):
            continue
        domain_raw = sp.get("domain")
        domain_val: str | None = None
        if isinstance(domain_raw, str) and domain_raw.strip():
            domain_val = domain_raw.strip().lower()
        sub_problems.append(
            SubProblem(
                id=str(sp.get("id") or f"Q{i + 1}"),
                statement=str(sp.get("statement", "")),
                problem_types=_coerce_problem_types(sp.get("problem_types", [])),
                known_quantities=[str(x) for x in (sp.get("known_quantities") or [])],
                unknown_quantities=[str(x) for x in (sp.get("unknown_quantities") or [])],
                deliverables=[str(x) for x in (sp.get("deliverables") or [])],
                domain=domain_val,
            )
        )

    return ProblemSpec(
        title=str(meta.get("title") or pp.stem),
        contest="cumcm",
        year=meta.get("year") if isinstance(meta.get("year"), int) else None,
        problem_letter=meta.get("problem_letter"),
        background=str(meta.get("background", "")),
        sub_problems=sub_problems,
        data_files=data_files,
        raw_text=raw_text,
    )
