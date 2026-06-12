"""Tablizer agent — turn DataFrame-like kernel variables into publication tables.

Writer references tables via {{tab:id}} placeholders. The Tablizer's job is to
materialize those ResultTable artifacts before Writer runs, so that:
  - The LaTeX renderer has actual table bodies to insert.
  - Writer can refer to real table captions/ids that the reader will see.

The Tablizer runs inside the Jupyter kernel and uses pandas.DataFrame.to_latex()
for high-quality math-ready output. It picks variables from each sub-problem's
execution, asks the LLM for a caption, and persists both Markdown and LaTeX bodies.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..runtime.kernel import JupyterRuntime
from ..runtime.llm import LLMCaller, extract_json
from ..runtime.models import LLMRequest, ResultTable


TABLIZER_SYSTEM_PROMPT = """你是建模论文的制表 agent。给你一个 DataFrame 的预览,你给出论文级表注。

规则:
1. 表注要具体(包含"展示什么"和"关键发现"),不能是"数据表"这种空话。
2. 输出 JSON: {"caption": "表注", "short_name": "snake_case 简短标识"}
"""


@dataclass
class TableRequest:
    table_id: str
    sub_problem_id: str
    kernel_var: str                  # which kernel variable is the DataFrame
    description: str                 # user intent
    max_rows: int = 20               # truncate giant tables
    max_cols: int = 12


async def _var_is_dataframe(kernel: JupyterRuntime, name: str) -> bool:
    r = await kernel.execute(
        f"import pandas as _pd\n"
        f"try:\n"
        f"    print('YES' if isinstance({name}, _pd.DataFrame) else 'NO')\n"
        f"except NameError:\n"
        f"    print('MISSING')\n",
        record=False, save_figures=False,
    )
    return "YES" in r.stdout_text()


async def _preview_dataframe(kernel: JupyterRuntime, name: str, rows: int, cols: int) -> tuple[str, str, str]:
    """Return (markdown_preview, latex_body, csv_path_relative) from a kernel DataFrame.

    LaTeX output uses booktabs three-line table style (\\toprule / \\midrule /
    \\bottomrule) instead of the default \\hline, matching the publication-grade
    formatting in the CUMCM template (which loads the booktabs package).
    """
    snippet = f"""\
import pandas as _pd, os as _os
_df = {name}
_rows, _cols = _df.shape
_trim = _df.iloc[:{rows}, :{cols}]
_md = _trim.to_markdown(index=False)
# Booktabs three-line table: try pandas Styler (1.4+) for proper \\toprule etc.,
# fall back to a post-processing replace on the legacy \\hline output.
try:
    _tex = _trim.style.hide(axis='index').format(precision=4).to_latex(
        column_format='l' + 'r' * (_trim.shape[1] - 1),
        hrules=True,
    )
except Exception:
    _tex = _trim.to_latex(index=False, escape=True, float_format='%.4g')
    # Replace the awkward \\hline cluster with three-line booktabs rules.
    _lines = _tex.split('\\n')
    _out = []
    _hline_seen = 0
    for _l in _lines:
        if _l.strip() == '\\\\hline':
            _hline_seen += 1
            if _hline_seen == 1:
                _out.append('\\\\toprule')
            elif _hline_seen == 2:
                _out.append('\\\\midrule')
            else:
                _out.append('\\\\bottomrule')
        else:
            _out.append(_l)
    _tex = '\\n'.join(_out)
_csv = 'outputs/tables/{name}_{uuid.uuid4().hex[:8]}.csv'
_os.makedirs(_os.path.dirname(_csv), exist_ok=True)
_df.to_csv(_csv, index=False)
print('ROWS=' + str(_rows) + ' COLS=' + str(_cols))
print('<MD>')
print(_md)
print('</MD>')
print('<TEX>')
print(_tex)
print('</TEX>')
print('<CSV>' + _csv + '</CSV>')
"""
    r = await kernel.execute(snippet, record=False, save_figures=False)
    if not r.ok:
        return "", "", ""
    out = r.stdout_text()
    md = _extract_between(out, "<MD>", "</MD>")
    tex = _extract_between(out, "<TEX>", "</TEX>")
    csv = _extract_between(out, "<CSV>", "</CSV>").strip()
    return md, tex, csv


def _extract_between(text: str, start: str, end: str) -> str:
    i = text.find(start)
    j = text.find(end, i + 1) if i >= 0 else -1
    if i < 0 or j < 0:
        return ""
    return text[i + len(start) : j].strip("\n")


async def make_table(
    req: TableRequest,
    *,
    llm: LLMCaller,
    kernel: JupyterRuntime,
    workspace: Path,
) -> ResultTable | None:
    """Materialize one ResultTable from a kernel DataFrame."""
    if not await _var_is_dataframe(kernel, req.kernel_var):
        return None

    md_preview, latex_body, csv_rel = await _preview_dataframe(
        kernel, req.kernel_var, req.max_rows, req.max_cols
    )
    if not latex_body:
        return None

    # Ask LLM for a caption given the preview
    user_prompt = (
        f"# 目的\n{req.description}\n\n"
        f"# 表格预览 (Markdown)\n{md_preview[:2000]}\n\n"
        "给一个适合放在国赛论文里的中文表注,一句话 + 一句关键发现。"
    )
    caption = req.description
    for _attempt in range(2):
        resp = await llm(LLMRequest(
            messages=[
                {"role": "system", "content": TABLIZER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model="chat", temperature=0.2, max_tokens=500,
            response_format="json_object",
        ))
        try:
            parsed = extract_json(resp.content)
            caption = str(parsed.get("caption") or req.description).strip()
            break
        except ValueError:
            continue

    return ResultTable(
        table_id=req.table_id,
        caption=caption,
        markdown=md_preview,
        latex=latex_body,
        csv_path=csv_rel,
        source_cell_id=f"tab_{uuid.uuid4().hex[:8]}",
        sub_problem_id=req.sub_problem_id,
    )
