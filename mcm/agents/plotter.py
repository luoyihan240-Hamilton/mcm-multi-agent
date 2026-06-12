"""Plotter agent — produce publication-quality figures with captions.

Unlike the Coder (who may incidentally save figures), the Plotter's sole job
is to turn a plain description + source data variable into a properly styled
figure with a caption suitable for a CUMCM paper.

Style rules enforced:
- Chinese-capable font (set in kernel bootstrap)
- Explicit axis labels / title / legend
- DPI ≥ 150 for print
- Both PNG (for markdown preview) and PDF (for LaTeX) saved
- Each figure gets a stable figure_id used by Writer for referencing
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from ..runtime.kernel import JupyterRuntime
from ..runtime.llm import LLMCaller, extract_json
from ..runtime.models import Figure, LLMRequest


PLOTTER_SYSTEM_PROMPT = """你是建模论文的制图 agent。任务:基于已有 kernel 变量绘制出版级图表。

规则:
1. 必须用 matplotlib(seaborn/plotnine 不可,避免依赖问题)。
2. **出版风格**(参照国赛一等奖论文):
   - 白底,无灰色背景
   - 使用 plt.rcParams 设置全局风格:
     ```python
     import matplotlib.pyplot as plt
     plt.rcParams.update({
         'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
         'axes.unicode_minus': False,
         'figure.dpi': 200,
         'savefig.dpi': 200,
         'font.size': 11,
         'axes.titlesize': 13,
         'axes.labelsize': 12,
         'xtick.labelsize': 10,
         'ytick.labelsize': 10,
         'legend.fontsize': 10,
         'axes.linewidth': 0.8,
         'axes.grid': True,
         'grid.alpha': 0.3,
         'grid.linewidth': 0.5,
         'lines.linewidth': 1.5,
         'lines.markersize': 5,
     })
     ```
   - figsize 根据内容选择:(8,5) 单图 / (10,4) 宽图 / (6,5) 方图
   - 颜色使用 tab10 或手选高对比色,不要默认蓝
   - 坐标轴标签必须有单位(如"温度 (°C)"、"时间 (s)")
   - 标题简洁,不超过 15 字
   - 若有多系列必须有 legend,放在不遮挡数据的位置
   - 使用 ax.spines 去掉上/右边框(更清爽)
3. DPI=200,同时保存 PNG 和 PDF:
     plt.savefig(png_path, dpi=200, bbox_inches='tight', facecolor='white')
     plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
     plt.close()
4. 代码里**不要 plt.show()**。
5. 输出 JSON: {
     "code": "绘图代码(完整可运行)",
     "caption": "论文图注,中文,一句话说明展示内容 + 一句话说明关键结论"
   }
"""


@dataclass
class PlotRequest:
    """What the caller wants plotted."""

    figure_id: str                          # caller-assigned stable id
    sub_problem_id: str
    description: str                        # "问题1 收敛曲线" / "问题2 聚类散点"
    kernel_vars: list[str]                  # which variables the plotter may use
    plot_hint: str = ""                     # e.g. "use log scale on y-axis"


async def make_figure(
    req: PlotRequest,
    *,
    llm: LLMCaller,
    kernel: JupyterRuntime,
    workspace: Path,
) -> Figure | None:
    """Produce one figure. Returns None if plotting failed after retries."""
    figures_dir = workspace / "outputs" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    png_path = figures_dir / f"{req.figure_id}.png"
    pdf_path = figures_dir / f"{req.figure_id}.pdf"

    # Inspect the variables so the LLM knows what types/shapes it's dealing with
    var_summaries: list[str] = []
    for vname in req.kernel_vars:
        info = await kernel.execute(
            f"import pandas as _pd, numpy as _np\n"
            f"try:\n"
            f"    _v = {vname}\n"
            f"    if isinstance(_v, _pd.DataFrame):\n"
            f"        print(f'{vname}: DataFrame shape={{_v.shape}} columns={{list(_v.columns)[:30]}}')\n"
            f"    elif isinstance(_v, (_np.ndarray,)):\n"
            f"        print(f'{vname}: ndarray shape={{_v.shape}} dtype={{_v.dtype}}')\n"
            f"    elif isinstance(_v, (list, tuple)):\n"
            f"        print(f'{vname}: {{type(_v).__name__}} len={{len(_v)}}, sample={{str(_v[:5])[:300]}}')\n"
            f"    elif isinstance(_v, dict):\n"
            f"        print(f'{vname}: dict keys={{list(_v.keys())[:30]}}')\n"
            f"    else:\n"
            f"        print(f'{vname}: {{type(_v).__name__}} repr={{repr(_v)[:300]}}')\n"
            f"except NameError:\n"
            f"    print(f'{vname}: __UNDEFINED__')\n",
            record=False,
            save_figures=False,
        )
        var_summaries.append(info.stdout_text().strip())

    # Assemble prompt
    user_prompt = (
        f"# 要求\n"
        f"{req.description}\n\n"
        f"# 提示\n{req.plot_hint or '(无额外提示)'}\n\n"
        f"# 可用 kernel 变量\n" + "\n".join(f"- {s}" for s in var_summaries) + "\n\n"
        f"# 保存路径(必须使用这两个)\n"
        f"png_path = r'{png_path}'\n"
        f"pdf_path = r'{pdf_path}'\n\n"
        f"输出 JSON。代码必须真正产出文件;不要绘制后忘记 savefig。"
    )

    messages = [
        {"role": "system", "content": PLOTTER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    caption = ""
    source_cell_id = ""

    for attempt in range(3):
        llm_req = LLMRequest(
            messages=messages,
            model="chat",
            temperature=0.2,
            max_tokens=2500,
            response_format="json_object",
        )
        resp = await llm(llm_req)

        try:
            parsed = extract_json(resp.content)
        except ValueError:
            messages.append({"role": "assistant", "content": resp.content})
            messages.append({"role": "user", "content": "请只输出合法 JSON。"})
            continue

        code = str(parsed.get("code", "")).strip()
        caption = str(parsed.get("caption", "")).strip()
        if not code:
            continue

        # Inject the path vars so even if the LLM forgot to reference them,
        # the expected files can still be written via `png_path` / `pdf_path`.
        prelude = f"png_path = r'{png_path}'\npdf_path = r'{pdf_path}'\n"
        full_code = prelude + code

        kr = await kernel.execute(full_code, save_figures=False)
        source_cell_id = f"plot_{uuid.uuid4().hex[:8]}"

        if kr.ok and png_path.exists():
            break

        # Feedback on failure
        fail_reason = (
            f"{kr.error_name}: {kr.error_value}"
            if not kr.ok
            else f"png file not produced at {png_path}"
        )
        messages.append({"role": "assistant", "content": resp.content})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"绘图失败: {fail_reason}\n\n"
                    f"stderr 尾部:\n{kr.stderr_text()[-1000:]}\n\n"
                    f"请修正后重新输出完整代码。"
                ),
            }
        )
    else:
        return None

    return Figure(
        figure_id=req.figure_id,
        caption=caption or req.description,
        png_path=str(png_path.relative_to(workspace)),
        pdf_path=str(pdf_path.relative_to(workspace)) if pdf_path.exists() else "",
        source_cell_id=source_cell_id,
        sub_problem_id=req.sub_problem_id,
    )
