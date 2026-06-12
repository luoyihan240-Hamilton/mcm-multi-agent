"""Coder agent — generate code, execute in Jupyter kernel, self-repair on error.

The Coder does real Python computation. LLM proposes code given the task
context (problem + model + data file previews + prior kernel state), Jupyter
executes it, and on failure the error is fed back to the LLM for repair.

Self-repair loop:
  1. LLM generates code (json: {code, purpose, produces})
  2. Kernel executes
  3. If error → feed stderr+traceback back to LLM for fixed code, retry
  4. Max repair attempts = 3 per task (prevents runaway budget burn)

The Coder is driven externally by a **task list** — one task per sub-problem.
Each task describes what the code should accomplish. This decouples the LLM's
"what to compute" from the Coder agent's "run it and fix it" duty.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

from ..runtime.kernel import JupyterRuntime, KernelResult
from ..runtime.llm import LLMCaller, extract_json
from ..runtime.models import CellStatus, CodeCell, LLMRequest, ModelSpec, ProblemSpec, ProblemType, SubProblem


MAX_REPAIR_ATTEMPTS = 3

# P11: Coder max_tokens — raised from 4000 to 6000 to reduce truncation.
CODER_MAX_TOKENS = 6000
CODER_MAX_TOKENS_L3 = 4000

# P11: Truncation detection threshold.
_TRUNCATION_RATIO = 0.98
_CODER_MAX_TOKENS_HARD_CAP = 8000

# P13: Per-task-type execution timeout (seconds).
# PDE/simulation/optimization can take several minutes on large problems.
# "other" tasks (data load, preprocessing) are fast.
_TASK_TIMEOUT: dict[str, float] = {
    "pde-solve":       300.0,
    "simulation":      240.0,
    "optimization":    240.0,
    "fitting":         180.0,
    "hypothesis-test": 120.0,
    "other":            90.0,
}
_TASK_TIMEOUT_L3 = 60.0  # L3验证 cell — framework-generated, always fast


def _task_timeout(task_type: str, *, is_l3: bool = False) -> float:
    """P13: Return the execution timeout for a task, by type."""
    if is_l3:
        return _TASK_TIMEOUT_L3
    return _TASK_TIMEOUT.get(task_type, 120.0)

# Caps to prevent LLM from planning / attempting absurd workloads:
# - A single sub-problem rarely needs >8 sequential tasks in a real MCM paper
# - Over-eager plans torch the budget; the Coder writes 50-200 line blocks, so
#   8 tasks already exceeds a typical grader's attention span.
MAX_PLANNED_TASKS_PER_SUB = 8
MIN_PLANNED_TASKS_PER_SUB = 2

# P2-6: task_type 白名单 — 这些类型的 task fail 后自动标记 critical,
# 触发后续 task 跳过。核心计算类(优化/PDE/拟合)fail 意味着结果无效,
# 继续执行只会产生基于错误状态的垃圾输出。
_CRITICAL_TASK_TYPES: frozenset[str] = frozenset({
    "optimization",
    "pde-solve",
    "fitting",
})

# P0: mock 数据检测模式。
# 目标：捕获 LLM 在 self-repair 时用示例值/随机数绕过真实计算的行为。
# 设计原则：
#   - 只匹配"赋值给变量的 mock"，不匹配注释里的说明文字
#   - np.random 只在"赋值给结果变量"时才算 mock，Monte Carlo 仿真本身不算
#   - except NameError 后跟赋值是最明确的 mock 信号
_MOCK_PATTERNS: list[tuple[str, str]] = [
    # except NameError: variable = value  — 最明确的 mock 信号
    (r"except\s+NameError\s*:", "except_name_error"),
    # 注释里含"示例值/示例数据/假设已有/实际使用时替换"后紧跟赋值语句
    (r"#\s*(示例值|示例数据|假设已有|实际使用时替换)[^\n]*\n\s*\w+\s*=", "mock_comment_then_assign"),
    # 变量 = 数字  # 示例  (行内注释含"示例"，支持负数和科学计数法)
    (r"\w+\s*=\s*-?[\d.]+(?:[eE][+-]?\d+)?\s*#[^\n]*(示例|placeholder|dummy|mock)", "inline_mock_assign"),
    # np.random.{uniform,normal,randn,randint} 赋值给非 seed 变量
    # 排除 np.random.seed(...)
    (r"(?<!\bseed\b)\b\w+\s*=\s*np\.random\.(uniform|normal|randn|randint)\s*\(", "random_assign"),
    # P4-A: 重定义 bootstrap 注入函数 — 覆盖修复版本，导致已知 bug 重现
    (r"def\s+load_attachment\s*\(", "redefine_load_attachment"),
    (r"def\s+compute_(?:fast_)?reception_ratio\s*\(", "redefine_reception_ratio"),
]

_MOCK_PATTERN_COMPILED = [(re.compile(p, re.MULTILINE), label) for p, label in _MOCK_PATTERNS]


def _detect_mock(code: str) -> str | None:
    """检测代码是否使用了 mock/示例数据绕过真实计算。

    返回命中的 label（字符串），未命中返回 None。

    设计约束：
    - 只检测代码字符串，不执行
    - 误报优先于漏报：宁可多报，让人工确认
    - Monte Carlo 仿真（题目要求随机模拟）是合法用途，但无法在此层区分；
      由 task_type 上层逻辑豁免（simulation task 不触发 mock fail）
    """
    for pattern, label in _MOCK_PATTERN_COMPILED:
        if pattern.search(code):
            return label
    return None


CODER_SYSTEM_PROMPT = """你是国赛建模的代码执行 agent。你在一个持续运行的 Jupyter kernel 里写 Python。

规则:
1. 变量跨 cell 持久(pandas / numpy / polars / matplotlib 已 import,polars 可用 `pl`)。可以假设 df 之类变量存在若前面已定义。
2. **数据路径**:如果 prompt 末尾的"领域规则与数据说明"给了 `path:` 字段,**必须**使用其中的**绝对路径**(整段路径原样写入 `pd.read_parquet(...)` / `pl.read_parquet(...)` / `pd.read_csv(...)`),不要写相对路径,不要假设 cwd。如果 spec 没给路径但消息里有 data_files 预览,用 inputs 的 `path` 字段。
3. 禁止 pip install。所有需要的库假设已安装。
   **P16 可用库白名单**(直接 import 无需 try/except):pandas, numpy, polars(pl), scipy, statsmodels, sklearn(scikit-learn), matplotlib, sympy, networkx。
   **P16 不可用库**(必须 try/except 或用 scipy 替代):cvxpy, gurobipy, cplex, gekko。
   **优化 fallback 规则**:任何优化代码必须只用 scipy.optimize(minimize/linprog/milp)；若尝试 cvxpy/gurobipy 必须加 try/except 并提供 scipy 降级路径。
4. 画图用 matplotlib,支持中文(font 已配置,rcParams 已设置为出版风格)。
5. **图保存路径**:所有 plt.savefig 必须存到 `outputs/figures/` 目录(已存在,不用 mkdir):
     `plt.savefig('outputs/figures/描述性名称.png', dpi=200, bbox_inches='tight'); plt.close()`
   不要存到当前目录或其他位置。文件名用英文蛇形(`q1_temperature.png`),不用中文。
6. 产生的主要结果用 print 输出或赋值给清晰命名的变量。
7. 不要凭空假设样本量、数字结果或统计量;真实样本量必须来自 `len(df)` / `df.shape[0]` 等真实计算。
8. **load_attachment() 已全局可用(P2-9)**:kernel 启动时已注入 `load_attachment(filename)` 函数,**读取任何 CSV 或 xlsx 附件必须用它**,不要用 `pd.read_csv` 或 `pd.read_excel`。**严禁重新定义 `load_attachment` 函数**。
   - 自动处理 GBK/UTF-8 编码(CSV)
   - 自动检测并处理 xlsx 首行是标题字符串的情况(国赛附件常见)
   - 自动将所有列转为数值类型（字符串节点编号列保留为字符串）
   - 示例: `df = load_attachment('附件1-凸轮边缘曲线.xlsx')`
   - 多 sheet: `df = load_attachment('附件.xlsx', sheet_name='Sheet2')`
9. **compute_fast_reception_ratio() 已全局可用(P3-C)**:FAST 2021A Q3 接收比计算函数已注入 kernel,**含正确物理参数(F=139.8m,feed_radius=69.9m)**。如果任务是 FAST 接收比计算,**优先调用这个便捷版本**,不要重写光线追迹代码,不要用 feed_radius=0.5。
   - 便捷版: `compute_fast_reception_ratio(nodes_dict, panels_df, alpha_deg, beta_deg) -> float`
     - `alpha_deg`: 天体方位角(度),Q1=0,Q3=36.795
     - `beta_deg`: 天体仰角(度),Q1=90,Q3=78.169
     - 内置正确参数:F=139.8m,feed_radius=69.9m,feed_pos 自动计算
   - 完整版(需手动传参): `compute_reception_ratio(nodes_dict, panels_df, k_in, feed_pos, feed_radius) -> float`
   - 构建 nodes_dict 示例:
     ```python
     nodes_df = load_attachment('附件1.csv')
     node_id_col = nodes_df.columns[0]
     nodes_dict = {row[node_id_col]: np.array([row[nodes_df.columns[1]],row[nodes_df.columns[2]],row[nodes_df.columns[3]]]) for _,row in nodes_df.iterrows()}
     panels_df = load_attachment('附件3.csv')
     ratio = compute_fast_reception_ratio(nodes_dict, panels_df, alpha_deg=36.795, beta_deg=78.169)
     ```
8. **数值求解 sanity check**(PDE / ODE / 优化的常见陷阱):
   - 求解后**先 print 结果范围**:`print(f"T range: [{T.min():.2f}, {T.max():.2f}]")`、`print(f"x_opt={x_opt}, f(x_opt)={f(x_opt)}")`
   - 若**结果未变化**(如初始温度 = 终态温度)→ 必定是边界条件、源项、或迭代循环没生效,**主动加 assert 检查**:
     `assert abs(T.max() - T.min()) > 1e-3, "解恒等于初始条件,检查边界条件/求解循环"`
   - 若优化结果**等于初值或边界**(`x_opt == x0` / `x_opt == lb`)→ 可能是目标函数梯度为 0,需要检查约束是否冲突
   - 若 RMSE / 误差**异常大**(> 10× 数据量级)→ 不要静默接受,print 出来并标注"⚠ 误差异常"让下游可见
9. **严禁使用 mock / 示例数据绕过真实计算**(P0 强制约束):
   - 禁止 `except NameError: variable = 示例值` 或 `except NameError: variable = 0.85` 等模式
   - 禁止 `# 假设已有变量 x_opt，此处用示例值` 后跟硬编码数字
   - 禁止用 `np.random.uniform/normal/randn` 生成假数据替代真实计算结果
   - 如果需要的变量未定义(NameError),**必须**从数据文件重新加载或重新计算,不得用占位符
   - 唯一合法的随机数用途:Monte Carlo 仿真本身(题目明确要求随机模拟)
10. **严禁重定义 bootstrap 注入函数(P4-A)**:以下函数已在 kernel 启动时正确注入,**绝对禁止用 `def` 重新定义**:
    - `load_attachment` — 重定义会覆盖修复后的版本（含正确的 GBK/首行检测/重复列名处理），导致附件读取出错
    - `compute_fast_reception_ratio` / `compute_reception_ratio` — 重定义会丢失正确的物理参数和节点ID修复
    - **正确做法**: 直接调用 `load_attachment('附件3.csv')`，不要在代码里 `def load_attachment(...):`
11. 输出 JSON: {
     "purpose": "这段代码的意图(一句话)",
     "code": "Python 源码",
     "expected_outputs": ["stdout 预期打印什么 / 哪些变量会被定义 / 是否产生图"],
     "next_steps_hint": "下一步该做什么(供下一轮参考)"
   }
"""


@dataclass
class CoderTask:
    """A single task the Coder should solve with one or more cells."""

    sub_problem_id: str
    purpose: str                        # human description
    hint: str = ""                      # optional guidance
    produces: list[str] = None          # expected artifacts: "table" / "figure" / "variable:name"
    task_type: str = "other"            # v3 (Phase 1.3): enum for L3 dispatch:
                                        # optimization | pde-solve | hypothesis-test
                                        # | fitting | simulation | other
    critical: bool = False              # P2-6: if True and this task fails, skip remaining tasks

    def __post_init__(self) -> None:
        if self.produces is None:
            self.produces = []


@dataclass
class CoderOutcome:
    """What the Coder produced for one task."""

    task: CoderTask
    cells: list[CodeCell]               # all cells attempted (including repairs)
    success: bool
    final_result_summary: str           # last successful cell's stdout (truncated)
    saved_figures: list[str]            # png paths accumulated
    errors_encountered: list[str]       # all error messages across attempts
    # P0-2 (v0.6.5): list of (resolved_path, row_count) captured by kernel
    # monkey-patch on pd/pl readers. Empty when this task didn't load anything
    # (e.g. it was just doing computation on already-loaded vars).
    load_log: list[tuple[str, int]] = None  # type: ignore[assignment]
    # P5: structured metrics extracted by framework-generated validation cell.
    # None  = validation cell not run (old runs / skipped).
    # {}    = ran but parse failed or task_type=other with nothing to extract.
    # {...} = actual metrics dict.
    structured_metrics: dict | None = None

    def __post_init__(self) -> None:
        if self.load_log is None:
            self.load_log = []


# ============================================================================
# Prompt builders
# ============================================================================


def _task_context(
    problem: ProblemSpec,
    sub: SubProblem,
    model: ModelSpec,
    task: CoderTask,
    *,
    kernel_state_summary: str = "",
) -> str:
    """Build the per-task prompt body."""
    data_files_block = "\n".join(
        f"- `{df.filename}` ({df.format}, {df.size_bytes}B)\n  预览(前 1500 字符):\n  ```\n{df.preview_head[:1500]}\n  ```"
        for df in problem.data_files
    )
    parts = [
        f"# 赛题: {problem.title}",
        f"# 当前子问题: {sub.id} — {sub.statement[:300]}",
        f"# 选定模型: {model.chosen}",
        f"  建模说明: {model.formulation_explanation[:500]}",
    ]
    if model.objective_latex:
        parts.append(f"  目标函数: {model.objective_latex}")
    if model.constraints_latex:
        parts.append("  约束:")
        for c in model.constraints_latex[:8]:
            parts.append(f"    - {c}")
    if problem.data_files:
        parts.append("\n# 可用数据文件")
        parts.append(data_files_block)
    if kernel_state_summary:
        parts.append("\n# 当前 kernel 已定义变量")
        parts.append(kernel_state_summary)
    parts.append("\n# 本次任务")
    parts.append(f"- 目的: {task.purpose}")
    if task.hint:
        parts.append(f"- 提示: {task.hint}")
    if task.produces:
        parts.append(f"- 期望产出: {', '.join(task.produces)}")
    return "\n".join(parts)


def _repair_prompt(
    previous_code: str,
    result: KernelResult,
) -> str:
    tb = result.traceback_text()[-2000:]  # last N chars, tracebacks can be huge
    stderr = result.stderr_text()[-1500:]
    # 针对 NameError 特别提示，防止 LLM 用 mock 数据绕过
    name_error_warning = ""
    if result.error_name == "NameError":
        name_error_warning = (
            "\n⚠ **NameError 修复规则(P0 强制)**:\n"
            "- 禁止用 `except NameError: variable = 示例值` 绕过\n"
            "- 禁止用 `np.random` 生成假数据替代真实结果\n"
            "- 禁止硬编码占位符(如 `x_opt = [0.5, 310.0]  # 示例`)\n"
            "- 正确做法: 从数据文件重新加载,或重新执行前序计算步骤\n"
        )
    return (
        "上一轮代码执行失败。请修正错误后重新输出完整可运行代码(不是 diff)。\n\n"
        f"## 上一轮代码\n```python\n{previous_code}\n```\n\n"
        f"## 错误类型\n{result.error_name}: {result.error_value}\n\n"
        f"## Traceback(截断)\n```\n{tb}\n```\n\n"
        f"## stderr\n```\n{stderr}\n```\n"
        f"{name_error_warning}\n"
        "要求:\n"
        "- 分析根本原因(在 purpose 字段中用一句话说明修复思路)\n"
        "- 输出修正后的完整代码\n"
        "- JSON 格式不变"
    )


# ============================================================================
# P5: 结构化验证 cell — task 成功后框架自动执行，提取关键数值到 structured_metrics
# ============================================================================

# 每种 task_type 需要提取的变量列表（按优先级排，前面的优先尝试）
_VALIDATION_VARS: dict[str, list[str]] = {
    "optimization": ["x_opt", "x_star", "sol", "res", "result", "opt_result",
                     "x0", "x_init", "f_opt", "obj", "objective",
                     "bounds", "t_opt", "delta", "delta_r"],
    "pde-solve":    ["T", "u", "y", "sol", "solution", "temp", "theta"],
    "simulation":   ["ratio_adj", "ratio_base", "eta_parabolic", "eta_spherical",
                     "ratio", "result"],
    "hypothesis-test": ["p_value", "p_val", "pvalue", "p", "p_hat", "stat",
                        "t_stat", "z_stat", "chi2_stat"],
    "fitting":      ["rmse", "mse", "r2", "r_squared", "params", "coef_"],
}

_VALIDATION_SENTINEL_BEGIN = "__MCM_METRICS_BEGIN__"
_VALIDATION_SENTINEL_END   = "__MCM_METRICS_END__"


def _build_validation_cell(task_type: str) -> str:
    """P5: 按 task_type 生成结构化验证 cell 代码字符串。

    框架直接 execute（record=False），不经 LLM。
    提取的数值存为 JSON 打印到 stdout，由 _parse_validation_output 解析。

    设计约束：
    - try/except 全包：任何提取失败只写 _error，不抛异常
    - 不修改任何已有变量
    - 不进入 _cells_history（调用时 record=False）
    - 对 "other" 类型只尝试通用数值变量，不做 task_type 特定逻辑
    """
    var_list = _VALIDATION_VARS.get(task_type, [])

    lines = [
        "import json as _mcm_j_",
        "_mcm_m_ = {}",
        "try:",
    ]

    if task_type == "optimization":
        lines += [
            "    if 'x_opt' in dir() or 'x_star' in dir() or 'sol' in dir() or 'res' in dir():",
            "        _xo = next((v for v in [globals().get('x_opt'), globals().get('x_star'),",
            "                    globals().get('sol'), globals().get('res')] if v is not None), None)",
            "        if _xo is not None:",
            "            import numpy as _np_v",
            "            _xo_arr = _np_v.atleast_1d(_xo).astype(float)",
            "            _mcm_m_['x_opt_max_abs'] = float(_np_v.max(_np_v.abs(_xo_arr)))",
            "            _mcm_m_['x_opt_defined'] = True",
            "            if 'x0' in dir() or 'x_init' in dir():",
            "                _xi = globals().get('x0') or globals().get('x_init')",
            "                if _xi is not None:",
            "                    _xi_arr = _np_v.atleast_1d(_xi).astype(float)",
            "                    _mcm_m_['x_opt_eq_x0'] = bool(_np_v.allclose(_xo_arr, _xi_arr, rtol=1e-4))",
            "    if 'objective' in dir() and ('x_opt' in dir() or 'x0' in dir()):",
            "        _xo2 = globals().get('x_opt') or globals().get('x_star')",
            "        _xi2 = globals().get('x0') or globals().get('x_init')",
            "        if _xo2 is not None and _xi2 is not None and callable(objective):",
            "            try:",
            "                _fi = float(objective(_xi2)); _fo = float(objective(_xo2))",
            "                _mcm_m_['f_init'] = _fi",
            "                _mcm_m_['f_opt'] = _fo",
            "                _mcm_m_['f_improvement_pct'] = (_fi - _fo) / max(abs(_fi), 1e-10) * 100",
            "            except Exception: pass",
            "    if 'bounds' in dir() and bounds is not None:",
            "        try:",
            "            import numpy as _np_v",
            "            _xo3 = globals().get('x_opt') or globals().get('x_star')",
            "            if _xo3 is not None:",
            "                _lb = _np_v.array([b[0] if b[0] is not None else -_np_v.inf for b in bounds])",
            "                _ub = _np_v.array([b[1] if b[1] is not None else  _np_v.inf for b in bounds])",
            "                _xo3a = _np_v.atleast_1d(_xo3).astype(float)",
            "                _mcm_m_['bounds_violations'] = int(_np_v.sum((_xo3a < _lb - 1e-6) | (_xo3a > _ub + 1e-6)))",
            "        except Exception: pass",
        ]

    elif task_type == "pde-solve":
        lines += [
            "    _sol = next((globals().get(n) for n in ['T','u','y','sol','solution','temp','theta'] if globals().get(n) is not None), None)",
            "    if _sol is not None:",
            "        import numpy as _np_v",
            "        _sa = _np_v.atleast_1d(_sol).astype(float).ravel()",
            "        _mcm_m_['sol_defined'] = True",
            "        _mcm_m_['sol_has_nan'] = bool(_np_v.any(_np_v.isnan(_sa)))",
            "        _mcm_m_['sol_min'] = float(_np_v.nanmin(_sa))",
            "        _mcm_m_['sol_max'] = float(_np_v.nanmax(_sa))",
            "        _mcm_m_['sol_range'] = float(_np_v.nanmax(_sa) - _np_v.nanmin(_sa))",
        ]

    elif task_type == "simulation":
        lines += [
            "    for _vn in ['ratio_adj','ratio_base','eta_parabolic','eta_spherical','ratio']:",
            "        _vv = globals().get(_vn)",
            "        if _vv is not None:",
            "            try: _mcm_m_[_vn] = float(_vv)",
            "            except Exception: pass",
            "    if 'valid_panels' in dir() or 'valid' in dir():",
            "        _vp = globals().get('valid_panels') or globals().get('valid')",
            "        if _vp is not None:",
            "            try: _mcm_m_['valid_panels'] = int(_vp)",
            "            except Exception: pass",
        ]

    elif task_type == "hypothesis-test":
        lines += [
            "    for _vn in ['p_value','p_val','pvalue','p']:",
            "        _vv = globals().get(_vn)",
            "        if _vv is not None:",
            "            try: _mcm_m_['p_value'] = float(_vv); break",
            "            except Exception: pass",
            "    for _vn in ['p_hat','p_hat_']:",
            "        _vv = globals().get(_vn)",
            "        if _vv is not None:",
            "            try: _mcm_m_['p_hat'] = float(_vv); break",
            "            except Exception: pass",
            "    for _vn in ['stat','t_stat','z_stat','chi2_stat']:",
            "        _vv = globals().get(_vn)",
            "        if _vv is not None:",
            "            try:",
            "                import math as _m_v",
            "                _mcm_m_['stat_is_nan'] = bool(_m_v.isnan(float(_vv))); break",
            "            except Exception: pass",
        ]

    elif task_type == "fitting":
        lines += [
            "    for _vn in ['rmse','mse']:",
            "        _vv = globals().get(_vn)",
            "        if _vv is not None:",
            "            try: _mcm_m_[_vn] = float(_vv); break",
            "            except Exception: pass",
            "    for _vn in ['r2','r_squared']:",
            "        _vv = globals().get(_vn)",
            "        if _vv is not None:",
            "            try: _mcm_m_[_vn] = float(_vv); break",
            "            except Exception: pass",
        ]

    # 通用：DataFrame shape=(0,...) 检测（所有 task_type）
    lines += [
        "    _empty_dfs = []",
        "    for _vn, _vv in list(globals().items()):",
        "        if _vn.startswith('_'): continue",
        "        try:",
        "            import pandas as _pd_v",
        "            if isinstance(_vv, _pd_v.DataFrame) and len(_vv) == 0:",
        "                _empty_dfs.append(_vn)",
        "        except Exception: pass",
        "    if _empty_dfs: _mcm_m_['empty_dataframes'] = _empty_dfs",
    ]

    lines += [
        "    _mcm_m_['task_type'] = '" + task_type + "'",
        "except Exception as _mcm_e_:",
        "    _mcm_m_['_error'] = str(_mcm_e_)[:200]",
        f"print('{_VALIDATION_SENTINEL_BEGIN}')",
        "print(_mcm_j_.dumps(_mcm_m_))",
        f"print('{_VALIDATION_SENTINEL_END}')",
    ]
    return "\n".join(lines)


def _parse_validation_output(stdout: str) -> dict:
    """P5: 从 validation cell 的 stdout 解析 structured_metrics dict。

    返回空 dict 表示解析失败（不是错误，只是没有结构化数据）。
    """
    import json as _json
    try:
        begin = stdout.index(_VALIDATION_SENTINEL_BEGIN)
        end   = stdout.index(_VALIDATION_SENTINEL_END)
        payload = stdout[begin + len(_VALIDATION_SENTINEL_BEGIN):end].strip()
        return _json.loads(payload)
    except (ValueError, _json.JSONDecodeError):
        return {}


# ============================================================================
# Public API
# ============================================================================

# P1-A: 常见优化/计算结果变量名，按重要性排序。
# 只查这些，避免 dir() 返回几百个内置变量淹没 LLM。
_L3_SNAPSHOT_VARS: list[str] = [
    # 优化结果
    "x_opt", "result", "res", "sol", "x_star", "opt_result",
    # 伸缩量
    "t_opt", "delta", "delta_r", "dr",
    # 目标函数
    "objective", "f_opt", "obj",
    # 初值
    "x0", "x_init",
    # 接收比
    "eta_parabolic", "eta_spherical", "ratio_adj", "ratio_base",
    # 节点坐标
    "nodes", "node_coords", "P", "coords",
]


async def _snapshot_kernel_vars(kernel: "JupyterRuntime") -> str:
    """P1-A: 查询 kernel 当前定义的变量，返回注入 L3 post hint 头部的快照字符串。

    只查 _L3_SNAPSHOT_VARS 白名单，避免污染上下文。
    未定义的变量跳过，不报错。
    返回格式示例：
        ## 当前 kernel 已定义变量（L3验证可直接使用）
        - x_opt = array([-6.134, 300.000])
        - x0 = array([0.0, 300.0])
        - objective = <function ...>
    """
    lines = []
    for name in _L3_SNAPSHOT_VARS:
        try:
            val = await kernel.get_var_repr(name, max_len=200)
        except Exception:
            continue
        if val and val != "__UNDEFINED__":
            lines.append(f"- {name} = {val}")
    if not lines:
        return ""
    return (
        "## 当前 kernel 已定义变量（L3验证可直接使用，无需重新定义）\n"
        + "\n".join(lines)
        + "\n\n**重要**：直接使用上方已存在的变量，不要重新定义或用示例值替代。"
    )


async def run_task(
    task: CoderTask,
    problem: ProblemSpec,
    sub: SubProblem,
    model: ModelSpec,
    *,
    llm: LLMCaller,
    kernel: JupyterRuntime,
    data_spec_md: str = "",
) -> CoderOutcome:
    """Execute one Coder task with repair loop.

    data_spec_md (P0-1, v0.6.5): pre-rendered DataSpec markdown appended to
    the user prompt so the LLM sees absolute file paths + domain rules.
    """
    cells: list[CodeCell] = []
    errors: list[str] = []
    saved_figures: list[str] = []
    success = False
    final_stdout = ""
    load_log: list[tuple[str, int]] = []     # P0-2: filled on first OK cell

    # P1-A: L3 post 验证 task 在执行前注入 kernel 变量快照。
    # 目的：让 LLM 知道当前 kernel 里实际定义了哪些优化/计算结果变量，
    # 避免 NameError → mock 数据绕过的循环。
    # 只对 purpose 含 "[L3验证]" 的 task 生效，其他 task 不影响。
    l3_hint_prefix = ""
    if task.purpose.startswith("[L3验证]"):
        l3_hint_prefix = await _snapshot_kernel_vars(kernel)

    # Build initial task context
    effective_task = task
    if l3_hint_prefix:
        new_hint = (l3_hint_prefix + "\n\n" + task.hint) if task.hint else l3_hint_prefix
        effective_task = CoderTask(
            sub_problem_id=task.sub_problem_id,
            purpose=task.purpose,
            hint=new_hint,
            produces=list(task.produces),
            task_type=task.task_type,
        )

    context = _task_context(problem, sub, model, effective_task)
    if data_spec_md:
        context = context + "\n\n" + data_spec_md
    messages = [
        {"role": "system", "content": CODER_SYSTEM_PROMPT},
        {"role": "user", "content": context},
    ]

    previous_code = ""

    # P11: 根据 task 类型选择 max_tokens 起始值
    # L3验证 task 输出短，用 4000；普通 task 用 6000
    is_l3 = task.purpose.startswith("[L3验证]")
    cur_max_tokens = CODER_MAX_TOKENS_L3 if is_l3 else CODER_MAX_TOKENS

    for attempt in range(MAX_REPAIR_ATTEMPTS + 1):
        # 1. Ask LLM for code
        req = LLMRequest(
            messages=messages,
            model="chat",
            temperature=0.2,
            max_tokens=cur_max_tokens,
            response_format="json_object",
        )
        resp = await llm(req)

        # P11: 截断检测 — output_tokens 接近 max_tokens 说明 JSON 被强制截断
        # 不走 repair loop（repair 会重送同样的截断响应），而是扩 token 预算重试
        if (resp.output_tokens >= cur_max_tokens * _TRUNCATION_RATIO
                and cur_max_tokens < _CODER_MAX_TOKENS_HARD_CAP):
            new_limit = min(cur_max_tokens + 2000, _CODER_MAX_TOKENS_HARD_CAP)
            errors.append(
                f"[attempt {attempt}] output truncated "
                f"({resp.output_tokens}>={int(cur_max_tokens*_TRUNCATION_RATIO)}) "
                f"— retrying with max_tokens={new_limit}"
            )
            cur_max_tokens = new_limit
            continue  # 直接重试，不走 JSON parse / repair 分支

        try:
            parsed = extract_json(resp.content)
        except ValueError as e:
            errors.append(f"[attempt {attempt}] JSON parse failed: {e}")
            # Give the model one reminder
            messages.append({"role": "assistant", "content": resp.content})
            messages.append(
                {
                    "role": "user",
                    "content": "你的上次输出无法解析为 JSON。请只输出一个有效的 JSON 对象。",
                }
            )
            continue

        code = str(parsed.get("code", "")).strip()
        purpose = str(parsed.get("purpose") or task.purpose)
        if not code:
            errors.append(f"[attempt {attempt}] LLM returned empty code")
            break
        previous_code = code

        # 2. Execute — P13: use per-task-type timeout
        exec_timeout = _task_timeout(task.task_type, is_l3=is_l3)
        kr = await kernel.execute(code, timeout_sec=exec_timeout)
        cell = CodeCell(
            cell_id=f"c_{uuid.uuid4().hex[:10]}",
            purpose=purpose,
            source=code,
            status=CellStatus.OK if kr.ok else CellStatus.ERROR,
            stdout=kr.stdout_text()[:8000],
            stderr=kr.stderr_text()[:4000],
            error_name=kr.error_name,
            error_value=kr.error_value,
            traceback=kr.traceback_text()[:6000],
            duration_sec=kr.duration_sec,
            retry_count=attempt,
        )
        cells.append(cell)
        saved_figures.extend(kr.saved_figures)

        if kr.ok:
            # P0: mock 检测 — 代码执行成功但使用了示例数据绕过真实计算
            # simulation task 豁免：Monte Carlo 仿真本身需要 np.random
            mock_label = _detect_mock(code) if task.task_type != "simulation" else None
            if mock_label:
                errors.append(
                    f"[attempt {attempt}] MockDataDetected({mock_label}): "
                    "代码使用了示例数据/随机占位符而非真实计算结果，"
                    "请从数据文件重新加载或重新执行前序计算步骤"
                )
                # 把 mock 检测结果作为 repair prompt 反馈给 LLM
                if attempt < MAX_REPAIR_ATTEMPTS:
                    mock_repair = (
                        f"代码执行成功，但检测到 mock 数据模式({mock_label})，"
                        "这违反了 P0 强制约束。\n\n"
                        f"## 问题代码片段\n```python\n{code[:1500]}\n```\n\n"
                        "## 修复要求\n"
                        "- 删除所有 `except NameError: variable = 示例值` 模式\n"
                        "- 删除所有 `np.random` 生成的假数据\n"
                        "- 删除所有硬编码占位符\n"
                        "- 从数据文件重新加载，或重新执行前序计算步骤获取真实变量\n"
                        "- 输出修正后的完整代码，JSON 格式不变"
                    )
                    messages.append({"role": "assistant", "content": resp.content})
                    messages.append({"role": "user", "content": mock_repair})
                    continue
                # 超过修复次数上限，标记失败
                break

            success = True
            final_stdout = kr.stdout_text()[-3000:]
            # P0-2: pull load log captured by the kernel monkey-patch.
            # fetch_load_log returns only entries new since last fetch, so
            # one call per task is correct. Failure to fetch ⇒ empty list,
            # not a crash.
            try:
                load_log = await kernel.fetch_load_log()
            except Exception:  # noqa: BLE001
                load_log = []
            break

        # 3. Failed — prepare repair prompt for next attempt
        errors.append(f"[attempt {attempt}] {kr.error_name}: {kr.error_value}")
        if attempt >= MAX_REPAIR_ATTEMPTS:
            break

        messages.append({"role": "assistant", "content": resp.content})
        messages.append({"role": "user", "content": _repair_prompt(code, kr)})

    # P5: 结构化验证 cell — 只在 task 成功且 task_type 有对应验证规则时执行。
    # record=False：不污染 notebook；失败不影响 success 标志。
    structured_metrics: dict | None = None
    if success and task.task_type in _VALIDATION_VARS:
        try:
            val_code = _build_validation_cell(task.task_type)
            val_kr = await kernel.execute(val_code, record=False, save_figures=False)
            structured_metrics = _parse_validation_output(val_kr.stdout_text())
        except Exception:  # noqa: BLE001
            structured_metrics = {}   # 提取失败 → 空 dict，不降级 L3

    return CoderOutcome(
        task=task,
        cells=cells,
        success=success,
        final_result_summary=final_stdout,
        saved_figures=saved_figures,
        errors_encountered=errors,
        load_log=load_log,
        structured_metrics=structured_metrics,
    )


async def plan_tasks_for_sub_problem(
    problem: ProblemSpec,
    sub: SubProblem,
    model: ModelSpec,
    *,
    llm: LLMCaller,
    data_spec_md: str = "",
    requires_baseline_override: bool | None = None,
) -> list[CoderTask]:
    """Ask the LLM to decompose one sub-problem into a sequence of Coder tasks.

    Typical plan for a CUMCM sub-problem:
      1. Load & inspect data
      2. Preprocessing (cleaning, encoding, missing values)
      3. Descriptive statistics / EDA
      4. Fit/solve the chosen model
      5. Validate / sensitivity analysis
      6. Save final results

    data_spec_md (P0-1, v0.6.5): pre-rendered DataSpec markdown appended to
    the planner prompt so the LLM sees absolute file paths + domain rules.

    requires_baseline_override (P1-2, v0.7): when not None, force the baseline
    constraint on/off regardless of the heuristic. Orchestrator computes this
    from state.data_spec.domain.rules.sub_problem_constraints.{sub_id}.
    """
    # P1-2 (v0.7): baseline constraint — inject when sub-problem is
    # prediction/classification (heuristic) or DataSpec says requires_baseline.
    needs_baseline = _sub_needs_baseline(sub, override=requires_baseline_override)
    baseline_block = ""
    if needs_baseline:
        baseline_block = """

**[P1-2 基线对照]** 本子问题属于预测/分类/策略评估类,任务列表必须**包含一个**"基线对照"任务:
  - 计算一个朴素基线;具体形态依题目领域而定:
    * 预测/时间序列 → 历史均值预测、随机游走、上一期值(persistence)
    * 分类 → 多数类、均匀随机、按类先验抽样
    * 策略/择时 → buy-and-hold、随机入场、固定权重
    * 回归 → 全样本均值/中位数预测
    * 网络/聚类 → 随机划分、按度数排序
  - 将策略/模型结果与基线做对比,print 出"模型 vs 基线"的差异(指标 + 差值)
  - 在 produces 里写 ["variable:baseline_result"] 或 ["table:baseline_comparison"]
  - 目的:让评委看到"模型是否优于朴素方法",而非只看绝对数字
不要把基线对照混在主求解任务里 — 必须是独立可见的一个 task。"""

    # P1-3 (v0.7): multi-CI requirement piggybacks on the same heuristic —
    # any sub-problem that benefits from a baseline is one where reporting
    # uncertainty matters. Forces ≥3 CI methods (Wilson + Clopper-Pearson +
    # Bootstrap for proportions, t + bootstrap + percentile for means) so a
    # single brittle estimate can't masquerade as a robust finding.
    multi_ci_block = ""
    if needs_baseline:
        multi_ci_block = """

**[P1-3 多重置信区间]** 假设检验任务里,**关键统计量**(比例 / 均值 / 回归系数 / 模型指标)必须**同时给出至少 3 种 95% 置信区间方法**:
  - 比例(P(...))场景:Wilson + Clopper-Pearson + Bootstrap
    (`statsmodels.stats.proportion.proportion_confint(method='wilson'|'beta')` + `scipy.stats.bootstrap`)
  - 均值场景:t 分布 CI(`scipy.stats.t.interval`) + Bootstrap percentile + Bootstrap BCa
  - 回归系数:Wald(标准误×临界值) + Bootstrap + 经验分布
  - 三个 CI 都 print 出来,带方法名,例:`Wilson 95% CI: [...]` `Clopper-Pearson 95% CI: [...]` `Bootstrap 95% CI: [...]`
  - 目的:看结果对方法的稳健性。三个 CI 高度重合 → 结论可靠;差异大 → 论文要讨论原因
不要只报一种 CI;评委需要看到方法间一致性。"""

    # P1-4 (v0.7): sensitivity-analysis requirement, same gate as P1-2/3.
    # Without this block the LLM tends to skip parameter perturbation and the
    # Writer falls back to a generic "we did not perform sensitivity" caveat.
    sensitivity_block = ""
    if needs_baseline:
        sensitivity_block = """

**[P1-4 灵敏度分析]** 任务列表必须**包含一个**专门做"参数扰动 / 灵敏度分析"的任务:
  - 选 1-3 个**关键参数**,依题目类型而定:
    * 统计模型 → 阈值、显著性水平、窗口长度、bootstrap 重抽次数
    * 优化模型 → 约束松紧、权重系数、初值
    * 物理/机理模型 → 已知常数(密度、摩擦系数、阻尼比),边界条件
    * 机器学习 → 超参数、训练集切分比例、正则化系数
  - 对每个参数做 ±10% / ±20% 或离散网格的扰动,**重新跑核心指标**
  - 输出"参数→指标变化"的对照表(print 表格 + 保存到 variable),例:
    `param=阈值, base=9.9, value=9.0, metric=0.4612 (Δ=-0.0117)`
  - 在 produces 里写 ["table:sensitivity"] 或 ["variable:sensitivity_df"]
  - 目的:让评委看到结论对参数选择的稳健性
不要把灵敏度分析合并到主求解任务里 — 必须是独立可见的 task。"""

    # P1-5 (v0.7): cross-cell data-consistency assertions, same gate.
    # Catches the SWUFE-class failure where task A says N=63109, task B
    # silently re-filters and reports N=58000, task C cites task A's number
    # — all three numbers print successfully, none of them agree.
    consistency_block = ""
    if needs_baseline:
        consistency_block = """

**[P1-5 一致性断言]** 涉及**样本量/筛选数**的任务必须用 `assert` 把关键数字写死:
  - 关键 task 末尾(载入 / 筛选 / 信号生成 / 假设检验)用 `assert len(df) == N` 形式锁定
    例:`N_events = len(df_events); assert N_events > 100, f"事件样本量 {N_events} 异常,请核对筛选逻辑"`
  - **任务序列末尾**(最后一个 task)新增"汇总核对"步骤:重新打印每个关键变量 + len,
    确保贯穿 task 的 N 在最后一刻仍未漂移
    例:`print(f"FINAL N_events={len(df_events)}, N_test={len(df_test)}, metric={p_hat:.4f}")`
  - 目的:防止 task 之间筛选/截断悄悄改了样本,论文里出现互相矛盾的 N
不要靠"看 stdout 自己核对" — 用 assert 让 kernel 直接抛错强制 self-repair。"""

    prompt = f"""你要把一个国赛子问题的代码工作拆成一串顺序任务,给 Coder agent 逐项执行。

# 子问题
{sub.id}: {sub.statement[:400]}

# 选定模型
{model.chosen}
{model.formulation_explanation[:400]}

# 可用数据文件
{chr(10).join(f"- {df.filename} ({df.format})" for df in problem.data_files) or "(无)"}

# 任务
拆成 3-6 个任务。每个任务应当可以由一段代码(50-200 行)完成。
任务之间应该有清晰的数据依赖(task2 用 task1 产生的变量)。

**[v3 task_type 标注]** 每个任务必须给一个 task_type 标签(从下列枚举中选一个,不在表内的写 other):
  - `optimization`     调用任何优化算法(SQP/GA/SA/PSO/Bayesian/cvxpy/pulp/手写循环)
  - `pde-solve`        求解 PDE(有限差分/有限元/谱方法/Crank-Nicolson)
  - `hypothesis-test`  假设检验 / CI / p-value
  - `fitting`          参数拟合 / 回归 / 标定
  - `simulation`       仿真 / ODE 求解 / Monte Carlo
  - `other`            其他(数据加载、清洗、画图、汇总)

**[P0-4 强约束]** 任务列表必须**至少包含一个**专门做"假设检验 + 置信区间"的任务,
该任务应:
  - 用 scipy.stats(binomtest / ttest_1samp / ttest_ind / chi2_contingency 等)
  - 输出 H0/H1 文字、统计量值、p-value、95% 置信区间;**全部 print 出来**(供 Writer 引用)
  - 在 produces 里至少写 ["table:hypothesis_test"] 或 ["variable:p_value"]
不要把假设检验混在"主求解"任务里跳过 — 必须是独立可见的一个 task,这样 Writer 才能直接引用。{multi_ci_block}{baseline_block}{sensitivity_block}{consistency_block}

输出 JSON:
{{
  "tasks": [
    {{"purpose": "简短目的", "task_type": "optimization|pde-solve|hypothesis-test|fitting|simulation|other", "hint": "具体方法/注意点", "produces": ["variable:df_clean", "table", "figure"]}},
    ...
  ]
}}"""
    if data_spec_md:
        prompt = prompt + "\n\n" + data_spec_md
    req = LLMRequest(
        messages=[
            {"role": "system", "content": "你是建模任务规划师,输出严格 JSON。"},
            {"role": "user", "content": prompt},
        ],
        model="chat",
        temperature=0.2,
        max_tokens=2500,
        response_format="json_object",
    )
    # Protect the pipeline: if the planner returns malformed JSON or the LLM
    # errors out, we fall through with an empty plan. stage_code logs a warning
    # and moves on rather than aborting all remaining sub-problems.
    try:
        resp = await llm(req)
        parsed = extract_json(resp.content)
    except Exception:
        return []
    raw_tasks = parsed.get("tasks", [])
    out: list[CoderTask] = []
    for item in raw_tasks:
        if not isinstance(item, dict) or not item.get("purpose"):
            continue
        # v3 (Phase 1.3): task_type enum,LLM 输出不在白名单时落 other
        from ..runtime.instincts import TASK_TYPES
        raw_type = str(item.get("task_type", "other")).strip().lower()
        task_type = raw_type if raw_type in TASK_TYPES else "other"
        # P2-6: 核心计算类 task 自动标记 critical — fail 后跳过后续 task
        critical = task_type in _CRITICAL_TASK_TYPES
        out.append(
            CoderTask(
                sub_problem_id=sub.id,
                purpose=str(item["purpose"]),
                hint=str(item.get("hint", "")),
                produces=[str(x) for x in (item.get("produces") or [])],
                task_type=task_type,
                critical=critical,
            )
        )

    # Apply hard caps. If the LLM over-plans, we trim from the tail (keep the
    # earliest tasks because they set up state the later ones depend on).
    # If the LLM under-plans (0 or 1 task), leave it — the Coder can still
    # produce something, and `stage_code` logs a warning on empty.
    if len(out) > MAX_PLANNED_TASKS_PER_SUB:
        out = out[:MAX_PLANNED_TASKS_PER_SUB]

    # v3 (Phase 1.3): L3 deterministic 拼接 — 扫每个 task 的 task_type,
    # 命中 L3 trigger_task_type 则在该 task 后插入一个验证 task。
    # 这是"硬注入",不依赖 LLM 自觉(2020A 已证明 system prompt 反说指导无效)。
    # v3.1 (Phase 2.2): 支持 inject_mode=pre 的实现模板(把 action 拼到 task.hint 头部)
    out = _augment_with_l3(out, sub.id, domain=sub.domain)

    return out


def _augment_with_l3(
    tasks: list[CoderTask],
    sub_id: str,
    *,
    domain: str | None = None,
) -> list[CoderTask]:
    """L3 双模式注入 + L2 域级 pre 注入。(P2-5 扩展)

    - inject_mode=pre (L3): L3.action 作为代码模板拼到匹配 task 的 hint 头部
    - inject_mode=post (L3, 默认): L3.action 作为新的验证 task 拼到匹配 task 之后
    - L2 coder pre (P2-5): inject_at 包含 'code' 的 L2 instinct 拼到第一个 task 的 hint 头部
      (不按 task_type 过滤,只按 domain 过滤;确保几何约束等领域规则直达 Coder)

    与 plan_tasks 主流程解耦,方便单测。失败(经验库读不到)时返回原列表,
    不阻断 pipeline — instinct 注入是增强,不该让原本能跑的任务列表崩。
    """
    try:
        from ..runtime.instincts import load_instincts, select_l3_for_task, select_l2_for_coder

        instincts = load_instincts()
    except Exception:
        return tasks
    if not instincts:
        return tasks

    # P2-5: L2 域级 pre 注入 — 把 inject_at 包含 'code' 的 L2 instinct 拼到第一个 task
    l2_coder_hits = select_l2_for_coder(instincts, domain=domain)
    l2_prefix = ""
    if l2_coder_hits:
        parts = []
        for l2 in l2_coder_hits:
            parts.append(f"[L2领域规则 {l2.id}] {l2.trigger}\n{l2.action.strip()}")
        l2_prefix = "\n\n".join(parts)

    augmented: list[CoderTask] = []
    seen_post_ids: set[str] = set()           # 同 sub 内同一 post-mode L3 只插一次
    seen_pre_ids: set[str] = set()            # 同 sub 内同一 pre-mode 模板只拼一次
    l2_injected = False                       # L2 coder pre 只注入到第一个 task
    for t in tasks:
        l3_hits = select_l3_for_task(
            instincts, t.task_type,
            purpose=t.purpose, hint=t.hint, domain=domain,
        )
        # pre-mode: 把模板拼到 hint 头部,task 本身保留(不复制)
        pre_templates: list[str] = []
        for l3 in l3_hits:
            if l3.inject_mode != "pre":
                continue
            if l3.id in seen_pre_ids:
                continue
            seen_pre_ids.add(l3.id)
            pre_templates.append(
                f"[L3模板 {l3.id}] {l3.trigger}\n{l3.action.strip()}"
            )
        # P2-5: 第一个 task 额外拼 L2 coder prefix
        if not l2_injected and l2_prefix:
            pre_templates.insert(0, l2_prefix)
            l2_injected = True
        if pre_templates:
            augmented_hint = "\n\n".join(pre_templates) + "\n\n" + t.hint
            t = CoderTask(
                sub_problem_id=t.sub_problem_id,
                purpose=t.purpose,
                hint=augmented_hint,
                produces=list(t.produces),
                task_type=t.task_type,
            )
        augmented.append(t)
        # post-mode: 拼验证 task 到原 task 之后
        for l3 in l3_hits:
            if l3.inject_mode != "post":
                continue
            if l3.id in seen_post_ids:
                continue
            seen_post_ids.add(l3.id)
            augmented.append(
                CoderTask(
                    sub_problem_id=sub_id,
                    purpose=f"[L3验证] {l3.id}: {l3.trigger}",
                    hint=l3.action.strip(),
                    produces=[],
                    task_type="other",        # 验证 task 自身不再触发新 L3
                )
            )
    return augmented


# 向后兼容别名 — 旧测试可能直接 import _append_l3_validation_tasks
_append_l3_validation_tasks = _augment_with_l3


# P1-2 (v0.7): per-sub-problem baseline requirement. Heuristic by default
# (prediction/classification → needs baseline), DataSpec can force-on/off via
# sub_problem_constraints.{Q}.requires_baseline. The orchestrator computes the
# resolved bool from state.data_spec and passes it as `requires_baseline` —
# this keeps coder.py free of DataSpec parsing concerns.
_BASELINE_HEURISTIC_TYPES = {ProblemType.PREDICTION, ProblemType.CLASSIFICATION}


def _sub_needs_baseline(
    sub: SubProblem,
    *,
    override: bool | None = None,
) -> bool:
    """Return whether this sub-problem should produce a baseline comparison.

    Heuristic: any prediction/classification problem needs a baseline.
    DataSpec override (when not None) takes precedence over the heuristic.
    """
    if override is not None:
        return override
    return any(t in _BASELINE_HEURISTIC_TYPES for t in sub.problem_types)
