"""Jupyter kernel manager for stateful code execution.

Design:
- One kernel per paper_slug (isolated workspace).
- Variables persist across executions (pandas DataFrames loaded once, reused).
- Captures stdout/stderr/errors/display_data (for figures).
- Writes execution history to a real .ipynb file so users can open it in Jupyter.
- On-disk layout:
    workspace/{slug}/notebook.ipynb
    workspace/{slug}/outputs/figures/*.png
    workspace/{slug}/outputs/tables/*.csv
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from pathlib import Path
from typing import Any

import nbformat
from jupyter_client.manager import AsyncKernelManager


class KernelExecutionError(Exception):
    """Raised when a cell fails in a way the agent should see."""


class KernelResult:
    """Structured result from executing one piece of code."""

    def __init__(self) -> None:
        self.stdout: list[str] = []
        self.stderr: list[str] = []
        self.error_name: str = ""
        self.error_value: str = ""
        self.traceback: list[str] = []
        self.display_data: list[dict[str, Any]] = []   # figures, rich repr
        self.execute_result: list[dict[str, Any]] = []  # return value
        self.saved_figures: list[str] = []              # png paths written to disk
        self.duration_sec: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.error_name

    def stdout_text(self) -> str:
        return "".join(self.stdout)

    def stderr_text(self) -> str:
        return "".join(self.stderr)

    def traceback_text(self) -> str:
        return "\n".join(self.traceback)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stdout": self.stdout_text(),
            "stderr": self.stderr_text(),
            "error_name": self.error_name,
            "error_value": self.error_value,
            "traceback": self.traceback_text(),
            "saved_figures": self.saved_figures,
            "duration_sec": self.duration_sec,
        }


class JupyterRuntime:
    """Stateful Jupyter kernel bound to a workspace directory.

    Lifecycle:
      runtime = JupyterRuntime(workspace)
      await runtime.start()
      result = await runtime.execute("x = 1 + 1")
      runtime.save_notebook()
      await runtime.stop()
    """

    _BOOTSTRAP = """\
import os, sys, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# Optional polars import (P1-6, available when installed).
try:
    import polars as pl
    _polars_ok = True
except ImportError:
    _polars_ok = False

# Chinese font detection — try common system fonts, report which one won.
# CUMCM papers must render Chinese in figure labels/titles or they fail review.
import matplotlib.font_manager as _fm
_candidates = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Zen Hei',
               'Noto Sans CJK SC', 'Source Han Sans SC',
               'Arial Unicode MS', 'PingFang SC', 'Heiti SC']
_available = {f.name for f in _fm.fontManager.ttflist}
_chosen_font = None
for _f in _candidates:
    if _f in _available:
        _chosen_font = _f
        break
if _chosen_font is not None:
    matplotlib.rcParams['font.sans-serif'] = [_chosen_font]
    matplotlib.rcParams['axes.unicode_minus'] = False
    print(f'[mcm kernel] Chinese font ready: {_chosen_font}')
else:
    print('[mcm kernel] WARNING: no Chinese font found. Figures with Chinese labels will show tofu boxes.')
    print('[mcm kernel] Install one of: ' + ', '.join(_candidates[:4]))

# v0.7.3: publication-style defaults — matches CUMCM 一等奖 papers (white bg,
# subtle grid, no top/right spines, DPI 200). Coder/Plotter inherits this so
# every saved figure looks consistent without needing per-call boilerplate.
matplotlib.rcParams.update({
    'figure.dpi': 200,
    'savefig.dpi': 200,
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'white',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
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
    'grid.linestyle': '--',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
    'legend.frameon': True,
    'legend.framealpha': 0.9,
    'legend.edgecolor': '0.8',
    'figure.autolayout': True,
})

# P0-2 (v0.6.5): data load log + monkey-patch on pandas/polars readers.
# Each successful read appends (resolved_absolute_path, row_count) to the global.
# stage_code post-validation uses this to detect "Coder hallucinated N=5000".
_mcm_load_log = []

def _mcm_log_load(path, n_rows):
    try:
        from pathlib import Path as _P
        _abs = str(_P(str(path)).expanduser().resolve())
    except Exception:
        _abs = str(path)
    _mcm_load_log.append((_abs, int(n_rows)))

_pd_read_parquet_orig = pd.read_parquet
def _mcm_pd_read_parquet(path, *args, **kwargs):
    _r = _pd_read_parquet_orig(path, *args, **kwargs)
    _mcm_log_load(path, len(_r))
    return _r
pd.read_parquet = _mcm_pd_read_parquet

_pd_read_csv_orig = pd.read_csv
def _mcm_pd_read_csv(path, *args, **kwargs):
    _r = _pd_read_csv_orig(path, *args, **kwargs)
    _mcm_log_load(path, len(_r))
    return _r
pd.read_csv = _mcm_pd_read_csv

_pd_read_excel_orig = pd.read_excel
def _mcm_pd_read_excel(path, *args, **kwargs):
    _r = _pd_read_excel_orig(path, *args, **kwargs)
    _mcm_log_load(path, len(_r))
    return _r
pd.read_excel = _mcm_pd_read_excel

if _polars_ok:
    _pl_read_parquet_orig = pl.read_parquet
    def _mcm_pl_read_parquet(path, *args, **kwargs):
        _r = _pl_read_parquet_orig(path, *args, **kwargs)
        _mcm_log_load(path, _r.height)
        return _r
    pl.read_parquet = _mcm_pl_read_parquet

    _pl_read_csv_orig = pl.read_csv
    def _mcm_pl_read_csv(path, *args, **kwargs):
        _r = _pl_read_csv_orig(path, *args, **kwargs)
        _mcm_log_load(path, _r.height)
        return _r
    pl.read_csv = _mcm_pl_read_csv

print('[mcm kernel] ready. cwd=', os.getcwd(), 'polars=', _polars_ok)

# P2-9: load_attachment() injected into every kernel session globally.
# All tasks can call load_attachment() directly without redefining it.
def _first_row_is_header(df):
    # Returns True if the first data row looks like a header row (Chinese titles, units, etc.)
    # Guard: if current column names already contain Chinese / brackets, pandas already
    # read the header correctly -- don't promote the first data row again.
    # Cases:
    #   Should promote  (no Chinese cols, data row has Chinese): '节点编号' in df.iloc[0]
    #   Should NOT      (cols already Chinese like '问题','频率'): 问题1 in df.iloc[0] is data
    #   Should NOT      (data like 'A0','B1'): short alphanumeric, no Chinese
    if len(df) == 0:
        return False
    import re as _re
    header_pattern = _re.compile(r'[一-鿿（）【】()\\[\\]°%]')
    # If existing column names already contain meaningful Chinese strings, pandas already
    # used the header row -- don't re-promote.
    existing_cols_str = ' '.join(str(c) for c in df.columns)
    if header_pattern.search(existing_cols_str):
        return False  # columns already have Chinese titles -> header already applied
    has_header_str = False
    all_look_like_data = True
    for val in df.iloc[0]:
        if not isinstance(val, str) or not val.strip():
            continue
        if header_pattern.search(val):
            has_header_str = True
        else:
            if not _re.fullmatch(r'[A-Za-z][0-9]{0,3}', val.strip()):
                all_look_like_data = False
    return has_header_str or not all_look_like_data

def load_attachment(filename, sheet_name=0, header=0):
    # Unified attachment reader: handles GBK/UTF-8 CSV + xlsx first-row-as-header.
    # Traps: (1) CSV without encoding=gbk -> garbled column names -> KeyError
    #        (2) xlsx where row 0 is a title string, not data -> object dtype -> TypeError
    #        (3) multi-block xlsx with NaN separator column -> all_object check misses it
    if str(filename).endswith('.csv'):
        try:
            _df = _pd_read_csv_orig(filename, encoding='gbk', header=header)
        except UnicodeDecodeError:
            _df = _pd_read_csv_orig(filename, encoding='utf-8-sig', header=header)
        _mcm_log_load(filename, len(_df))
    else:
        _df = _pd_read_excel_orig(filename, sheet_name=sheet_name, header=header)
        _mcm_log_load(filename, len(_df))
    _df.columns = _df.columns.astype(str).str.strip()
    # Handle duplicate column names before to_numeric
    if _df.columns.duplicated().any():
        seen = {}
        new_cols = []
        for c in _df.columns:
            if c in seen:
                seen[c] += 1
                new_cols.append(f'{c}.{seen[c]}')
            else:
                seen[c] = 0
                new_cols.append(c)
        _df.columns = new_cols
    if _first_row_is_header(_df):
        _new_cols = _df.iloc[0].astype(str).str.strip().tolist()
        _df = _df.iloc[1:].reset_index(drop=True)
        _df.columns = _new_cols
        # P17: 提升 header 后可能出现新的重复列名，再次去重
        if pd.Index(_new_cols).duplicated().any():
            _seen2 = {}
            _dedup2 = []
            for _c2 in _new_cols:
                if _c2 in _seen2:
                    _seen2[_c2] += 1
                    _dedup2.append(f'{_c2}.{_seen2[_c2]}')
                else:
                    _seen2[_c2] = 0
                    _dedup2.append(_c2)
            _df.columns = _dedup2
        for _col in _df.columns:
            # P17: 双重保护 — 去重后 _df[_col] 仍可能返回 DataFrame（极端边缘情况）
            _val = _df[_col]
            if isinstance(_val, pd.DataFrame):
                _val = _val.iloc[:, 0]
            _df[_col] = pd.to_numeric(_val, errors='coerce')
        print(f'[load_attachment] {filename}: first row promoted to header')
    else:
        for _col in _df.columns:
            # P17: 保护 — 重复列名时 _df[_col] 返回 DataFrame（无 .dtype 属性）
            _val = _df[_col]
            if isinstance(_val, pd.DataFrame):
                _val = _val.iloc[:, 0]
            if _val.dtype == object:
                _conv = pd.to_numeric(_val, errors='coerce')
                if _conv.notna().sum() > 0:
                    _df[_col] = _conv
    print(f'[load_attachment] {filename}: shape={_df.shape} cols={_df.columns.tolist()[:6]}')
    print(f'  dtypes={ {c: str(_df[c].dtype) for c in _df.columns} }')
    return _df

print('[mcm kernel] load_attachment() ready.')

# P3-C: FAST 2021A Q3 ray-tracing function injected globally.
# compute_reception_ratio(nodes_dict, panels_df, k_in, feed_pos, feed_radius) -> float
# History: v2~v9 (9 runs) all failed Q3 reception ratio via LLM-written code.
# Bootstrap injection (same pattern as load_attachment) forces LLM to CALL this
# rather than rewrite it from scratch.
def _trace_panel_fast(p1, p2, p3, k_in, feed_pos, feed_radius):
    # Mirror-reflect one triangular panel; return (hit, proj_area).
    center = (p1 + p2 + p3) / 3.0
    v1 = p2 - p1; v2 = p3 - p1
    normal = np.cross(v1, v2)
    norm_len = np.linalg.norm(normal)
    if norm_len < 1e-10:
        return False, 0.0
    normal /= norm_len
    if np.dot(normal, -k_in) < 0:
        normal = -normal
    cos_i = np.dot(-k_in, normal)
    if cos_i <= 0:
        return False, 0.0
    k_ref = k_in + 2 * cos_i * normal
    k_ref = k_ref / (np.linalg.norm(k_ref) + 1e-12)
    n_feed = -k_in
    denom = np.dot(k_ref, n_feed)
    if abs(denom) < 1e-10:
        return False, 0.0
    t = np.dot(feed_pos - center, n_feed) / denom
    if t < 0:
        return False, 0.0
    hit_point = center + t * k_ref
    dist = np.linalg.norm(hit_point - feed_pos)
    hit = bool(dist <= feed_radius)
    area = 0.5 * norm_len * cos_i
    return hit, area

def compute_reception_ratio(nodes_dict, panels_df, k_in, feed_pos, feed_radius):
    # Compute reception ratio for FAST reflector.
    # nodes_dict: {node_id: np.array([x,y,z])}  — keys should match panels_df IDs
    # panels_df: DataFrame with columns [col0=n1, col1=n2, col2=n3]
    # NOTE: node IDs in panels_df may be strings (e.g. 'A0'); ensure nodes_dict keys are also strings.
    total_area = 0.0; received_area = 0.0; valid = 0
    cols = panels_df.columns.tolist()
    # Build string-keyed lookup to avoid float/str mismatch after load_attachment's to_numeric
    nodes_str = {str(k): v for k, v in nodes_dict.items()}
    for _, row in panels_df.iterrows():
        n1 = str(row[cols[0]]) if not (isinstance(row[cols[0]], float) and np.isnan(row[cols[0]])) else None
        n2 = str(row[cols[1]]) if not (isinstance(row[cols[1]], float) and np.isnan(row[cols[1]])) else None
        n3 = str(row[cols[2]]) if not (isinstance(row[cols[2]], float) and np.isnan(row[cols[2]])) else None
        if n1 is None or n2 is None or n3 is None: continue
        if n1 not in nodes_str or n2 not in nodes_str or n3 not in nodes_str:
            continue
        p1, p2, p3 = nodes_str[n1], nodes_str[n2], nodes_str[n3]
        hit, area = _trace_panel_fast(p1, p2, p3, k_in, feed_pos, feed_radius)
        total_area += area
        if hit:
            received_area += area
        valid += 1
    ratio = received_area / total_area if total_area > 0 else 0.0
    print(f'[compute_reception_ratio] valid_panels={valid} total_area={total_area:.1f} received={received_area:.1f} ratio={ratio:.6f}')
    return ratio

def compute_fast_reception_ratio(nodes_dict, panels_df, alpha_deg, beta_deg):
    # Convenience wrapper for FAST 2021A with correct physical parameters.
    # alpha_deg: azimuth angle of the celestial body (degrees), e.g. 0 for Q1, 36.795 for Q3
    # beta_deg: elevation angle (degrees), e.g. 90 for Q1, 78.169 for Q3
    # Returns reception ratio (float, 0~1).
    #
    # Physical parameters (fixed for FAST 2021A):
    #   R = 300.4 m (sphere radius)
    #   F = 0.466 * R = 139.8 m (focal length)
    #   feed_radius = 0.5 * F = 69.9 m (feed cabin effective radius, approx)
    #   feed_pos = focal point of paraboloid along observation axis
    R = 300.4
    F = 0.466 * R  # = 139.8 m
    feed_radius = 0.5 * F  # 69.9 m — effective reception radius
    alpha = np.radians(alpha_deg)
    beta  = np.radians(beta_deg)
    # Incident direction (from celestial body toward ground)
    k_in = -np.array([np.cos(beta)*np.cos(alpha), np.cos(beta)*np.sin(alpha), np.sin(beta)])
    # Feed cabin position: focal point of the working paraboloid, along the axis
    # Approximate: ~(R - F) along -k_in from origin
    feed_pos = (R - F) * (-k_in)
    print(f'[FAST Q3] alpha={alpha_deg}deg beta={beta_deg}deg k_in={np.round(k_in,3)} feed_pos={np.round(feed_pos,1)} feed_radius={feed_radius:.1f}m')
    return compute_reception_ratio(nodes_dict, panels_df, k_in, feed_pos, feed_radius)

print('[mcm kernel] compute_reception_ratio() + compute_fast_reception_ratio() ready.')
"""

    def __init__(self, workspace: Path | str, *, kernel_name: str = "python3",
                 cwd: Path | str | None = None):
        """
        workspace: where notebook + figures + tables get persisted.
        cwd (P0-2, v0.6.5): kernel's runtime working dir for relative paths.
            Defaults to workspace; pass `data_dir` here to make relative
            `pd.read_parquet('foo.parquet')` resolve against the user's data
            folder. This is the most surgical fix for the "Coder writes
            relative path → kernel can't find file → LLM falls back to
            hallucinated mock data" failure mode.
        """
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.figures_dir = self.workspace / "outputs" / "figures"
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir = self.workspace / "outputs" / "tables"
        self.tables_dir.mkdir(parents=True, exist_ok=True)

        self._cwd = Path(cwd).expanduser().resolve() if cwd is not None else self.workspace

        self._km: AsyncKernelManager | None = None
        self._kc: Any = None
        self._kernel_name = kernel_name
        self._cells_history: list[nbformat.NotebookNode] = []
        # P0-2: per-execution baseline of _mcm_load_log size, for diff capture.
        self._load_log_total_seen = 0
        # P7: restart tracking — how many times the kernel has been auto-restarted
        # after a crash. Surfaced in blame reports for accountability.
        self.restart_count: int = 0

    async def start(self) -> None:
        self._km = AsyncKernelManager(kernel_name=self._kernel_name)
        await self._km.start_kernel(cwd=str(self._cwd))
        self._kc = self._km.client()
        self._kc.start_channels()
        await self._kc.wait_for_ready(timeout=60)
        # Bootstrap: chdir + common imports + font
        boot = await self.execute(self._BOOTSTRAP, record=False)
        if not boot.ok:
            raise RuntimeError(f"Kernel bootstrap failed: {boot.error_value}\n{boot.traceback_text()}")

    async def _restart_kernel(self) -> None:
        """P7: 检测到 kernel 死亡后原地重启并重跑 bootstrap。

        重启后 kernel 状态清空（所有变量丢失）。调用方（execute）
        会把这次执行当作普通 KernelDeadError 返回，让 Coder 的 repair
        loop 处理后续 NameError。

        重启失败（bootstrap 跑不通）时抛 RuntimeError，让 stage_code
        的 finally 正常 stop，不再重试。
        """
        import logging as _log
        log = _log.getLogger("mcm.kernel")
        log.warning("kernel dead — attempting restart (count=%d)", self.restart_count + 1)
        try:
            if self._kc is not None:
                self._kc.stop_channels()
        except Exception:
            pass
        if self._km is not None:
            try:
                await self._km.restart_kernel(now=True)
            except Exception as e:
                raise RuntimeError(f"Kernel restart failed: {e}") from e
        self._kc = self._km.client()  # type: ignore[union-attr]
        self._kc.start_channels()
        await self._kc.wait_for_ready(timeout=60)
        # 重跑 bootstrap：恢复 load_attachment / compute_fast_reception_ratio 等注入
        boot = await self.execute(self._BOOTSTRAP, record=False)
        if not boot.ok:
            raise RuntimeError(
                f"Kernel restart bootstrap failed: {boot.error_value}\n{boot.traceback_text()}"
            )
        # load_log 计数器重置（kernel 重启后变量全丢，计数器必须跟着重置）
        self._load_log_total_seen = 0
        self.restart_count += 1
        log.info("kernel restarted successfully (restart_count=%d)", self.restart_count)

    async def stop(self) -> None:
        if self._kc is not None:
            self._kc.stop_channels()
        if self._km is not None:
            await self._km.shutdown_kernel(now=False)
        self._km = None
        self._kc = None

    async def interrupt(self) -> None:
        if self._km is not None:
            await self._km.interrupt_kernel()

    async def execute(
        self,
        code: str,
        *,
        timeout_sec: float = 120.0,
        record: bool = True,
        save_figures: bool = True,
    ) -> KernelResult:
        """Execute code in the kernel, wait for idle, collect all messages.

        Returns a KernelResult even on error; check result.ok.

        P7: 在发送 execute 请求前检测 kernel 是否存活。
        kernel 死亡时自动重启（_restart_kernel），然后返回一个
        KernelDeadError 结果——不执行代码，让 Coder repair loop 处理。
        这样避免了"死 kernel 每次超时 120s × MAX_REPAIR_ATTEMPTS 次"
        的连锁延迟（最坏情况 480s per task）。
        """
        if self._kc is None:
            raise RuntimeError("Kernel not started")

        # P7: 存活检测 — jupyter_client AsyncKernelManager.is_alive() 是 async
        if self._km is not None:
            try:
                alive = await self._km.is_alive()
            except Exception:
                alive = False
            if not alive:
                restart_result = KernelResult()
                try:
                    await self._restart_kernel()
                    # 重启成功，但本次 task 的代码没有执行（kernel 状态已清空）。
                    # 返回一个明确的错误让 Coder repair loop 感知到变量丢失。
                    restart_result.error_name = "KernelDeadError"
                    restart_result.error_value = (
                        f"Kernel was dead and has been restarted (restart #{self.restart_count}). "
                        "All kernel variables have been lost. "
                        "Please reload data files and recompute from scratch."
                    )
                except RuntimeError as e:
                    restart_result.error_name = "KernelRestartFailed"
                    restart_result.error_value = str(e)
                return restart_result

        result = KernelResult()
        start = time.monotonic()

        msg_id = self._kc.execute(code, store_history=True, allow_stdin=False)
        deadline = start + timeout_sec

        # Drain iopub until idle for this request
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                try:
                    await self._km.interrupt_kernel()  # type: ignore[union-attr]
                except Exception:
                    pass
                result.error_name = "TimeoutError"
                result.error_value = f"Execution exceeded {timeout_sec}s"
                break
            try:
                msg = await asyncio.wait_for(self._kc.get_iopub_msg(), timeout=remaining)
            except asyncio.TimeoutError:
                continue

            parent = msg.get("parent_header", {})
            if parent.get("msg_id") != msg_id:
                continue

            msg_type = msg.get("msg_type")
            content = msg.get("content", {})

            if msg_type == "stream":
                text = content.get("text", "")
                if content.get("name") == "stderr":
                    result.stderr.append(text)
                else:
                    result.stdout.append(text)

            elif msg_type == "error":
                result.error_name = content.get("ename", "Error")
                result.error_value = content.get("evalue", "")
                result.traceback = content.get("traceback", [])

            elif msg_type == "display_data":
                data = content.get("data", {})
                result.display_data.append(data)
                if save_figures and "image/png" in data:
                    path = self._save_png(data["image/png"])
                    result.saved_figures.append(str(path))

            elif msg_type == "execute_result":
                data = content.get("data", {})
                result.execute_result.append(data)
                if save_figures and "image/png" in data:
                    path = self._save_png(data["image/png"])
                    result.saved_figures.append(str(path))

            elif msg_type == "status":
                if content.get("execution_state") == "idle":
                    break

        result.duration_sec = time.monotonic() - start

        if record:
            cell = nbformat.v4.new_code_cell(source=code)
            outputs: list[Any] = []
            if result.stdout:
                outputs.append(nbformat.v4.new_output(
                    "stream", name="stdout", text=result.stdout_text()
                ))
            if result.stderr:
                outputs.append(nbformat.v4.new_output(
                    "stream", name="stderr", text=result.stderr_text()
                ))
            for dd in result.display_data:
                outputs.append(nbformat.v4.new_output("display_data", data=dd, metadata={}))
            for er in result.execute_result:
                outputs.append(nbformat.v4.new_output(
                    "execute_result", data=er, metadata={}, execution_count=None,
                ))
            if not result.ok:
                outputs.append(nbformat.v4.new_output(
                    "error",
                    ename=result.error_name,
                    evalue=result.error_value,
                    traceback=result.traceback,
                ))
            cell.outputs = outputs
            self._cells_history.append(cell)

        return result

    def _save_png(self, b64: str) -> Path:
        """Decode and save a base64 PNG to figures_dir. Returns path."""
        filename = f"fig_{uuid.uuid4().hex[:10]}.png"
        path = self.figures_dir / filename
        path.write_bytes(base64.b64decode(b64))
        return path

    def save_notebook(self, path: Path | None = None) -> Path:
        """Persist execution history as a real .ipynb file."""
        target = path or self.workspace / "notebook.ipynb"
        nb = nbformat.v4.new_notebook()
        nb.cells = list(self._cells_history)
        nb.metadata = {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": self._kernel_name,
            },
        }
        with target.open("w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        return target

    async def get_var_repr(self, name: str, *, max_len: int = 2000) -> str:
        """Fetch a compact repr of a variable from the running kernel."""
        code = (
            f"try:\n"
            f"    _v = {name}\n"
            f"    _r = repr(_v)\n"
            f"    print(_r[:{max_len}])\n"
            f"except NameError:\n"
            f"    print('__UNDEFINED__')\n"
        )
        r = await self.execute(code, record=False, save_figures=False)
        return r.stdout_text().strip()

    async def fetch_load_log(self) -> list[tuple[str, int]]:
        """P0-2: pull (path, row_count) entries appended since last fetch.

        The kernel-side `_mcm_load_log` is monotonic across all cells; we
        diff against the last seen size so each call returns ONLY entries
        produced by cells run after the prior fetch. Caller (Coder) calls
        this once after every cell to attribute loads to the right task.
        """
        if self._kc is None:
            return []
        # Print only the slice [_load_log_total_seen:], JSON-encoded.
        code = (
            f"import json as _j\n"
            f"_slice = _mcm_load_log[{self._load_log_total_seen}:]\n"
            f"print('__MCM_LOAD_LOG_BEGIN__')\n"
            f"print(_j.dumps(_slice, ensure_ascii=False))\n"
            f"print('__MCM_LOAD_LOG_END__')\n"
        )
        r = await self.execute(code, record=False, save_figures=False)
        if not r.ok:
            return []
        out = r.stdout_text()
        try:
            payload = out.split("__MCM_LOAD_LOG_BEGIN__", 1)[1]
            payload = payload.split("__MCM_LOAD_LOG_END__", 1)[0].strip()
            import json as _json
            entries = _json.loads(payload)
        except (IndexError, ValueError):
            return []
        # Coerce to list of tuples; advance baseline.
        result: list[tuple[str, int]] = [
            (str(e[0]), int(e[1])) for e in entries
            if isinstance(e, (list, tuple)) and len(e) == 2
        ]
        self._load_log_total_seen += len(result)
        return result
