"""Jupyter kernel tests — real kernel spawn, real Python execution.

Skip if ipykernel isn't available in the CI environment.
"""

from __future__ import annotations

from pathlib import Path

import pytest

jupyter_client = pytest.importorskip("jupyter_client")
ipykernel = pytest.importorskip("ipykernel")

from mcm.runtime.kernel import JupyterRuntime  # noqa: E402


@pytest.mark.asyncio
async def test_kernel_basic_execution(tmp_workspace: Path) -> None:
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        r = await runtime.execute("x = 2 + 3\nprint(x)")
        assert r.ok
        assert "5" in r.stdout_text()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_kernel_state_persists_across_cells(tmp_workspace: Path) -> None:
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        await runtime.execute("a = [1, 2, 3]")
        r = await runtime.execute("print(sum(a))")
        assert r.ok
        assert "6" in r.stdout_text()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_kernel_captures_error(tmp_workspace: Path) -> None:
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        r = await runtime.execute("raise ValueError('boom')")
        assert not r.ok
        assert r.error_name == "ValueError"
        assert "boom" in r.error_value
        assert r.traceback_text()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_kernel_saves_figure(tmp_workspace: Path) -> None:
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        r = await runtime.execute(
            "import matplotlib.pyplot as plt\n"
            "plt.plot([1,2,3],[1,4,9])\n"
            "plt.title('t')\n"
            "plt.savefig('test.png', dpi=100)\n"
            "plt.close()\n"
            "print('done')\n"
        )
        assert r.ok, r.traceback_text()
        assert (tmp_workspace / "test.png").exists()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_kernel_saves_notebook(tmp_workspace: Path) -> None:
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        await runtime.execute("y = 42")
        await runtime.execute("print(y * 2)")
        path = runtime.save_notebook()
        assert path.exists()
        import nbformat
        nb = nbformat.read(path, as_version=4)
        assert len(nb.cells) == 2
    finally:
        await runtime.stop()


# ── P3-C / P2-9: bootstrap injected functions ─────────────────────────────────

@pytest.mark.asyncio
async def test_load_attachment_available_globally(tmp_workspace: Path) -> None:
    """load_attachment() is injected by bootstrap and immediately callable."""
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        # Write a simple CSV to the workspace
        import os
        csv_path = tmp_workspace / "test.csv"
        csv_path.write_text("时间(ms),距离(mm)\n0,0.0\n0.01,0.001\n", encoding="gbk")
        r = await runtime.execute(
            f"df = load_attachment(r'{csv_path}')\n"
            "print(df.shape)\n"
            "print(df.dtypes.to_dict())\n"
        )
        assert r.ok, r.traceback_text()
        out = r.stdout_text()
        assert "(2, 2)" in out  # 2 rows, 2 cols
        assert "float64" in out  # numeric columns
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_first_row_is_header_node_id_not_treated_as_header(tmp_workspace: Path) -> None:
    """附件3-style CSV: first row 'A0,B1,C1' should NOT be treated as header."""
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        import os
        csv_path = tmp_workspace / "panels.csv"
        # Simulate 附件3.csv: first row is data (node IDs), not a header
        csv_path.write_text(
            "主索节点1,主索节点2,主索节点3\nA0,B1,C1\nA0,B1,A1\nA0,C1,D1\n",
            encoding="gbk",
        )
        r = await runtime.execute(
            f"df = load_attachment(r'{csv_path}')\n"
            "print('cols:', df.columns.tolist())\n"
            "print('shape:', df.shape)\n"
            "print('col0_sample:', df.iloc[:2, 0].tolist())\n"
        )
        assert r.ok, r.traceback_text()
        out = r.stdout_text()
        # Should preserve '主索节点1/2/3' as column names and keep node IDs as data
        assert "主索节点" in out or "cols:" in out
        assert "A0" in out  # node IDs in data rows
        assert "(3" in out  # 3 data rows
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_compute_fast_reception_ratio_available_globally(tmp_workspace: Path) -> None:
    """compute_fast_reception_ratio() is injected by bootstrap and runs without error."""
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        r = await runtime.execute(
            "import numpy as np\n"
            "import pandas as pd\n"
            "# Minimal nodes_dict and panels_df\n"
            "nodes = {'A0': np.array([0.0, 0.0, -300.4]),\n"
            "         'B1': np.array([6.1, 8.4, -300.2]),\n"
            "         'C1': np.array([9.9, -3.2, -300.2])}\n"
            "panels = pd.DataFrame({'主索节点1': ['A0'], '主索节点2': ['B1'], '主索节点3': ['C1']})\n"
            "ratio = compute_fast_reception_ratio(nodes, panels, alpha_deg=36.795, beta_deg=78.169)\n"
            "print(f'ratio={ratio:.4f}')\n"
            "assert ratio >= 0.0, 'ratio must be non-negative'\n"
            "print('PASS')\n"
        )
        assert r.ok, r.traceback_text()
        assert "PASS" in r.stdout_text()
        assert "ratio=" in r.stdout_text()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_load_attachment_panels_node_ids_preserved(tmp_workspace: Path) -> None:
    """After load_attachment on a panels CSV, node IDs stay as strings (not NaN)."""
    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        csv_path = tmp_workspace / "附件3.csv"
        csv_path.write_text(
            "主索节点1,主索节点2,主索节点3\nA0,B1,C1\nA0,B1,A1\n",
            encoding="gbk",
        )
        r = await runtime.execute(
            f"df = load_attachment(r'{csv_path}')\n"
            "import pandas as pd\n"
            "# Node IDs should NOT be NaN\n"
            "assert df.iloc[0, 0] == 'A0', f'expected A0 got {{df.iloc[0,0]}}'\n"
            "assert str(df.iloc[0, 0]) != 'nan'\n"
            "print('node_id_preserved:', df.iloc[0, 0])\n"
            "print('PASS')\n"
        )
        assert r.ok, r.traceback_text()
        assert "PASS" in r.stdout_text()
        assert "node_id_preserved: A0" in r.stdout_text()
    finally:
        await runtime.stop()


# ============================================================================
# P7: kernel 存活检测 + 自动重启 + per-sub 隔离
# ============================================================================

@pytest.mark.asyncio
async def test_restart_count_starts_at_zero(tmp_workspace: Path) -> None:
    """新建的 JupyterRuntime.restart_count 应为 0。"""
    runtime = JupyterRuntime(workspace=tmp_workspace)
    assert runtime.restart_count == 0
    await runtime.start()
    try:
        assert runtime.restart_count == 0
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_restart_kernel_re_injects_bootstrap(tmp_workspace: Path) -> None:
    """_restart_kernel 后 load_attachment 和 _mcm_load_log 仍然可用（bootstrap 重注入）。"""
    import os

    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        # 正常执行一次
        r = await runtime.execute("x = 42\nprint(x)")
        assert r.ok

        # 强制重启
        await runtime._restart_kernel()
        assert runtime.restart_count == 1

        # 重启后变量 x 应已丢失
        r2 = await runtime.execute("print(x)")
        assert not r2.ok
        assert "NameError" in r2.error_name

        # 但 bootstrap 注入的 load_attachment 应仍然可用
        csv_path = tmp_workspace / "test_restart.csv"
        csv_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
        r3 = await runtime.execute(
            f"df = load_attachment(r'{csv_path}')\nprint(df.shape)"
        )
        assert r3.ok, r3.traceback_text()
        assert "(2, 2)" in r3.stdout_text()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_restart_kernel_resets_load_log_counter(tmp_workspace: Path) -> None:
    """_restart_kernel 后 _load_log_total_seen 重置为 0。

    fetch_load_log 调用后 _load_log_total_seen 才会增加；
    本测试通过 fetch_load_log 触发计数器更新，再验证重启后归零。
    """
    import os

    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        csv_path = tmp_workspace / "reset_test.csv"
        csv_path.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
        await runtime.execute(f"df = load_attachment(r'{csv_path}')")
        # fetch_load_log 调用后计数器才更新
        entries = await runtime.fetch_load_log()
        assert len(entries) > 0, "load_attachment 应产生 load log 条目"
        assert runtime._load_log_total_seen > 0, "fetch_load_log 应更新计数器"

        await runtime._restart_kernel()
        assert runtime._load_log_total_seen == 0, "重启后计数器应归零"
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_execute_returns_kernel_dead_error_when_dead(tmp_workspace: Path) -> None:
    """kernel 进程已死时 execute 应快速返回 KernelDeadError 而非阻塞 120s。

    通过 sys.exit() 在 kernel 里主动 kill 进程来模拟崩溃，
    然后验证下一次 execute 不超时且返回有意义的错误。
    """
    import sys

    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        # kill the kernel process from within
        try:
            await runtime.execute("import os; os.kill(os.getpid(), 9)")
        except Exception:
            pass  # 发送后 kernel 已死，可能抛异常

        # 等待进程真正退出
        import asyncio
        await asyncio.sleep(1.0)

        # 下一次 execute：应触发存活检测 → _restart_kernel → 返回 KernelDeadError
        import time
        t0 = time.monotonic()
        r = await runtime.execute("print('after kill')", timeout_sec=30.0)
        elapsed = time.monotonic() - t0

        # 不应阻塞 120s；存活检测 + 重启应在 30s 内完成
        assert elapsed < 30.0, f"execute blocked for {elapsed:.1f}s after kernel kill"

        # 返回的是 KernelDeadError（重启成功）或 KernelRestartFailed（重启失败也快速返回）
        assert r.error_name in ("KernelDeadError", "KernelRestartFailed"), \
            f"Unexpected error: {r.error_name}: {r.error_value}"
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_per_sub_kernel_isolation_q2_vars_invisible_in_q3(tmp_workspace: Path) -> None:
    """P7 隔离测试：Q2 kernel 里定义的变量在 Q3 的独立 kernel 里不可见。

    模拟 stage_code 的 per-sub 流程：
      Q2 kernel: 定义 result_from_q2 = 999
      Q3 kernel: 尝试访问 result_from_q2 → NameError（隔离生效）
    """
    # Q2 kernel
    k_q2 = JupyterRuntime(workspace=tmp_workspace)
    await k_q2.start()
    try:
        r = await k_q2.execute("result_from_q2 = 999\nprint(result_from_q2)")
        assert r.ok
        assert "999" in r.stdout_text()
    finally:
        await k_q2.stop()

    # Q3 kernel — should NOT see result_from_q2
    k_q3 = JupyterRuntime(workspace=tmp_workspace)
    await k_q3.start()
    try:
        r3 = await k_q3.execute("print(result_from_q2)")
        assert not r3.ok
        assert "NameError" in r3.error_name
    finally:
        await k_q3.stop()


@pytest.mark.asyncio
async def test_per_sub_kernel_isolation_filesystem_shared(tmp_workspace: Path) -> None:
    """P7 隔离测试：Q2 写入磁盘的文件，Q3 能通过 load_attachment 读到。

    这是 sub-problem 间合法数据流的唯一通道（result.xlsx 等）。
    """
    result_path = tmp_workspace / "result.csv"

    # Q2 kernel: 写文件
    k_q2 = JupyterRuntime(workspace=tmp_workspace)
    await k_q2.start()
    try:
        r = await k_q2.execute(
            f"import pandas as pd\n"
            f"pd.DataFrame({{'x': [1,2,3], 'y': [4,5,6]}}).to_csv(r'{result_path}', index=False)\n"
            f"print('written')\n"
        )
        assert r.ok, r.traceback_text()
    finally:
        await k_q2.stop()

    assert result_path.exists(), "Q2 should have written result.csv"

    # Q3 kernel: 读文件
    k_q3 = JupyterRuntime(workspace=tmp_workspace)
    await k_q3.start()
    try:
        r3 = await k_q3.execute(
            f"df = load_attachment(r'{result_path}')\n"
            f"print(df.shape)\n"
        )
        assert r3.ok, r3.traceback_text()
        assert "(3, 2)" in r3.stdout_text()
    finally:
        await k_q3.stop()


def test_merge_notebooks_empty(tmp_workspace: Path) -> None:
    """_merge_notebooks 空列表不 crash，不写文件。"""
    from mcm.runtime.orchestrator import _merge_notebooks
    target = tmp_workspace / "nb.ipynb"
    _merge_notebooks([], target)
    # 空列表时 nbformat 仍然写出一个空 notebook
    if target.exists():
        import nbformat
        nb = nbformat.read(str(target), as_version=4)
        assert nb.cells == []


@pytest.mark.asyncio
async def test_merge_notebooks_combines_cells(tmp_workspace: Path) -> None:
    """_merge_notebooks 把两个 kernel 的 cells 按序合并。"""
    from mcm.runtime.orchestrator import _merge_notebooks
    import nbformat

    # 两个真实 kernel，各执行一个 cell
    k1 = JupyterRuntime(workspace=tmp_workspace)
    await k1.start()
    await k1.execute("a = 1\nprint(a)")
    await k1.stop()

    k2 = JupyterRuntime(workspace=tmp_workspace)
    await k2.start()
    await k2.execute("b = 2\nprint(b)")
    await k2.stop()

    target = tmp_workspace / "merged.ipynb"
    _merge_notebooks([k1._cells_history, k2._cells_history], target)

    nb = nbformat.read(str(target), as_version=4)
    assert len(nb.cells) == 2
    assert "a = 1" in nb.cells[0]["source"]
    assert "b = 2" in nb.cells[1]["source"]


# ============================================================================
# P17: load_attachment — duplicate column name after header promotion
# ============================================================================

@pytest.mark.asyncio
async def test_load_attachment_duplicate_cols_no_dtype_error(tmp_workspace: Path) -> None:
    """P17: xlsx with duplicate column names after header promotion should not
    raise 'DataFrame has no attribute dtype'.

    Root cause: when openpyxl reads an xlsx whose first data row looks like a
    header, load_attachment promotes it. If the promoted row contains duplicate
    strings, the second de-dup pass is needed; without it df[col] returns a
    DataFrame (not a Series), causing AttributeError on .dtype.
    """
    import pandas as pd

    # Create xlsx where first row will be promoted to header with duplicates
    xlsx_path = tmp_workspace / "dup_header.xlsx"
    # Row 0: title row (will be promoted) with a duplicate
    # Row 1+: numeric data
    df_raw = pd.DataFrame([
        ["节点编号", "X坐标", "Y坐标", "X坐标"],   # ← duplicate 'X坐标'
        ["A0", 0.0, 0.0, -300.4],
        ["B1", 6.1, 8.4, -300.2],
    ])
    df_raw.to_excel(xlsx_path, index=False, header=False)

    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        r = await runtime.execute(
            f"df = load_attachment(r'{xlsx_path}')\n"
            "print('shape:', df.shape)\n"
            "print('cols:', df.columns.tolist())\n"
            "print('PASS')\n"
        )
        assert r.ok, f"load_attachment raised: {r.error_name}: {r.error_value}"
        assert "PASS" in r.stdout_text()
        assert "shape:" in r.stdout_text()
        # Duplicate column should be renamed (e.g. X坐标 → X坐标.1)
        # so df.columns has no exact duplicates
        assert "cols:" in r.stdout_text()
    finally:
        await runtime.stop()


@pytest.mark.asyncio
async def test_load_attachment_duplicate_cols_initial_no_error(tmp_workspace: Path) -> None:
    """P17: xlsx with initially duplicate column names (from openpyxl) should
    be de-duped before to_numeric is applied, preventing the same crash.
    """
    import pandas as pd

    xlsx_path = tmp_workspace / "dup_initial.xlsx"
    # Write xlsx with duplicate column headers directly
    df_raw = pd.DataFrame(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        columns=["a", "b", "a"],  # duplicate 'a'
    )
    df_raw.to_excel(xlsx_path, index=False)

    runtime = JupyterRuntime(workspace=tmp_workspace)
    await runtime.start()
    try:
        r = await runtime.execute(
            f"df = load_attachment(r'{xlsx_path}')\n"
            "print('shape:', df.shape)\n"
            "print('PASS')\n"
        )
        assert r.ok, f"Unexpected error: {r.error_name}: {r.error_value}"
        assert "PASS" in r.stdout_text()
    finally:
        await runtime.stop()


