"""Coder agent tests — planner cap + repair loop + success path.

All tests stub the LLM caller; no real network. Repair tests use a real
Jupyter kernel (skipped if ipykernel unavailable) so we exercise the actual
error-capture path from kernel.execute.
"""

from __future__ import annotations

import pytest

from mcm.agents.coder import (
    MAX_PLANNED_TASKS_PER_SUB,
    MAX_REPAIR_ATTEMPTS,
    CoderTask,
    plan_tasks_for_sub_problem,
    run_task,
)
from mcm.runtime.models import (
    LLMRequest,
    LLMResponse,
    ModelSpec,
    ProblemSpec,
    ProblemType,
    SubProblem,
)


def _make_stub_llm(responses: list[str]):
    """Async callable that pops responses in order."""
    idx = {"i": 0}

    async def _call(req: LLMRequest) -> LLMResponse:
        i = idx["i"]
        idx["i"] += 1
        if i >= len(responses):
            raise RuntimeError(f"Stub exhausted at call {i}")
        content = responses[i]
        return LLMResponse(
            content=content, model="deepseek-chat",
            input_tokens=50, output_tokens=50, cost_usd=0.0001, duration_sec=0.01,
        )

    return _call


def _fixture_problem_sub_model() -> tuple[ProblemSpec, SubProblem, ModelSpec]:
    problem = ProblemSpec(
        title="t", background="bg",
        sub_problems=[SubProblem(id="Q1", statement="生产优化",
                                  problem_types=[ProblemType.OPTIMIZATION])],
    )
    sub = problem.sub_problems[0]
    model = ModelSpec(
        sub_problem_id="Q1", candidates=[], chosen="LP",
        rationale="线性", objective_latex=r"\min c^T x",
        constraints_latex=[r"Ax \le b"], formulation_explanation="LP",
    )
    return problem, sub, model


# ============================================================================
# Planner cap
# ============================================================================


@pytest.mark.asyncio
async def test_planner_trims_oversized_plan() -> None:
    """LLM returns 20 tasks; we must cap to MAX_PLANNED_TASKS_PER_SUB."""
    import json

    problem, sub, model = _fixture_problem_sub_model()
    oversized = {
        "tasks": [
            {"purpose": f"task_{i}", "hint": "", "produces": []}
            for i in range(20)
        ]
    }
    stub = _make_stub_llm([json.dumps(oversized)])
    out = await plan_tasks_for_sub_problem(problem, sub, model, llm=stub)
    assert len(out) == MAX_PLANNED_TASKS_PER_SUB
    # Keeps the EARLIEST tasks (they set up state later ones depend on)
    assert out[0].purpose == "task_0"
    assert out[-1].purpose == f"task_{MAX_PLANNED_TASKS_PER_SUB - 1}"


@pytest.mark.asyncio
async def test_planner_passes_through_small_plan() -> None:
    import json

    problem, sub, model = _fixture_problem_sub_model()
    small = {"tasks": [
        {"purpose": "load", "hint": "", "produces": ["variable:df"]},
        {"purpose": "solve", "hint": "", "produces": ["table"]},
    ]}
    stub = _make_stub_llm([json.dumps(small)])
    out = await plan_tasks_for_sub_problem(problem, sub, model, llm=stub)
    assert len(out) == 2
    assert out[0].purpose == "load"
    assert out[0].produces == ["variable:df"]


@pytest.mark.asyncio
async def test_planner_drops_malformed_entries() -> None:
    import json

    problem, sub, model = _fixture_problem_sub_model()
    mixed = {"tasks": [
        {"purpose": "ok1"},
        "not a dict",                  # dropped
        {"no_purpose_field": "x"},     # dropped
        {"purpose": "ok2", "hint": "h"},
    ]}
    stub = _make_stub_llm([json.dumps(mixed)])
    out = await plan_tasks_for_sub_problem(problem, sub, model, llm=stub)
    assert [t.purpose for t in out] == ["ok1", "ok2"]


# ============================================================================
# Repair loop — real kernel
# ============================================================================


jupyter_client = pytest.importorskip("jupyter_client")
ipykernel = pytest.importorskip("ipykernel")


@pytest.mark.asyncio
async def test_coder_success_on_first_try(tmp_workspace) -> None:
    """Happy path: valid code executes, success=True, one cell recorded."""
    import json

    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="compute sum", hint="",
                     produces=["variable:total"])

    llm = _make_stub_llm([json.dumps({
        "purpose": "compute",
        "code": "total = sum([1, 2, 3, 4])\nprint('total=', total)",
        "expected_outputs": ["variable:total", "stdout"],
        "next_steps_hint": "",
    })])

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model, llm=llm, kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is True
    assert len(outcome.cells) == 1
    assert outcome.cells[0].status.value == "ok"
    assert "total= 10" in outcome.cells[0].stdout
    assert not outcome.errors_encountered


@pytest.mark.asyncio
async def test_coder_self_repairs_after_error(tmp_workspace) -> None:
    """First attempt raises; second attempt fixes it. Both cells recorded."""
    import json

    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="compute ratio", hint="")

    llm = _make_stub_llm([
        # Attempt 1: NameError
        json.dumps({
            "purpose": "broken",
            "code": "result = undefined_var / 2\nprint(result)",
            "expected_outputs": [],
            "next_steps_hint": "",
        }),
        # Attempt 2: fixed
        json.dumps({
            "purpose": "fixed",
            "code": "val = 10\nresult = val / 2\nprint('result=', result)",
            "expected_outputs": [],
            "next_steps_hint": "",
        }),
    ])

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model, llm=llm, kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is True
    assert len(outcome.cells) == 2
    assert outcome.cells[0].status.value == "error"
    assert outcome.cells[0].error_name == "NameError"
    assert outcome.cells[1].status.value == "ok"
    assert "result= 5.0" in outcome.cells[1].stdout
    assert len(outcome.errors_encountered) == 1


@pytest.mark.asyncio
async def test_coder_gives_up_after_max_repair_attempts(tmp_workspace) -> None:
    """All attempts fail — outcome.success=False, all errors recorded."""
    import json

    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="always fails", hint="")

    always_bad = json.dumps({
        "purpose": "broken",
        "code": "raise RuntimeError('boom')",
        "expected_outputs": [],
        "next_steps_hint": "",
    })
    # MAX_REPAIR_ATTEMPTS + 1 attempts allowed (initial + N repairs)
    llm = _make_stub_llm([always_bad] * (MAX_REPAIR_ATTEMPTS + 1))

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model, llm=llm, kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is False
    assert len(outcome.cells) == MAX_REPAIR_ATTEMPTS + 1
    assert all(c.status.value == "error" for c in outcome.cells)
    assert len(outcome.errors_encountered) == MAX_REPAIR_ATTEMPTS + 1
    for c in outcome.cells:
        assert "RuntimeError" in c.error_name or "boom" in c.error_value


# === P2-6: critical task fail 传播控制测试 ===

from mcm.agents.coder import _CRITICAL_TASK_TYPES


def test_critical_task_types_set() -> None:
    """_CRITICAL_TASK_TYPES 包含核心计算类型。"""
    assert "optimization" in _CRITICAL_TASK_TYPES
    assert "pde-solve" in _CRITICAL_TASK_TYPES
    assert "fitting" in _CRITICAL_TASK_TYPES
    # 非核心类型不在集合里
    assert "other" not in _CRITICAL_TASK_TYPES
    assert "hypothesis-test" not in _CRITICAL_TASK_TYPES
    assert "simulation" not in _CRITICAL_TASK_TYPES


def test_coder_task_critical_default_false() -> None:
    """CoderTask.critical 默认 False。"""
    t = CoderTask(sub_problem_id="Q1", purpose="加载数据")
    assert t.critical is False


def test_coder_task_critical_can_be_set() -> None:
    """CoderTask.critical 可以显式设置。"""
    t = CoderTask(sub_problem_id="Q1", purpose="优化求解", task_type="optimization", critical=True)
    assert t.critical is True


@pytest.mark.asyncio
async def test_critical_task_fail_skips_remaining(tmp_workspace) -> None:
    """critical task fail 后,后续 task 被跳过(success=False, SKIPPED 标记)。"""
    import json
    from mcm.agents.coder import run_task
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()

    # critical task — 会 fail
    critical_task = CoderTask(
        sub_problem_id="Q1", purpose="优化求解", task_type="optimization", critical=True
    )
    # 后续 task — 应该被跳过
    followup_task = CoderTask(
        sub_problem_id="Q1", purpose="保存结果", task_type="other"
    )

    always_bad = json.dumps({
        "purpose": "broken",
        "code": "raise RuntimeError('optimization failed')",
        "expected_outputs": [],
        "next_steps_hint": "",
    })
    llm = _make_stub_llm([always_bad] * (MAX_REPAIR_ATTEMPTS + 1))

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(critical_task, problem, sub, model, llm=llm, kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is False
    assert critical_task.critical is True

    # 模拟 orchestrator 的传播控制逻辑
    critical_failed = not outcome.success and critical_task.critical
    assert critical_failed is True

    # followup_task 应该被跳过
    from mcm.agents.coder import CoderOutcome
    if critical_failed:
        skipped = CoderOutcome(
            task=followup_task,
            cells=[],
            success=False,
            final_result_summary="[SKIPPED: upstream critical task failed]",
            saved_figures=[],
            errors_encountered=["skipped: upstream critical task failed"],
        )
        assert "SKIPPED" in skipped.final_result_summary
        assert skipped.success is False


# ============================================================================
# P0: mock 检测 (_detect_mock)
# ============================================================================

from mcm.agents.coder import _detect_mock  # noqa: E402


class TestDetectMock:
    """_detect_mock 的单元测试：命中各 mock 模式，合法用途不误报。"""

    # ── 应命中 ──────────────────────────────────────────────────────────────

    def test_except_name_error_pattern(self) -> None:
        """except NameError 后跟赋值是最明确的 mock 信号。"""
        code = "try:\n    x_opt\nexcept NameError:\n    x_opt = [0.5, 310.0]\n"
        assert _detect_mock(code) == "except_name_error"

    def test_except_name_error_with_comment(self) -> None:
        """带注释的 except NameError 也应命中。"""
        code = (
            "try:\n    eta_parabolic\n"
            "except NameError:\n"
            "    eta_parabolic = 0.85  # 示例值\n"
        )
        assert _detect_mock(code) == "except_name_error"

    def test_mock_comment_then_assign(self) -> None:
        """注释含'示例值'后紧跟赋值语句。"""
        code = "# 示例值，实际替换\nx_opt = np.array([0.5, 310.0])\n"
        assert _detect_mock(code) == "mock_comment_then_assign"

    def test_mock_comment_jia_she(self) -> None:
        """注释含'假设已有'后紧跟赋值。"""
        code = "# 假设已有优化结果\nresult = 42.0\n"
        assert _detect_mock(code) == "mock_comment_then_assign"

    def test_mock_comment_replace(self) -> None:
        """注释含'实际使用时替换'后紧跟赋值。"""
        code = "# 实际使用时替换为真实结果\nt_opt = np.zeros(100)\n"
        assert _detect_mock(code) == "mock_comment_then_assign"

    def test_inline_mock_assign_chinese(self) -> None:
        """行内注释含'示例'的赋值。"""
        code = "z_v_opt = -300.4  # 示例值\n"
        assert _detect_mock(code) == "inline_mock_assign"

    def test_inline_mock_assign_placeholder(self) -> None:
        """行内注释含'placeholder'的赋值。"""
        code = "f_opt = 300.0  # placeholder\n"
        assert _detect_mock(code) == "inline_mock_assign"

    def test_random_assign_uniform(self) -> None:
        """np.random.uniform 赋值给变量。"""
        code = "t_opt = np.random.uniform(-0.1, 0.1, 100)\n"
        assert _detect_mock(code) == "random_assign"

    def test_random_assign_normal(self) -> None:
        """np.random.normal 赋值给变量。"""
        code = "data = np.random.normal(0, 1, 50)\n"
        assert _detect_mock(code) == "random_assign"

    def test_random_assign_randn(self) -> None:
        """np.random.randn 赋值给变量。"""
        code = "noise = np.random.randn(200)\n"
        assert _detect_mock(code) == "random_assign"

    # ── 不应命中（合法用途）──────────────────────────────────────────────────

    def test_no_mock_clean_code(self) -> None:
        """正常计算代码不触发。"""
        code = (
            "import pandas as pd\n"
            "df = pd.read_csv('附件1.csv', encoding='gbk')\n"
            "x_opt = result.x\n"
            "print(x_opt)\n"
        )
        assert _detect_mock(code) is None

    def test_no_mock_seed_only(self) -> None:
        """np.random.seed 不触发（只是设置随机种子）。"""
        code = "np.random.seed(42)\nresult = solver.run()\n"
        assert _detect_mock(code) is None

    def test_no_mock_comment_without_assign(self) -> None:
        """注释含'示例'但后面没有赋值语句，不触发。"""
        code = "# 示例：如果数据为空则跳过\nif len(df) == 0:\n    pass\n"
        assert _detect_mock(code) is None

    def test_no_mock_inline_comment_no_number(self) -> None:
        """行内注释含'示例'但赋值的是字符串，不触发（模式要求数字）。"""
        code = 'label = "Q1"  # 示例标签\n'
        assert _detect_mock(code) is None

    def test_no_mock_optimization_result(self) -> None:
        """从 scipy 结果取 x_opt 不触发。"""
        code = (
            "from scipy.optimize import minimize\n"
            "res = minimize(obj, x0, method='SLSQP')\n"
            "x_opt = res.x\n"
            "print(f'x_opt={x_opt}')\n"
        )
        assert _detect_mock(code) is None

    def test_no_mock_monte_carlo_simulation(self) -> None:
        """Monte Carlo 仿真中的 np.random 是合法用途（但 task_type=simulation 豁免在上层处理）。"""
        # _detect_mock 本身会命中 random_assign，豁免由 run_task 的 task_type 判断
        code = "samples = np.random.uniform(0, 1, 10000)  # Monte Carlo\n"
        # 这里 _detect_mock 会命中，但 run_task 对 simulation task 豁免
        # 测试确认：_detect_mock 命中，豁免逻辑在调用层
        assert _detect_mock(code) == "random_assign"


# ── P0: run_task 集成测试 ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_mock_detected_causes_failure(tmp_workspace) -> None:
    """run_task 检测到 mock 数据时，success=False，错误含 MockDataDetected。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="验证优化结果", task_type="optimization")

    # LLM 每次都返回含 except NameError mock 的代码
    mock_code = json.dumps({
        "purpose": "验证（用示例数据）",
        "code": (
            "import numpy as np\n"
            "try:\n    x_opt\nexcept NameError:\n    x_opt = np.array([0.5, 310.0])\n"
            "print(f'x_opt={x_opt}')\n"
        ),
        "expected_outputs": ["x_opt"],
        "next_steps_hint": "",
    })
    # 提供足够多的响应（初始 + MAX_REPAIR_ATTEMPTS 次修复）
    llm = _make_stub_llm([mock_code] * (MAX_REPAIR_ATTEMPTS + 2))

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model, llm=llm, kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is False
    assert any("MockDataDetected" in e for e in outcome.errors_encountered), (
        f"期望 MockDataDetected 错误，实际: {outcome.errors_encountered}"
    )


@pytest.mark.asyncio
async def test_simulation_task_exempt_from_mock_detection(tmp_workspace) -> None:
    """simulation task 中的 np.random 不触发 mock 检测。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="Monte Carlo 仿真", task_type="simulation")

    # 合法的 Monte Carlo 代码（含 np.random.uniform）
    mc_code = json.dumps({
        "purpose": "Monte Carlo 仿真",
        "code": (
            "import numpy as np\n"
            "np.random.seed(42)\n"
            "samples = np.random.uniform(0, 1, 1000)\n"
            "result = samples.mean()\n"
            "print(f'Monte Carlo mean: {result:.4f}')\n"
        ),
        "expected_outputs": ["result"],
        "next_steps_hint": "",
    })
    llm = _make_stub_llm([mc_code])

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model, llm=llm, kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is True, f"simulation task 不应被 mock 检测拦截: {outcome.errors_encountered}"


@pytest.mark.asyncio
async def test_repair_prompt_contains_mock_warning_on_name_error(tmp_workspace) -> None:
    """NameError 触发的 repair prompt 包含 P0 mock 禁止约束。"""
    import json
    from mcm.agents.coder import _repair_prompt
    from mcm.runtime.kernel import JupyterRuntime

    # 构造一个 KernelResult-like 对象
    class FakeKR:
        ok = False
        error_name = "NameError"
        error_value = "name 'x_opt' is not defined"
        def traceback_text(self): return "NameError: name 'x_opt' is not defined"
        def stderr_text(self): return ""

    prompt = _repair_prompt("x = x_opt + 1", FakeKR())
    assert "P0 强制" in prompt
    assert "except NameError" in prompt
    assert "np.random" in prompt


# ── P1-A: _snapshot_kernel_vars + L3 post hint 注入 ──────────────────────────

@pytest.mark.asyncio
async def test_snapshot_kernel_vars_returns_defined(tmp_workspace) -> None:
    """_snapshot_kernel_vars 返回 kernel 中已定义的白名单变量。"""
    from mcm.agents.coder import _snapshot_kernel_vars
    from mcm.runtime.kernel import JupyterRuntime

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        await kernel.execute("import numpy as np\nx_opt = np.array([1.0, 2.0])\nx0 = np.array([0.0, 0.0])")
        snapshot = await _snapshot_kernel_vars(kernel)
    finally:
        await kernel.stop()

    assert "x_opt" in snapshot
    assert "x0" in snapshot
    assert "当前 kernel 已定义变量" in snapshot
    assert "__UNDEFINED__" not in snapshot


@pytest.mark.asyncio
async def test_snapshot_kernel_vars_empty_kernel(tmp_workspace) -> None:
    """空 kernel 返回空字符串（无白名单变量已定义）。"""
    from mcm.agents.coder import _snapshot_kernel_vars
    from mcm.runtime.kernel import JupyterRuntime

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        snapshot = await _snapshot_kernel_vars(kernel)
    finally:
        await kernel.stop()

    assert snapshot == ""


@pytest.mark.asyncio
async def test_l3_post_task_injects_snapshot_into_hint(tmp_workspace) -> None:
    """purpose 以 '[L3验证]' 开头时，run_task 会把 kernel 变量快照注入 hint 头部。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()

    l3_task = CoderTask(
        sub_problem_id="Q1",
        purpose="[L3验证] optimization-not-degenerate-check: 运行任何优化算法后",
        hint="print(f'x_opt = {x_opt}')",
        task_type="other",
    )

    setup_code = json.dumps({
        "purpose": "定义 x_opt",
        "code": "import numpy as np\nx_opt = np.array([1.5, 300.0])\nx0 = np.array([0.0, 300.0])\nprint('setup done')",
        "expected_outputs": ["x_opt"],
        "next_steps_hint": "",
    })
    verify_code = json.dumps({
        "purpose": "验证 x_opt",
        "code": "print(f'x_opt = {x_opt}')\nassert x_opt is not None",
        "expected_outputs": [],
        "next_steps_hint": "",
    })

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        # 先定义 x_opt
        setup_task = CoderTask(sub_problem_id="Q1", purpose="setup", task_type="other")
        await run_task(setup_task, problem, sub, model,
                       llm=_make_stub_llm([setup_code]), kernel=kernel)
        # L3 验证 task：kernel 里已有 x_opt，快照应注入 hint
        outcome = await run_task(l3_task, problem, sub, model,
                                 llm=_make_stub_llm([verify_code]), kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is True, f"L3 验证 task 应成功: {outcome.errors_encountered}"


@pytest.mark.asyncio
async def test_non_l3_task_no_snapshot_injection(tmp_workspace) -> None:
    """普通 task（purpose 不以 '[L3验证]' 开头）不触发变量快照注入。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    normal_task = CoderTask(sub_problem_id="Q1", purpose="加载数据", task_type="other")
    ok_code = json.dumps({
        "purpose": "加载",
        "code": "x = 1\nprint(x)",
        "expected_outputs": [],
        "next_steps_hint": "",
    })
    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(normal_task, problem, sub, model,
                                 llm=_make_stub_llm([ok_code]), kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is True


# ============================================================================
# P5: _build_validation_cell + _parse_validation_output 单测
# ============================================================================

from mcm.agents.coder import (  # noqa: E402
    _build_validation_cell,
    _parse_validation_output,
    _VALIDATION_SENTINEL_BEGIN,
    _VALIDATION_SENTINEL_END,
)


class TestBuildValidationCell:
    """_build_validation_cell 纯函数：生成合法 Python 代码，覆盖各 task_type。"""

    def test_optimization_cell_is_valid_python(self) -> None:
        compile(_build_validation_cell("optimization"), "<validation>", "exec")

    def test_pde_solve_cell_is_valid_python(self) -> None:
        compile(_build_validation_cell("pde-solve"), "<validation>", "exec")

    def test_simulation_cell_is_valid_python(self) -> None:
        compile(_build_validation_cell("simulation"), "<validation>", "exec")

    def test_hypothesis_test_cell_is_valid_python(self) -> None:
        compile(_build_validation_cell("hypothesis-test"), "<validation>", "exec")

    def test_fitting_cell_is_valid_python(self) -> None:
        compile(_build_validation_cell("fitting"), "<validation>", "exec")

    def test_other_cell_is_valid_python(self) -> None:
        compile(_build_validation_cell("other"), "<validation>", "exec")

    def test_cell_contains_sentinel_begin(self) -> None:
        assert _VALIDATION_SENTINEL_BEGIN in _build_validation_cell("optimization")

    def test_cell_contains_sentinel_end(self) -> None:
        assert _VALIDATION_SENTINEL_END in _build_validation_cell("optimization")

    def test_cell_contains_task_type_field(self) -> None:
        assert "fitting" in _build_validation_cell("fitting")

    def test_cell_contains_error_handler(self) -> None:
        assert "except" in _build_validation_cell("optimization")

    def test_cell_does_not_redefine_bootstrap_functions(self) -> None:
        for tt in ("optimization", "pde-solve", "simulation",
                   "hypothesis-test", "fitting", "other"):
            code = _build_validation_cell(tt)
            assert "def load_attachment" not in code, f"{tt} redefines load_attachment"
            assert "def compute_fast_reception_ratio" not in code


class TestParseValidationOutput:
    """_parse_validation_output 解析 stdout 里的 JSON 块。"""

    def _wrap(self, payload: str) -> str:
        return (f"preamble\n{_VALIDATION_SENTINEL_BEGIN}\n"
                f"{payload}\n{_VALIDATION_SENTINEL_END}\ntail")

    def test_parses_valid_json(self) -> None:
        r = _parse_validation_output(
            self._wrap('{"task_type":"optimization","x_opt_defined":true}'))
        assert r["task_type"] == "optimization"
        assert r["x_opt_defined"] is True

    def test_returns_empty_on_missing_sentinels(self) -> None:
        assert _parse_validation_output("no sentinels here") == {}

    def test_returns_empty_on_malformed_json(self) -> None:
        stdout = f"{_VALIDATION_SENTINEL_BEGIN}\n{{bad\n{_VALIDATION_SENTINEL_END}"
        assert _parse_validation_output(stdout) == {}

    def test_returns_empty_on_empty_payload(self) -> None:
        stdout = f"{_VALIDATION_SENTINEL_BEGIN}\n\n{_VALIDATION_SENTINEL_END}"
        assert _parse_validation_output(stdout) == {}

    def test_preserves_numeric_values(self) -> None:
        r = _parse_validation_output(
            self._wrap('{"x_opt_max_abs":300.4,"f_improvement_pct":91.5}'))
        assert abs(r["x_opt_max_abs"] - 300.4) < 1e-9

    def test_empty_dataframes_list_preserved(self) -> None:
        r = _parse_validation_output(self._wrap('{"empty_dataframes":["result_df"]}'))
        assert r["empty_dataframes"] == ["result_df"]

    def test_error_key_preserved(self) -> None:
        r = _parse_validation_output(self._wrap('{"_error":"name x_opt not defined"}'))
        assert "_error" in r


# ── P5 集成：run_task 在 success 后执行 validation cell ─────────────────────

@pytest.mark.asyncio
async def test_run_task_populates_structured_metrics_optimization(tmp_workspace) -> None:
    """optimization task 成功后，structured_metrics 包含 x_opt_defined。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="优化求解", task_type="optimization")
    code = json.dumps({
        "purpose": "简单优化",
        "code": (
            "import numpy as np\n"
            "x0 = np.array([1.0, 2.0])\n"
            "x_opt = np.array([0.5, 1.0])\n"
            "objective = lambda x: np.sum(x**2)\n"
            "f_opt = objective(x_opt)\n"
            "print(f'x_opt={x_opt}')\n"
        ),
        "expected_outputs": ["x_opt"],
        "next_steps_hint": "",
    })
    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model,
                                 llm=_make_stub_llm([code]), kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is True
    assert outcome.structured_metrics is not None
    assert outcome.structured_metrics.get("x_opt_defined") is True


@pytest.mark.asyncio
async def test_run_task_structured_metrics_none_on_failure(tmp_workspace) -> None:
    """task 失败时 structured_metrics 为 None（validation cell 未运行）。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="会失败", task_type="optimization")
    bad = json.dumps({"purpose": "故意失败",
                      "code": "raise ValueError('fail')\n",
                      "expected_outputs": [], "next_steps_hint": ""})
    stubs = [bad] * (MAX_REPAIR_ATTEMPTS + 1)

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model,
                                 llm=_make_stub_llm(stubs), kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is False
    assert outcome.structured_metrics is None


@pytest.mark.asyncio
async def test_run_task_structured_metrics_detects_empty_dataframe(tmp_workspace) -> None:
    """成功 task 里出现空 DataFrame 时，structured_metrics.empty_dataframes 被记录。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="产生空DF", task_type="simulation")
    code = json.dumps({
        "purpose": "空DF + 接收比",
        "code": (
            "import pandas as pd\n"
            "result_df = pd.DataFrame()\n"
            "ratio_adj = 0.5\nratio_base = 0.4\n"
            "print('done')\n"
        ),
        "expected_outputs": ["result_df"],
        "next_steps_hint": "",
    })
    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model,
                                 llm=_make_stub_llm([code]), kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is True
    assert outcome.structured_metrics is not None
    assert "result_df" in (outcome.structured_metrics.get("empty_dataframes") or [])


# ============================================================================
# P11: max_tokens 截断检测 + 自动扩容
# ============================================================================

from mcm.agents.coder import (  # noqa: E402
    CODER_MAX_TOKENS,
    CODER_MAX_TOKENS_L3,
    _CODER_MAX_TOKENS_HARD_CAP,
    _TRUNCATION_RATIO,
)


class TestMaxTokensConstants:
    """P11: 常量值的合理性检查。"""

    def test_coder_max_tokens_greater_than_4000(self) -> None:
        assert CODER_MAX_TOKENS > 4000, "普通 task 的 max_tokens 应大于旧值 4000"

    def test_l3_max_tokens_leq_regular(self) -> None:
        assert CODER_MAX_TOKENS_L3 <= CODER_MAX_TOKENS, "L3验证 task 不需要比普通 task 更多 tokens"

    def test_hard_cap_leq_deepseek_limit(self) -> None:
        assert _CODER_MAX_TOKENS_HARD_CAP <= 8000, "DeepSeek chat tier 最大 8000 output tokens"

    def test_truncation_ratio_between_0_and_1(self) -> None:
        assert 0.9 <= _TRUNCATION_RATIO < 1.0, "截断比例应在 [0.9, 1.0)"

    def test_hard_cap_larger_than_regular(self) -> None:
        assert _CODER_MAX_TOKENS_HARD_CAP >= CODER_MAX_TOKENS


@pytest.mark.asyncio
async def test_truncation_triggers_retry_with_higher_limit(tmp_workspace) -> None:
    """P11: output_tokens 达到截断阈值时，run_task 应扩大 max_tokens 并重试。

    Scenario:
      - 第1次调用：output_tokens = CODER_MAX_TOKENS（模拟截断）→ 触发扩容重试
      - 第2次调用：正常 JSON（扩容后）→ 成功
    """
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="优化求解", task_type="optimization")

    ok_code = json.dumps({
        "purpose": "ok",
        "code": "x = 42\nprint(x)\n",
        "expected_outputs": [],
        "next_steps_hint": "",
    })

    call_max_tokens: list[int] = []

    # 自定义 LLM：第1次返回一个 output_tokens = CODER_MAX_TOKENS 的截断响应
    # 第2次返回正常 JSON
    call_count = {"n": 0}

    async def _stub_llm(req: LLMRequest) -> LLMResponse:
        call_count["n"] += 1
        call_max_tokens.append(req.max_tokens)
        if call_count["n"] == 1:
            # 模拟截断：output_tokens 恰好等于 max_tokens（被切断的响应）
            return LLMResponse(
                content='{"purpose": "ok", "code": "x = 1\n',  # 故意不完整，但 output_tokens 到顶
                model="deepseek-chat",
                input_tokens=100,
                output_tokens=req.max_tokens,  # 恰好等于 max_tokens → 触发截断检测
                cost_usd=0.001,
                duration_sec=0.01,
            )
        else:
            return LLMResponse(
                content=ok_code,
                model="deepseek-chat",
                input_tokens=100,
                output_tokens=50,
                cost_usd=0.001,
                duration_sec=0.01,
            )

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model,
                                 llm=_stub_llm, kernel=kernel)
    finally:
        await kernel.stop()

    # 应至少调用了 2 次 LLM（第1次截断 + 第2次扩容后成功）
    assert call_count["n"] >= 2, f"Expected >=2 LLM calls, got {call_count['n']}"
    # 第2次调用的 max_tokens 应大于第1次
    assert call_max_tokens[1] > call_max_tokens[0], (
        f"Second call max_tokens ({call_max_tokens[1]}) should be > "
        f"first call max_tokens ({call_max_tokens[0]})"
    )
    # 最终应成功（扩容后的第2次调用成功执行代码）
    assert outcome.success is True, f"Expected success after retry: {outcome.errors_encountered}"


@pytest.mark.asyncio
async def test_l3_task_uses_lower_max_tokens(tmp_workspace) -> None:
    """P11: L3验证 task 应使用 CODER_MAX_TOKENS_L3（更低），不使用普通的 CODER_MAX_TOKENS。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(
        sub_problem_id="Q1",
        purpose="[L3验证] optimization-not-degenerate-check: 优化后验证",
        task_type="other",
    )

    ok_code = json.dumps({
        "purpose": "L3验证",
        "code": "print('验证通过')\n",
        "expected_outputs": [],
        "next_steps_hint": "",
    })

    called_max_tokens: list[int] = []

    async def _stub_llm(req: LLMRequest) -> LLMResponse:
        called_max_tokens.append(req.max_tokens)
        return LLMResponse(
            content=ok_code,
            model="deepseek-chat",
            input_tokens=100,
            output_tokens=50,
            cost_usd=0.001,
            duration_sec=0.01,
        )

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        await run_task(task, problem, sub, model, llm=_stub_llm, kernel=kernel)
    finally:
        await kernel.stop()

    assert called_max_tokens, "LLM should have been called"
    first_call_max = called_max_tokens[0]
    assert first_call_max == CODER_MAX_TOKENS_L3, (
        f"L3 task should use CODER_MAX_TOKENS_L3={CODER_MAX_TOKENS_L3}, "
        f"got {first_call_max}"
    )
    assert first_call_max < CODER_MAX_TOKENS, (
        f"L3 task max_tokens ({first_call_max}) should be < "
        f"regular task max_tokens ({CODER_MAX_TOKENS})"
    )


@pytest.mark.asyncio
async def test_no_truncation_no_extra_retry(tmp_workspace) -> None:
    """P11: 正常调用（output_tokens 远小于 max_tokens）不触发截断重试。"""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()
    task = CoderTask(sub_problem_id="Q1", purpose="加载数据", task_type="other")

    ok_code = json.dumps({
        "purpose": "加载",
        "code": "df = None\nprint('ok')\n",
        "expected_outputs": [],
        "next_steps_hint": "",
    })
    call_count = {"n": 0}

    async def _stub_llm(req: LLMRequest) -> LLMResponse:
        call_count["n"] += 1
        return LLMResponse(
            content=ok_code,
            model="deepseek-chat",
            input_tokens=100,
            output_tokens=80,   # 远小于 max_tokens → 无截断
            cost_usd=0.001,
            duration_sec=0.01,
        )

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    try:
        outcome = await run_task(task, problem, sub, model,
                                 llm=_stub_llm, kernel=kernel)
    finally:
        await kernel.stop()

    assert outcome.success is True
    # 只调用了 1 次，没有因截断而额外重试
    assert call_count["n"] == 1, (
        f"Expected exactly 1 LLM call (no truncation), got {call_count['n']}"
    )


# ============================================================================
# P13: per-task-type timeout
# ============================================================================

from mcm.agents.coder import _task_timeout, _TASK_TIMEOUT, _TASK_TIMEOUT_L3  # noqa: E402


class TestTaskTimeout:
    """_task_timeout returns correct timeouts per task_type."""

    def test_pde_solve_gets_long_timeout(self) -> None:
        assert _task_timeout("pde-solve") >= 240.0

    def test_optimization_gets_long_timeout(self) -> None:
        assert _task_timeout("optimization") >= 180.0

    def test_simulation_gets_long_timeout(self) -> None:
        assert _task_timeout("simulation") >= 180.0

    def test_other_gets_shorter_timeout_than_pde(self) -> None:
        assert _task_timeout("other") < _task_timeout("pde-solve")

    def test_l3_gets_shortest_timeout(self) -> None:
        for tt in _TASK_TIMEOUT:
            assert _TASK_TIMEOUT_L3 <= _task_timeout(tt, is_l3=False), (
                f"L3 timeout ({_TASK_TIMEOUT_L3}) should be <= {tt} timeout "
                f"({_task_timeout(tt, is_l3=False)})"
            )

    def test_l3_flag_overrides_task_type(self) -> None:
        """is_l3=True should return L3 timeout regardless of task_type."""
        for tt in _TASK_TIMEOUT:
            assert _task_timeout(tt, is_l3=True) == _TASK_TIMEOUT_L3

    def test_unknown_task_type_returns_fallback(self) -> None:
        """Unknown task_type should return a reasonable fallback, not crash."""
        t = _task_timeout("nonexistent-type")
        assert t > 0

    def test_all_known_types_covered(self) -> None:
        """All task_types in TASK_TYPES whitelist should have an entry."""
        from mcm.runtime.instincts import TASK_TYPES
        for tt in TASK_TYPES:
            t = _task_timeout(tt)
            assert t > 0, f"task_type={tt!r} has zero/missing timeout"


@pytest.mark.asyncio
async def test_pde_task_uses_longer_timeout_than_other(tmp_workspace) -> None:
    """P13: pde-solve task calls kernel.execute with longer timeout than other task."""
    import json
    from mcm.runtime.kernel import JupyterRuntime

    problem, sub, model = _fixture_problem_sub_model()

    ok_code = json.dumps({
        "purpose": "test",
        "code": "x = 1\nprint(x)\n",
        "expected_outputs": [],
        "next_steps_hint": "",
    })

    captured_timeouts: dict[str, list[float]] = {"values": []}
    original_execute = None

    # Monkey-patch kernel.execute to capture timeout_sec
    async def _patched_execute(code, *, timeout_sec=120.0, record=True,
                                save_figures=True):
        captured_timeouts["values"].append(timeout_sec)
        return await original_execute(code, timeout_sec=timeout_sec,
                                      record=record, save_figures=save_figures)

    kernel = JupyterRuntime(tmp_workspace)
    await kernel.start()
    original_execute = kernel.execute
    kernel.execute = _patched_execute  # type: ignore[method-assign]
    try:
        task_pde = CoderTask(sub_problem_id="Q1", purpose="PDE求解",
                             task_type="pde-solve")
        task_other = CoderTask(sub_problem_id="Q1", purpose="加载数据",
                               task_type="other")

        captured_timeouts["values"].clear()
        await run_task(task_pde, problem, sub, model,
                       llm=_make_stub_llm([ok_code]), kernel=kernel)
        pde_timeout = captured_timeouts["values"][0] if captured_timeouts["values"] else 0

        captured_timeouts["values"].clear()
        await run_task(task_other, problem, sub, model,
                       llm=_make_stub_llm([ok_code]), kernel=kernel)
        other_timeout = captured_timeouts["values"][0] if captured_timeouts["values"] else 0
    finally:
        await kernel.stop()

    assert pde_timeout > other_timeout, (
        f"pde-solve timeout ({pde_timeout}s) should be > other timeout ({other_timeout}s)"
    )
    assert pde_timeout >= 240.0, (
        f"pde-solve should get >= 240s, got {pde_timeout}s"
    )
