"""FrameworkEngine tests — stub the LLM caller, drive steps end-to-end."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

import pytest

from mcm.runtime.framework import Framework, FrameworkEngine, StepSpec
from mcm.runtime.models import LLMRequest, LLMResponse


def _stub_caller(
    responses: list[str],
) -> Callable[[LLMRequest], Awaitable[LLMResponse]]:
    """Return an async callable that pops responses in order."""
    idx = {"i": 0}

    async def _call(req: LLMRequest) -> LLMResponse:
        i = idx["i"]
        idx["i"] += 1
        if i >= len(responses):
            raise RuntimeError(f"Stub ran out of responses at call {i}")
        return LLMResponse(
            content=responses[i], model="deepseek-chat",
            input_tokens=10, output_tokens=20, cost_usd=0.0001, duration_sec=0.01,
        )

    return _call


SIMPLE_FRAMEWORK = Framework(
    name="test_fw",
    description="2-step test framework",
    steps=[
        StepSpec(
            id="step_1",
            description="identify topic",
            prompt_template="pick a topic",
            output_schema={"topic": "one word"},
        ),
        StepSpec(
            id="step_2",
            description="elaborate",
            prompt_template="elaborate on prior topic",
            output_schema={"elaboration": "two sentences"},
        ),
    ],
)


@pytest.mark.asyncio
async def test_framework_runs_all_steps() -> None:
    caller = _stub_caller([
        json.dumps({"topic": "optimization"}),
        json.dumps({"elaboration": "linear programming is classic. Branch and bound for integer."}),
    ])
    engine = FrameworkEngine(caller)
    result = await engine.run(SIMPLE_FRAMEWORK, inputs={"seed": "x"})
    assert result.status == "ok"
    assert len(result.steps) == 2
    assert all(s.status == "ok" for s in result.steps)
    assert result.final_output["step_1"]["topic"] == "optimization"
    assert "linear programming" in result.final_output["step_2"]["elaboration"]


@pytest.mark.asyncio
async def test_framework_retries_on_invalid_json() -> None:
    # First attempt: prose (no JSON). Second: valid JSON.
    caller = _stub_caller([
        "sorry I forgot the json format",
        json.dumps({"topic": "classification"}),
        json.dumps({"elaboration": "logistic regression works. So does random forest."}),
    ])
    engine = FrameworkEngine(caller, max_retries_per_step=2)
    result = await engine.run(SIMPLE_FRAMEWORK, inputs={})
    assert result.status == "ok"
    assert result.steps[0].status == "ok"


@pytest.mark.asyncio
async def test_framework_partial_on_single_failure() -> None:
    # step_1 succeeds; step_2 keeps returning prose past retry budget.
    caller = _stub_caller([
        json.dumps({"topic": "ok"}),
        "not json",
        "still not json",
        "still not json",
    ])
    engine = FrameworkEngine(caller, max_retries_per_step=2)
    result = await engine.run(SIMPLE_FRAMEWORK, inputs={})
    assert result.status == "partial"
    assert result.steps[0].status == "ok"
    assert result.steps[1].status == "failed"
    assert result.steps[1].error is not None
    # final_output contains only successful steps
    assert "step_1" in result.final_output
    assert "step_2" not in result.final_output


@pytest.mark.asyncio
async def test_framework_passes_prior_outputs() -> None:
    # Capture what step 2 sees as its prompt
    seen: list[str] = []

    async def capturing_caller(req: LLMRequest) -> LLMResponse:
        seen.append(req.messages[-1]["content"])
        # Return per-step valid JSON
        idx = len(seen) - 1
        if idx == 0:
            return LLMResponse(content='{"topic": "X-thing"}', model="deepseek-chat",
                               input_tokens=1, output_tokens=1, cost_usd=0, duration_sec=0)
        return LLMResponse(content='{"elaboration": "done"}', model="deepseek-chat",
                           input_tokens=1, output_tokens=1, cost_usd=0, duration_sec=0)

    engine = FrameworkEngine(capturing_caller)
    await engine.run(SIMPLE_FRAMEWORK, inputs={})
    # step 2's prompt must contain step_1's output
    assert any("X-thing" in p for p in seen[1:])


@pytest.mark.asyncio
async def test_data_resolver_called_when_needed() -> None:
    fw = Framework(
        name="with_data", description="",
        steps=[
            StepSpec(
                id="s1", description="uses data",
                prompt_template="use the data", data_needed=["stock_daily"],
                output_schema={"summary": "short"},
            ),
        ],
    )
    caller = _stub_caller([json.dumps({"summary": "done"})])

    calls: list[tuple[list[str], dict[str, Any]]] = []

    async def resolver(keys: list[str], inputs: dict[str, Any]) -> dict[str, Any]:
        calls.append((keys, inputs))
        return {"stock_daily": [{"date": "2024-01-01", "close": 100}]}

    engine = FrameworkEngine(caller, data_resolver=resolver)
    result = await engine.run(fw, inputs={"ticker": "ABC"})
    assert result.status == "ok"
    assert calls == [(["stock_daily"], {"ticker": "ABC"})]
    assert "stock_daily" in result.steps[0].data_results


# ============================================================================
# P15: _preview_data_file — xlsx/parquet to_csv uses explicit UTF-8 encoding
# ============================================================================

def test_xlsx_preview_columns_not_garbled(tmp_path: Path) -> None:
    """P15: xlsx preview should contain readable Chinese column names, not GBK garbage.

    Root cause: pd.to_csv() without explicit encoding uses system encoding (GBK
    on Windows), converting Chinese unicode to raw GBK bytes that appear garbled
    when read back as UTF-8 — causing LLM to write wrong column names → KeyError.
    Fix: to_csv(encoding='utf-8').
    """
    import pandas as pd
    from mcm.agents.problem_parser import _preview_data_file

    # Create a small xlsx with Chinese column names (simulating 2022A 附件4.xlsx)
    xlsx_path = tmp_path / "附件4.xlsx"
    df = pd.DataFrame({
        "参数": ["浮体质量 (kg)", "海水密度 (kg/m3)", "弹簧刚度 (N/m)"],
        "取值": [4866.0, 1025.0, 80000.0],
    })
    df.to_excel(xlsx_path, index=False)

    data_file = _preview_data_file(xlsx_path)
    preview = data_file.preview_head

    # The preview should contain readable Chinese characters, not GBK garbage
    # GBK-encoded "参数" looks like "����" or similar garbled bytes when misread
    assert "参数" in preview, (
        f"Column name '参数' not found in preview — GBK encoding bug? preview={preview[:200]!r}"
    )
    assert "取值" in preview, (
        f"Column name '取值' not found in preview — preview={preview[:200]!r}"
    )
    assert "浮体质量" in preview, (
        f"Row value '浮体质量' not found in preview — preview={preview[:200]!r}"
    )


def test_xlsx_preview_without_chinese_works(tmp_path: Path) -> None:
    """Non-Chinese xlsx preview should still work correctly after the fix."""
    import pandas as pd
    from mcm.agents.problem_parser import _preview_data_file

    xlsx_path = tmp_path / "data.xlsx"
    df = pd.DataFrame({"time_s": [0.0, 0.1, 0.2], "value": [1.0, 2.5, 3.1]})
    df.to_excel(xlsx_path, index=False)

    data_file = _preview_data_file(xlsx_path)
    assert "time_s" in data_file.preview_head
    assert "value" in data_file.preview_head


def test_csv_preview_gbk_file(tmp_path: Path) -> None:
    """CSV files with GBK encoding should still be readable in preview (utf-8 errors=replace)."""
    from mcm.agents.problem_parser import _preview_data_file

    csv_path = tmp_path / "data.csv"
    # Write GBK content
    csv_path.write_bytes("时间,值\n1,100\n2,200\n".encode("gbk"))

    # Should not crash; content may be garbled but no exception
    data_file = _preview_data_file(csv_path)
    assert isinstance(data_file.preview_head, str)
    # Size and filename should be correct regardless
    assert data_file.filename == "data.csv"
    assert data_file.size_bytes > 0
