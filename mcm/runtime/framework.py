"""Framework Engine — execute a multi-step pipeline of LLM+tool calls.

Design mirrors polymarket skills/event/frameworks/engine.py:
- A Framework is a list of named Steps.
- Each Step declares a prompt template, JSON output schema hint, and optional
  data_needed / available_tools.
- Each Step receives all prior steps' outputs as context.
- On JSON parse failure, retry with an explicit "output JSON only" reminder.
- Full step trace is captured for observability (writing_log.jsonl equivalent).

The engine is stateless — callers own context/budget. Caller passes in an
LLMCaller plus optional tool_runner + data_resolver.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .llm import LLMCaller, extract_json
from .models import LLMRequest


# ============================================================================
# Step / Framework definitions
# ============================================================================


@dataclass(frozen=True)
class StepSpec:
    """Declarative spec for one framework step."""

    id: str                                        # "step_1_restate"
    description: str                               # human-readable
    prompt_template: str                           # uses {input.x} {prior.step_1.y} placeholders
    output_schema: dict[str, str] = field(default_factory=dict)  # field → hint
    data_needed: list[str] = field(default_factory=list)          # keys for DataResolver
    available_tools: list[str] = field(default_factory=list)      # keys for ToolRunner
    model_tier: str = "chat"                       # which LLM tier
    max_tokens: int = 4000
    temperature: float = 0.3


@dataclass(frozen=True)
class Framework:
    """A named multi-step pipeline."""

    name: str
    description: str
    steps: list[StepSpec]
    system_prompt: str = (
        "你是一位国赛(CUMCM)建模专家。严格按照每一步要求输出 JSON。"
        "不要编造数据。若信息不足,在 JSON 中标记 'needs_more_info' 字段。"
    )


# ============================================================================
# Resolvers / runners — callbacks injected by caller
# ============================================================================


DataResolver = Callable[[list[str], dict[str, Any]], Awaitable[dict[str, Any]]]
"""Given a list of data_needed keys and the current step's input dict,
return a dict of {key: resolved_value}. May hit connectors or kernel."""

ToolRunner = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
"""Given a tool key and args, return tool output as a dict."""


# ============================================================================
# Trace types
# ============================================================================


@dataclass
class StepTrace:
    step_id: str
    status: str                     # "ok" | "failed" | "skipped"
    prompt: str
    raw_response: str
    parsed_output: dict[str, Any]
    data_results: dict[str, Any]
    tool_results: dict[str, Any]
    duration_sec: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "status": self.status,
            "prompt_chars": len(self.prompt),
            "raw_response_chars": len(self.raw_response),
            "parsed_output": self.parsed_output,
            "data_results_keys": list(self.data_results.keys()),
            "tool_results_keys": list(self.tool_results.keys()),
            "duration_sec": round(self.duration_sec, 3),
            "error": self.error,
        }


@dataclass
class FrameworkResult:
    framework_name: str
    status: str                     # "ok" | "partial" | "failed"
    steps: list[StepTrace]
    final_output: dict[str, Any]    # merged outputs from all ok steps

    def step(self, step_id: str) -> StepTrace | None:
        for s in self.steps:
            if s.step_id == step_id:
                return s
        return None


# ============================================================================
# Engine
# ============================================================================


class FrameworkEngine:
    """Executes a Framework step by step, accumulating context."""

    def __init__(
        self,
        llm: LLMCaller,
        *,
        data_resolver: DataResolver | None = None,
        tool_runner: ToolRunner | None = None,
        max_retries_per_step: int = 2,
        data_spec_md: str = "",
    ) -> None:
        """data_spec_md: pre-rendered domain-rules markdown (P0-1, v0.6.5).
        If non-empty, it's appended to every step's user prompt so the LLM
        has the user-provided domain rules in front of it on each call.
        Empty string ⇒ no injection (legacy behavior).
        """
        self.llm = llm
        self.data_resolver = data_resolver
        self.tool_runner = tool_runner
        self.max_retries = max_retries_per_step
        self.data_spec_md = data_spec_md

    async def run(
        self,
        framework: Framework,
        inputs: dict[str, Any],
    ) -> FrameworkResult:
        prior_outputs: dict[str, dict[str, Any]] = {}
        traces: list[StepTrace] = []
        any_ok = False

        for step in framework.steps:
            trace = await self._run_step(framework, step, inputs, prior_outputs)
            traces.append(trace)
            if trace.status == "ok":
                prior_outputs[step.id] = trace.parsed_output
                any_ok = True
            else:
                # Still record the failure marker so later steps see what was tried,
                # but don't count it as progress for the overall status decision.
                prior_outputs[step.id] = {"__failed__": True, "error": trace.error}

        # Overall status: ok iff every step succeeded; failed iff none did;
        # partial otherwise. The old code used "prior_outputs truthy" which
        # treated failure markers as successes.
        if all(t.status == "ok" for t in traces):
            overall_status = "ok"
        elif not any_ok:
            overall_status = "failed"
        else:
            overall_status = "partial"

        final: dict[str, Any] = {}
        for sid, out in prior_outputs.items():
            if not out.get("__failed__"):
                final[sid] = out

        return FrameworkResult(
            framework_name=framework.name,
            status=overall_status,
            steps=traces,
            final_output=final,
        )

    async def _run_step(
        self,
        framework: Framework,
        step: StepSpec,
        inputs: dict[str, Any],
        prior_outputs: dict[str, dict[str, Any]],
    ) -> StepTrace:
        start = time.monotonic()

        # 1. Resolve data
        data_results: dict[str, Any] = {}
        if step.data_needed and self.data_resolver is not None:
            try:
                data_results = await self.data_resolver(step.data_needed, inputs)
            except Exception as e:  # noqa: BLE001
                data_results = {"_error": f"data_resolver failed: {e}"}

        # 2. Build prompt
        prompt = self._build_prompt(framework, step, inputs, prior_outputs, data_results)

        # 3. Call LLM with retries
        tool_results: dict[str, Any] = {}
        raw_response = ""
        parsed_output: dict[str, Any] = {}
        error: str | None = None
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                req = LLMRequest(
                    messages=[
                        {"role": "system", "content": framework.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    model=step.model_tier,
                    temperature=step.temperature,
                    max_tokens=step.max_tokens,
                    response_format="json_object",
                )
                resp = await self.llm(req)
                raw_response = resp.content
                parsed_output = extract_json(resp.content)

                # 4. Optional tool calls (if LLM requested any)
                if self.tool_runner and step.available_tools:
                    requested = parsed_output.get("requested_tools", [])
                    allowed = set(step.available_tools)
                    for tool_req in requested:
                        if isinstance(tool_req, dict):
                            tkey = tool_req.get("tool")
                            targs = tool_req.get("args", {})
                        elif isinstance(tool_req, str):
                            tkey = tool_req
                            targs = {}
                        else:
                            continue
                        if tkey in allowed:
                            try:
                                tool_results[tkey] = await self.tool_runner(tkey, targs)
                            except Exception as te:  # noqa: BLE001
                                tool_results[tkey] = {"_error": str(te)}
                break
            except ValueError as ve:
                # JSON parse failed — add reminder and retry
                last_exc = ve
                prompt = prompt + (
                    "\n\n**提醒**:上一次输出无法解析为 JSON。请只输出一个有效的 "
                    "JSON 对象,不要添加任何额外的说明文字。"
                )
                if attempt == self.max_retries:
                    error = f"JSON parse failed after {attempt+1} attempts: {ve}"
            except Exception as e:  # noqa: BLE001
                last_exc = e
                if attempt == self.max_retries:
                    error = f"LLM call failed: {e}"
                else:
                    await asyncio.sleep(1.0 + attempt)

        status = "ok" if error is None else "failed"
        duration = time.monotonic() - start

        return StepTrace(
            step_id=step.id,
            status=status,
            prompt=prompt,
            raw_response=raw_response,
            parsed_output=parsed_output,
            data_results=data_results,
            tool_results=tool_results,
            duration_sec=duration,
            error=error,
        )

    def _build_prompt(
        self,
        framework: Framework,
        step: StepSpec,
        inputs: dict[str, Any],
        prior_outputs: dict[str, dict[str, Any]],
        data_results: dict[str, Any],
    ) -> str:
        """Assemble the user prompt with inputs, prior step outputs, data, and schema."""
        import json as _json

        lines = []
        lines.append(f"# 框架: {framework.name}")
        lines.append(f"# 当前步骤: {step.id} — {step.description}")
        lines.append("")
        lines.append("## 用户输入")
        lines.append("```json")
        lines.append(_json.dumps(inputs, ensure_ascii=False, indent=2))
        lines.append("```")
        if prior_outputs:
            lines.append("")
            lines.append("## 先前步骤输出")
            lines.append("```json")
            lines.append(_json.dumps(prior_outputs, ensure_ascii=False, indent=2, default=str))
            lines.append("```")
        if data_results:
            lines.append("")
            lines.append("## 真实数据参考 (data_needed)")
            lines.append("```json")
            lines.append(_json.dumps(data_results, ensure_ascii=False, indent=2, default=str))
            lines.append("```")
        lines.append("")
        lines.append("## 本步任务")
        lines.append(step.prompt_template)
        if step.output_schema:
            lines.append("")
            lines.append("## 输出格式 (JSON)")
            lines.append("必须严格输出以下字段的 JSON 对象:")
            for k, hint in step.output_schema.items():
                lines.append(f"- `{k}`: {hint}")
        if step.available_tools:
            lines.append("")
            lines.append("## 可选工具")
            lines.append(
                "若需调用工具,在 JSON 中加入 `requested_tools` 字段,值为 "
                "`[{\"tool\": \"key\", \"args\": {...}}]`。"
            )
            lines.append(f"可用工具: {', '.join(step.available_tools)}")
        # P0-1 (v0.6.5): data spec injection.
        # User-provided domain rules / data file paths / column meanings get
        # appended to every step prompt. Empty string ⇒ no-op (legacy behavior).
        if self.data_spec_md:
            lines.append("")
            lines.append(self.data_spec_md)
        return "\n".join(lines)
