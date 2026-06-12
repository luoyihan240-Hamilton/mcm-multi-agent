"""LLM client layer with tiered model routing, JSON parsing, retry, cost tracking.

Design notes:
- DeepSeek API, OpenAI-compatible schema via httpx (no SDK dependency).
- Three model tiers: pro (complex reasoning) / chat (bulk filling) / flash (cheap scanning).
- Strict error handling: non-200 raises, missing 'choices' raises (no silent fallbacks).
- Tracked caller wraps any caller with budget enforcement (pre-call check + post-call debit).
- JSON parsing uses bracket-matching state machine for robustness against nested structures.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx

from .models import Budget, CostRecord, LLMRequest, LLMResponse


# ============================================================================
# Model registry — tier → concrete model id + pricing
# ============================================================================


@dataclass(frozen=True)
class ModelSpec:
    name: str
    tier: str                     # "pro" | "chat" | "flash"
    input_usd_per_1m: float
    output_usd_per_1m: float
    max_tokens_cap: int
    supports_json: bool = True


MODELS: dict[str, ModelSpec] = {
    # DeepSeek official pricing (2026-05), subject to change
    "deepseek-reasoner": ModelSpec(
        name="deepseek-reasoner",
        tier="pro",
        input_usd_per_1m=1.74,
        output_usd_per_1m=3.48,
        max_tokens_cap=8000,
    ),
    "deepseek-chat": ModelSpec(
        name="deepseek-chat",
        tier="chat",
        input_usd_per_1m=0.27,
        output_usd_per_1m=1.10,
        max_tokens_cap=8000,
    ),
}

TIER_DEFAULTS: dict[str, str] = {
    "pro": "deepseek-reasoner",
    "chat": "deepseek-chat",
    "flash": "deepseek-chat",      # DeepSeek has no cheaper tier; reuse chat
}


def resolve_model(tier_or_name: str) -> ModelSpec:
    """Accept either a tier ('pro'/'chat'/'flash') or a concrete model name."""
    if tier_or_name in TIER_DEFAULTS:
        tier_or_name = TIER_DEFAULTS[tier_or_name]
    if tier_or_name not in MODELS:
        raise ValueError(f"Unknown model or tier: {tier_or_name}")
    return MODELS[tier_or_name]


# ============================================================================
# Budget enforcement
# ============================================================================


class BudgetExceeded(Exception):
    """Raised before a call is sent when pre-check fails."""


def estimate_cost(model: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * model.input_usd_per_1m / 1_000_000
        + output_tokens * model.output_usd_per_1m / 1_000_000
    )


def estimate_tokens(text: str) -> int:
    """Rough estimate: 2.5 chars/token for Chinese-heavy text."""
    return max(1, int(len(text) / 2.5))


# ============================================================================
# DeepSeek HTTP client
# ============================================================================


class DeepSeekClient:
    """Thin async wrapper around DeepSeek's OpenAI-compatible chat completions."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 180.0,
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not set")
        self.base_url = (
            base_url
            or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        ).rstrip("/")
        self.timeout = timeout_sec

    async def complete(self, req: LLMRequest) -> LLMResponse:
        model = resolve_model(req.model)
        body: dict[str, Any] = {
            "model": model.name,
            "messages": req.messages,
            "temperature": req.temperature,
            "max_tokens": min(req.max_tokens, model.max_tokens_cap),
        }
        if req.response_format == "json_object" and model.supports_json:
            body["response_format"] = {"type": "json_object"}

        start = time.monotonic()
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            resp = await http.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
        duration = time.monotonic() - start

        # Strict error checks — no silent fallback
        if resp.status_code != 200:
            raise RuntimeError(
                f"LLM HTTP {resp.status_code} from {model.name}: {resp.text[:500]}"
            )
        data = resp.json()
        if "choices" not in data or not data["choices"]:
            raise RuntimeError(f"LLM response missing 'choices': {str(data)[:500]}")

        content = data["choices"][0].get("message", {}).get("content", "")
        usage = data.get("usage", {})
        input_tokens = int(usage.get("prompt_tokens", estimate_tokens(json.dumps(req.messages))))
        output_tokens = int(usage.get("completion_tokens", estimate_tokens(content)))
        cost = estimate_cost(model, input_tokens, output_tokens)

        return LLMResponse(
            content=content,
            model=model.name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            duration_sec=duration,
            raw=data,
        )


# ============================================================================
# Retry wrapper
# ============================================================================


async def complete_with_retry(
    client: DeepSeekClient,
    req: LLMRequest,
    *,
    max_attempts: int = 5,
) -> LLMResponse:
    """Exponential backoff on 5xx / 429 / empty content.

    On 'Empty LLM content' (DeepSeek occasionally returns "" in json_object mode
    even on a healthy 200), nudge temperature on retry so we don't keep landing
    in the same degenerate sampling region.
    """
    backoff = [1.0, 4.0, 8.0, 16.0, 32.0]
    last_exc: Exception | None = None
    cur_req = req
    for attempt in range(max_attempts):
        try:
            resp = await client.complete(cur_req)
            if not resp.content.strip():
                raise RuntimeError("Empty LLM content")
            return resp
        except Exception as e:  # noqa: BLE001
            last_exc = e
            msg = str(e)
            retriable = (
                "429" in msg
                or "502" in msg
                or "503" in msg
                or "504" in msg
                or "Empty LLM content" in msg
                or "timeout" in msg.lower()
            )
            if attempt == max_attempts - 1 or not retriable:
                raise
            # On Empty content, perturb temperature to escape degenerate sampling.
            if "Empty LLM content" in msg:
                from .models import LLMRequest as _LR
                bumped = min(1.0, max(0.1, cur_req.temperature + 0.15))
                cur_req = _LR(
                    messages=cur_req.messages,
                    model=cur_req.model,
                    temperature=bumped,
                    max_tokens=cur_req.max_tokens,
                    response_format=cur_req.response_format,
                )
            await asyncio.sleep(backoff[min(attempt, len(backoff) - 1)])
    assert last_exc is not None
    raise last_exc


# ============================================================================
# API key preflight
# ============================================================================


class PreflightFailed(Exception):
    """Raised when the LLM endpoint is unreachable / unauthorised pre-flight.

    The user-facing message must be actionable ("check .env", "check network")
    so users fail in 3 seconds instead of burning their 10-minute pipeline
    budget and *then* discovering a bad key.
    """


async def preflight_check(client: DeepSeekClient, *, timeout_sec: float = 15.0) -> None:
    """One trivial call to verify auth + reachability before running a pipeline.

    Not counted against user's paper budget — it's a sanity check.
    On failure raises PreflightFailed with a user-facing message.
    """
    old_timeout = client.timeout
    client.timeout = timeout_sec
    try:
        resp = await client.complete(LLMRequest(
            messages=[
                {"role": "system", "content": "Respond with exactly: pong"},
                {"role": "user", "content": "ping"},
            ],
            model="chat",
            temperature=0.0,
            max_tokens=4,
            response_format="text",
        ))
    except Exception as e:  # noqa: BLE001
        msg = str(e).lower()
        if "401" in msg or "unauthorized" in msg or "invalid api key" in msg or "authentication" in msg:
            hint = (
                "DeepSeek API rejected the key. Check DEEPSEEK_API_KEY in .env "
                "(format: sk-...). Generate a new key at https://platform.deepseek.com."
            )
        elif "timeout" in msg or "connection" in msg or "resolve" in msg or "network" in msg:
            hint = (
                "Cannot reach the DeepSeek endpoint. Check internet connectivity "
                "and DEEPSEEK_BASE_URL (default: https://api.deepseek.com/v1)."
            )
        elif "402" in msg or "insufficient" in msg or "balance" in msg:
            hint = "DeepSeek account has insufficient balance. Top up before running."
        else:
            hint = f"Unexpected LLM error: {e}"
        raise PreflightFailed(hint) from e
    finally:
        client.timeout = old_timeout

    if not resp.content.strip():
        raise PreflightFailed(
            "LLM responded with empty content — the endpoint may be misconfigured."
        )


# ============================================================================
# Budget-tracked caller
# ============================================================================


LLMCaller = Callable[[LLMRequest], Awaitable[LLMResponse]]

# Trace logger — records every LLM call for post-hoc accountability.
# Writes JSONL to workspace/trace/{agent}_{seq}.jsonl. Each line is one call
# with full prompt, response, timing, and cost. Enabled when TRACE_DIR is set
# on the caller (set by orchestrator from state.workspace + "/trace/").
_trace_seq: dict[str, int] = {}


def _write_trace(
    trace_dir: str | None,
    agent_name: str,
    req: LLMRequest,
    resp: LLMResponse | None,
    error: str | None = None,
) -> None:
    """Append one trace entry. Non-blocking, never raises."""
    if not trace_dir:
        return
    import os
    from pathlib import Path
    try:
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
        seq = _trace_seq.get(agent_name, 0)
        _trace_seq[agent_name] = seq + 1
        entry = {
            "seq": seq,
            "agent": agent_name,
            "model": req.model,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "prompt": req.messages,
            "response": resp.content[:8000] if resp else None,
            "input_tokens": resp.input_tokens if resp else 0,
            "output_tokens": resp.output_tokens if resp else 0,
            "cost_usd": resp.cost_usd if resp else 0,
            "duration_sec": resp.duration_sec if resp else 0,
            "error": error,
        }
        trace_path = Path(trace_dir) / f"{agent_name}.jsonl"
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass  # trace is best-effort, never crash the pipeline


def tracked_caller(
    client: DeepSeekClient,
    budget: Budget,
    *,
    agent_name: str,
    trace_dir: str | None = None,
    on_exceed: Callable[[Budget], None] | None = None,
) -> LLMCaller:
    """Return an async callable that debits budget on every call.

    Pre-call: pessimistic upper-bound estimate (max_tokens at output rate).
    Post-call: record actual cost from usage.

    trace_dir (v0.7.4): when set, every call's prompt + response is logged to
    {trace_dir}/{agent_name}.jsonl for post-hoc accountability and root-cause
    analysis during 复盘.
    """
    _exceed_notified = {"flag": False}

    async def _call(req: LLMRequest) -> LLMResponse:
        model = resolve_model(req.model)
        # Pre-check: pessimistic upper bound
        worst_input = estimate_tokens(json.dumps(req.messages))
        worst_output = min(req.max_tokens, model.max_tokens_cap)
        worst_cost = estimate_cost(model, worst_input, worst_output)
        if budget.consumed_usd + worst_cost > budget.budget_limit_usd:
            if not _exceed_notified["flag"] and on_exceed is not None:
                _exceed_notified["flag"] = True
                on_exceed(budget)
            raise BudgetExceeded(
                f"Budget would exceed: consumed=${budget.consumed_usd:.3f} "
                f"+ upper=${worst_cost:.3f} > limit=${budget.budget_limit_usd:.3f}"
            )

        try:
            resp = await complete_with_retry(client, req)
        except Exception as e:
            _write_trace(trace_dir, agent_name, req, None, error=str(e))
            raise

        budget.add(
            CostRecord(
                agent=agent_name,
                model=resp.model,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
            )
        )
        _write_trace(trace_dir, agent_name, req, resp)
        return resp

    return _call


# ============================================================================
# Robust JSON parsing from LLM output
# ============================================================================


def extract_json(content: str) -> dict[str, Any]:
    """Extract the first top-level JSON object from LLM text output.

    Uses bracket matching with proper string-escape handling. Accepts:
      - Pure JSON
      - JSON wrapped in ```json fences
      - JSON mixed with prose before/after

    Raises ValueError on failure.
    """
    # Strip common markdown fences
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            # ```json\n...\n```
            text = "\n".join(lines[1:-1]) if lines[-1].strip().startswith("```") else "\n".join(lines[1:])

    # Find balanced top-level { ... } with string awareness
    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidate = text[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    # Continue scanning — next balanced block might parse
                    start = -1

    raise ValueError(f"No valid JSON object found in content:\n{content[:500]}")
