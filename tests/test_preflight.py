"""Preflight check tests — stub DeepSeekClient, verify we fail fast and loud."""

from __future__ import annotations

import pytest

from mcm.runtime.llm import (
    DeepSeekClient,
    PreflightFailed,
    preflight_check,
)
from mcm.runtime.models import LLMRequest, LLMResponse


class _StubClient(DeepSeekClient):
    """Drive preflight_check without touching the network."""

    def __init__(self, behaviour) -> None:
        self.api_key = "stub"
        self.base_url = "https://stub.invalid"
        self.timeout = 15.0
        self._behaviour = behaviour
        self.call_count = 0

    async def complete(self, req: LLMRequest) -> LLMResponse:  # type: ignore[override]
        self.call_count += 1
        if isinstance(self._behaviour, Exception):
            raise self._behaviour
        if callable(self._behaviour):
            return self._behaviour(req)
        return self._behaviour


@pytest.mark.asyncio
async def test_preflight_succeeds_on_normal_reply() -> None:
    ok = LLMResponse(
        content="pong", model="deepseek-chat",
        input_tokens=3, output_tokens=1, cost_usd=0.0, duration_sec=0.01,
    )
    client = _StubClient(ok)
    await preflight_check(client)           # must not raise
    assert client.call_count == 1


@pytest.mark.asyncio
async def test_preflight_unauth_gives_actionable_hint() -> None:
    client = _StubClient(RuntimeError("LLM HTTP 401 from deepseek-chat: invalid api key"))
    with pytest.raises(PreflightFailed) as exc:
        await preflight_check(client)
    msg = str(exc.value)
    assert "DEEPSEEK_API_KEY" in msg or "api key" in msg.lower()


@pytest.mark.asyncio
async def test_preflight_network_error_gives_network_hint() -> None:
    client = _StubClient(RuntimeError("httpx ConnectError: cannot resolve api.deepseek.com"))
    with pytest.raises(PreflightFailed) as exc:
        await preflight_check(client)
    msg = str(exc.value).lower()
    assert "reach" in msg or "connectivity" in msg or "base_url" in msg or "network" in msg


@pytest.mark.asyncio
async def test_preflight_balance_error_gives_balance_hint() -> None:
    client = _StubClient(RuntimeError("LLM HTTP 402 from deepseek-chat: insufficient balance"))
    with pytest.raises(PreflightFailed) as exc:
        await preflight_check(client)
    assert "balance" in str(exc.value).lower()


@pytest.mark.asyncio
async def test_preflight_empty_content_flagged() -> None:
    empty = LLMResponse(
        content="   ", model="deepseek-chat",
        input_tokens=1, output_tokens=0, cost_usd=0.0, duration_sec=0.0,
    )
    client = _StubClient(empty)
    with pytest.raises(PreflightFailed) as exc:
        await preflight_check(client)
    assert "empty" in str(exc.value).lower()


@pytest.mark.asyncio
async def test_preflight_restores_timeout() -> None:
    """Even on failure, client.timeout must go back to its original value."""
    ok = LLMResponse(content="pong", model="deepseek-chat",
                     input_tokens=1, output_tokens=1, cost_usd=0.0, duration_sec=0.0)
    client = _StubClient(ok)
    original = client.timeout
    await preflight_check(client, timeout_sec=3.0)
    assert client.timeout == original
