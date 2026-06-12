"""LLM client + JSON extraction + budget + retry tests.

No real network calls — we stub DeepSeekClient.complete and drive tracked_caller.
"""

from __future__ import annotations

import pytest

from mcm.runtime.llm import (
    BudgetExceeded,
    DeepSeekClient,
    MODELS,
    estimate_cost,
    estimate_tokens,
    extract_json,
    resolve_model,
    tracked_caller,
)
from mcm.runtime.models import Budget, LLMRequest, LLMResponse


class TestExtractJson:
    def test_pure_json(self) -> None:
        out = extract_json('{"a": 1, "b": "x"}')
        assert out == {"a": 1, "b": "x"}

    def test_json_in_fence(self) -> None:
        text = '```json\n{"key": [1, 2, 3]}\n```'
        assert extract_json(text) == {"key": [1, 2, 3]}

    def test_json_with_prose(self) -> None:
        text = '这是分析:\n{"result": "ok"}\n\n供参考。'
        assert extract_json(text) == {"result": "ok"}

    def test_nested_braces(self) -> None:
        text = '{"outer": {"inner": {"deep": 42}}}'
        assert extract_json(text) == {"outer": {"inner": {"deep": 42}}}

    def test_braces_inside_string(self) -> None:
        text = '{"code": "for i in range(10): {print(i)}", "ok": true}'
        out = extract_json(text)
        assert out["ok"] is True
        assert "range(10)" in out["code"]

    def test_escaped_quotes_in_string(self) -> None:
        text = r'{"msg": "he said \"hi\" to me"}'
        out = extract_json(text)
        assert "hi" in out["msg"]

    def test_invalid_raises(self) -> None:
        with pytest.raises(ValueError):
            extract_json("not json at all, no braces")


class TestModelResolution:
    def test_known_tier(self) -> None:
        m = resolve_model("chat")
        assert m.name in MODELS

    def test_known_name(self) -> None:
        m = resolve_model("deepseek-chat")
        assert m.name == "deepseek-chat"

    def test_unknown_raises(self) -> None:
        with pytest.raises(ValueError):
            resolve_model("gpt-9000")


class TestCostEstimation:
    def test_cost_calc(self) -> None:
        model = MODELS["deepseek-chat"]
        cost = estimate_cost(model, input_tokens=1_000_000, output_tokens=1_000_000)
        assert abs(cost - (model.input_usd_per_1m + model.output_usd_per_1m)) < 1e-9

    def test_token_estimate(self) -> None:
        assert estimate_tokens("") >= 1  # floor at 1
        assert estimate_tokens("x" * 100) > 1


class TestTrackedCaller:
    @pytest.mark.asyncio
    async def test_budget_enforced_before_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """tracked_caller should raise BudgetExceeded pre-flight — no LLM call made."""
        client = DeepSeekClient.__new__(DeepSeekClient)  # bypass __init__
        client.api_key = "fake"
        client.base_url = "https://example"
        client.timeout = 5

        called = {"count": 0}

        async def fake_complete(self: DeepSeekClient, req: LLMRequest) -> LLMResponse:
            called["count"] += 1
            return LLMResponse(content="{}", model="deepseek-chat",
                               input_tokens=1, output_tokens=1, cost_usd=0.0001,
                               duration_sec=0.01)

        monkeypatch.setattr(DeepSeekClient, "complete", fake_complete)

        budget = Budget(paper_slug="t", budget_limit_usd=0.000001)  # absurdly tiny
        call = tracked_caller(client, budget, agent_name="x")

        with pytest.raises(BudgetExceeded):
            await call(LLMRequest(messages=[{"role": "user", "content": "hi"}],
                                  model="chat", max_tokens=1000))
        assert called["count"] == 0, "budget check must happen before the HTTP call"

    @pytest.mark.asyncio
    async def test_cost_recorded_after_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = DeepSeekClient.__new__(DeepSeekClient)
        client.api_key = "fake"
        client.base_url = "https://example"
        client.timeout = 5

        async def fake_complete(self: DeepSeekClient, req: LLMRequest) -> LLMResponse:
            return LLMResponse(content='{"ok": true}', model="deepseek-chat",
                               input_tokens=500, output_tokens=200, cost_usd=0.0003,
                               duration_sec=0.1)

        monkeypatch.setattr(DeepSeekClient, "complete", fake_complete)

        budget = Budget(paper_slug="t", budget_limit_usd=5.0)
        call = tracked_caller(client, budget, agent_name="agent-x")
        resp = await call(LLMRequest(messages=[{"role": "user", "content": "hi"}],
                                     model="chat", max_tokens=500))

        assert resp.content == '{"ok": true}'
        assert len(budget.records) == 1
        assert budget.records[0].agent == "agent-x"
        assert abs(budget.consumed_usd - 0.0003) < 1e-9

    @pytest.mark.asyncio
    async def test_on_exceed_notified_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = DeepSeekClient.__new__(DeepSeekClient)
        client.api_key = "fake"
        client.base_url = "https://example"
        client.timeout = 5

        calls: list[str] = []

        async def fake_complete(self: DeepSeekClient, req: LLMRequest) -> LLMResponse:
            return LLMResponse(content='{}', model="deepseek-chat",
                               input_tokens=1, output_tokens=1, cost_usd=0.0,
                               duration_sec=0.0)

        monkeypatch.setattr(DeepSeekClient, "complete", fake_complete)

        budget = Budget(paper_slug="t", budget_limit_usd=1e-9)
        notify_count = {"n": 0}
        call = tracked_caller(client, budget, agent_name="x",
                              on_exceed=lambda _: notify_count.__setitem__("n", notify_count["n"] + 1))

        for _ in range(3):
            with pytest.raises(BudgetExceeded):
                await call(LLMRequest(messages=[{"role": "user", "content": "hi"}],
                                      model="chat", max_tokens=1000))
        assert notify_count["n"] == 1, "on_exceed must fire exactly once"
