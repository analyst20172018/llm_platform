"""Offline context-budget regressions for both Anthropic request paths."""

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_platform.adapters.anthropic_adapter import (
    AnthropicAdapter,
    BETA_FLAGS,
    ContextWindowExceededError,
    TokenCountError,
)
from llm_platform.helpers.model_config import Model
from llm_platform.services.conversation import Conversation, Message
from llm_platform.services.files import ImageFile


def make_adapter(input_tokens, asynchronous=False, *, output_cap=128_000, adaptive=True):
    adapter = AnthropicAdapter()
    adapter.model_config = {"test": Model({
        "name": "test", "context_window": 1_000_000, "adaptive_thinking": adaptive,
        "additional_parameters": {"max_tokens": {"default": output_cap}},
    })}
    client = MagicMock()
    mock = AsyncMock if asynchronous else MagicMock
    count = mock(return_value=NS(input_tokens=input_tokens))
    create = mock(return_value=NS(
        model="test", stop_reason="end_turn", content=[NS(type="text", text="done")],
        usage=NS(input_tokens=123, output_tokens=7),
    ))
    client.beta.messages.count_tokens = count
    client.beta.messages.create = create
    if asynchronous:
        adapter._async_client = client
    else:
        adapter._client = client
    return adapter, count, create


def run_round(adapter, asynchronous, model, state, **kwargs):
    if asynchronous:
        return asyncio.run(adapter.request_llm_async(model, state, **kwargs))
    return adapter.request_llm(model, state, **kwargs)


def request(adapter, asynchronous, functions=None, **parameters):
    state = Conversation([Message("user", "news")], "Analyze the evidence.")
    parameters = {"max_tokens": 128_000, "reasoning": {"effort": "high"}, **parameters}
    return run_round(adapter, asynchronous, "test", state, functions=functions, additional_parameters=parameters)


def web_search(query: str):
    """Client function that shares the hosted search tool's name."""
    return query


def lookup(query: str):
    return query


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("input_tokens", [1_530_595, 1_000_000, 999_000])
def test_oversized_prompt_never_reaches_generation(asynchronous, input_tokens):
    adapter, count, create = make_adapter(input_tokens, asynchronous)
    with pytest.raises(ContextWindowExceededError, match="Reduce or split") as error:
        request(adapter, asynchronous)
    assert error.value.input_tokens == input_tokens
    assert error.value.context_window == 1_000_000
    assert error.value.max_tokens == 128_000
    count.assert_called_once()
    create.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("functions", [[], [web_search]], ids=["plain", "client-function"])
def test_count_failure_stops_generation_and_preserves_cause(asynchronous, functions):
    adapter, count, create = make_adapter(0, asynchronous)
    cause = RuntimeError("count service unavailable")
    count.side_effect = cause
    with pytest.raises(TokenCountError) as error:
        request(adapter, asynchronous, functions)
    assert error.value.__cause__ is cause
    count.assert_called_once()
    create.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("functions", [[], [web_search]], ids=["plain", "client-function"])
def test_count_uses_full_request_and_stream_choice_uses_corrected_limit(asynchronous, functions, monkeypatch):
    monkeypatch.setitem(BETA_FLAGS, "test", ["test-beta"])
    adapter, count, create = make_adapter(989_000, asynchronous)
    result = request(adapter, asynchronous, functions)
    assert result.content == "done"
    counted = count.call_args.kwargs
    sent = create.call_args.kwargs
    for name in ("model", "system", "messages", "tools", "thinking", "output_config", "betas", "cache_control"):
        assert counted[name] == sent[name]
    assert [tool["name"] for tool in sent["tools"]] == [func.__name__ for func in functions]
    assert sent["max_tokens"] == 10_000
    assert not sent.get("stream", False)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_fixed_thinking_budget_requires_room_for_visible_output(asynchronous):
    adapter, count, create = make_adapter(990_000, asynchronous, adaptive=False)
    with pytest.raises(ContextWindowExceededError):
        request(adapter, asynchronous)
    create.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(("hosted", "functions", "requested", "expected"), [
    (["web_search"], [], 4_096, 4_096),
    (["web_search"], [lookup], None, 8_192),
    (["code_execution"], [], 16_384, 8_192),
    (["code_execution"], [web_search], 16_384, 8_192),
    (["web_search", "code_execution"], [], 16_384, 8_192),
])
def test_hosted_tools_generate_without_counting(asynchronous, hosted, functions, requested, expected):
    adapter, count, create = make_adapter(1_530_595, asynchronous, output_cap=8_192)
    options = dict.fromkeys(hosted, True)
    if "web_search" in hosted:
        options["web_search_options"] = {"max_uses": 3}
    result = request(adapter, asynchronous, functions, max_tokens=requested, **options)

    count.assert_not_called()
    create.assert_called_once()
    sent = create.call_args.kwargs
    expected_names = [func.__name__ for func in functions] + hosted
    assert [tool["name"] for tool in sent["tools"]] == expected_names
    for tool in sent["tools"]:
        if tool["name"] in hosted:
            assert tool["type"].startswith(tool["name"] + "_")
        else:
            assert "query" in tool["input_schema"]["properties"]
    if "web_search" in hosted:
        search = next(tool for tool in sent["tools"] if tool["name"] == "web_search")
        assert search["max_uses"] == 3
    assert sent["max_tokens"] == expected
    assert result.usage["prompt_tokens"] == 123
    assert result.usage["completion_tokens"] == 7


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(("requested", "output_cap", "adaptive", "error"), [
    (0, 128_000, True, "max_tokens"),
    (True, 128_000, True, "max_tokens"),
    ("4096", 128_000, True, "max_tokens"),
    (16_000, 128_000, False, "16001"),
    (32_000, 8_192, False, "Model output limit"),
    (4_096, 0, True, "Model output limit"),
])
def test_hosted_tools_validate_output_budget_locally(asynchronous, requested, output_cap, adaptive, error):
    adapter, count, create = make_adapter(0, asynchronous, output_cap=output_cap, adaptive=adaptive)
    with pytest.raises(ValueError, match=error):
        request(adapter, asynchronous, web_search=True, max_tokens=requested)
    count.assert_not_called()
    create.assert_not_called()


@pytest.mark.parametrize("value", [-1, "100", None, True])
def test_invalid_provider_token_count_is_not_treated_as_available_space(value):
    adapter, count, create = make_adapter(value)
    with pytest.raises(TokenCountError):
        request(adapter, False)
    create.assert_not_called()


def test_valid_limits_and_buffer_are_preserved():
    adapter, _, _ = make_adapter(0)
    assert adapter._clamp_max_tokens("test", 100, 4_096) == 4_096
    assert adapter._clamp_max_tokens("test", 100, None) == 128_000
    assert adapter._clamp_max_tokens("test", 100, 200_000) == 128_000
    assert adapter._clamp_max_tokens("test", 998_999, 100) == 1
    with pytest.raises(ValueError, match="max_tokens"):
        adapter._clamp_max_tokens("test", 100, 0)
    adapter, _, _ = make_adapter(0, output_cap=8_192)
    with pytest.raises(ValueError, match="Model output limit"):
        adapter._clamp_max_tokens("test", 100, 128_000, minimum_output_tokens=16_001)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_hosted_tool_reports_provider_context_stop_and_usage(asynchronous):
    adapter, count, create = make_adapter(0, asynchronous)
    state = Conversation([Message("user", "Look up the source.")])
    create.return_value.stop_reason = "model_context_window_exceeded"
    result = run_round(adapter, asynchronous, "test", state, max_tokens=123, web_search=True)
    count.assert_not_called()
    assert "web_search" not in create.call_args.kwargs
    assert create.call_args.kwargs["tools"][0]["name"] == "web_search"
    assert result.status == "incomplete"
    assert result.finish_reason == "model_context_window_exceeded"
    assert result.usage["provider_usage"] == {"input_tokens": 123, "output_tokens": 7}


def send_with_sdk(adapter, asynchronous, respond, model, state, parameters):
    import anthropic
    import httpx2

    if asynchronous:
        async def run():
            async with anthropic.AsyncAnthropic(
                api_key="test", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
            ) as client:
                adapter._async_client = client
                return await adapter.request_llm_async(model, state, additional_parameters=parameters)
        return asyncio.run(run())
    with anthropic.Anthropic(
        api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(respond)),
    ) as client:
        adapter._client = client
        return adapter.request_llm(model, state, additional_parameters=parameters)


def sdk_response(model, content):
    import httpx2

    return httpx2.Response(200, json={
        "id": "msg_test", "type": "message", "role": "assistant", "model": model,
        "stop_reason": "end_turn", "stop_sequence": None, "content": content,
        "usage": {"input_tokens": 120, "output_tokens": 3},
    })


@pytest.mark.parametrize("asynchronous", [False, True])
def test_sdk_serializes_matching_count_and_generation_payloads(asynchronous):
    import httpx2

    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        if request.url.path.endswith("count_tokens"):
            return httpx2.Response(200, json={"input_tokens": 120})
        return sdk_response(model, [{"type": "text", "text": "done"}])

    model = "claude-fable-5-2"
    state = Conversation([Message("user", "Evidence")], "Preserve all source dates.")
    parameters = {"max_tokens": 4_096, "reasoning": {"effort": "high"}}
    result = send_with_sdk(AnthropicAdapter(), asynchronous, respond, model, state, parameters)
    assert result.content == "done"
    assert len(payloads) == 2
    counted, generated = payloads
    for name in ("model", "system", "messages", "tools", "thinking", "output_config", "cache_control"):
        assert counted[name] == generated[name]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_enable_search_in_restored_fable_chat(asynchronous):
    model = "claude-fable-5-2"
    parameters = {"web_search": True, "web_search_options": {"max_uses": 2},
                  "max_tokens": 4_096, "reasoning": {"effort": "high"}}
    state = Conversation(system_prompt="Keep source dates.")
    prefix = []
    for turn in (1, 2):
        prompt = [{"type": "text", "text": f"Read source {turn}."}]
        image = ImageFile(b"evidence", f"source-{turn}.png")
        blocks = [{"type": "thinking", "thinking": "", "signature": f"signed-{turn}"},
                  {"type": "text", "text": f"Answer {turn}."}]
        state.messages.extend([
            Message("user", prompt, files=[image]),
            # A pre-fix save carries native blocks and no request-side tool metadata.
            Message("assistant", blocks[-1]["text"], provider="anthropic", model=model,
                    provider_data={"content": blocks, "container": None}),
        ])
        prefix.extend([
            {"role": "user", "content": [*prompt, {"type": "image", "source": {
                "type": "base64", "media_type": "image/png", "data": image.base64}}]},
            {"role": "assistant", "content": blocks},
        ])

    addition = {"role": "system", "content": [{
        "type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
            "type": "web_search_20260318", "name": "web_search", "max_uses": 2,
        }},
    }]}
    generated = [{"type": "thinking", "thinking": "", "signature": "signed-with-search"},
                 {"type": "text", "text": "Found a source."}]
    calls = []

    def respond(request):
        assert request.url.path == "/v1/messages"
        assert "inline-tools-2026-09-15" in request.headers["anthropic-beta"].split(",")
        body = json.loads(request.content)
        assert body["system"] == "Keep source dates."
        assert body["tools"] == []
        assert body["max_tokens"] == 4_096
        assert body["messages"] == prefix
        calls.append(body)
        return sdk_response(model, generated)

    for turn, prompt in enumerate(("Search for updates.", "Check those dates.")):
        state = Conversation.read_from_json(json.loads(json.dumps(state.save_to_json())))
        state.messages.append(Message("user", prompt))
        original = state.save_to_json()["messages"]
        prefix.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
        if turn == 0:
            prefix.append(addition)
        result = send_with_sdk(AnthropicAdapter(), asynchronous, respond, model, state, parameters)
        assert result.content == "Found a source."
        assert state.save_to_json()["messages"][:-1] == original
        prefix.append({"role": "assistant", "content": generated})
    assert len(calls) == 2


@pytest.mark.parametrize("asynchronous", [False, True])
def test_fable_keeps_original_tools_even_when_unused(asynchronous):
    model = "claude-fable-5-2"
    adapter, count, create = make_adapter(0, asynchronous)
    adapter.model_config[model] = adapter.model_config["test"]
    create.return_value.content.insert(0, NS(type="thinking", thinking="", signature="signed-with-tools"))
    parameters = {"max_tokens": 4_096, "code_execution": True}
    state = Conversation([Message("user", "Read the data.")])
    run_round(adapter, asynchronous, model, state, functions=[lookup], additional_parameters=parameters)
    initial = create.call_args.kwargs["tools"]
    assert [tool["name"] for tool in initial] == ["lookup", "code_execution"]

    state = Conversation.read_from_json(json.loads(json.dumps(state.save_to_json())))
    state.messages.append(Message("user", "Search for updates."))
    run_round(adapter, asynchronous, model, state, functions=[lookup],
              additional_parameters={**parameters, "web_search": True})
    followup = create.call_args.kwargs
    assert followup["tools"] == initial
    assert followup["messages"][-1] == {"role": "system", "content": [{
        "type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
            "type": "web_search_20260318", "name": "web_search", "max_uses": 10,
        }},
    }]}
    count.assert_not_called()
