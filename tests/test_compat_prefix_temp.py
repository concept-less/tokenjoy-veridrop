"""Regression tests for provider-prefixed model IDs and temperature stripping."""
import asyncio
import json

import httpx

from relay_detector.protocols.anthropic.client import (
    AnthropicClient,
    _sanitize_body as anthropic_sanitize_body,
)
from relay_detector.protocols.anthropic.config import lookup_model, models_match as anthropic_match
from relay_detector.protocols.anthropic.detectors.knowledge import _applies, _grade
from relay_detector.protocols.anthropic.detectors.structured_output import StructuredOutputDetector
from relay_detector.protocols.anthropic.detectors.thinking_signature import _adaptive_effort_for_model
from relay_detector.protocols.gemini.config import models_match as gemini_match
from relay_detector.protocols.openai.client import (
    OpenAIChatClient,
    _sanitize_body as openai_sanitize_body,
)
from relay_detector.protocols.openai.config import models_match as openai_match


def test_anthropic_prefixed_claude5_lookup_and_match():
    info = lookup_model("anthropic/claude-opus-5-6")
    assert info is not None
    assert info.supports_adaptive_thinking is True
    assert info.supports_extended_thinking is False
    assert info.context_tokens == 1_000_000

    assert lookup_model("cuosor/claude-opus-4-6") is not None
    assert lookup_model("anthropic/claude-opus-6-1") is not None
    assert lookup_model("anthropic/claude-fable-5-2") is not None
    assert anthropic_match("anthropic/claude-opus-5-6", "claude-opus-5-6") is True
    assert anthropic_match("cuosor/claude-opus-4-6", "claude-opus-4-6-20260205") is True
    assert _adaptive_effort_for_model("anthropic/claude-opus-4-8") == "xhigh"
    assert _adaptive_effort_for_model("anthropic/claude-opus-5-6") == "high"


def test_anthropic_sanitize_and_knowledge_prefix():
    body = anthropic_sanitize_body({"model": "anthropic/claude-opus-5-6", "temperature": 0, "max_tokens": 10})
    assert "temperature" not in body
    assert "temperature" not in anthropic_sanitize_body({"model": "cuosor/claude-opus-4-7", "temperature": 0})
    assert "temperature" not in anthropic_sanitize_body({"model": "anthropic/claude-sonnet-5-5", "temperature": 0})
    assert "temperature" not in anthropic_sanitize_body({"model": "anthropic/claude-opus-6-0", "temperature": 0})
    assert anthropic_sanitize_body({"model": "claude-haiku-4-5", "temperature": 0})["temperature"] == 0

    q = {"applicable_models": ["claude-opus-4-6"], "expected_by_model": {"claude-opus-4-6": ["blue"]}}
    assert _applies(q, "cuosor/claude-opus-4-6") is True
    assert _grade("it is blue", q, "cuosor/claude-opus-4-6") is True


def test_openai_and_gemini_prefix_and_temperature():
    assert "temperature" not in openai_sanitize_body({"model": "openai/gpt-6.3-astra", "temperature": 0})
    assert "temperature" not in openai_sanitize_body({"model": "gpt-5.6-sol", "temperature": 0})
    assert "temperature" not in openai_sanitize_body({"model": "o3-mini", "temperature": 0})
    assert openai_sanitize_body({"model": "gpt-5.4-mini", "temperature": 0})["temperature"] == 0

    assert openai_match("openai/gpt-6.3-astra", "gpt-6.3-astra") is True
    assert gemini_match("aistudio/gemini-4-neon", "gemini-4-neon") is True
    assert gemini_match("models/gemini-2.5-flash", "gemini-2.5-flash-001") is True


def test_anthropic_client_retries_once_without_temperature_on_400():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if "temperature" in payload:
            return httpx.Response(400, json={"error": {"message": "upstream rejected the request as invalid"}})
        return httpx.Response(200, json={"id": "msg_1", "model": payload["model"], "content": []})

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            body, data, _h, _lat = await client.messages_create(
                model="anthropic/claude-custom-x", max_tokens=16, temperature=0, messages=[]
            )
            assert "temperature" not in body
            assert data["id"] == "msg_1"
            assert len(seen) == 2
            assert "temperature" in seen[0] and "temperature" not in seen[1]

            # Second call on same model remembers to skip temperature without retrying.
            await client.messages_create(
                model="anthropic/claude-custom-x", max_tokens=16, temperature=0, messages=[]
            )
            assert len(seen) == 3
            assert "temperature" not in seen[2]
        finally:
            await client.aclose()

    asyncio.run(run())


def test_openai_client_retries_once_without_temperature_on_400():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if "temperature" in payload:
            return httpx.Response(400, json={"error": {"message": "upstream rejected the request as invalid"}})
        return httpx.Response(200, json={"id": "chatcmpl-1", "model": payload["model"], "choices": []})

    async def run():
        client = OpenAIChatClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(handler))
        try:
            body, data, _h, _lat = await client.chat_completions_create(
                model="custom/some-new-model", max_tokens=16, temperature=0, messages=[]
            )
            assert "temperature" not in body
            assert data["id"] == "chatcmpl-1"
            assert len(seen) == 2
            assert "temperature" in seen[0] and "temperature" not in seen[1]

            await client.chat_completions_create(
                model="custom/some-new-model", max_tokens=16, temperature=0, messages=[]
            )
            assert len(seen) == 3
            assert "temperature" not in seen[2]
        finally:
            await client.aclose()

    asyncio.run(run())


def test_anthropic_stream_retries_once_without_temperature_on_400():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if "temperature" in payload:
            return httpx.Response(400, json={"error": {"message": "invalid"}})
        sse = 'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1"}}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            events = [ev async for ev, _ms in client.messages_stream(
                model="anthropic/claude-stream-x", max_tokens=16, temperature=0, messages=[]
            )]
            assert len(events) == 1
            assert len(seen) == 2
            assert "temperature" in seen[0] and "temperature" not in seen[1]
        finally:
            await client.aclose()

    asyncio.run(run())


def test_openai_stream_retries_once_without_temperature_on_400():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if "temperature" in payload:
            return httpx.Response(400, json={"error": {"message": "invalid"}})
        sse = 'data: {"id":"chatcmpl-1","choices":[]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    async def run():
        client = OpenAIChatClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(handler))
        try:
            chunks = [ch async for ch, _ms in client.chat_completions_stream(
                model="custom/stream-model", max_tokens=16, temperature=0, messages=[]
            )]
            assert len(chunks) == 2
            assert len(seen) == 2
            assert "temperature" in seen[0] and "temperature" not in seen[1]
        finally:
            await client.aclose()

    asyncio.run(run())


def _tool_use_response(model: str, *, include_thinking: bool = False) -> dict:
    content = []
    if include_thinking:
        content.append({"type": "thinking", "thinking": "checking weather", "signature": "sig_123"})
    content.append({
        "type": "tool_use",
        "id": "toolu_01abc",
        "name": "get_weather",
        "input": {"city": "Tokyo", "unit": "celsius"},
    })
    return {
        "id": "msg_1",
        "model": model,
        "stop_reason": "tool_use",
        "content": content,
    }


def test_structured_output_primary_any_succeeds():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        return httpx.Response(200, json=_tool_use_response(payload["model"]))

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await StructuredOutputDetector().run(client, "anthropic/claude-opus-5-6")
            assert res.status == "pass"
            assert res.score == 100.0
            assert res.details["tool_choice_mode"] == "any"
            assert len(seen) == 1
            assert seen[0]["tool_choice"] == {"type": "any"}
            assert "thinking" not in seen[0]
        finally:
            await client.aclose()

    asyncio.run(run())


def test_structured_output_fallback_disables_thinking():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if len(seen) == 1:
            return httpx.Response(400, json={"error": {"message": "Thinking may not be enabled when tool_choice forces tool use."}})
        return httpx.Response(200, json=_tool_use_response(payload["model"]))

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await StructuredOutputDetector().run(client, "anthropic/claude-opus-5-6")
            assert res.status == "pass"
            assert res.score == 100.0
            assert res.details["tool_choice_mode"] == "any_thinking_disabled"
            assert len(seen) == 2
            assert seen[1]["thinking"] == {"type": "disabled"}
            assert seen[1]["tool_choice"] == {"type": "any"}
        finally:
            await client.aclose()

    asyncio.run(run())


def test_structured_output_fallback_omits_tool_choice():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if len(seen) <= 2:
            return httpx.Response(400, json={"error": {"message": "upstream rejected the request as invalid"}})
        return httpx.Response(200, json=_tool_use_response(payload["model"], include_thinking=True))

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await StructuredOutputDetector().run(client, "anthropic/claude-opus-5-6")
            assert res.status == "pass"
            assert res.score == 100.0
            assert res.details["tool_choice_mode"] == "auto_fallback"
            assert len(seen) == 3
            assert "tool_choice" not in seen[2]
            assert seen[2]["max_tokens"] == 2048
            assert "thinking" not in seen[2]
        finally:
            await client.aclose()

    asyncio.run(run())


def test_structured_output_fallback_plain_text_fails():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if len(seen) <= 2:
            return httpx.Response(400, json={"error": {"message": "invalid_request_error"}})
        return httpx.Response(200, json={
            "id": "msg_1",
            "model": payload["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "It is sunny in Tokyo."}],
        })

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await StructuredOutputDetector().run(client, "anthropic/claude-opus-5-6")
            assert res.status == "fail"
            assert res.score == 0.0
            assert res.details["tool_choice_mode"] == "auto_fallback"
            assert len(seen) == 3
        finally:
            await client.aclose()

    asyncio.run(run())


def test_structured_output_no_fallback_on_non_compat_errors():
    cases = [
        (500, "internal server error"),
        (400, "Your credit balance is too low"),
        (400, "model_not_found: unknown model"),
    ]
    for status, msg in cases:
        seen = []

        def handler(request: httpx.Request, s=status, m=msg) -> httpx.Response:
            seen.append(json.loads(request.content))
            return httpx.Response(s, json={"error": {"message": m}})

        async def run():
            client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
            try:
                res = await StructuredOutputDetector().run(client, "anthropic/claude-opus-5-6")
                assert res.status == "error"
                assert len(seen) == 1
            finally:
                await client.aclose()

        asyncio.run(run())
