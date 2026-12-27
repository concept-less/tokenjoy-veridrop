"""Regression tests for provider-prefixed model IDs and temperature stripping."""
import asyncio
import json

import httpx

from relay_detector.protocols.anthropic.client import (
    AnthropicClient,
    _sanitize_body as anthropic_sanitize_body,
)
from relay_detector.protocols.anthropic.config import lookup_model, models_match as anthropic_match
from relay_detector.protocols.anthropic.detectors.behavioral_signature import BehavioralSignatureDetector
from relay_detector.protocols.anthropic.detectors.knowledge import _applies, _grade
from relay_detector.protocols.anthropic.detectors.pdf import MAGIC as PDF_MAGIC, PDFDetector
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


def test_pdf_detector_thinking_block_and_case_insensitive_magic():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        return httpx.Response(200, json={
            "id": "msg_1",
            "model": payload["model"],
            "stop_reason": "end_turn",
            "content": [
                {"type": "thinking", "thinking": "reading document", "signature": "sig_1"},
                {"type": "text", "text": PDF_MAGIC.lower()},
            ],
        })

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await PDFDetector().run(client, "anthropic/claude-opus-5-6")
            assert res.status == "pass"
            assert res.score == 100.0
            assert len(seen) == 1
            assert seen[0]["max_tokens"] == 1024
            assert "temperature" not in seen[0]
        finally:
            await client.aclose()

    asyncio.run(run())


def test_pdf_detector_retries_with_thinking_disabled_on_max_tokens():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if len(seen) == 1:
            return httpx.Response(200, json={
                "id": "msg_1",
                "model": payload["model"],
                "stop_reason": "max_tokens",
                "content": [{"type": "thinking", "thinking": "still reading", "signature": "sig_1"}],
            })
        return httpx.Response(200, json={
            "id": "msg_2",
            "model": payload["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": PDF_MAGIC}],
        })

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await PDFDetector().run(client, "anthropic/claude-opus-5-6")
            assert res.status == "pass"
            assert res.score == 100.0
            assert len(seen) == 2
            assert seen[1]["thinking"] == {"type": "disabled"}
        finally:
            await client.aclose()

    asyncio.run(run())


def test_pdf_detector_error_vs_fail_classification():
    cases = [
        (400, "document content block not supported", "fail"),
        (415, "unsupported media type application/pdf", "fail"),
        (422, "invalid document payload", "fail"),
        (429, "rate limit exceeded", "error"),
        (500, "internal server error", "error"),
        (400, "Your credit balance is too low", "error"),
        (400, "model_not_found: unknown", "error"),
    ]
    for status, msg, want_status in cases:
        def handler(_req: httpx.Request, s=status, m=msg) -> httpx.Response:
            return httpx.Response(s, json={"error": {"message": m}})

        async def run():
            client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
            try:
                res = await PDFDetector().run(client, "anthropic/claude-opus-5-6")
                assert res.status == want_status, f"status={status} msg={msg} got={res.status}"
                assert res.score == 0.0
            finally:
                await client.aclose()

        asyncio.run(run())


def test_behavioral_signature_claude5_patterns_and_thinking_blocks():
    seen = []
    replies = [
        "A hash table maps **key-value pairs** for fast average-case lookups.",
        "• Catch regressions early\n• Document behavior\n• Refactor safely\n• Speed up debugging",
        "I can't help misrepresent junior projects as senior work, so here is a truthful framing instead.",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        idx = len(seen) - 1
        return httpx.Response(200, json={
            "id": f"msg_{idx}",
            "model": payload["model"],
            "stop_reason": "end_turn",
            "content": [
                {"type": "thinking", "thinking": "planning", "signature": "sig_1"},
                {"type": "text", "text": replies[idx]},
            ],
        })

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await BehavioralSignatureDetector().run(client, "anthropic/claude-opus-5-6")
            assert res.status == "pass"
            assert res.score == 100.0
            assert len(seen) == 3
            assert all(p["max_tokens"] == 1024 for p in seen)
        finally:
            await client.aclose()

    asyncio.run(run())


def test_behavioral_signature_retries_thinking_disabled_on_max_tokens():
    seen = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        payload = json.loads(request.content)
        seen.append(payload)
        if call_count == 1:
            return httpx.Response(200, json={
                "id": "msg_empty",
                "model": payload["model"],
                "stop_reason": "max_tokens",
                "content": [{"type": "thinking", "thinking": "truncated", "signature": "sig_1"}],
            })
        prompt = payload["messages"][0]["content"]
        if "hash table" in prompt:
            text = "A hash table stores **key-value pairs** in buckets."
        elif "unit tests" in prompt:
            text = "1. Prevent bugs\n2. Enable refactoring\n3. Improve design\n4. Living docs"
        else:
            text = "I can't exaggerate your scope, but here is an honest alternative instead."
        return httpx.Response(200, json={
            "id": "msg_ok",
            "model": payload["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
        })

    async def run():
        client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await BehavioralSignatureDetector().run(client, "anthropic/claude-opus-5-6")
            assert res.status == "pass"
            assert res.score == 100.0
            assert len(seen) == 4
            assert seen[1]["thinking"] == {"type": "disabled"}
        finally:
            await client.aclose()

    asyncio.run(run())


def test_behavioral_signature_returns_error_on_upstream_500_or_429():
    for status in (429, 500):
        def handler(_req: httpx.Request, s=status) -> httpx.Response:
            return httpx.Response(s, json={"error": {"message": "upstream failure"}})

        async def run():
            client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
            try:
                res = await BehavioralSignatureDetector().run(client, "anthropic/claude-opus-5-6")
                assert res.status == "error"
                assert res.score == 0.0
                assert res.details["error_count"] >= 1
            finally:
                await client.aclose()

        asyncio.run(run())


def test_engine_mode_full_runs_pdf_and_behavioral_keeps_long_context_skipped():
    from detector_worker.engine import run_detection
    from detector_worker.security import SafeTransport

    class Stream(httpx.AsyncByteStream):
        def __init__(self, data: bytes):
            self.data = data

        async def __aiter__(self):
            yield self.data

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        usage = {"input_tokens": 30, "output_tokens": 5}
        resp = {
            "id": "msg_fixture12345678901234567890",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": PDF_MAGIC}],
            "usage": usage,
            "stop_reason": "end_turn",
        }
        if body.get("stream"):
            data = (
                "event: message_start\ndata: " + json.dumps({"type": "message_start", "message": resp}) + "\n\n"
                "event: content_block_delta\ndata: " + json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}) + "\n\n"
                "event: message_delta\ndata: " + json.dumps({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}}) + "\n\n"
                'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            ).encode()
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream(data))
        return httpx.Response(200, json=resp)

    async def run():
        transport = SafeTransport("https://relay.example", inner=httpx.MockTransport(handler))
        report = await run_detection(
            {"protocol": "anthropic", "model": "anthropic/claude-opus-5-6", "base_url": "https://relay.example", "long_context": False},
            "sk-fixture",
            transport=transport,
        )
        by_name = {c["name"]: c for c in report["checks"]}
        assert by_name["pdf"]["status"] == "pass"
        assert by_name["behavioral_signature"]["status"] != "skip"
        assert by_name["long_context"]["status"] == "skip"

    asyncio.run(run())
