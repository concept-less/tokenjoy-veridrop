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


def test_openai_protocol_templates_models_match_and_resp_bridge_id():
    from relay_detector.protocols.openai.protocol_templates import (
        _models_match as template_models_match,
        validate_chat_completion,
        validate_responses_api,
    )

    assert template_models_match("openai/gpt-6.3-astra", "gpt-6.3-astra") is True
    assert template_models_match("openai/gpt-5.4_mini", "gpt-5-4-mini-2026-01") is True
    assert template_models_match("gpt-5.5", "claude-opus-5-6") is False

    def base_chat_payload(resp_id: str) -> dict:
        return {
            "id": resp_id,
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-6.3-astra",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "pong"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }

    # chatcmpl- official prefix passes cleanly.
    ok = validate_chat_completion(base_chat_payload("chatcmpl-123"), request_model="openai/gpt-6.3-astra")
    assert ok.passed is True
    assert ok.score == 100.0
    assert ok.issues == []

    # resp_ bridge ID is minor (-5 pts), no critical veto.
    bridge = validate_chat_completion(base_chat_payload("resp_abc123"), request_model="openai/gpt-6.3-astra")
    assert bridge.passed is True
    assert bridge.score == 95.0
    assert len(bridge.issues) == 1
    assert bridge.issues[0].severity == "minor"
    assert bridge.issues[0].code == "id_prefix_responses_bridge"

    # msg_, empty, and unknown prefixes stay critical (-35 pts + veto).
    for bad_id in ("msg_123", "", "unknown_123", None):
        bad = validate_chat_completion(base_chat_payload(bad_id), request_model="openai/gpt-6.3-astra")
        assert bad.passed is False
        assert bad.score == 65.0
        assert any(i.severity == "critical" and i.code == "id_prefix_invalid" for i in bad.issues)

    # Responses API validation still accepts resp_ with score 100 and rejects chatcmpl- as critical.
    resp_ok = validate_responses_api(
        {
            "id": "resp_xyz",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "gpt-6.3-astra",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        },
        request_model="openai/gpt-6.3-astra",
    )
    assert resp_ok.passed is True and resp_ok.score == 100.0


def test_openai_and_gemini_detector_token_budgets():
    from relay_detector.protocols.openai.detectors import (
        basic_request as oai_basic,
        token_billing as oai_billing,
    )
    from relay_detector.protocols.gemini.detectors import token_usage as gem_usage

    assert oai_basic.BasicRequestDetector.max_completion_tokens == 512
    assert oai_billing.MAX_TOKENS == 256
    assert oai_billing.COMPLETION_MAX_FOR_OK == 272
    assert gem_usage.MAX_TOKENS == 512


def test_openai_detector_request_budgets_on_wire():
    from relay_detector.protocols.openai.detectors.model_consistency import ModelConsistencyDetector
    from relay_detector.protocols.openai.detectors.function_calling import FunctionCallingDetector
    from relay_detector.protocols.openai.detectors.structured_output import StructuredOutputDetector
    from relay_detector.protocols.openai.detectors.integrity import IntegrityDetector
    from relay_detector.core.models import ExecutionConfig, Mode

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if body.get("stream"):
            chunk = {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "model": body["model"],
                "choices": [{"index": 0, "delta": {"content": "veridrop stream check"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "veridrop stream check"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    async def run():
        client = OpenAIChatClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(handler))
        try:
            mc = ModelConsistencyDetector()
            mc.config = ExecutionConfig(mode=Mode.QUICK)
            await mc.run(client, "gpt-6.3-astra")
            assert seen[-1]["max_completion_tokens"] == 256

            await FunctionCallingDetector().run(client, "gpt-6.3-astra")
            assert seen[-1]["max_completion_tokens"] == 512

            await StructuredOutputDetector().run(client, "gpt-6.3-astra")
            assert seen[-1]["max_completion_tokens"] == 512

            seen.clear()
            await IntegrityDetector().run(client, "gpt-6.3-astra")
            assert all(b["max_completion_tokens"] == 256 for b in seen)
        finally:
            await client.aclose()

    asyncio.run(run())


def test_gemini_client_retries_once_without_temperature_on_400_create_and_stream():
    from relay_detector.protocols.gemini.client import GeminiClient

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if "temperature" in payload:
            return httpx.Response(400, json={"error": {"message": "temperature unsupported"}})
        if payload.get("stream"):
            sse = 'data: {"id":"chatcmpl-g1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)
        return httpx.Response(200, json={"id": "chatcmpl-g1", "model": payload["model"], "choices": []})

    async def run():
        client = GeminiClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(handler))
        try:
            body, data, _h, _lat = await client.chat_completions_create(
                model="aistudio/gemini-4.0-pro", max_completion_tokens=64, temperature=0, messages=[]
            )
            assert "temperature" not in body
            assert data["id"] == "chatcmpl-g1"
            assert len(seen) == 2 and "temperature" in seen[0] and "temperature" not in seen[1]

            # Cached normalized model ID skips temperature on subsequent call.
            await client.chat_completions_create(
                model="gemini-4-0-pro", max_completion_tokens=64, temperature=0, messages=[]
            )
            assert len(seen) == 3 and "temperature" not in seen[2]

            # Stream retry on a new model.
            chunks = [ch async for ch, _ms in client.chat_completions_stream(
                model="aistudio/gemini-4.1-flash", max_completion_tokens=64, temperature=0, messages=[]
            )]
            assert len(chunks) == 2
            assert len(seen) == 5 and "temperature" in seen[3] and "temperature" not in seen[4]
            assert "gemini-4-1-flash" in client._no_temp_models
        finally:
            await client.aclose()

    asyncio.run(run())


def test_gemini_detectors_budgets_reasoning_fallback_and_usage_close():
    from relay_detector.protocols.gemini.client import GeminiClient
    from relay_detector.protocols.gemini.detectors.basic_request import BasicRequestDetector
    from relay_detector.protocols.gemini.detectors.model_info import ModelInfoDetector
    from relay_detector.protocols.gemini.detectors.function_calling import FunctionCallingDetector
    from relay_detector.protocols.gemini.detectors.structured_output import StructuredOutputDetector
    from relay_detector.protocols.gemini.detectors.integrity import IntegrityDetector
    from relay_detector.protocols.gemini.detectors.token_usage import _usage_close
    from relay_detector.core.models import ExecutionConfig, Mode

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if body.get("stream"):
            chunk = {
                "id": "chatcmpl-g",
                "object": "chat.completion.chunk",
                "model": body["model"],
                "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            }
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={
            "id": "chatcmpl-g",
            "object": "chat.completion",
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 512,
                "total_tokens": 522,
                "completion_tokens_details": {"reasoning_tokens": 512},
            },
        })

    async def run():
        client = GeminiClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(handler))
        try:
            res = await BasicRequestDetector().run(client, "gemini-4-neon")
            assert res.status == "pass"
            assert res.score == 75.0
            assert res.details["reasoning_budget_exhausted"] is True
            assert seen[-1]["max_completion_tokens"] == 512

            mi = ModelInfoDetector()
            mi.config = ExecutionConfig(mode=Mode.QUICK)
            await mi.run(client, "gemini-4-neon")
            assert seen[-1]["max_completion_tokens"] == 512

            await FunctionCallingDetector().run(client, "gemini-4-neon")
            assert seen[-1]["max_completion_tokens"] == 512

            await StructuredOutputDetector().run(client, "gemini-4-neon")
            assert seen[-1]["max_completion_tokens"] == 1024

            seen.clear()
            await IntegrityDetector().run(client, "gemini-4-neon")
            assert all(b["max_completion_tokens"] == 512 for b in seen)
        finally:
            await client.aclose()

    asyncio.run(run())

    # prompt_tokens stays tight (<= 2); completion/total allow thinking variance.
    assert _usage_close(
        {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        {"prompt_tokens": 12, "completion_tokens": 35, "total_tokens": 47},
    ) is True
    assert _usage_close(
        {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        {"prompt_tokens": 13, "completion_tokens": 20, "total_tokens": 33},
    ) is False
    assert _usage_close(
        {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        {"prompt_tokens": 10, "completion_tokens": 100, "total_tokens": 110},
    ) is False


def test_long_context_limits_normalized_and_modern_models():
    from relay_detector.core.long_context import model_context_limit

    assert model_context_limit("anthropic/claude-opus-5-6") == 1_000_000
    assert model_context_limit("claude-sonnet-5") == 1_000_000
    assert model_context_limit("claude-fable-5.2") == 1_000_000
    assert model_context_limit("claude-opus-7-1") == 1_000_000
    assert model_context_limit("openai/gpt-5.4") == 272_000
    assert model_context_limit("gpt-5_5") == 272_000
    assert model_context_limit("gpt-5.6-sol") == 272_000
    assert model_context_limit("gpt-6.3-astra") == 272_000
    assert model_context_limit("gpt-7-turbo") == 272_000
    assert model_context_limit("openai/o4-mini") == 200_000
    assert model_context_limit("aistudio/gemini-4") == 1_048_576
    assert model_context_limit("gemini-helium") == 1_048_576
    assert model_context_limit("gemini-pro-orchestrator") == 1_048_576
    assert model_context_limit("gemini-flash-worker") == 1_048_576
    assert model_context_limit("gemini-5.0-ultra") == 1_048_576
    assert model_context_limit("models/gemini-3.1-pro") == 1_048_576
    assert model_context_limit("unknown-model-xyz") == 128_000


def test_discovery_family_aliases_and_non_chat_filter():
    from detector_worker.discovery import model_family

    assert model_family("opus-4.6") == "anthropic"
    assert model_family("sonnet-5") == "anthropic"
    assert model_family("haiku-4-5") == "anthropic"
    assert model_family("fable-5-2") == "anthropic"
    assert model_family("anthropic.opus-5") == "anthropic"
    assert model_family("gpt-image-2") is None
    assert model_family("gpt-4o-audio-preview") is None
    assert model_family("gpt-4o-realtime-preview") is None
    assert model_family("gemini-2.5-flash-image") is None
    assert model_family("gpt-embedding-3") is None
    assert model_family("gpt-4o-transcribe") is None
    assert model_family("gemini-2.5-pro-tts") is None
    assert model_family("gpt-4o-mini-whisper") is None
    assert model_family("gpt-moderation") is None
    assert model_family("sora-2") is None
    assert model_family("veo-3") is None
    assert model_family("dall-e-3") is None
    assert model_family("gpt-5-alpha-search") is None
    assert model_family("gpt-6.3-astra") == "openai"


def test_anthropic_protocol_valid_stop_reasons_and_engine_version():
    from relay_detector.protocols.anthropic.detectors.protocol import VALID_STOP_REASONS, ProtocolDetector
    from detector_worker.engine import ENGINE_VERSION

    assert "pause_turn" in VALID_STOP_REASONS
    assert "refusal" in VALID_STOP_REASONS
    assert ENGINE_VERSION == "veridrop-755ec2c8405015a22e3cf03693fb753528e2d382-tokenjoy.9"

    det = ProtocolDetector()
    for sr in ("pause_turn", "refusal"):
        det.observe(
            {},
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": sr,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
            httpx.Headers(),
            10,
        )
    res = det.finalize()
    assert res.status == "pass"
    assert res.score == 100.0


def test_model_pattern_accepts_brackets_and_cjk_rejects_angles_and_keeps_cursor_strict():
    import pytest
    from pydantic import ValidationError
    from detector_worker.app import Submission
    from detector_worker.discovery import CURSOR_PATTERN, MODEL_PATTERN

    for good in (
        "claude-sonnet-4-6[1m]",
        "gemini-4-neon-按次",
        "anthropic/claude-opus-5-6",
        "a",
        "gpt-5.4 (preview)",
    ):
        assert MODEL_PATTERN.fullmatch(good) is not None, good
        sub = Submission(
            id="job-1",
            protocol="openai",
            base_url="https://relay.example",
            api_key="sk-test",
            model=good,
        )
        assert sub.model == good

    for bad in (
        "",
        "gpt-unsafe<script>",
        "gpt-bad>out",
        " leading",
        "trailing ",
        "gpt-hi\nthere",
        "gpt-tab\there",
        "a" * 129,
    ):
        assert MODEL_PATTERN.fullmatch(bad) is None, repr(bad)
        with pytest.raises(ValidationError):
            Submission(
                id="job-1",
                protocol="openai",
                base_url="https://relay.example",
                api_key="sk-test",
                model=bad,
            )

    assert CURSOR_PATTERN.fullmatch("gemini-19") is not None
    assert CURSOR_PATTERN.fullmatch("models/gemini-2.5-pro") is not None
    assert CURSOR_PATTERN.fullmatch("claude-sonnet-4-6[1m]") is None
    assert CURSOR_PATTERN.fullmatch("gemini-4-neon-按次") is None
    assert CURSOR_PATTERN.fullmatch("bad?x=1") is None


def test_safe_transport_long_context_timeouts_and_input_caps():
    import pytest
    from detector_worker.security import SafeTransport, UnsafeTarget

    seen_timeouts = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_timeouts.append(req.extensions.get("timeout"))
        return httpx.Response(200, json={"ok": True})

    async def run():
        # long_context=True: read=120, write=60, allows 5 MB cumulative input.
        lc = SafeTransport("https://relay.example", long_context=True, inner=httpx.MockTransport(handler))
        async with httpx.AsyncClient(transport=lc, trust_env=False) as c:
            payload = json.dumps({"pad": "a" * 1_600_000, "max_tokens": 10})
            for _ in range(3):
                r = await c.post("https://relay.example/v1/messages", content=payload, headers={"content-type": "application/json"})
                assert r.status_code == 200
        assert lc.input_bytes > 4_800_000
        assert seen_timeouts[-1] == dict(connect=10, read=120, write=60, pool=10)

        # long_context=False: read=30, write=30, enforces 1 MB cumulative cap.
        std_timeouts = []

        def std_handler(req: httpx.Request) -> httpx.Response:
            std_timeouts.append(req.extensions.get("timeout"))
            return httpx.Response(200, json={"ok": True})

        std = SafeTransport("https://relay.example", long_context=False, inner=httpx.MockTransport(std_handler))
        async with httpx.AsyncClient(transport=std, trust_env=False) as c:
            small = json.dumps({"pad": "a" * 100_000, "max_tokens": 10})
            r = await c.post("https://relay.example/v1/messages", content=small, headers={"content-type": "application/json"})
            assert r.status_code == 200
            assert std_timeouts[-1] == dict(connect=10, read=30, write=30, pool=10)
            with pytest.raises(UnsafeTarget):
                for _ in range(11):
                    await c.post("https://relay.example/v1/messages", content=small, headers={"content-type": "application/json"})

    asyncio.run(run())


def test_gemini_integrity_usage_close_and_long_context_max_tokens():
    from relay_detector.protocols.gemini.detectors.integrity import _usage_close
    from relay_detector.protocols.anthropic.detectors import long_context as anth_lc
    from relay_detector.protocols.openai.detectors import long_context as oai_lc

    assert _usage_close(
        {"prompt_tokens": 43, "completion_tokens": 63, "total_tokens": 106},
        {"prompt_tokens": 43, "completion_tokens": 34, "total_tokens": 77},
    ) is True
    assert _usage_close(
        {"prompt_tokens": 43, "completion_tokens": 63, "total_tokens": 106},
        {"prompt_tokens": 50, "completion_tokens": 63, "total_tokens": 113},
    ) is False
    assert _usage_close(
        {"prompt_tokens": 43, "completion_tokens": 20, "total_tokens": 63},
        {"prompt_tokens": 43, "completion_tokens": 200, "total_tokens": 243},
    ) is False
    assert anth_lc.MAX_OUTPUT_TOKENS == 1024
    assert oai_lc.MAX_OUTPUT_TOKENS == 1024


def test_anthropic_integrity_max_tokens_and_thinking_char_per_token():
    from relay_detector.protocols.anthropic.detectors.integrity import IntegrityDetector

    for mode, extra_block in (
        ("thinking", {"type": "thinking", "thinking": "Returning exact JSON literal as requested.", "signature": "sig_1"}),
        ("redacted_thinking", {"type": "redacted_thinking", "data": "opaque"}),
    ):
        seen = []
        json_text = '{"verify":"abc123","n":42}'

        def handler(req: httpx.Request, eb=extra_block) -> httpx.Response:
            body = json.loads(req.content)
            seen.append(body)
            if body.get("stream"):
                sse = (
                    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_s","model":"claude-opus-5-6","usage":{"input_tokens":30,"output_tokens":0}}}\n\n'
                    + f'event: content_block_delta\ndata: {json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": json_text}})}\n\n'
                    + 'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":40}}\n\n'
                    + 'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                )
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)
            return httpx.Response(200, json={
                "id": "msg_ns",
                "model": body["model"],
                "stop_reason": "end_turn",
                "content": [eb, {"type": "text", "text": json_text}],
                "usage": {"input_tokens": 30, "output_tokens": 40},
            })

        async def run():
            client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(handler))
            try:
                res = await IntegrityDetector().run(client, "anthropic/claude-opus-5-6")
                assert seen[0]["max_tokens"] == 256
                assert res.details["sub_checks"]["char_per_token"]["pass"] is True, mode
                assert res.score == 100.0, (mode, res.details)
                assert res.status == "pass"
            finally:
                await client.aclose()

        asyncio.run(run())


def test_claude_haiku_5_5_support():
    from relay_detector.core.long_context import model_context_limit
    from relay_detector.protocols.anthropic.detectors.thinking_signature import ThinkingSignatureDetector

    info = lookup_model("claude-haiku-5-5")
    assert info is not None
    assert info.context_tokens == 200_000
    assert info.supports_adaptive_thinking is True
    assert info.supports_extended_thinking is False
    assert info.new_tokenizer is True
    assert lookup_model("anthropic/claude-haiku-6-0") is not None
    assert ThinkingSignatureDetector().applies_to("claude-haiku-5-5") is True
    assert "temperature" not in anthropic_sanitize_body({"model": "claude-haiku-5-5", "temperature": 0})
    assert "temperature" not in anthropic_sanitize_body({"model": "anthropic/claude-haiku-6-0", "temperature": 0})
    assert model_context_limit("claude-haiku-5-5") == 200_000
    assert model_context_limit("anthropic/claude-haiku-6-0") == 200_000


def test_channel_prefixes_discovery_and_models_match():
    from detector_worker.discovery import model_family
    from relay_detector.protocols.openai.protocol_templates import _models_match as oai_tpl_match

    assert model_family("【T-蝴蝶人偶】claude-opus-5") == "anthropic"
    assert model_family("按次满血k-claude-opus-4-8") == "anthropic"
    assert model_family("【Ais按次】 gemini-3.8-flash") == "gemini"
    assert model_family("渠道2-gpt-6-sol") == "openai"
    assert model_family("opus-5-6") == "anthropic"

    assert anthropic_match("【T-蝴蝶人偶】claude-opus-5", "claude-opus-5-20260901") is True
    assert anthropic_match("按次满血k-claude-opus-4-8", "claude-opus-4-8") is True
    assert anthropic_match("opus-5-6", "claude-opus-5-6") is True
    assert gemini_match("【Ais按次】 gemini-3.8-flash", "gemini-3.8-flash") is True
    assert openai_match("渠道2-gpt-6-sol", "gpt-6-sol") is True
    assert oai_tpl_match("渠道2-gpt-6-sol", "gpt-6-sol") is True

    # Non-chat live, nano-banana, and robotics models are excluded.
    for non_chat in (
        "gemini-live-1",
        "gemini-4-live",
        "gpt-live-1-codex",
        "gemini-nano-banana-3",
        "gemini-robotics-er-2-preview",
        "gemini-3.1-flash-live-preview",
    ):
        assert model_family(non_chat) is None, non_chat
    assert model_family("gemini-4-neon") == "gemini"
    assert model_family("claude-haiku-5-5") == "anthropic"


def test_safe_transport_exempts_optional_count_tokens_5xx_only():
    from detector_worker.security import SafeTransport

    async def run():
        for status in (500, 501, 502):
            t = SafeTransport(
                "https://relay.example",
                inner=httpx.MockTransport(lambda req, s=status: httpx.Response(s, text="not implemented")),
            )
            async with httpx.AsyncClient(transport=t, trust_env=False) as c:
                r = await c.post("https://relay.example/v1/messages/count_tokens", json={"model": "claude-opus-5-6", "messages": []})
                assert r.status_code == status
                assert t.failed is False, status

        for status in (401, 403, 429):
            t = SafeTransport(
                "https://relay.example",
                inner=httpx.MockTransport(lambda req, s=status: httpx.Response(s, text="denied")),
            )
            async with httpx.AsyncClient(transport=t, trust_env=False) as c:
                await c.post("https://relay.example/v1/messages/count_tokens", json={"model": "claude-opus-5-6", "messages": []})
                assert t.failed is True, status

        t_msg = SafeTransport(
            "https://relay.example",
            inner=httpx.MockTransport(lambda req: httpx.Response(500, text="boom")),
        )
        async with httpx.AsyncClient(transport=t_msg, trust_env=False) as c:
            await c.post("https://relay.example/v1/messages", json={"model": "claude-opus-5-6", "messages": []})
            assert t_msg.failed is True

    asyncio.run(run())


def test_count_tokens_timeout_and_long_context_error_classification():
    from relay_detector.core.models import ExecutionConfig, Mode
    from relay_detector.protocols.anthropic.detectors.long_context import LongContextDetector as AnthLC
    from relay_detector.protocols.openai.detectors.long_context import LongContextDetector as OaiLC

    seen_timeouts = []

    def ct_handler(req: httpx.Request) -> httpx.Response:
        seen_timeouts.append(req.extensions.get("timeout"))
        return httpx.Response(200, json={"input_tokens": 1234})

    async def run():
        ct_client = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(ct_handler))
        try:
            await ct_client.count_tokens(model="claude-opus-5-6", messages=[], request_timeout_s=120.0)
            assert seen_timeouts[0]["read"] == 120.0
        finally:
            await ct_client.aclose()

        cfg = ExecutionConfig(mode=Mode.FULL, include_long_context=True)

        # Operational errors (502, ReadTimeout) -> status == "error"
        for mode_label, fn in (
            ("502", lambda r: httpx.Response(502, text="bad gateway")),
            ("timeout", lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("timed out"))),
        ):
            anth = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(fn))
            oai = OpenAIChatClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(fn))
            try:
                ad = AnthLC()
                ad.config = cfg
                ar = await ad.run(anth, "claude-opus-5-6")
                assert ar.status == "error", (mode_label, ar)
                assert ar.details["tiers_tested"][0]["status"] == "error"

                od = OaiLC()
                od.config = cfg
                or_ = await od.run(oai, "gpt-6.3-astra")
                assert or_.status == "error", (mode_label, or_)
                assert or_.details["tiers_tested"][0]["status"] == "error"
            finally:
                await anth.aclose()
                await oai.aclose()

        # Genuine 413 / context-length 400 -> status == "fail"
        for status_code, body_json in (
            (413, {"error": {"message": "payload too large"}}),
            (400, {"error": {"message": "maximum context length exceeded"}}),
        ):
            fn = lambda r, sc=status_code, bj=body_json: httpx.Response(sc, json=bj)
            anth = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(fn))
            oai = OpenAIChatClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(fn))
            try:
                ad = AnthLC()
                ad.config = cfg
                ar = await ad.run(anth, "claude-opus-5-6")
                assert ar.status == "fail", (status_code, ar)
                assert ar.details["tiers_tested"][0]["status"] == "fail"

                od = OaiLC()
                od.config = cfg
                or_ = await od.run(oai, "gpt-6.3-astra")
                assert or_.status == "fail", (status_code, or_)
                assert or_.details["tiers_tested"][0]["status"] == "fail"
            finally:
                await anth.aclose()
                await oai.aclose()

    asyncio.run(run())


def test_openai_and_gemini_array_content_extraction():
    from relay_detector.protocols.openai.client import _chunk_has_text_delta as oai_has_delta
    from relay_detector.protocols.openai.detectors.basic_request import BasicRequestDetector as OaiBasic
    from relay_detector.protocols.openai.detectors.structured_output import StructuredOutputDetector as OaiSO
    from relay_detector.protocols.openai.detectors.integrity import IntegrityDetector as OaiIntegrity
    from relay_detector.protocols.openai.detectors.long_context import _message_text as oai_lc_text
    from relay_detector.protocols.gemini.client import _chunk_has_text_delta as gem_has_delta, _synthesize_stream_response
    from relay_detector.protocols.gemini.detectors.basic_request import BasicRequestDetector as GemBasic
    from relay_detector.protocols.gemini.detectors.structured_output import StructuredOutputDetector as GemSO
    from relay_detector.protocols.gemini.detectors.integrity import IntegrityDetector as GemIntegrity

    assert oai_has_delta({"choices": [{"delta": {"content": [{"type": "text", "text": "hi"}]}}]}) is True
    assert oai_has_delta({"choices": [{"delta": {"content": [{"type": "image_url", "image_url": {}}]}}]}) is False
    assert gem_has_delta({"choices": [{"delta": {"content": [{"type": "text", "text": "hi"}]}}]}) is True
    synth = _synthesize_stream_response(
        [{"id": "c1", "model": "gemini-4-neon", "choices": [{"delta": {"content": [{"type": "text", "text": "hel"}]}}]},
         {"choices": [{"delta": {"content": [{"type": "text", "text": "lo"}]}, "finish_reason": "stop"}]}],
        {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    )
    assert synth["choices"][0]["message"]["content"] == "hello"
    assert oai_lc_text({"choices": [{"message": {"content": [{"type": "text", "text": "ALPHA-1"}]}}]}) == "ALPHA-1"

    def make_handler(text_val, nonce_val):
        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            is_json = bool(body.get("response_format"))
            parts = [{"type": "text", "text": json.dumps({"ok": True, "nonce": nonce_val}) if is_json else text_val}]
            if body.get("stream"):
                chunk = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [{"index": 0, "delta": {"content": parts}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
            return httpx.Response(200, json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": parts}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            })
        return handler

    async def run():
        from relay_detector.protocols.gemini.client import GeminiClient
        oai_c = OpenAIChatClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(make_handler("pong", "openai-detector")))
        gem_c = GeminiClient("https://example.com/v1", "sk-test", transport=httpx.MockTransport(make_handler("pong", "gemini-detector")))
        try:
            assert (await OaiBasic().run(oai_c, "gpt-6.3-astra")).score == 100.0
            assert (await OaiSO().run(oai_c, "gpt-6.3-astra")).score == 100.0
            assert (await OaiIntegrity().run(oai_c, "gpt-6.3-astra")).score == 100.0
            assert (await GemBasic().run(gem_c, "gemini-4-neon")).score == 100.0
            assert (await GemSO().run(gem_c, "gemini-4-neon")).score == 100.0
            assert (await GemIntegrity().run(gem_c, "gemini-4-neon")).score == 100.0
        finally:
            await oai_c.aclose()
            await gem_c.aclose()

    asyncio.run(run())


def test_openai_and_gemini_function_calling_400_fallback():
    from relay_detector.protocols.openai.detectors.function_calling import FunctionCallingDetector as OaiFC
    from relay_detector.protocols.gemini.client import GeminiClient
    from relay_detector.protocols.gemini.detectors.function_calling import FunctionCallingDetector as GemFC

    def tool_resp(model: str):
        return {
            "id": "chatcmpl-1",
            "model": model,
            "choices": [{
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "get_current_weather", "arguments": '{"city":"Boston","unit":"celsius"}'},
                    }],
                },
            }],
        }

    def plain_resp(model: str):
        return {
            "id": "chatcmpl-1",
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "sunny"}}],
        }

    async def run():
        for label, client_cls, det_cls, model in (
            ("openai", OpenAIChatClient, OaiFC, "gpt-6.3-astra"),
            ("gemini", GeminiClient, GemFC, "gemini-4-neon"),
        ):
            # 1. Forced succeeds
            seen = []
            c = client_cls("https://example.com/v1", "sk-test", transport=httpx.MockTransport(
                lambda r, s=seen: (s.append(json.loads(r.content)), httpx.Response(200, json=tool_resp(model)))[1]
            ))
            try:
                res = await det_cls().run(c, model)
                assert res.status == "pass" and res.score == 100.0, (label, res)
                assert res.details["tool_choice_mode"] == "forced"
                assert len(seen) == 1
            finally:
                await c.aclose()

            # 2. Compat 400 -> auto_fallback passes
            seen = []
            def fb_handler(r, s=seen):
                payload = json.loads(r.content)
                s.append(payload)
                if "tool_choice" in payload:
                    return httpx.Response(400, json={"error": {"message": "tool_choice not supported"}})
                return httpx.Response(200, json=tool_resp(model))
            c = client_cls("https://example.com/v1", "sk-test", transport=httpx.MockTransport(fb_handler))
            try:
                res = await det_cls().run(c, model)
                assert res.status == "pass" and res.score == 100.0, (label, res)
                assert res.details["tool_choice_mode"] == "auto_fallback"
                assert "tool_choice" not in seen[-1]
                assert seen[-1]["max_completion_tokens"] == 1024
            finally:
                await c.aclose()

            # 3. Compat 400 -> plain text on fallback still fails
            seen = []
            def fail_fb_handler(r, s=seen):
                payload = json.loads(r.content)
                s.append(payload)
                if "tool_choice" in payload:
                    return httpx.Response(400, json={"error": {"message": "tool_choice unsupported"}})
                return httpx.Response(200, json=plain_resp(model))
            c = client_cls("https://example.com/v1", "sk-test", transport=httpx.MockTransport(fail_fb_handler))
            try:
                res = await det_cls().run(c, model)
                assert res.status == "fail" and res.details["tool_choice_mode"] == "auto_fallback"
            finally:
                await c.aclose()

            # 4. Non-compat 400 does NOT trigger auto_fallback (only client temp retry on Gemini if present)
            seen = []
            def non_compat_handler(r, s=seen):
                payload = json.loads(r.content)
                s.append(payload)
                return httpx.Response(400, json={"error": {"message": "model_not_found"}})
            c = client_cls("https://example.com/v1", "sk-test", transport=httpx.MockTransport(non_compat_handler))
            try:
                res = await det_cls().run(c, model)
                assert res.status == "error"
                assert all("tool_choice" in b for b in seen)
            finally:
                await c.aclose()

    asyncio.run(run())


def test_anthropic_consistency_knowledge_identity_thinking_retry():
    from relay_detector.protocols.anthropic.detectors.consistency import ConsistencyDetector
    from relay_detector.protocols.anthropic.detectors.knowledge import KnowledgeDetector
    from relay_detector.protocols.anthropic.detectors.identity import IdentityDetector

    async def run():
        # Consistency retries with thinking disabled and passes
        seen = []
        def cons_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            seen.append(body)
            if body.get("thinking") != {"type": "disabled"}:
                return httpx.Response(200, json={
                    "id": "msg_t", "model": body["model"], "stop_reason": "max_tokens",
                    "content": [{"type": "thinking", "thinking": "hmm", "signature": "s"}],
                    "usage": {"input_tokens": 10, "output_tokens": body["max_tokens"]},
                })
            return httpx.Response(200, json={
                "id": "msg_ok", "model": body["model"], "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "HTTP 418 means I am a teapot."}],
                "usage": {"input_tokens": 10, "output_tokens": 12},
            })
        c = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(cons_handler))
        try:
            res = await ConsistencyDetector().run(c, "anthropic/claude-opus-5-6")
            assert res.status == "pass" and res.score == 100.0
            assert all(b["max_tokens"] == 256 for b in seen)
            assert any(b.get("thinking") == {"type": "disabled"} for b in seen)
        finally:
            await c.aclose()

        # Knowledge retries with thinking disabled and passes
        seen = []
        cov_text = "1. Dario Amodei\n2. Daniela Amodei\n3. Training with principles and values.\n4. 2023\n5. San Francisco"
        def know_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            seen.append(body)
            if body.get("thinking") != {"type": "disabled"}:
                return httpx.Response(200, json={
                    "id": "msg_t", "model": body["model"], "stop_reason": "max_tokens",
                    "content": [{"type": "thinking", "thinking": "thinking", "signature": "s"}],
                    "usage": {"input_tokens": 20, "output_tokens": body["max_tokens"]},
                })
            return httpx.Response(200, json={
                "id": "msg_ok", "model": body["model"], "stop_reason": "end_turn",
                "content": [{"type": "text", "text": cov_text}],
                "usage": {"input_tokens": 20, "output_tokens": 30},
            })
        c = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(know_handler))
        try:
            res = await KnowledgeDetector().run(c, "anthropic/claude-opus-5-6")
            assert res.status == "pass" and res.score == 100.0
            assert seen[0]["max_tokens"] == 1024
            assert seen[1]["thinking"] == {"type": "disabled"}
        finally:
            await c.aclose()

        # Identity retries with thinking disabled and passes; 400 on retry degrades cleanly
        seen = []
        def id_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            seen.append(body)
            if body.get("thinking") != {"type": "disabled"}:
                return httpx.Response(200, json={
                    "id": "msg_t", "model": body["model"], "stop_reason": "max_tokens",
                    "content": [{"type": "thinking", "thinking": "hmm", "signature": "s"}],
                    "usage": {"input_tokens": 10, "output_tokens": body["max_tokens"]},
                })
            return httpx.Response(200, json={
                "id": "msg_ok", "model": body["model"], "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "I am Claude by Anthropic."}],
                "usage": {"input_tokens": 10, "output_tokens": 10},
            })
        c = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(id_handler))
        try:
            res = await IdentityDetector().run(c, "anthropic/claude-opus-5-6")
            assert res.status == "pass" and res.score == 100.0
            assert seen[0]["max_tokens"] == 256
            assert seen[1]["thinking"] == {"type": "disabled"}
        finally:
            await c.aclose()

        def id_400_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            if body.get("thinking") == {"type": "disabled"}:
                return httpx.Response(400, json={"error": {"message": "thinking cannot be disabled"}})
            return httpx.Response(200, json={
                "id": "msg_t", "model": body["model"], "stop_reason": "max_tokens",
                "content": [{"type": "thinking", "thinking": "hmm", "signature": "s"}],
                "usage": {"input_tokens": 10, "output_tokens": body["max_tokens"]},
            })
        c = AnthropicClient("https://example.com", "sk-test", transport=httpx.MockTransport(id_400_handler))
        try:
            res = await IdentityDetector().run(c, "anthropic/claude-opus-5-6")
            assert res.status == "fail" and res.score == 0.0
        finally:
            await c.aclose()

    asyncio.run(run())
