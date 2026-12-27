"""Smallest possible Chat Completions probe — does the relay reply at all?"""

from __future__ import annotations

from ....core.models import DetectorResult
from .base import ActiveDetector
from .utils import finish_reason, message_text, usage


class BasicRequestDetector(ActiveDetector):
    name = "basic_request"
    display_name = "基础请求"
    weight = 15.0

    async def run(self, client, model: str) -> DetectorResult:
        try:
            # 512 tokens: Gemini 3/4 series default to thinking-on and can burn
            # substantial reasoning tokens before any text is emitted.
            _req, resp, _h, _lat = await client.chat_completions_create(
                model=model,
                max_completion_tokens=512,
                temperature=0,
                messages=[{"role": "user", "content": "Reply with exactly: pong"}],
            )
        except Exception as e:  # noqa: BLE001
            return self._result("error", 0.0, error=str(e))

        text = message_text(resp)
        finish = finish_reason(resp)
        resp_usage = usage(resp)
        reasoning_exhausted = _looks_like_reasoning_budget_exhausted(
            resp_usage, finish, text
        )
        ok = "pong" in text.lower()
        score = 100.0 if ok else 50.0 if text else 75.0 if reasoning_exhausted else 0.0
        return self._result(
            "pass" if score >= 70.0 else "fail",
            score,
            {
                "response_text": text[:300],
                "object": resp.get("object"),
                "model": resp.get("model"),
                "id": resp.get("id"),
                "finish_reason": finish,
                "usage": resp_usage,
                "reasoning_budget_exhausted": reasoning_exhausted,
            },
        )


def _looks_like_reasoning_budget_exhausted(
    usage_obj: object, finish: object, text: str
) -> bool:
    if text or finish != "length" or not isinstance(usage_obj, dict):
        return False
    completion_tokens = usage_obj.get("completion_tokens")
    details = usage_obj.get("completion_tokens_details")
    if not isinstance(completion_tokens, int) or isinstance(completion_tokens, bool) or completion_tokens <= 0:
        return False
    if not isinstance(details, dict):
        return False
    reasoning_tokens = details.get("reasoning_tokens")
    return (
        isinstance(reasoning_tokens, int)
        and not isinstance(reasoning_tokens, bool)
        and reasoning_tokens >= completion_tokens
    )
