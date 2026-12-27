"""OpenAI function/tool calling detector."""

from __future__ import annotations

import json

from ....core.chat_content import extract_chat_message_text
from ....core.models import DetectorResult
from ..client import OpenAIAPIError
from .base import ActiveDetector


TOOL_NAME = "get_current_weather"
AUTO_FALLBACK_MAX_TOKENS = 1024
AUTO_FALLBACK_PROMPT = (
    "Use the get_current_weather tool for Boston, MA in celsius. "
    "Call the tool directly without answering in plain text."
)
_NON_COMPAT_400_PATTERNS = (
    "credit balance",
    "usage limits",
    "insufficient_quota",
    "billing",
    "model_not_found",
    "model not found",
    "model_not_available",
    "model not available",
    "no available channel",
    "无可用渠道",
)


def _is_non_compat_400(exc: OpenAIAPIError) -> bool:
    body = (exc.body or "").lower()
    return any(pattern in body for pattern in _NON_COMPAT_400_PATTERNS)
TOOL_DEF = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    },
}


class FunctionCallingDetector(ActiveDetector):
    name = "function_calling"
    display_name = "函数调用"
    weight = 15.0

    async def run(self, client, model: str) -> DetectorResult:
        tool_choice_mode = "forced"
        try:
            _req, resp, _h, _lat = await client.chat_completions_create(
                model=model,
                max_completion_tokens=512,
                temperature=0,
                messages=[
                    {
                        "role": "user",
                        "content": "Use get_current_weather for Boston, MA in celsius. Do not answer directly.",
                    }
                ],
                tools=[TOOL_DEF],
                tool_choice={"type": "function", "function": {"name": TOOL_NAME}},
            )
        except OpenAIAPIError as e:
            if e.status != 400 or _is_non_compat_400(e):
                return self._result("error", 0.0, error=str(e))
            tool_choice_mode = "auto_fallback"
            try:
                _req, resp, _h, _lat = await client.chat_completions_create(
                    model=model,
                    max_completion_tokens=AUTO_FALLBACK_MAX_TOKENS,
                    temperature=0,
                    messages=[{"role": "user", "content": AUTO_FALLBACK_PROMPT}],
                    tools=[TOOL_DEF],
                )
            except Exception as e2:  # noqa: BLE001
                return self._result("error", 0.0, error=str(e2))
        except Exception as e:  # noqa: BLE001
            return self._result("error", 0.0, error=str(e))

        score = 0.0
        sub: dict[str, dict] = {}
        tool_calls = _tool_calls(resp)
        has_call = bool(tool_calls)
        sub["has_tool_call"] = {"value": has_call, "pass": has_call}
        if has_call:
            score += 20
        else:
            return self._result(
                "fail",
                score,
                {
                    "sub_checks": sub,
                    "finish_reason": _finish_reason(resp),
                    "message_text": _message_text(resp)[:300],
                    "tool_choice_mode": tool_choice_mode,
                },
            )

        call = tool_calls[0]
        cid = call.get("id")
        ok = isinstance(cid, str) and cid.startswith("call_")
        sub["id_prefix"] = {"value": cid, "pass": ok}
        if ok:
            score += 20

        ok = call.get("type") == "function"
        sub["type"] = {"value": call.get("type"), "pass": ok}
        if ok:
            score += 20

        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = fn.get("name")
        ok = name == TOOL_NAME
        sub["name"] = {"value": name, "pass": ok}
        if ok:
            score += 20

        args_raw = fn.get("arguments")
        parsed = None
        try:
            parsed = json.loads(args_raw) if isinstance(args_raw, str) else None
        except json.JSONDecodeError:
            parsed = None
        ok = (
            isinstance(parsed, dict)
            and isinstance(parsed.get("city"), str)
            and parsed.get("unit") in ("celsius", "fahrenheit")
        )
        sub["arguments_json"] = {"value": parsed if parsed is not None else args_raw, "pass": ok}
        if ok:
            score += 20

        return self._result(
            "pass" if score >= 70 else "fail",
            score,
            {"sub_checks": sub, "finish_reason": _finish_reason(resp), "tool_choice_mode": tool_choice_mode},
        )


def _tool_calls(resp: dict) -> list[dict]:
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return []
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    calls = msg.get("tool_calls") if isinstance(msg, dict) else None
    return [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []


def _finish_reason(resp: dict):
    choices = resp.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0].get("finish_reason")
    return None


def _message_text(resp: dict) -> str:
    return extract_chat_message_text(resp)
