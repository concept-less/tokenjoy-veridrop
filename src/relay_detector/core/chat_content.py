"""Extract visible text from OpenAI-compatible message/delta content values."""

from __future__ import annotations

from typing import Any


def extract_chat_content(content: Any) -> str:
    """Return text from either a plain string or an OpenAI content-part array
    (`[{"type": "text", "text": "..."}]`). Non-text parts (e.g. reasoning,
    image_url) are ignored."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype in (None, "text", "output_text"):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def extract_chat_message_text(resp: dict[str, Any]) -> str:
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return ""
    return extract_chat_content(msg.get("content"))
