"""Canonical model ID normalization across provider and relay channel prefixes."""

from __future__ import annotations

import re

_PRIMARY_ANCHOR_RE = re.compile(
    r"(?:^|[^a-z0-9])((?:claude|gpt|chatgpt|codex|gemini)(?:[-._:]|$).*)",
    re.I,
)
_BARE_CLAUDE_ANCHOR_RE = re.compile(
    r"(?:^|[^a-z0-9])((?:opus|sonnet|haiku|fable)[-._:][0-9].*)",
    re.I,
)
_O_SERIES_ANCHOR_RE = re.compile(
    r"(?:^|[^a-z0-9])(o[134](?:[-._:]|$).*)",
    re.I,
)


def normalize_model_id(model_id: str) -> str:
    """Strip slash prefixes (`anthropic/`, `aistudio/`) and relay channel labels
    (`【T-蝴蝶人偶】`, `按次满血k-`, `渠道2-`, `anthropic.`) down to the canonical
    model token, lowercased with `.`/`_` -> `-`. Bare Claude tier aliases like
    `opus-5-6` normalize to `claude-opus-5-6`."""
    leaf = model_id.rsplit("/", 1)[-1].strip()
    m = _PRIMARY_ANCHOR_RE.search(leaf)
    if m:
        leaf = m.group(1)
    else:
        mb = _BARE_CLAUDE_ANCHOR_RE.search(leaf)
        if mb:
            leaf = "claude-" + mb.group(1)
        else:
            mo = _O_SERIES_ANCHOR_RE.search(leaf)
            if mo:
                leaf = mo.group(1)
    return leaf.lower().replace(".", "-").replace("_", "-")
