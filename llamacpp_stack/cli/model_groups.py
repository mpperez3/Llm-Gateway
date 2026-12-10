"""Gateway-side engine selection: one request name, several engines behind it.

A *model group* is a name whose members are different engines serving the same weights
(here: Basalt-Ada and NInfer for Qwen4-35B-A3B). The gateway picks the member per request
instead of pinning one, using what the request itself says and what we measured per member:

1. **Capability filter.** A member that cannot serve a tool type in the request is out.
   NInfer answers `tool_type_not_supported` for `custom` tools; Basalt serves them, so real
   Hermes traffic with custom tools can only go to Basalt.
2. **Predicted latency.** For the members left, estimate
   `prompt_tokens / prefill_tps + output_tokens / decode_tps` and keep the smallest. Those
   two rates come from measurements on this host, in the catalog entry, not from a vendor doc.
3. **Unavailable members are skipped**, so a member that is loading or whose card is busy
   does not make the request wait when another member can serve it.

Config (conf.json -> experimental.model_groups):

    "qwen4": {
      "members": [
        {"model": "Qwen4-35B-A3B-Basalt", "tool_types": ["function", "custom"],
         "prefill_tps": 11150, "decode_tps": 344},
        {"model": "Qwen4-35B-A3B-UD-IQ4_XS", "tool_types": ["function"],
         "prefill_tps": 7120, "decode_tps": 333}
      ],
      "default_output_tokens": 512,
      "fallback": "Qwen4-35B-A3B-Basalt"
    }

Nothing here touches the network or the filesystem: the caller passes the config it read and
the set of members it knows to be available.
"""
from __future__ import annotations

from typing import Any, Iterable

# Measured on this host: the project's real prompts average ~3.6 characters per token
# (244,548 tokens for 900,000 characters of captured traffic).
CHARS_PER_TOKEN = 3.6
DEFAULT_OUTPUT_TOKENS = 512


def _iter_text(value: Any):
    """Yield every string inside a nested payload structure."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_text(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_text(item)


def estimate_prompt_tokens(payload: dict) -> int:
    """Approximate prompt size in tokens.

    Chat requests carry `messages`; Responses requests carry `instructions` + `input`.
    Data URLs (base64 images) are skipped: they are not prompt tokens and would swamp the
    character count.
    """
    if not isinstance(payload, dict):
        return 0
    chars = 0
    for key in ("messages", "instructions", "input"):
        for value in _iter_text(payload.get(key)):
            if value.startswith("data:"):
                continue
            chars += len(value)
    return int(chars / CHARS_PER_TOKEN)


def request_tool_types(payload: dict) -> set[str]:
    """Tool types the request declares (`function`, `custom`, ...)."""
    found: set[str] = set()
    tools = payload.get("tools") if isinstance(payload, dict) else None
    for tool in tools or []:
        if isinstance(tool, dict):
            found.add(str(tool.get("type") or "function").strip().lower())
    return found


def member_supports(member: dict, tool_types: set[str]) -> bool:
    declared = {str(t).strip().lower() for t in (member.get("tool_types") or ["function"])}
    return tool_types.issubset(declared)


def output_tokens(payload: dict, default: int = DEFAULT_OUTPUT_TOKENS) -> int:
    if not isinstance(payload, dict):
        return default
    for key in ("max_output_tokens", "max_tokens", "max_completion_tokens"):
        value = payload.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return default


LONG_CONTEXT_TOKENS = 140_000


def is_continuation(payload: dict) -> bool:
    """True when the conversation already carries an assistant turn (a cached prefix)."""
    if not isinstance(payload, dict):
        return False
    for key in ("messages", "input"):
        items = payload.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and str(item.get("role") or "").lower() == "assistant":
                return True
    return False


def predicted_latency_s(member: dict, prompt_tokens: int, out_tokens: int, *, cached: bool = False) -> float:
    """Seconds this member should take for this request, from its measured rates.

    A continuation reuses most of its prefix, so only a small share of the prompt is read;
    past LONG_CONTEXT_TOKENS the decode rate degrades and `decode_tps_long` applies when the
    member declares it.
    """
    prefill = float(member.get("prefill_tps") or 0) or 1.0
    if cached and member.get("decode_tps_cached"):
        decode_key = "decode_tps_cached"
    elif prompt_tokens >= LONG_CONTEXT_TOKENS and member.get("decode_tps_long"):
        decode_key = "decode_tps_long"
    else:
        decode_key = "decode_tps"
    decode = float(member.get(decode_key) or member.get("decode_tps") or 0) or 1.0
    # A continuation is served from the context cache (measured: 35,242 of 35,293 tokens cached
    # on turn 2), so the prompt read is negligible next to the generated tokens.
    read = 0 if cached else prompt_tokens
    return read / prefill + out_tokens / decode


def choose_group_model(
    group: dict,
    payload: dict,
    available: Iterable[str] | None = None,
) -> tuple[str | None, str]:
    """Pick the member for this request. Returns (model_id or None, reason)."""
    if not isinstance(group, dict):
        return None, "no_group"
    members = [m for m in (group.get("members") or []) if isinstance(m, dict) and m.get("model")]
    if not members:
        return None, "no_members"
    tool_types = request_tool_types(payload)
    eligible = [m for m in members if member_supports(m, tool_types)]
    if not eligible:
        fallback = str(group.get("fallback") or "").strip()
        if any(m["model"] == fallback for m in members):
            return fallback, "fallback_capability"
        return members[0]["model"], "capability_fallback_first"
    if available is not None:
        names = set(available)
        live = [m for m in eligible if m["model"] in names]
        if live:
            eligible = live
    tokens = estimate_prompt_tokens(payload)
    out = output_tokens(payload, int(group.get("default_output_tokens") or DEFAULT_OUTPUT_TOKENS))
    cached = is_continuation(payload)
    best = min(eligible, key=lambda m: predicted_latency_s(m, tokens, out, cached=cached))
    ms = predicted_latency_s(best, tokens, out, cached=cached) * 1000
    kind = "cached" if cached else ("long" if tokens >= LONG_CONTEXT_TOKENS else "cold")
    return best["model"], f"latency:{kind}:{tokens}tok+{out}out={ms:.0f}ms"
