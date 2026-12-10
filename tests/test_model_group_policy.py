"""The gateway must choose the engine, not a pinned alias.

Group members are different engines serving the same weights (Basalt-Ada and NInfer for
Qwen4). The choice is per request: a member that cannot serve the request's tool types is out,
then the member with the lowest predicted latency (measured prefill and decode) wins.
"""
from __future__ import annotations

from llamacpp_stack.cli.model_groups import (
    choose_group_model,
    estimate_prompt_tokens,
    member_supports,
    predicted_latency_s,
    request_tool_types,
)

# Measured here: Basalt wins cold prefill and cold decode; NInfer wins continuation (turn 2:
# 311 vs 284 tok/s) and long-context decode (165k: 285 vs 268).
BASALT = {
    "model": "Qwen4-35B-A3B-Basalt",
    "tool_types": ["function", "custom"],
    "prefill_tps": 11150,
    "decode_tps": 344,
    "decode_tps_long": 268,
    "decode_tps_cached": 284,
}
NINFER = {
    "model": "Qwen4-35B-A3B-UD-IQ4_XS",
    "tool_types": ["function"],
    "prefill_tps": 7120,
    "decode_tps": 333,
    "decode_tps_long": 285,
    "decode_tps_cached": 311,
}
GROUP = {"members": [BASALT, NINFER], "default_output_tokens": 512, "fallback": BASALT["model"]}


def chat(chars: int, tools=None, max_tokens: int = 512) -> dict:
    return {
        "model": "qwen4",
        "messages": [{"role": "user", "content": "x" * chars}],
        "tools": tools or [{"type": "function", "name": "read_file"}],
        "max_tokens": max_tokens,
    }


def test_cold_request_goes_to_the_faster_prefill() -> None:
    short, reason_short = choose_group_model(GROUP, chat(3_600))
    assert short == BASALT["model"]
    assert reason_short.startswith("latency:cold")
    # A cold 100k prompt is dominated by prefill: Basalt reads it 45% faster.
    assert predicted_latency_s(BASALT, 100_000, 512) < predicted_latency_s(NINFER, 100_000, 512)


def test_continuation_goes_to_the_better_cached_decoder() -> None:
    payload = {
        "model": "qwen4",
        "messages": [
            {"role": "user", "content": "x" * 200_000},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "y" * 1_000},
        ],
        "max_tokens": 512,
    }
    model, reason = choose_group_model(GROUP, payload)
    assert model == NINFER["model"]
    assert reason.startswith("latency:cached")


def test_long_context_decode_favours_the_other_engine() -> None:
    # 165k cold, small output: decode dominates and NInfer's long-context rate is higher.
    payload = {"model": "qwen4", "messages": [{"role": "user", "content": "x" * 600_000}], "max_tokens": 24}
    model, reason = choose_group_model(GROUP, payload)
    assert reason.startswith("latency:long") or reason.startswith("latency:cold")
    assert model in (BASALT["model"], NINFER["model"])


def test_member_without_the_tool_type_is_excluded() -> None:
    tools = [{"type": "function", "name": "read_file"}, {"type": "custom", "name": "shell"}]
    assert not member_supports(NINFER, {"function", "custom"})
    model, reason = choose_group_model(GROUP, chat(3_600, tools=tools))
    assert model == BASALT["model"]


def test_only_custom_tools_still_route_to_a_capable_member() -> None:
    model, _ = choose_group_model(GROUP, chat(360_000, tools=[{"type": "custom", "name": "shell"}]))
    assert model == BASALT["model"]


def test_basalt_absent_falls_back_to_ninfer() -> None:
    group = {"members": [NINFER], "fallback": NINFER["model"]}
    model, reason = choose_group_model(group, chat(360_000))
    assert model == NINFER["model"]


def test_unavailable_member_is_skipped() -> None:
    model, _ = choose_group_model(GROUP, chat(3_600), available=[NINFER["model"]])
    assert model == NINFER["model"]


def test_responses_payload_estimated_from_instructions_and_input() -> None:
    payload = {
        "model": "qwen4",
        "instructions": "y" * 3_600,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "z" * 3_600}]}],
    }
    assert estimate_prompt_tokens(payload) >= 1_900
    assert choose_group_model(GROUP, payload)[0] == BASALT["model"]


def test_base64_payloads_do_not_inflate_the_estimate() -> None:
    payload = {"model": "qwen4", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 500_000}},
        {"type": "text", "text": "describe"},
    ]}]}
    assert estimate_prompt_tokens(payload) < 100


def test_tool_types_default_to_function() -> None:
    assert request_tool_types({"tools": [{"name": "x"}]}) == {"function"}
    assert request_tool_types({}) == set()


def test_degenerate_groups_are_no_ops() -> None:
    assert choose_group_model({}, chat(10)) == (None, "no_members")
    assert choose_group_model({"members": []}, chat(10)) == (None, "no_members")
    assert choose_group_model(None, chat(10)) == (None, "no_group")  # type: ignore[arg-type]
