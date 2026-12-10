"""The :11436 entry point must remap what the Qwen4 template rejects.

Hermes talks to the guard (:11436), not to the gateway (:11435), and sends
`reasoning.effort = "medium"` in its real traffic (see
tests/fixtures/gateway_raw_examples/failing_27_developer_late_raw.json). Qwen4's template
only accepts xhigh/high/low/off, so without this remap every real request answers 400.
"""
from __future__ import annotations

import json

import pytest

from llamacpp_stack._cli_impl import _rewrite_engine_compat_body


def body(**overrides) -> bytes:
    payload = {"model": "Qwen4-35B-A3B-Basalt", "messages": [{"role": "user", "content": "hi"}]}
    payload.update(overrides)
    return json.dumps(payload).encode()


def test_medium_is_remapped_for_qwen4() -> None:
    out = json.loads(_rewrite_engine_compat_body(body(reasoning={"effort": "medium"})))
    assert out["reasoning"]["effort"] == "high"
    assert out["messages"][0]["content"] == "hi"


def test_supported_efforts_are_left_alone() -> None:
    for effort in ("high", "xhigh", "low", "off"):
        raw = body(reasoning={"effort": effort})
        assert _rewrite_engine_compat_body(raw) == raw


def test_other_models_are_left_alone() -> None:
    raw = body(model="gemma-4-31b-it", reasoning={"effort": "medium"})
    assert _rewrite_engine_compat_body(raw) == raw


def test_non_json_and_empty_bodies_pass_through() -> None:
    assert _rewrite_engine_compat_body(b"") == b""
    assert _rewrite_engine_compat_body(b"not json") == b"not json"
    assert _rewrite_engine_compat_body(None) is None


def test_missing_reasoning_is_a_no_op() -> None:
    raw = body()
    assert _rewrite_engine_compat_body(raw) == raw


def test_responses_payload_shape_is_handled() -> None:
    payload = {
        "model": "qwen4",
        "instructions": "x",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "reasoning": {"effort": "medium", "summary": "auto"},
    }
    out = json.loads(_rewrite_engine_compat_body(json.dumps(payload).encode()))
    assert out["reasoning"]["effort"] == "high"
    assert out["reasoning"]["summary"] == "auto"
    assert out["input"][0]["content"][0]["text"] == "hi"

def test_flat_reasoning_effort_is_remapped() -> None:
    """What the peer actually sends: the OpenAI SDK style flat field."""
    out = json.loads(_rewrite_engine_compat_body(body(reasoning_effort="medium")))
    assert out["reasoning_effort"] == "high"


def test_chat_template_kwargs_effort_is_remapped() -> None:
    payload = {"model": "Qwen4-35B-A3B-Basalt", "messages": [],
               "chat_template_kwargs": {"reasoning_effort": "medium"}}
    out = json.loads(_rewrite_engine_compat_body(json.dumps(payload).encode()))
    assert out["chat_template_kwargs"]["reasoning_effort"] == "high"


def test_flat_field_of_other_models_is_untouched() -> None:
    raw = body(model="gemma-4-31b-it", reasoning_effort="medium")
    assert _rewrite_engine_compat_body(raw) == raw
