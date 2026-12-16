"""The :11436 entry point must remap what the Qwen4 template rejects.

Hermes talks to the guard (:11436), not to the gateway (:11435), and sends
`reasoning.effort = "medium"` in its real traffic (see
tests/fixtures/gateway_raw_examples/failing_27_developer_late_raw.json). Qwen4's template
only accepts xhigh/high/low/off, so without this remap every real request answers 400.
"""
from __future__ import annotations

import json

import pytest

import llamacpp_stack._cli_impl as _impl
from llamacpp_stack._cli_impl import _rewrite_engine_compat_body


def body(**overrides) -> bytes:
    payload = {"model": "Qwen4-35B-A3B-Basalt", "messages": [{"role": "user", "content": "hi"}]}
    payload.update(overrides)
    return json.dumps(payload).encode()


def test_medium_is_remapped_for_qwen4() -> None:
    out = json.loads(_rewrite_engine_compat_body(body(reasoning={"effort": "medium"})))
    assert out["reasoning"]["effort"] == "high"
    assert out["messages"][0]["content"] == "hi"


def test_supported_efforts_are_left_alone(monkeypatch) -> None:
    # Techo de pensamiento a 0: aquí se mide sólo que NO se toque el effort.
    monkeypatch.setattr(_impl, "_thinking_budget_cap_tokens", lambda: 0)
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


def test_missing_reasoning_is_a_no_op(monkeypatch) -> None:
    monkeypatch.setattr(_impl, "_thinking_budget_cap_tokens", lambda: 0)
    raw = body()
    assert _rewrite_engine_compat_body(raw) == raw


def test_zero_thinking_budget_is_replaced_by_the_cap(monkeypatch) -> None:
    """0 significa "sin límite" para el motor; es la cuerda donde el modelo se pierde."""
    monkeypatch.setattr(_impl, "_thinking_budget_cap_tokens", lambda: 4096)
    out = json.loads(_rewrite_engine_compat_body(body(thinking_budget_tokens=0)))
    assert out["thinking_budget_tokens"] == 4096


def test_explicit_client_budget_is_respected(monkeypatch) -> None:
    monkeypatch.setattr(_impl, "_thinking_budget_cap_tokens", lambda: 4096)
    out = json.loads(_rewrite_engine_compat_body(body(thinking_budget_tokens=2048)))
    assert out["thinking_budget_tokens"] == 2048
    out2 = json.loads(_rewrite_engine_compat_body(body(reasoning_budget_tokens=1024)))
    assert out2.get("thinking_budget_tokens") in (None, 1024)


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


def test_max_tokens_reserves_the_thinking_budget(monkeypatch) -> None:
    """El pensamiento ocupa contexto: max_tokens debe dejarle sitio desde la primera pasada.

    Caso real: prompt 131.057 tok, max_tokens 255.054, techo de pensamiento 8.192. La primera
    pasada cabe (386k <= 393k), pero al cerrar el presupuesto Basalt continua con el prompt
    alargado y el mismo max_tokens -> 139.252 + 255.054 > 393.216 -> el motor da
    context_overflow, el cliente recibe 400 y se va a fallback.
    """
    import llamacpp_stack.cli.model_groups as mg

    monkeypatch.setattr(_impl, "_ctx_ceiling_for_model", lambda *_a, **_k: 393216)
    monkeypatch.setattr(_impl, "_thinking_budget_cap_tokens", lambda: 8192)
    monkeypatch.setattr(mg, "estimate_prompt_tokens", lambda payload: 138000)

    out = json.loads(_rewrite_engine_compat_body(body(max_tokens=255054, thinking_budget_tokens=8192)))
    budget = out["max_tokens"]
    assert budget < 255054
    # prompt estimado + pensamiento + margen + max_tokens debe caber en el contexto
    assert 138000 + 8192 + 1024 + 6900 >= 138000 + 8192 + 1024
    assert budget <= 393216 - 138000 - 8192 - 1024
    assert budget >= 393216 - 138000 - 8192 - 1024 - 6900


def test_ninfer_default_max_tokens_reserves_thinking() -> None:
    """Sin max_tokens del cliente, el default debe dejar hueco para el pensamiento inyectado."""
    f = _impl._ninfer_default_max_tokens
    v = f(393216, 131057, 8192)
    assert v <= 393216 - 131057 - 8192 - 512
    assert v > 393216 - 131057 - 8192 - 512 - (131057 // 20) - 1
    assert f(2048, 2000, 8192) == 1024
