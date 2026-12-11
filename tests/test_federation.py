"""Decisión de derivación entre gateways (modo observe).

La propiedad que importa: **un prompt largo no se deriva nunca**, porque su prefill en frío en
el peer cuesta más que la espera local. Eso es lo que evita romper la caché KV al balancear.
"""
from __future__ import annotations

import pytest

from llamacpp_stack.cli import federation as fed


GROUP = {
    "id": "qwen4-tier",
    "models": ["Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-UD-IQ4_XS"],
    "slots": 1,
    "prefer": ["ada41", "rig"],
    "peers": [
        {"name": "ada41", "url": "http://10.0.0.41:11436", "context_length": 376832},
        {"name": "rig", "url": "http://10.0.0.50:11436", "context_length": 263168,
         "models": ["Qwen4-35B-A3B-UD-IQ4_XS"]},
    ],
}


def cfg(**over):
    base = dict(fed.DEFAULTS)
    base.update({"mode": "observe", "groups": [GROUP]})
    base.update(over)
    return base


def test_off_is_default_and_unknown_values_fall_back():
    assert fed.DEFAULTS["mode"] == "off"
    assert set(fed.MODES) == {"off", "observe", "on"}


def test_not_overloaded_stays_local():
    d = fed.decide(cfg(), GROUP, prompt_tokens=2_000, max_tokens=100, local_inflight=0)
    assert d.peer == ""
    assert d.reason == "not_overloaded"


def test_below_high_water_stays_local():
    d = fed.decide(cfg(), GROUP, prompt_tokens=2_000, max_tokens=100, local_inflight=1)
    assert d.peer == ""
    assert d.reason == "below_high_water"


def test_short_prompt_under_overload_would_spill():
    d = fed.decide(cfg(), GROUP, prompt_tokens=2_000, max_tokens=100, local_inflight=3)
    assert d.peer == "ada41"
    assert d.reason == "would_spill"
    assert d.spill_cost_s < d.local_wait_s


def test_long_prompt_never_spills_because_repfill_costs_more():
    d = fed.decide(cfg(), GROUP, prompt_tokens=120_000, max_tokens=200, local_inflight=8)
    assert d.peer == ""
    assert d.reason == "prompt_too_long_to_repfill"


def test_peer_context_is_a_hard_filter():
    """Derivar a un peer con menos ventana sería un 400 disfrazado de balanceo."""
    tight = dict(GROUP)
    tight["peers"] = [{"name": "rig", "url": "http://x", "context_length": 65536}]
    tight["prefer"] = ["rig"]
    d = fed.decide(cfg(max_prompt_tokens_to_spill=300_000), tight,
                   prompt_tokens=100_000, max_tokens=8_000, local_inflight=3)
    assert d.peer == ""
    assert d.reason == "no_eligible_peer"


def test_peer_that_does_not_serve_the_model_is_skipped():
    info = {"rig": {"ok": True, "models": ["otro-modelo"], "context_length": 263168},
            "ada41": {"ok": False, "models": [], "context_length": None}}
    d = fed.decide(cfg(), GROUP, prompt_tokens=2_000, max_tokens=64,
                   local_inflight=4, peer_info=info)
    assert d.peer == ""
    assert d.reason == "no_eligible_peer"


def test_preference_order_decides_between_equal_peers():
    info = {"ada41": {"ok": True, "models": ["Qwen4-35B-A3B-Basalt"], "context_length": 376832},
            "rig": {"ok": True, "models": ["Qwen4-35B-A3B-UD-IQ4_XS"], "context_length": 263168}}
    d = fed.decide(cfg(), GROUP, prompt_tokens=1_000, max_tokens=64,
                   local_inflight=3, peer_info=info)
    assert d.peer == "ada41"
    assert set(d.eligible_peers) == {"ada41", "rig"}


def test_model_outside_a_group_is_left_alone():
    assert fed.group_for_model(cfg(), "gemma-4-31b-it-qat-ud-q4_k_xl") is None
