"""Derivación por salud (failover): el nodo local no tiene el modelo cargado y un peer sí.

Propiedad: con el modelo local frío/cargando, la petición se deriva al peer que lo tiene
cargado (status loaded en su /v1/models); un peer frío no se elige; el modelo fuera de grupo
no se toca; y `decide()` (por carga) no cambia de comportamiento.
"""
from __future__ import annotations

import io
import json

from llamacpp_stack.cli import federation as fed


def _models(*pairs):
    return {"data": [{"id": i, "status": {"value": s}, "context_length": 1048576 if i == "Qwen4-35B-A3B-Basalt" else None}
                     for i, s in pairs]}


class _Resp:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


GROUP = {
    "id": "qwen4-tier",
    "models": ["Qwen4-35B-A3B-Basalt"],
    "slots": 4,
    "prefer": ["rig", "ada41"],
    "peers": [
        {"name": "rig", "url": "http://rig.t", "context_length": 1032192, "models": ["Qwen4-35B-A3B-Basalt"]},
        {"name": "ada41", "url": "http://ada.t", "context_length": 1032192, "models": ["Qwen4-35B-A3B-Basalt"]},
    ],
}
CFG = {"mode": "on", "probe_ttl_s": 0.0, "probe_timeout_s": 0.5, "groups": [GROUP]}
PAYLOAD = {"messages": [{"role": "user", "content": "hola"}], "max_tokens": 16}


def _fake_urlopen(monkeypatch):
    def fake(req, timeout=0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "rig.t" in url:
            # rig: modelo cargado
            return _Resp(_models(("Qwen4-35B-A3B-Basalt", "loaded"), ("Qwen3.8-27B-EXL3", "unloaded")))
        if "ada.t" in url:
            # ada41: modelo sin cargar
            return _Resp(_models(("Qwen4-35B-A3B-Basalt", "unloaded")))
        raise OSError("no peer")
    monkeypatch.setattr(fed.urllib.request, "urlopen", fake)


def test_probe_peer_collects_loaded(monkeypatch):
    fed._PROBE_CACHE.clear()
    _fake_urlopen(monkeypatch)
    info = fed.probe_peer("http://rig.t")
    assert info["ok"] is True
    assert "Qwen4-35B-A3B-Basalt" in info["loaded"]
    assert info["context_length"] == 1048576


def test_failover_picks_warm_peer_and_skips_cold(monkeypatch):
    fed._PROBE_CACHE.clear()
    _fake_urlopen(monkeypatch)
    d = fed.failover_decision(CFG, "Qwen4-35B-A3B-Basalt", PAYLOAD)
    assert d is not None and d.peer == "rig"
    assert d.reason == "local_not_loaded"
    assert d.eligible_peers == ["rig"]


def test_failover_none_when_no_peer_warm(monkeypatch):
    fed._PROBE_CACHE.clear()

    def fake(req, timeout=0):
        return _Resp(_models(("Qwen4-35B-A3B-Basalt", "unloaded")))
    monkeypatch.setattr(fed.urllib.request, "urlopen", fake)
    d = fed.failover_decision(CFG, "Qwen4-35B-A3B-Basalt", PAYLOAD)
    assert d is not None and d.peer == ""
    assert d.reason == "no_warm_peer"


def test_failover_ignores_model_outside_group(monkeypatch):
    fed._PROBE_CACHE.clear()
    _fake_urlopen(monkeypatch)
    assert fed.failover_decision(CFG, "otro-modelo", PAYLOAD) is None


def test_failover_respects_context(monkeypatch):
    fed._PROBE_CACHE.clear()
    _fake_urlopen(monkeypatch)
    big = {"messages": [{"role": "user", "content": "x" * (4 * 1048576)}], "max_tokens": 16}
    d = fed.failover_decision(CFG, "Qwen4-35B-A3B-Basalt", big)
    assert d is not None and d.peer == ""
