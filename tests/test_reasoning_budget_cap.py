"""El presupuesto de razonamiento `half_context` necesita techo.

Sobre una ventana de 376k, la mitad son ~188k tokens de pensamiento: si el modelo entra en
bucle, nadie lo corta hasta que el cliente abandona el stream (que es lo que pasó). El techo
`reasoning_budget_max_tokens` acota esa cuerda.
"""
from __future__ import annotations

from llamacpp_stack import _cli_impl as impl
from llamacpp_stack.cli import server_commands as sc


def _model():
    return impl.ManagedModel(
        model_id="Qwen4-35B-A3B-Basalt",
        repo_id="local/x",
        quant="q",
        filename="a.basalt",
        local_path="/tmp/a.basalt",
        ctx_size=376832,
        load_capabilities=[],
    )


def _defaults() -> dict:
    return {"reasoning_budget": "half_context", "reasoning": "on"}


def test_cap_limits_half_context(monkeypatch):
    monkeypatch.setattr(sc, "_reasoning_budget_max_tokens", lambda: 4096)
    budget, reason = sc.resolve_request_reasoning_budget(
        {"max_tokens": 300_000, "messages": [{"role": "user", "content": "hola"}]},
        _model(),
        server_defaults=_defaults(),
    )
    assert budget == 4096, f"el techo no se aplicó: {budget} ({reason})"


def test_without_generation_limit_the_cap_still_applies(monkeypatch):
    """Sin `predict` ni `max_tokens` el presupuesto era literalmente medio contexto."""
    monkeypatch.setattr(sc, "_reasoning_budget_max_tokens", lambda: 8192)
    budget, reason = sc.resolve_request_reasoning_budget(
        {"messages": [{"role": "user", "content": "hola"}]},
        _model(),
        server_defaults=_defaults(),
    )
    assert budget == 8192, f"esperaba el techo, llegó {budget} ({reason})"


def test_cap_zero_restores_previous_behaviour(monkeypatch):
    monkeypatch.setattr(sc, "_reasoning_budget_max_tokens", lambda: 0)
    budget, reason = sc.resolve_request_reasoning_budget(
        {"messages": [{"role": "user", "content": "hola"}]},
        _model(),
        server_defaults=_defaults(),
    )
    assert budget == 376832 // 2, f"con techo 0 debe volver a mitad de contexto, llegó {budget}"
