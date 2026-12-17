"""Federación entre gateways: derivar tráfico a un peer cuando el local está saturado.

Sólo se implementa por ahora la parte que **no mueve tráfico**: el cálculo de la decisión y su
registro (`spill_would_route`) en modo `observe`. La derivación real (`on`) queda para cuando
los datos de `observe` digan que merece la pena.

El conflicto con la caché KV se resuelve dentro de la propia regla: el coste de derivar incluye
el prefill en frío del peer, así que un prompt largo nunca cruza el umbral (su re-prefill cuesta
más que la espera) y los que sí lo cruzan son cortos, que no tenían caché que perder.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

# Modos: off (nada), observe (sólo registra), on (deriva de verdad)
MODES = ("off", "observe", "on")

DEFAULTS: dict[str, Any] = {
    "mode": "off",
    "high_water_requests": 2,
    "low_water_requests": 1,
    "max_prompt_tokens_to_spill": 16000,
    "local_prefill_tps": 4500.0,
    "avg_service_s": 30.0,
    "probe_ttl_s": 5.0,
    "probe_timeout_s": 1.5,
    "groups": [],
}

_PROBE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CFG_CACHE: tuple[float, dict[str, Any]] | None = None
# Ventana de carga reciente. El contador de `in_flight` del router se incrementa después de
# este punto, así que en una ráfaga simultánea todas las peticiones verían 0. Contar las
# llegadas de los últimos segundos mide lo mismo que importa aquí: cuánta cola hay.
_RECENT: list[float] = []


def note_arrival(window_s: float = 30.0) -> int:
    """Registra esta llegada y devuelve cuántas hay en la ventana (incluida esta)."""
    now = time.monotonic()
    _RECENT.append(now)
    cutoff = now - max(1.0, window_s)
    while _RECENT and _RECENT[0] < cutoff:
        _RECENT.pop(0)
    return len(_RECENT)


@dataclass
class Decision:
    """Resultado de evaluar una petición. `peer` vacío = se queda en local."""

    peer: str = ""
    reason: str = ""
    prompt_tokens: int = 0
    local_wait_s: float = 0.0
    spill_cost_s: float = 0.0
    eligible_peers: list[str] = field(default_factory=list)

    def as_event(self) -> dict[str, Any]:
        return {
            "would_route_to": self.peer or None,
            "reason": self.reason,
            "prompt_tokens": self.prompt_tokens,
            "local_wait_s": round(self.local_wait_s, 1),
            "spill_cost_s": round(self.spill_cost_s, 2),
            "eligible_peers": self.eligible_peers,
        }


def load_config(args=None, *, ttl_s: float = 10.0) -> dict[str, Any]:
    """Lee `federation` de conf.json; devuelve DEFAULTS si no existe o está roto.

    Cacheado `ttl_s`: esto se consulta en el camino caliente de cada petición y leer el
    conf.json entero por request no es gratis.
    """
    global _CFG_CACHE
    now = time.monotonic()
    if _CFG_CACHE and now - _CFG_CACHE[0] < ttl_s:
        return _CFG_CACHE[1]
    cfg = dict(DEFAULTS)
    try:
        from . import _server_config_payload  # type: ignore

        payload = _server_config_payload(args)
    except Exception:
        try:
            from llamacpp_stack._cli_impl import _load_server_config_payload  # type: ignore

            payload = _load_server_config_payload(args)
        except Exception:
            return cfg
    fed = payload.get("federation") if isinstance(payload, dict) else None
    if isinstance(fed, dict):
        cfg.update({k: v for k, v in fed.items() if v is not None})
    if cfg.get("mode") not in MODES:
        cfg["mode"] = "off"
    _CFG_CACHE = (now, cfg)
    return cfg


def estimate_prompt_tokens(payload: dict[str, Any]) -> int:
    """Estimación barata (~4 caracteres por token) sin tokenizar: aquí sólo decide un umbral."""
    total = 0
    for msg in payload.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
    total += len(str(payload.get("prompt") or ""))
    return total // 4


def group_for_model(cfg: dict[str, Any], model_name: str) -> dict[str, Any] | None:
    for group in cfg.get("groups") or []:
        if not isinstance(group, dict):
            continue
        if model_name in (group.get("models") or []):
            return group
    return None


def probe_peer(url: str, *, timeout_s: float = 1.5, ttl_s: float = 5.0) -> dict[str, Any]:
    """Sondeo barato: /v1/models del peer, cacheado. Nunca lanza."""
    key = url.rstrip("/")
    now = time.monotonic()
    cached = _PROBE_CACHE.get(key)
    if cached and now - cached[0] < ttl_s:
        return cached[1]

    info: dict[str, Any] = {"ok": False, "context_length": None, "models": [], "loaded": []}
    try:
        req = urllib.request.Request(f"{key}/v1/models")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read())
        models = data.get("data") or []
        info["ok"] = True
        info["models"] = [m.get("id") for m in models if isinstance(m, dict)]
        loaded = []
        for m in models:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            st = m.get("status")
            val = str(st.get("value") if isinstance(st, dict) else (st or "")).strip().lower()
            if val == "loaded":
                loaded.append(str(m["id"]))
        info["loaded"] = loaded
        ctxs = [m.get("context_length") for m in models if isinstance(m, dict) and m.get("context_length")]
        info["context_length"] = max(ctxs) if ctxs else None
    except Exception:
        pass
    _PROBE_CACHE[key] = (now, info)
    return info


def decide(
    cfg: dict[str, Any],
    group: dict[str, Any],
    *,
    model_name: str = "",
    prompt_tokens: int,
    max_tokens: int,
    local_inflight: int,
    peer_info: dict[str, dict[str, Any]] | None = None,
) -> Decision:
    """Decide si esta petición se derivaría, sin derivarla.

    Las reglas, en orden: saturación con histéresis, coste de prefill en frío, y ventana de
    contexto del peer. Un peer que no conoce el modelo o no publica contexto suficiente no es
    candidato: derivar ahí sería un 400 disfrazado de balanceo.
    """
    d = Decision(prompt_tokens=prompt_tokens)
    high = int(cfg.get("high_water_requests", 2) or 2)
    low = int(cfg.get("low_water_requests", 1) or 1)
    if local_inflight < low:
        d.reason = "not_overloaded"
        return d
    if local_inflight < high:
        d.reason = "below_high_water"
        return d

    needed = int(prompt_tokens) + int(max_tokens or 0)
    # 0 = sin tope: el límite real es el contexto del peer (se comprueba abajo, por peer).
    # Un tope fijo de tokens rechazaba el tráfico real de agentes (15-18k de prompt por turno)
    # mientras la cola local esperaba minutos — 945 de 1.483 decisiones morían aquí.
    spill_limit = int(cfg.get("max_prompt_tokens_to_spill", 0) or 0)
    prefill_tps = float(cfg.get("peer_prefill_tps", 0) or 0) or float(
        cfg.get("local_prefill_tps", 4500.0) or 4500.0)
    # Cambiar de nodo no es gratis: si el peer tiene el modelo frío se come la carga entera.
    switch_penalty = float(cfg.get("peer_switch_penalty_s", 15.0) or 0.0)
    avg_service = float(cfg.get("avg_service_s", 30.0) or 30.0)
    slots = max(1, int(group.get("slots", 1) or 1))
    d.local_wait_s = max(0.0, (local_inflight - slots + 1)) * avg_service

    if spill_limit > 0 and prompt_tokens > spill_limit:
        d.reason = "prompt_too_long_to_repfill"
        return d

    prefer = [p for p in (group.get("prefer") or []) if isinstance(p, str)]
    peers = {p.get("name"): p for p in (group.get("peers") or []) if isinstance(p, dict)}
    order = prefer or list(peers)
    best: tuple[float, str] | None = None
    for name in order:
        peer = peers.get(name)
        if not peer:
            continue
        info = (peer_info or {}).get(name) or {}
        if peer_info is not None and not info.get("ok"):
            continue
        ctx = peer.get("context_length") or info.get("context_length") or 0
        if ctx and needed > int(ctx):
            continue
        # El peer sólo sirve el modelo si es el mismo que pide el cliente. Comparar con lo
        # que publica el peer no sirve: cualquier modelo suyo pasaría el filtro y una petición
        # de Basalt acabaría en un nodo con otra cuantía y otro motor.
        models = peer.get("models") or []
        if models and model_name and model_name not in models:
            continue
        if models and info.get("models") and not set(models) & set(info["models"]):
            continue
        d.eligible_peers.append(name)
        cost = (prompt_tokens / prefill_tps if prefill_tps else float("inf")) + switch_penalty
        if best is None or cost < best[0]:
            best = (cost, name)

    if best is None:
        d.reason = "no_eligible_peer"
        return d
    d.spill_cost_s = best[0]
    if d.local_wait_s <= d.spill_cost_s:
        d.reason = "spill_cost_exceeds_wait"
        return d
    d.peer = best[1]
    d.reason = "would_spill"
    return d


def peer_url(group: dict[str, Any], name: str) -> str:
    for p in group.get("peers") or []:
        if isinstance(p, dict) and p.get("name") == name:
            return str(p.get("url") or "")
    return ""


def forward_chat(peer_url_base: str, payload: dict[str, Any], *, timeout: tuple[float, float] = (10.0, 600.0)):
    """POST al peer, en streaming si la petición lo es. Devuelve la respuesta de `requests`.

    Sin reintentos a propósito: si el peer falla, el llamador cae al camino local, que es el
    comportamiento correcto — reintentar aquí duplicaría la generación.
    """
    import requests

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return requests.post(
        f"{peer_url_base.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        stream=bool(payload.get("stream")),
        timeout=timeout,
    )


def evaluate_request(
    cfg: dict[str, Any],
    model_name: str,
    payload: dict[str, Any],
    *,
    local_inflight: int,
    probe: bool = True,
) -> Decision | None:
    """Punto de entrada del gateway. Devuelve None si el modelo no está en ningún grupo."""
    group = group_for_model(cfg, model_name)
    if group is None:
        return None
    peer_info: dict[str, dict[str, Any]] | None = None
    if probe:
        probed: dict[str, dict[str, Any]] = {}
        for peer in group.get("peers") or []:
            if isinstance(peer, dict) and peer.get("name") and peer.get("url"):
                probed[str(peer["name"])] = probe_peer(
                    str(peer["url"]),
                    timeout_s=float(cfg.get("probe_timeout_s", 1.5) or 1.5),
                    ttl_s=float(cfg.get("probe_ttl_s", 5.0) or 5.0),
                )
        peer_info = probed
    # La carga efectiva es la mayor entre el contador del router y las llegadas recientes:
    # en una ráfaga el contador aún no ha subido cuando se decide.
    load = max(int(local_inflight), note_arrival(float(cfg.get("avg_service_s", 30.0) or 30.0)) - 1)
    return decide(
        cfg,
        group,
        model_name=model_name,
        prompt_tokens=estimate_prompt_tokens(payload),
        max_tokens=int(payload.get("max_tokens") or 0),
        local_inflight=load,
        peer_info=peer_info,
    )


def failover_decision(
    cfg: dict[str, Any],
    model_name: str,
    payload: dict[str, Any],
    *,
    probe: bool = True,
) -> Decision | None:
    """Derivación por salud: el nodo local no tiene el modelo cargado (frío o recargando) y hay
    un peer que YA lo tiene cargado. No mira la carga local ni el tope de prompt: busca quién
    puede responder ahora mismo, para no hacer esperar al cliente la carga local ni un 503."""
    group = group_for_model(cfg, model_name)
    if group is None:
        return None
    peer_info: dict[str, dict[str, Any]] | None = None
    if probe:
        probed: dict[str, dict[str, Any]] = {}
        for peer in group.get("peers") or []:
            if isinstance(peer, dict) and peer.get("name") and peer.get("url"):
                probed[str(peer["name"])] = probe_peer(
                    str(peer["url"]),
                    timeout_s=float(cfg.get("probe_timeout_s", 1.5) or 1.5),
                    ttl_s=float(cfg.get("probe_ttl_s", 5.0) or 5.0),
                )
        peer_info = probed
    prompt_tokens = estimate_prompt_tokens(payload)
    max_tokens = int(payload.get("max_tokens") or 0)
    needed = prompt_tokens + max_tokens
    d = Decision(prompt_tokens=prompt_tokens)
    prefer = [p for p in (group.get("prefer") or []) if isinstance(p, str)]
    peers = {p.get("name"): p for p in (group.get("peers") or []) if isinstance(p, dict)}
    order = list(prefer) + [n for n in peers if n not in prefer]
    for name in order:
        peer = peers.get(name)
        if not peer:
            continue
        info = (peer_info or {}).get(name) or {}
        if not info.get("ok"):
            continue
        ctx = peer.get("context_length") or info.get("context_length") or 0
        if ctx and needed > int(ctx):
            continue
        models = peer.get("models") or []
        if models and model_name and model_name not in models:
            continue
        if models and info.get("models") and not set(models) & set(info["models"]):
            continue
        loaded = info.get("loaded") or []
        if model_name not in loaded:
            continue    # peer frío: derivar ahí es cambiar una espera por otra (o peor)
        d.eligible_peers.append(name)
        d.peer = name
        break
    d.reason = "local_not_loaded" if d.peer else "no_warm_peer"
    return d
