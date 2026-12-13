"""`llm-server federation`: qué peers hay, si responden y qué se ha derivado.

llama-swap no puede enseñarlo: la decisión de derivar es del gateway (:11435) y una
petición derivada **nunca llega** al router, así que su página de Activity sólo ve sus
propios procesos. Aquí se lee la misma fuente que usa el gateway (conf + api-requests.log).
"""

from __future__ import annotations

import glob
import json
import os
import re
import time
from datetime import datetime
from typing import Any

from . import federation as fed

_EVENT_KEYS = ("spill_routed", "spill_would_route", "spill_rejected_by_peer", "spill_failed",
               "federation_evaluated", "federation_eval_error")

_DEFAULT_SINCE = "2h"


def _state_dir() -> str:
    env = os.environ.get("LLM_SERVER_STATE_DIR")
    if env:
        return env
    home = os.path.expanduser("~")
    if os.geteuid() == 0:
        return "/var/lib/llm-server"
    return os.path.join(home, ".local", "state", "llm-server")


def _since_seconds(text: str) -> float:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", text or "")
    if not m:
        return 7200.0
    value, unit = float(m.group(1)), (m.group(2) or "s")
    return value * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]


def _iter_events(seconds: float) -> list[dict[str, Any]]:
    cutoff = time.time() - seconds
    # Los .partN se llaman igual y rotan cada pocos minutos: se recorren del mas reciente al
    # mas antiguo y se corta en el primero que ya queda fuera de la ventana. Cortar por numero
    # de ficheros dejaba fuera las derivaciones de hace unas horas.
    paths = sorted(
        (p for p in glob.glob(os.path.join(_state_dir(), "api-requests.log*")) if not os.path.islink(p)),
        key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0,
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for path in paths:
        try:
            if os.path.getmtime(path) < cutoff:
                break
            with open(path, errors="replace") as fh:
                for line in fh:
                    if "spill_" not in line and "federation_" not in line:
                        continue
                    try:
                        event = json.loads(line)
                    except Exception:
                        continue
                    kind = event.get("kind")
                    if kind not in _EVENT_KEYS:
                        continue
                    ts = event.get("ts") or ""
                    try:
                        when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    except Exception:
                        continue
                    if when.timestamp() >= cutoff:
                        out.append(event)
        except OSError:
            continue
    out.sort(key=lambda e: e.get("ts") or "")
    return out


def _fmt_when(ts: Any) -> str:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%d %H:%M:%S")
    except Exception:
        return str(ts or "")[11:19]


def _status(cfg: dict[str, Any]) -> list[str]:
    mode = cfg.get("mode") or "off"
    groups = cfg.get("groups") or []
    lines = [f"Federacion: {mode} · high_water {cfg.get('high_water_requests')} / "
             f"low_water {cfg.get('low_water_requests')} · "
             f"sin_tope_prompt {'si' if not cfg.get('max_prompt_tokens_to_spill') else cfg.get('max_prompt_tokens_to_spill')}"]
    if mode != "on":
        lines.append("  (modo distinto de 'on': el gateway solo registra, no deriva)")
    for group in groups:
        prefer = group.get("prefer") or []
        lines.append("")
        lines.append(f"Grupo {group.get('id')} · slots {group.get('slots')} · prefer: {', '.join(prefer) or '(ninguno)'}")
        header = f"  {'peer':8s} {'estado':11s} {'ctx':>9s}  modelos"
        lines.append(header)
        for peer in group.get("peers") or []:
            if not isinstance(peer, dict):
                continue
            name = str(peer.get("name") or "?")
            url = str(peer.get("url") or "")
            info = fed.probe_peer(url) if url else {"ok": False, "models": [], "error": "sin url"}
            if info.get("ok"):
                estado, local = "responde", ""
                if name not in prefer:
                    local = " (fuera de prefer)"
            else:
                estado, local = "sin respuesta", ""
            ctx = peer.get("context_length") or info.get("context_length") or "?"
            models = ", ".join(peer.get("models") or []) or "(cualquiera)"
            lines.append(f"  {name:8s} {estado:11s} {str(ctx):>9s}  {models}{local}")
    return lines


def _recent(events: list[dict[str, Any]], since: str, limit: int = 8) -> list[str]:
    routed = [e for e in events if e.get("kind") in ("spill_routed", "spill_would_route")]
    rejected = [e for e in events if e.get("kind") == "spill_rejected_by_peer"]
    failed = [e for e in events if e.get("kind") in ("spill_failed", "federation_eval_error")]
    evaluated = [e for e in events if e.get("kind") == "federation_evaluated"]
    reasons: dict[str, int] = {}
    for e in evaluated:
        reasons[str(e.get("reason"))] = reasons.get(str(e.get("reason")), 0) + 1

    lines = ["", f"Ultimas {since}:"]
    lines.append(f"  derivadas {len(routed)} · rechazadas por el peer {len(rejected)} · "
                 f"fallidas {len(failed)} · evaluaciones {len(evaluated)}")
    if reasons:
        resumen = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]))
        lines.append(f"  motivos: {resumen}")
    if routed:
        lines.append("")
        lines.append("  derivadas (ultimas):")
        for e in routed[-limit:]:
            tok = e.get("prompt_tokens")
            tok_txt = f"{int(tok)/1000:.1f}k tok" if isinstance(tok, (int, float)) else "? tok"
            cost = e.get("spill_cost_s")
            wait = e.get("local_wait_s")
            extra = ""
            if isinstance(cost, (int, float)) and isinstance(wait, (int, float)):
                extra = f" · coste {cost:.1f}s vs espera {wait:.0f}s"
            peer = e.get("peer") or e.get("would_route_to") or "?"
            dry = " (simulacion)" if e.get("kind") == "spill_would_route" else ""
            lines.append(f"    {_fmt_when(e.get('ts'))}  {e.get('model')} -> {peer}  {tok_txt}{extra}{dry}")
    if failed:
        lines.append("")
        lines.append("  fallos (ultimos):")
        for e in failed[-3:]:
            detail = e.get("error") or e.get("reason") or ""
            lines.append(f"    {_fmt_when(e.get('ts'))}  {e.get('peer')}  {str(detail)[:90]}")
    if rejected:
        codes: dict[str, int] = {}
        for e in rejected:
            codes[str(e.get("status"))] = codes.get(str(e.get("status")), 0) + 1
        lines.append("  rechazos por status: " + ", ".join(f"{k} x{v}" for k, v in sorted(codes.items())))
    return lines


def show_federation(args: Any) -> int:
    cfg = fed.load_config()
    since = str(getattr(args, "since", None) or _DEFAULT_SINCE)
    seconds = _since_seconds(since)
    action = str(getattr(args, "action", None) or "status").lower()
    lines: list[str] = []
    if action in ("status", "all"):
        lines.extend(_status(cfg))
    if action in ("log", "all", "status"):
        events = _iter_events(seconds)
        lines.extend(_recent(events, since))
    print("\n".join(lines))
    if action == "status":
        print("\nPara el detalle: llm-server federation log --since 6h")
    return 0
