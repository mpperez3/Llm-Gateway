"""Panel web de la federación: qué peers hay y qué se ha derivado.

Se sirve desde el gateway (`/federation`) porque llama-swap no puede enseñarlo: la
petición derivada sale hacia el peer y nunca llega al router. La página se refresca
sola contra `/federation/api`, sin dependencias externas.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any

from . import federation as fed
from .federation_status import _iter_events, _since_seconds


def _peers(group: dict[str, Any]) -> list[dict[str, Any]]:
    prefer = group.get("prefer") or []
    out: list[dict[str, Any]] = []
    for peer in group.get("peers") or []:
        if not isinstance(peer, dict):
            continue
        name = str(peer.get("name") or "?")
        url = str(peer.get("url") or "")
        started = time.time()
        # ttl_s=0: sin cache, para que la latencia mostrada sea la del peer de verdad.
        info = fed.probe_peer(url, ttl_s=0.0) if url else {"ok": False, "models": []}
        out.append({
            "name": name,
            "url": url,
            "ok": bool(info.get("ok")),
            "latency_ms": int(round((time.time() - started) * 1000)),
            "context_length": peer.get("context_length") or info.get("context_length"),
            "models": peer.get("models") or [],
            "preferred": name in prefer,
            "error": info.get("error"),
        })
    return out


def _router_load() -> dict[str, int]:
    """Carga viva del guard (:11436): es la que ve el trafico que no pasa por el gateway."""
    try:
        port = int(os.environ.get("LLM_SERVER_ROUTER_PORT") or 11436)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/guard/load", timeout=0.5) as resp:
            data = json.loads(resp.read() or b"{}")
        return {"total": int(data.get("total") or 0), "peak": int(data.get("peak") or 0)}
    except Exception:
        return {"total": 0, "peak": 0}


def build_state(since: str = "2h") -> dict[str, Any]:
    cfg = fed.load_config()
    seconds = _since_seconds(since)
    events = _iter_events(seconds)
    groups = []
    for group in cfg.get("groups") or []:
        groups.append({
            "id": group.get("id"),
            "slots": group.get("slots"),
            "prefer": group.get("prefer") or [],
            "peers": _peers(group),
        })

    routed = [e for e in events if e.get("kind") == "spill_routed"]
    dry = [e for e in events if e.get("kind") == "spill_would_route"]
    rejected = [e for e in events if e.get("kind") == "spill_rejected_by_peer"]
    failed = [e for e in events if e.get("kind") in ("spill_failed", "federation_eval_error")]
    evaluated = [e for e in events if e.get("kind") == "federation_evaluated"]
    reasons: dict[str, int] = {}
    for event in evaluated:
        key = str(event.get("reason"))
        reasons[key] = reasons.get(key, 0) + 1

    def _row(event: dict[str, Any]) -> dict[str, Any]:
        return {
            "ts": event.get("ts"),
            "model": event.get("model"),
            "peer": event.get("peer") or event.get("would_route_to"),
            "prompt_tokens": event.get("prompt_tokens"),
            "cost_s": event.get("spill_cost_s"),
            "wait_s": event.get("local_wait_s"),
            "kind": event.get("kind"),
            "status": event.get("status"),
            "error": (str(event.get("error"))[:120] if event.get("error") else None),
        }

    rows = [_row(e) for e in (routed + dry + failed + rejected)]
    rows.sort(key=lambda r: str(r.get("ts") or ""), reverse=True)
    return {
        "generated_at": time.time(),
        "router_load": _router_load(),
        "since": since,
        "mode": cfg.get("mode") or "off",
        "high_water": cfg.get("high_water_requests"),
        "low_water": cfg.get("low_water_requests"),
        "prompt_cap": cfg.get("max_prompt_tokens_to_spill") or 0,
        "groups": groups,
        "counts": {
            "routed": len(routed),
            "would_route": len(dry),
            "rejected": len(rejected),
            "failed": len(failed),
            "evaluated": len(evaluated),
        },
        "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "events": rows[:60],
    }


_HTML = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>Federacion · LLM Server</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#0f1115;--panel:#171a21;--panel2:#1e222b;--line:#2a2f3a;--txt:#e6e9ef;--dim:#98a2b3;
--ok:#3fb950;--warn:#d29922;--bad:#f85149;--accent:#58a6ff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.45 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:baseline;gap:16px;padding:18px 22px;border-bottom:1px solid var(--line);background:var(--panel)}
h1{font-size:17px;margin:0;font-weight:600;letter-spacing:.2px}
header .meta{color:var(--dim);font-size:12.5px}
main{padding:20px 22px;max-width:1180px;margin:0 auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-bottom:20px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .label{color:var(--dim);font-size:12px;text-transform:uppercase;letter-spacing:.6px}
.card .value{font-size:26px;font-weight:600;margin-top:6px}
.card .sub{color:var(--dim);font-size:12px;margin-top:4px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.8px;color:var(--dim);margin:26px 0 10px;font-weight:600}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
th{color:var(--dim);font-size:11.5px;text-transform:uppercase;letter-spacing:.6px;background:var(--panel2)}
tr:last-child td{border-bottom:none}
td.num{text-align:right}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600}
.b-ok{background:rgba(63,185,80,.15);color:var(--ok)}
.b-bad{background:rgba(248,81,73,.15);color:var(--bad)}
.b-warn{background:rgba(210,153,34,.15);color:var(--warn)}
.b-muted{background:rgba(152,162,179,.12);color:var(--dim)}
.b-accent{background:rgba(88,166,255,.15);color:var(--accent)}
.bars{display:flex;flex-direction:column;gap:8px}
.bar{display:grid;grid-template-columns:210px 1fr 56px;align-items:center;gap:10px;font-size:13px}
.bar .track{background:var(--panel2);border-radius:6px;height:16px;overflow:hidden}
.bar .fill{height:100%;background:linear-gradient(90deg,#1f6feb,#58a6ff)}
.bar .n{text-align:right;color:var(--dim)}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
.dim{color:var(--dim)}
.empty{padding:16px;color:var(--dim);background:var(--panel);border:1px dashed var(--line);border-radius:10px}
footer{padding:14px 22px;color:var(--dim);font-size:12px;border-top:1px solid var(--line)}
</style></head><body>
<header>
  <h1>Federacion</h1>
  <span class="meta" id="meta">cargando...</span>
  <span class="meta" style="margin-left:auto">
    <a href="?since=30m" style="color:var(--accent);text-decoration:none">30m</a> ·
    <a href="?since=2h" style="color:var(--accent);text-decoration:none">2h</a> ·
    <a href="?since=8h" style="color:var(--accent);text-decoration:none">8h</a> ·
    <a href="?since=2d" style="color:var(--accent);text-decoration:none">2d</a>
  </span>
</header>
<main>
  <div class="grid">
    <div class="card"><div class="label">Derivadas</div><div class="value" id="c-routed">-</div><div class="sub" id="c-routed-sub">&nbsp;</div></div>
    <div class="card"><div class="label">Rechazadas por el peer</div><div class="value" id="c-rejected">-</div><div class="sub">503 / 404 / sin respuesta</div></div>
    <div class="card"><div class="label">Fallidas</div><div class="value" id="c-failed">-</div><div class="sub">relay roto o evaluacion</div></div>
    <div class="card"><div class="label">Carga ahora</div><div class="value" id="c-load">-</div><div class="sub" id="c-load-sub">&nbsp;</div></div>
    <div class="card"><div class="label">Evaluaciones</div><div class="value" id="c-evaluated">-</div><div class="sub" id="c-window">&nbsp;</div></div>
  </div>

  <h2>Peers</h2>
  <div id="peers"></div>

  <h2>Por que no se derivo</h2>
  <div class="bars" id="reasons"></div>

  <h2>Actividad</h2>
  <div id="events"></div>
</main>
<footer>llama-swap no puede mostrar esto: la peticion derivada nunca llega al router. Refresco cada 3 s · <span class="mono" id="stamp"></span></footer>
<script>
const fmt = (n) => (n === null || n === undefined) ? '-' : n;
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const when = (ts) => { if(!ts) return '-'; const d = new Date(ts); return isNaN(d) ? ts.slice(11,19) : d.toLocaleTimeString(); };
function badge(txt, cls){ return `<span class="badge ${cls}">${esc(txt)}</span>`; }

function render(s){
  document.getElementById('meta').textContent =
    `modo ${s.mode} · high_water ${s.high_water} / low_water ${s.low_water} · tope de prompt ${s.prompt_cap ? s.prompt_cap : 'desactivado'}`;
  document.getElementById('c-routed').textContent = s.counts.routed;
  document.getElementById('c-routed-sub').textContent = s.counts.would_route ? `${s.counts.would_route} simuladas` : '\\u00a0';
  document.getElementById('c-rejected').textContent = s.counts.rejected;
  document.getElementById('c-failed').textContent = s.counts.failed;
  const load = s.router_load || {total:0, peak:0};
  document.getElementById('c-load').textContent = load.total;
  document.getElementById('c-load-sub').textContent = `pico ${load.peak} · umbral ${s.high_water}`;
  document.getElementById('c-evaluated').textContent = s.counts.evaluated;
  document.getElementById('c-window').textContent = `ventana ${s.since}`;
  document.getElementById('stamp').textContent = new Date(s.generated_at * 1000).toLocaleTimeString();

  let html = '';
  for(const g of s.groups){
    html += `<table><tr><th>peer</th><th>estado</th><th class="num">ctx</th><th>modelos</th><th>prefer</th></tr>`;
    for(const p of g.peers){
      const st = p.ok ? badge('responde', 'b-ok') : badge('sin respuesta', 'b-bad');
      html += `<tr><td>${esc(p.name)}<div class="mono dim">${esc(p.url)}</div></td>
        <td>${st} <span class="dim">${p.ok ? p.latency_ms + ' ms' : esc(p.error || '')}</span></td>
        <td class="num">${fmt(p.context_length)}</td>
        <td class="mono">${(p.models||[]).map(esc).join('<br>') || '<span class="dim">cualquiera</span>'}</td>
        <td>${p.preferred ? badge('si','b-accent') : badge('no','b-muted')}</td></tr>`;
    }
    html += '</table>';
  }
  document.getElementById('peers').innerHTML = html || '<div class="empty">Sin grupos configurados.</div>';

  const reasons = Object.entries(s.reasons || {});
  const max = Math.max(1, ...reasons.map(([,n]) => n));
  document.getElementById('reasons').innerHTML = reasons.length
    ? reasons.map(([k,n]) => `<div class="bar"><span class="mono">${esc(k)}</span>
        <div class="track"><div class="fill" style="width:${Math.round(n/max*100)}%"></div></div>
        <span class="n">${n}</span></div>`).join('')
    : '<div class="empty">Sin evaluaciones en la ventana.</div>';

  const rows = s.events || [];
  document.getElementById('events').innerHTML = rows.length ? `<table>
    <tr><th>hora</th><th>modelo</th><th>peer</th><th class="num">prompt</th><th class="num">coste</th><th class="num">espera local</th><th>resultado</th></tr>
    ${rows.map(r => {
      const res = r.kind === 'spill_routed' ? badge('derivada','b-ok')
        : r.kind === 'spill_would_route' ? badge('simulacion','b-muted')
        : r.kind === 'spill_rejected_by_peer' ? badge('rechazada ' + fmt(r.status),'b-warn')
        : badge('fallida','b-bad');
      const tok = r.prompt_tokens ? Math.round(r.prompt_tokens/1000*10)/10 + 'k' : '-';
      return `<tr><td class="mono">${when(r.ts)}</td><td>${esc(r.model)}</td>
        <td class="mono">${esc(r.peer || '-')}</td>
        <td class="num">${tok}</td>
        <td class="num">${r.cost_s == null ? '-' : (+r.cost_s).toFixed(1) + 's'}</td>
        <td class="num">${r.wait_s == null ? '-' : Math.round(r.wait_s) + 's'}</td>
        <td>${res}${r.error ? ` <span class="dim mono">${esc(r.error)}</span>` : ''}</td></tr>`;
    }).join('')}</table>` : '<div class="empty">Sin actividad de federacion en la ventana.</div>';
}

async function tick(){
  try{
    const r = await fetch('/federation/api' + location.search, {cache:'no-store'});
    render(await r.json());
  }catch(e){
    document.getElementById('meta').textContent = 'sin conexion con el gateway: ' + e;
  }
}
tick(); setInterval(tick, 3000);
</script>
</body></html>
"""


def render_html(since: str = "") -> bytes:
    """La ventana viaja en el propio HTML para que el primer render y el sondeo coincidan."""
    safe = (since or "").strip()
    if safe and not safe.replace(".", "").isalnum():
        safe = ""
    html = _HTML.replace("' + location.search", "' + (location.search || '?since=%s')" % (safe or "2h"))
    return html.encode("utf-8")
