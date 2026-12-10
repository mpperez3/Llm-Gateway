#!/usr/bin/env python3
"""Mide el modelo en el host remoto con el bloque `timings` del motor.

Caché fría forzada con un nonce distinto por petición: TTFT y deltas SSE no sirven
como métrica (dan cifras infladas cuando el prefijo está cacheado).
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

MODEL = os.environ.get("BENCH_MODEL", "Qwen4-35B-A3B-Basalt")
HOST = os.environ.get("BENCH_HOST", "http://127.0.0.1:11435")


def _key() -> str:
    try:
        conf = json.load(open(os.path.expanduser("~/.config/llm-server/conf.json")))
    except Exception:
        return ""
    return (conf.get("api_auth") or {}).get("api_key") or ""


def call(prompt: str, mt: int, label: str) -> dict | None:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": mt,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    key = _key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{HOST}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  [{label}] HTTP {e.code}: {e.read()[:200].decode(errors='replace')}")
        return None
    dt = time.time() - t0
    usage = d.get("usage") or {}
    tim = d.get("timings") or {}
    pre = round(tim.get("prompt_per_second") or 0)
    dec = round(tim.get("predicted_per_second") or 0)
    print(
        f"  [{label}] {dt:.1f}s prompt={usage.get('prompt_tokens')} out={usage.get('completion_tokens')} "
        f"finish={d['choices'][0].get('finish_reason')} prefill={pre} t/s decode={dec} t/s"
    )
    return {"dt": dt, "usage": usage, "timings": tim, "prefill": pre, "decode": dec}


def main() -> int:
    nonce = str(time.time())
    print(f"== {MODEL} en {HOST} ==")
    print("1. carga en frío")
    call(f"nonce-carga-{nonce}\n\nDi OK.", 8, "carga")
    print("2. prompt ~2k, 128 tokens nuevos")
    txt = "La memoria del proyecto dice que el gateway espera la carga en vez de rechazar. " * 160
    call(f"nonce-a-{nonce}\n{txt}\n\nResume en una sola línea.", 128, "2k")
    print("3. prompt ~30k, 64 tokens nuevos")
    big = "Ficha de rendimiento: prefill y decode se miden con el bloque timings. " * 3000
    call(f"nonce-b-{nonce}\n{big}\n\n¿De qué habla el texto? Una línea.", 64, "30k")
    return 0


if __name__ == "__main__":
    sys.exit(main())
