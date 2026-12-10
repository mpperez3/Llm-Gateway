#!/usr/bin/env python3
"""Sonda de contexto largo: manda un prompt grande y lee el bloque timings.

Uso: longctx_probe.py <modelo> [tokens_aprox] [http://host:puerto]
"""
import json
import sys
import time
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen4-35B-A3B-UD-IQ4_XS__gpu0"
TARGET = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
HOST = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:11436"

# ~4 caracteres por token en este relleno
chunk = "Ficha tecnica de rendimiento: el contexto debe ser maximo y medido. "
reps = max(1, TARGET * 4 // len(chunk))
prompt = f"nonce-{time.time()}\n" + chunk * reps + "\n\nResume el texto en una sola linea."

body = {
    "model": MODEL,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 48,
    "stream": False,
}
req = urllib.request.Request(
    f"{HOST}/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.time()
with urllib.request.urlopen(req, timeout=1800) as resp:
    data = json.loads(resp.read())

usage = data.get("usage") or {}
tim = data.get("timings") or {}
print(
    "prompt={} out={} finish={} prefill={} t/s decode={} t/s total={}s".format(
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
        data["choices"][0].get("finish_reason"),
        round(tim.get("prompt_per_second") or 0),
        round(tim.get("predicted_per_second") or 0),
        round(time.time() - t0, 1),
    )
)
