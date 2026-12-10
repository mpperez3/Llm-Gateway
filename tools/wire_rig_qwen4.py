#!/usr/bin/env python3
"""Añade/actualiza Qwen4 (NInfer) en el catálogo del rig. Idempotente.

Uso: wire_rig_qwen4.py <ruta.ninfer> [--ctx 131072] [--kv-tokens 65536] [--kv int8]

El rig (sing-gpus-1) sirve NInfer nativo sobre RTX 3090 (sm_86): los pesos del pack IQ4_XS
son 20,2 GiB en una tarjeta de 24 GiB, así que la ventana se anuncia corta y el resto del
KV vive en RAM del host (--kv-device-tokens), que es el patrón ya probado con el 27B.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MODEL_ID = "Qwen4-35B-A3B-UD-IQ4_XS"
CATALOG = Path(os.path.expanduser("~/.local/state/llm-server/catalog.json"))


def entry(artifact: Path, ctx: int, kv_tokens: int, kv: str) -> dict:
    return {
        "model_id": MODEL_ID,
        "repo_id": "local/Qwen4-35B-A3B-UD-IQ4_XS-ninfer",
        "quant": "UD-IQ4_XS 4.25bpw (NInfer v3, build sm86)",
        "filename": artifact.name,
        "local_path": str(artifact),
        "backend": "ninfer",
        "mmproj_filename": None,
        "mmproj_path": None,
        "load_capabilities": [],
        "aliases": ["qwen4"],
        "ctx_size": ctx,
        "n_gpu_layers": 999,
        "tensor_split": "1",
        "host": "127.0.0.1",
        "jinja": True,
        "description": (
            "Qwen4-35B-A3B UD-IQ4_XS en NInfer nativo sobre RTX 3090 (sm_86). "
            f"ctx {ctx} con KV {kv} y {kv_tokens} tokens residentes en tarjeta; "
            "el resto del KV se respalda en RAM del host."
        ),
        "downloaded_at": "2026-12-10T13:00:00+00:00",
        "speculative": False,
        "spec_variant_of": None,
        "spec_meta": {},
        "auto_ctx_failed": False,
        "auto_ctx_error": "",
        "ctx_probe_read_s": None,
        "ctx_probe_tokens_s": None,
        "ctx_probe_totals_s": None,
        "ctx_probe_latency_ms": None,
        "ctx_probe_speed_tps": None,
        "ctx_probe_kv_gb": None,
        "ctx_probe_prompt_tokens": None,
        "server_overrides": {
            "ninfer": {
                "gpu": 0,
                "model_id": "qwen4",
                "max_context": ctx,
                "kv_dtype": kv,
                "max_concurrency": 1,
                "max_pending_requests": 2,
                "pending_timeout_ms": 600000,
                "prefill_chunk": 2048,
                "device_state_slots": 1,
                "gdn_state_fp16": True,
                "ngram_table": str(Path(artifact).with_name(artifact.name.replace("UD-IQ4_XS-ninfer-v3.ninfer", "ngram-table-IQ4_NL-ninfer-v3.ninfer"))),
                "ngram_residency": "ram",
            },
            "replicas": 0,
        },
    }


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    artifact = Path(argv[0]).expanduser()
    ctx, kv_tokens, kv = 263168, 16384, "k8v4"
    if "--ctx" in argv:
        ctx = int(argv[argv.index("--ctx") + 1])
    if "--kv-tokens" in argv:
        kv_tokens = int(argv[argv.index("--kv-tokens") + 1])
    if "--kv" in argv:
        kv = argv[argv.index("--kv") + 1]
    if not artifact.is_file():
        print(f"no existe el artefacto: {artifact}")
        return 2

    catalog = json.loads(CATALOG.read_text())
    new = entry(artifact, ctx, kv_tokens, kv)
    out, replaced = [], False
    for m in catalog:
        if m.get("model_id") == MODEL_ID:
            out.append(new)
            replaced = True
        else:
            out.append(m)
    if not replaced:
        out.append(new)
    CATALOG.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{'actualizada' if replaced else 'añadida'}: {MODEL_ID} ctx={ctx} kv={kv} kv_device_tokens={kv_tokens} "
          f"({len(out)} modelos)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
