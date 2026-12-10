#!/usr/bin/env python3
"""Añade/actualiza la entrada Qwen4 de Basalt en el catálogo remoto. Idempotente.

Uso: python3 wire_qwen4_catalog.py <ruta-del-.basalt> [--replicas 1]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MODEL_ID = "Qwen4-35B-A3B-Basalt"
CATALOG = Path(os.path.expanduser("~/.local/state/llm-server/catalog.json"))


def build_entry(artifact: Path, replicas: int) -> dict:
    return {
        "model_id": MODEL_ID,
        "repo_id": "local/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-basalt",
        "quant": "GSQ-RCO IQ3_XXS 3.25bpw + Basalt-Ada sm_89",
        "filename": artifact.name,
        "local_path": str(artifact),
        "backend": "ninfer",
        "mmproj_filename": None,
        "mmproj_path": None,
        "load_capabilities": [],
        "aliases": ["qwen4", "qwen4-basalt"],
        "ctx_size": 376832,
        "n_gpu_layers": 999,
        "tensor_split": "1",
        "host": "127.0.0.1",
        "jinja": True,
        "description": (
            "Qwen4-35B-A3B GSQ-RCO IQ3_XXS (reparto por tensor) en Basalt-Ada sm_89. "
            "14,5 GB de pesos, motor 393.216 con KV k8v4, 376.832 publicados "
            "(16.384 reservados al pool de drafts)."
        ),
        "downloaded_at": "2026-12-10T11:00:00+00:00",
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
                "model_id": "qwen4",
                "max_context": 393216,
                "kv": "k8v4",
                "spec": 6,
                "vision": "dynamic",
                "resident_experts": True,
                "thinking_loop_tokens": 96,
                "fit_max_tokens": True,
                "answer_room": "auto",
            },
            "replicas": {"enabled": bool(replicas), "max": replicas, "vram_mib": 16000},
        },
    }


def main(argv: list[str]) -> int:
    if not argv:
        print("uso: wire_qwen4_catalog.py <ruta-del-.basalt> [--replicas N]")
        return 2
    artifact = Path(argv[0]).expanduser()
    replicas = 1
    if "--replicas" in argv:
        replicas = int(argv[argv.index("--replicas") + 1])
    if not artifact.is_file():
        print(f"no existe el artefacto: {artifact}")
        return 2

    catalog = json.loads(CATALOG.read_text())
    entry = build_entry(artifact, replicas)
    out, replaced = [], False
    for m in catalog:
        if m.get("model_id") == MODEL_ID:
            out.append(entry)
            replaced = True
        else:
            out.append(m)
    if not replaced:
        out.append(entry)
    CATALOG.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{'actualizada' if replaced else 'añadida'}: {MODEL_ID} -> {artifact} ({len(out)} modelos)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
