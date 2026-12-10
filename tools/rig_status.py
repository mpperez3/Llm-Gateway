#!/usr/bin/env python3
"""Estado del rig: binarios, catálogo y conf. Solo lectura."""
import json
import os
import subprocess
from pathlib import Path

HOME = Path.home()
OPT = HOME / ".local" / "opt" / "llm-server"


def find_bin(name: str) -> str | None:
    hits = list(OPT.glob(f"**/{name}"))
    hits = [h for h in hits if h.is_file() and os.access(h, os.X_OK)]
    hits.sort(key=lambda p: len(p.parts))
    return str(hits[0]) if hits else None


print("== binarios ==")
for n in ("llama-server", "llama-swap", "llm-server"):
    print(f"  {n}: {find_bin(n)}")

cat_p = HOME / ".local" / "state" / "llm-server" / "catalog.json"
conf_p = HOME / ".config" / "llm-server" / "conf.json"
print("\n== catalogo ==")
cat = json.loads(cat_p.read_text())
print(f"  {len(cat)} modelos")
for m in cat[:4]:
    lp = m.get("local_path") or ""
    print(f"  - {m.get('model_id')} | {m.get('backend')} | ctx={m.get('ctx_size')} | {lp}")

print("\n== conf ==")
conf = json.loads(conf_p.read_text())
for k in ("models_dir", "idle_ttl", "api_ctx_factor", "replicas"):
    print(f"  {k}: {conf.get(k)}")
print(f"  swap_port: {conf.get('swap_port')} public_port: {conf.get('public_port')}")

print("\n== servicios ==")
for unit in ("llm-server-manager", "llm-server-router"):
    r = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True)
    print(f"  {unit}: {r.stdout.strip()}")
