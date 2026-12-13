#!/usr/bin/env python3
"""Ventana de eventos del gateway: volumen por minuto y errores, desde los .partN."""
import collections
import glob
import json
import re
import sys

START = sys.argv[1] if len(sys.argv) > 1 else "09:"
END = sys.argv[2] if len(sys.argv) > 2 else "10:1"

per_min = collections.Counter()
errs = collections.Counter()
models = collections.Counter()

for f in sorted(glob.glob("api-requests.log.2026-12-11.part*")):
    with open(f, errors="replace") as fh:
        for line in fh:
            if '"ts": "2026-12-11T' not in line or '"kind"' not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            ts = d.get("ts", "")
            hhmm = ts[11:16]
            if not (START <= hhmm < END):
                continue
            per_min[hhmm] += 1
            k = d.get("kind", "")
            models[(hhmm, d.get("model"))] += 0
            if any(x in k for x in ("error", "interrupted", "failed", "rejected", "unsupported")):
                errs[(hhmm, k)] += 1

print(f"eventos por minuto ({START}-{END} UTC):")
for m in sorted(per_min):
    print(f"  {m}  {per_min[m]:6d}  {'#' * min(50, per_min[m] // 20)}")
print(f"\ntotal minutos con actividad: {len(per_min)}")
print("\nerrores:")
for (m, k), n in sorted(errs.items())[:25]:
    print(f"  {m}  {k}  x{n}")
