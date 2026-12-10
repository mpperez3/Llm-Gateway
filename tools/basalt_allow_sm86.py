#!/usr/bin/env python3
"""Permite compilar Basalt para sm_86 (RTX 3090) en el rig.

Basalt-Ada sólo admite 89/120/121 por una guarda explícita en cmake/target_arch.cmake.
Esta edición abre 86 en la copia local del rig para intentar el build; el original queda
como target_arch.cmake.orig. No toca upstream.
"""
import re
import sys
from pathlib import Path

p = Path.home() / "basalt-src" / "cmake" / "target_arch.cmake"
orig = p.with_suffix(".cmake.orig")
if not orig.exists():
    orig.write_text(p.read_text())

text = orig.read_text()
new, n = re.subn(r'\(89\|120\|121\)', '(86|89|120|121)', text)
if n == 0:
    print("no encontré la guarda de arquitecturas; revisar a mano")
    sys.exit(1)
p.write_text(new)
print(f"guarda abierta a 86 en {n} sitios")
for line in new.splitlines():
    if "MATCHES" in line and "86" in line:
        print(" ", line.strip()[:120])
