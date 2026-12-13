#!/usr/bin/env python3
"""¿Qué estaba repitiendo el modelo cuando entró en bucle? Analiza un stream dump SSE."""
import collections
import json
import sys
from pathlib import Path


def deltas(path: Path):
    content, reasoning, tools = [], [], []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if not body or body == "[DONE]":
            continue
        try:
            d = json.loads(body)
        except Exception:
            continue
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
            for key in ("reasoning_content", "reasoning"):
                if isinstance(delta.get(key), str):
                    reasoning.append(delta[key])
            for tc in delta.get("tool_calls") or []:
                fn = (tc.get("function") or {})
                tools.append(f"{fn.get('name','')}{fn.get('arguments','')}")
    return "".join(content), "".join(reasoning), "".join(tools)


def repeated_unit(text: str, min_len: int = 40) -> tuple[str, int]:
    """Unidad contigua más larga que se repite y cuántas veces."""
    best, best_n = "", 1
    n = len(text)
    for length in range(min_len, min(n // 2, 4000)):
        unit = text[:length]
        if not unit.strip():
            continue
        count = text.count(unit)
        if count >= 2 and length * count > len(best) * best_n:
            best, best_n = unit, count
    if not best:
        return "", 1
    return best, best_n


for arg in sys.argv[1:]:
    p = Path(arg)
    content, reasoning, tools = deltas(p)
    total = len(content) + len(reasoning) + len(tools)
    print(f"\n=== {p.name}  (content {len(content)} · reasoning {len(reasoning)} · tools {len(tools)} chars)")
    for label, text in (("REASONING", reasoning), ("CONTENT", content), ("TOOLS", tools)):
        if len(text) < 200:
            continue
        unit, times = repeated_unit(text)
        head = (unit[:160].replace("\n", " ⏎ ") if unit else text[:160].replace("\n", " ⏎ "))
        print(f"  {label}: unidad repetida x{times} ({len(unit)} chars): {head}")
        counter = collections.Counter(text[i:i + 60] for i in range(0, max(1, len(text) - 60), 60))
        top = counter.most_common(1)[0]
        print(f"    ventana más frecuente x{top[1]}: {top[0][:100]!r}")
