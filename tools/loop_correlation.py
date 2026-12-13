#!/usr/bin/env python3
"""Correlación de los turnos que acaban en bucle: qué tienen en común frente a los normales."""
import collections
import glob
import json
import statistics
import sys

parts = sorted(glob.glob("api-requests.log.*"))
reqs, totals, cut = {}, {}, set()

for f in parts:
    with open(f, errors="replace") as fh:
        for line in fh:
            if '"kind"' not in line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            k = d.get("kind")
            rid = d.get("request_id")
            if k == "openai_chat_request":
                p = d.get("payload") or {}
                reqs[rid] = {
                    "ts": d.get("ts", ""),
                    "model": p.get("model"),
                    "msgs": p.get("messages_count"),
                    "tools": p.get("tools_count"),
                    "imgs": p.get("total_image_count"),
                    "max_tokens": p.get("max_tokens"),
                    "stream": p.get("stream"),
                }
            elif k == "openai_chat_total":
                totals[rid] = {
                    "reasoning": d.get("reasoning_len") or 0,
                    "visible": d.get("visible_content_len") or 0,
                    "finish": d.get("finish_reason"),
                    "ms": d.get("total_ms") or 0,
                }
            elif k == "openai_chat_stream_interrupted":
                cut.add(rid)

def bucket(tag, ids):
    rs = [totals[i]["reasoning"] for i in ids if i in totals]
    vs = [totals[i]["visible"] for i in ids if i in totals]
    print(f"{tag}: {len(ids)} peticiones · con total {len(rs)}")
    if rs:
        print(f"   razonamiento: mediana {int(statistics.median(rs))} · p90 {sorted(rs)[int(len(rs)*0.9)-1]} · max {max(rs)}")
        print(f"   visible:      mediana {int(statistics.median(vs))} · max {max(vs)}")

cortadas = [r for r in reqs if r in cut]
completas = [r for r in reqs if r in totals and r not in cut]
bucket("cortadas por el cliente", cortadas)
bucket("completadas", completas)

print("\n¿qué distingue a las cortadas? (mediana de msgs/tools/max_tokens)")
for tag, ids in (("cortadas", cortadas), ("completadas", completas)):
    msgs = [reqs[i]["msgs"] for i in ids if isinstance(reqs[i].get("msgs"), int)]
    tools = [reqs[i]["tools"] for i in ids if isinstance(reqs[i].get("tools"), int)]
    mt = [reqs[i]["max_tokens"] for i in ids if isinstance(reqs[i].get("max_tokens"), int)]
    if msgs:
        print(f"  {tag:12s} msgs mediana {int(statistics.median(msgs))} (max {max(msgs)}) · "
              f"tools mediana {int(statistics.median(tools)) if tools else 0} · "
              f"max_tokens mediana {int(statistics.median(mt)) if mt else 0}")

print("\nreparto de razonamiento en las completadas:")
bins = collections.Counter()
for i in completas:
    r = totals[i]["reasoning"]
    bins[(r // 2000) * 2] += 1
for k in sorted(bins):
    print(f"  {k:>3d}-{k+2:<3d}k chars: {bins[k]}")
