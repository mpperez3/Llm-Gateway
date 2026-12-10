#!/usr/bin/env python3
"""Replay a long prompt and count how often the output degenerates into a repetition loop.

Use when a client reports "Model output entered a repetition loop" — that message is the client's
guard, so the question is whether the *model* degenerates at the sampling the engine actually
applies (clients usually send no sampling parameters at all, so engine defaults win).

Why a self-contained prompt: a repetitive prompt induces repetitive output and would fake a loop.
The filler here is varied on purpose (numbered records, mixed prose, distinct identifiers).

Cost: one prefill of `--chars` (~4.5 chars/token on agent traffic) plus `--samples` x `--max-tokens`.

Exit code is 0 regardless of the result; read the summary line.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import urllib.error
import urllib.request

SUBJECTS = [
    "the deployment script rewrites the artifact path before the container starts",
    "the router keeps one process per model and reloads it on the next request",
    "the gateway clamps the output budget to the usable input window",
    "the catalog merges new keys without overwriting the existing entry",
    "the benchmark parses the engine's own timings instead of inferring speed",
    "the image projector is loaded lazily and the first turn pays for it",
    "the context cache survives a turn only while the whole prefix fits one lane",
    "the wrapper resolves its cache directory without relying on HOME",
]
VERBS = ["verifies", "records", "discards", "replays", "summarises", "refuses", "exposes", "times"]
NOUNS = ["the request", "the run", "the log line", "the entry", "the container", "the client"]


def build_prompt(chars: int, seed: int = 7) -> str:
    rng = random.Random(seed)
    parts: list[str] = []
    size = 0
    i = 0
    while size < chars:
        i += 1
        chunk = (
            f"Record {i:06d}. {rng.choice(SUBJECTS).capitalize()}; the service {rng.choice(VERBS)} "
            f"{rng.choice(NOUNS)} on pass {i * 7 % 97}. Measurement note {i * 13 % 1000}: "
            f"prefill {1000 + i % 500} tok/s, decode {80 + i % 40} tok/s, context {i * 3 % 262144}.\n"
        )
        parts.append(chunk)
        size += len(chunk)
    parts.append("\n\nExplica paso a paso como migrar este proyecto a otro servidor, sin omitir pasos.\n")
    return "".join(parts)


def repeated_windows(text: str, size: int = 60, step: int = 30) -> tuple[int, str]:
    counter = collections.Counter(text[i:i + size] for i in range(0, max(0, len(text) - size), step))
    if not counter:
        return 0, ""
    fragment, count = counter.most_common(1)[0]
    return count, fragment.strip()[:60]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11436/v1/chat/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--chars", type=int, default=560_000, help="prompt size in characters")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=None, help="omit to use engine defaults")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--repeat-penalty", type=float, default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--threshold", type=int, default=3, help="n-gram repeats that count as a loop")
    args = ap.parse_args()

    prompt = build_prompt(args.chars)
    print(f"prompt chars={len(prompt)} samples={args.samples} model={args.model} "
          f"sampling={'engine-default' if args.temperature is None else args.temperature}", file=sys.stderr)
    hits = 0
    for i in range(args.samples):
        body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens, "stream": False}
        for key, value in (("temperature", args.temperature), ("top_p", args.top_p),
                           ("repeat_penalty", args.repeat_penalty)):
            if value is not None:
                body[key] = value
        headers = {"Content-Type": "application/json"}
        if args.api_key:
            headers["Authorization"] = f"Bearer {args.api_key}"
        request = urllib.request.Request(args.url, data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=3600) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            print(f"  sample {i + 1}: HTTP {exc.code} {exc.read()[:200]!r}")
            continue
        message = data["choices"][0]["message"]
        text = (message.get("content") or "") + (message.get("reasoning_content") or "")
        count, fragment = repeated_windows(text)
        looped = count >= args.threshold
        hits += looped
        usage = data.get("usage") or {}
        print(f"  sample {i + 1}: prompt={usage.get('prompt_tokens')} out={usage.get('completion_tokens')} "
              f"max_rep={count} loop={'YES' if looped else 'no'} frag={fragment!r}")
    print(f"summary: loops {hits}/{args.samples} at threshold {args.threshold}")


if __name__ == "__main__":
    main()
