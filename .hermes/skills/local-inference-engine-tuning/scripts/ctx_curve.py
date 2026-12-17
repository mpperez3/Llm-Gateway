#!/usr/bin/env python3
"""Curva decode tok/s vs tokens de prompt, contra el puerto directo del motor.

Uso:  python3 ctx_curve.py 8000 65536 131072 262144 524288 1023000
Env:  ENGINE_PORTS (default "18091,18094"), MODEL (default "qwen4"),
      OUT (default /tmp/ctx_clean.jsonl), MAX_OUT (default 80).

Una sola plantilla de prompt (lista 1..60 -> aceptación ~100 %) en todos los
puntos; sondea /slots cada 100 ms y solo acepta una medida si ningún otro slot
del mismo motor procesó durante la ventana de decode y no hubo cola de espera.
"""
import json, os, sys, threading, time, urllib.request

PORTS = [int(p) for p in os.environ.get("ENGINE_PORTS", "18091,18094").split(",")]
MODEL = os.environ.get("MODEL", "qwen4")
OUT = os.environ.get("OUT", "/tmp/ctx_clean.jsonl")
MAX_OUT = int(os.environ.get("MAX_OUT", "80"))
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron "
         "pi rho sigma tau upsilon phi chi psi omega").split()
CHARS_PER_TOKEN = 4.2688
CHARS_PER_WORD = 5.213


def get_slots(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=2) as r:
        return json.loads(r.read())


def live_ports():
    ok = []
    for p in PORTS:
        try:
            get_slots(p)
            ok.append(p)
        except Exception:
            pass
    return ok


def busy(port):
    try:
        return sum(1 for s in get_slots(port) if s.get("is_processing"))
    except Exception:
        return -1


def wait_idle(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for p in live_ports():
            if busy(p) == 0:
                time.sleep(0.8)
                if busy(p) == 0:
                    return p
        time.sleep(1.0)
    return None


def make_text(target_tokens):
    chars = max(0.0, (target_tokens - 60) * CHARS_PER_TOKEN)
    n = max(1, int(round(chars / CHARS_PER_WORD)))
    return " ".join((WORDS[(i * 7 + i // 13) % len(WORDS)] + ("." if i % 17 == 16 else "")) for i in range(n))


def once(target):
    port = wait_idle()
    if port is None:
        return {"target": target, "error": "no idle port"}
    time.sleep(1.5)
    if busy(port) != 0:
        return {"target": target, "port": port, "error": "busy at start"}
    content = (f"nonce-clean-{target}-{int(time.time())}\n\n{make_text(target)}\n\n"
               "Output the integers from 1 to 60 separated by single spaces. Nothing else.")
    body = json.dumps({
        "model": MODEL, "messages": [{"role": "user", "content": content}],
        "max_tokens": MAX_OUT, "temperature": 0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    samples = []
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            samples.append((time.time(), busy(port)))
            time.sleep(0.1)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t0 = time.time()
    row = {"target": target, "port": port}
    try:
        with urllib.request.urlopen(req, timeout=420) as r:
            d = json.loads(r.read())
        t1 = time.time()
        u = d.get("usage", {})
        tm = d.get("timings") or {}
        dec_s = (tm.get("predicted_ms") or 0) / 1000.0
        busy_decode = [b for (ts, b) in samples if ts >= t1 - dec_s - 0.05]
        wait_s = (t1 - t0) - ((tm.get("prompt_ms") or 0) + (tm.get("predicted_ms") or 0)) / 1000.0
        row.update({
            "prompt_tokens": u.get("prompt_tokens"),
            "out_tokens": u.get("completion_tokens"),
            "finish": d["choices"][0].get("finish_reason"),
            "prefill_tps": round(tm.get("prompt_per_second") or 0),
            "decode_tps": round(tm.get("predicted_per_second") or 0, 1),
            "predicted_ms": round(tm.get("predicted_ms") or 0, 1),
            "prompt_ms": round(tm.get("prompt_ms") or 0),
            "elapsed_s": round(t1 - t0, 1),
            "queue_wait_s": round(wait_s, 2),
            "max_busy_in_decode": max(busy_decode) if busy_decode else 0,
        })
        row["clean"] = (row["max_busy_in_decode"] <= 1 and row["queue_wait_s"] < 1.0
                         and row["finish"] == "length" and row["out_tokens"] >= MAX_OUT * 0.8)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    finally:
        stop.set()
        th.join(timeout=2)
    return row


def measure(target, tries=4):
    best = {"target": target, "error": "no attempt"}
    for i in range(tries):
        r = once(target)
        r["attempt"] = i
        if r.get("clean"):
            best = r
            break
        if "decode_tps" in r and (not best.get("clean") or r["decode_tps"] > best.get("decode_tps", 0)):
            best = r
    with open(OUT, "a") as fh:
        fh.write(json.dumps(best) + "\n")
    return best


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(json.dumps(measure(int(arg))), flush=True)
