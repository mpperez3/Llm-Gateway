# Cold load: wait, never reject — and how to test it honestly

A client sees this and silently switches model:

```
Model fallback: X could not respond (provider overloaded: HTTP 503:
Model 'X' is loading; the first request owns the load. Retry when that load completes.)
```

Agent clients read any 503 during a load as "provider overloaded" and fall back to a
different model, so a correct-but-impatient gateway converts a 20 s load into a permanently
wrong answer. The load is already in flight; waiting is strictly cheaper than a model switch.

## The fix

In the request path that decides whether to serve, when another request already owns the load:
poll the model's health endpoint on a short interval until it is ready, then serve the request
(return "do not reject", not a retry of the whole handler). Bound the wait with a configured
value and log `model_load_waited` with the elapsed seconds so it is visible.

Sizing the bound: **measure it, never copy a default.** A cold load through the supervisor is
19–43 s on a fast NVMe pack, but the same code on a slower read took **72 s** end to end (13.6 GiB
at ~200 MiB/s) — the 60 s default expired mid-load and clients still got 503, which they report as
"the service was unreachable". Compute it as `weights_GiB / measured_load_rate + init` and leave
2–3x margin (240 s costs nothing: it only applies while a load is genuinely in flight). Do not size
it from the engine's "loaded in 11.5 s" line — that measures placement only.

If the poll is cached (probe results usually are, a few seconds of TTL), drop the cache entry
for that target before each poll or every iteration re-reads the stale answer and the loop can
never observe the transition.

## Testing it without lying to yourself

- A negative test only counts if the model is **genuinely unloaded**. Restart the supervisor to
  unload it; a container you stopped by hand leaves the supervisor believing the model is up, so
  nothing reloads, your wait expires and you "prove" the fix fails.
- The passing shape: three concurrent requests against a cold model, all returning 200, with the
  wall time of each close to the load time rather than a multiple of it. Zero 503s in the log.
- The timeout path is also worth one deliberate run: three requests waiting the full bound and
  then being rejected is the evidence that the loop actually polls and gives up.
