---
name: llm-server-replica-routing
description: "Use when requests cluster on one replica."
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [llamacpp, replicas, routing, affinity, ninfer]
    related_skills: [systematic-debugging]
---

# Replica routing in llamacpp-stack

## When to use
- User asks why several requests landed on the same replica while another is idle.
- Diagnosing conversation affinity, spill, or sticky-owner behavior.
- Checking NInfer base/replica selection.
- A model answers but has **no replica at all** ("por que no carga replica?").

## Why a model gets no replica — check in this order
1. **Global gate.** `replicas.enabled` in the settings file. While it is `false` the renderer emits no replica for any model, no matter what the entry asks for. This is the usual answer when the user is sure replicas "are configured".
2. **Per-model gate.** `server_overrides.replicas` must be a **dict** (`{"enabled": true, "max": 2}`); an int is silently ignored and the global block wins (pitfall below). An entry with no `replicas` key simply renders the base route.
3. **Placement.** `placement: exclusive_gpus` needs a whole free card of at least `gpu_capacity_mib − safety_vram_mib` (e.g. 24,564 − 2,048 = 22,516 MiB). A warm ~21 GiB pack on card 0 leaves only the other cards, so the answer is often "it would go to the free card" — verify that card really is free (`nvidia-smi`) rather than assuming the idle TTL freed it.
4. **Cost check before promising anything.** Every replica is its own process with its own KV pool (262,144 at int8 ≈ 3 GiB on top of the weights), so N replicas occupy N cards for that model while warm and leave none for anything else. Say this when the user asks for 2 replicas of a 21 GiB model on a 2-card box.
5. **Confirm with the status builder, not with hope.** The replica status lines come from `replica.replica_status_lines` / `get_model_replica_config`: per model they read either `N replica(s), gpus_per_replica=…, gpu_sets=…` or `replicas enabled but no replica card - <refusal> (gpus_per_replica=…, max=…)`. Quote that line; it distinguishes a disabled gate from a capacity refusal instead of guessing.

Also state what a replica does *not* buy: it serves **different** conversations (and concurrent overflow), never a single conversation faster — with `max_concurrency: 1` for long context, one conversation can never spill.

## Mental model
- The NInfer path serves a base plus published `__replica_N` routes.
- Each conversation binds to one owner through an affinity key.
- An owned conversation stays sticky while the owner still has a free lane.
- Spill happens only when the owner's active count reaches its route capacity.
- Route capacity comes from the rendered route command (`--max-concurrency`, `--parallel`, or `--max-num-seqs`), not from the global admission limit.
- Sequential requests do not saturate a 2-lane owner, so they stay on the owner to preserve KV cache. An idle replica is for concurrent overflow or for a different conversation.
- Cache warming: when the owner serves a request and an idle replica exists (idle >=60s), a background thread sends a fire-and-forget copy of the prompt to the idle replica. The replica processes it and builds a partial KV cache (including triggering a model load if cold). When the owner later saturates, the spill target already has context and avoids a cold prefill. This is core (non-experimental). Warming targets any idle replica including cold ones — having the model loaded and a partial KV cache is always better than a completely cold replica. The warm-up request sets max_tokens=1, stream=False to minimize cost. Spill prefers already-warmed replicas.

## Affinity keys
- Explicit session/thread/agent headers win first.
- Without them, the fallback uses the agent fingerprint plus the first user message.
- Requests with the same first user message and no session id collapse into one conversation. If independent requests share a prompt, give them distinct session or thread ids.

## Diagnostics
1. Read recent `openai_chat_route_decision` events: upstream model, affinity key, and whether it is a replica.
2. Check `/api/replicas` for configured GPU sets and published replica ids.
3. Check the rendered route command for the capacity flags.
4. Look for `replica_spill_concurrent` and `replica_round_robin` events.
5. Confirm `request_finished` is releasing `_STATIC_ROUTE_RECENT` entries on every exit path.

## Serving stability (read before touching replicas on a shared rig)
- **Published `__gpuN` variants + replicas + idle_gpu_warmer make llama-swap swap the whole model between requests.** llama-swap keeps one model resident per recipe, so every route flip (`__gpu0` -> `__replica_0` -> base) stops the ninfer process and reloads all 13 GiB. Signature: TTFT 12-27 s on a prompt that prefills in <1 s, plus `server stopped` / `loading weights | 13.3 GiB` in the router log after nearly every request. Fix for single-model serving: `replicas.enabled=false` with `max: 0` and `experimental.idle_gpu_warmer.enabled=false` in conf.json, then prove it with 5 back-to-back requests and `grep -c 'server stopped' router.log` == 0.
- Disabling replicas per model with `server_overrides.replicas = 0` (an int) is silently ignored: `get_model_replica_config` only reads a dict there, so the global block wins and replicas stay on. Set `replicas.enabled=false` in conf.json instead.
- `idle_gpu_warmer` warms `__gpuN` route variants, which are separate llama-swap models. That is the churn generator: it keeps loading 13 GiB copies of the same model and evicting the one your request is using.
- **A route variant of model B landing on model A's card stops A, and that reload is the outage.** With `__gpuN` and `__replica_N` published for every eligible model, both big models end up with a route on both cards; 14–15 GiB + 13–14 GiB does not fit 24 GiB, so a request for B makes llama-swap stop A and cold-load B: `matrix: model=B set=pair_…` → `[server] stopped` → `loading weights | 13.x GiB` for 72 s. During that window every client of *both* models gets `model_load_blocked_by_concurrent_load` → 503, which they report as "the service was unreachable". Fix it by not publishing B's variants on A's card (replicas off on multi-model hosts), not by raising timeouts — and keep `LLM_SERVER_LOAD_WAIT_S` above the measured cold load as the net.
- Never judge speed from llama-swap or vLLM log throughput lines — they are 10 s window averages including idle time. Measure by streaming (TTFT + wall clock); see the `llm-server-remote-rig-setup` skill and its `scripts/bench_api.py`.

## Long-context routing (prompts above ~120k tokens)
- Set `max_concurrency: 1` for long-context profiles. Prefix reuse needs the whole prefix to fit one lane's share of the device KV; with two lanes each gets half and a 200k prefix can never be checkpointed, so every turn is reprocessed from scratch. Measured on the rig: same 210k prompt, 2 lanes = 448 s twice, 1 lane = 436 s then **1.97 s** (engine log: `cache 210,616 (100.0%, turn closure)`).
- Consequence for routing: with one lane per process, spill can never fire for the same conversation, so replicas only serve *different* conversations. Size replicate count to concurrent conversations, not to peak lanes.
- Do not raise concurrency to get parallelism when prompts are long. Parallelism for long-context work comes from one process per GPU plus affinity routing; lanes inside one process trade away the prefix cache, which is worth far more than the extra lane.
- A conversation whose second turn queues is correct behaviour here, not a bug: the queue costs one TTFT, the reprocess costs minutes.

## Placement: one model per card is physics, not a pin
- Catalog entries must **not** carry a hard `gpu` value. The renderer already publishes one route variant per card (`<model>__gpuN`); `select_model_route` keeps the base route unless its pinned card cannot host the model, then picks a free variant and logs `route_variant_selected` (reasons: `pinned_free`, `variant_gpuN`, `pinned_busy`).
- Two packs of ~20-24 GiB cannot share a 24 GiB card, so when both are warm each sits on its own card. That is arithmetic, not a layout policy; the idle TTL is what frees a card again. Say this when the user asks why "there is one model per GPU" — do not defend it as intended placement.
- Variant movement is the churn source above. For a single-model setup prefer `replicas.enabled=false` + warmer off (no route flip at all) over pinning `gpu`, which silently removes placement for every future model too.
- A second engine published as its own model is a different model to llama-swap: it will evict the other one off a card when it loads, which is correct behaviour and the reason a warm fallback is not guaranteed to stay warm.

## Pitfalls
- Do not expect sequential requests to load-balance across replicas; sticky ownership protects KV cache.
- Cache warming verification: send two sequential requests with the same first user message. The first binds to an owner (round-robin), the second is sticky. Check `api-requests.log` for `warming_try` (shows `_others` list and spill status) followed by `replica_cache_warmed` (shows which replica was warmed and its port). If `warming_try` appears but no `replica_cache_warmed`, the warming thread likely failed silently (cold replica, network error, or port mismatch).
- Capacity 2 means two active lanes, not one request total.
- Fallback affinity conflation can make independent same-prompt requests behave like one conversation.
- `_target_capacity` must resolve against the active config path; the wrong path can default to 1 and distort spill timing.
- If a ninfer model renders as `llama-server` instead of `ninfer-server` in config.yaml, check `_normalize_model_backend` for `.ninfer` extension handling and verify the catalog `backend` field is `"ninfer"`. The function falls through to `llama.cpp` for unknown extensions.
- All replicas (base, replica_0, replica_1) can fail independently with exit code 1. Check the router log for `ExitError` per route name and the FATAL line for the specific cause.
- `request_finished` pops one recent-entry bucket item; missing calls on error paths leave stale busy counts.
- Warming only fires in the sticky path, never on round-robin; on a spill the spill request itself warms the target. The warm call is a daemon thread with max_tokens=1, stream=False, and `is_warmed` uses a 60 s TTL so the same replica is not re-warmed. Probe a candidate replica's health before spilling to it.

## Verification
See `references/routing-diagnostics.md`.

## Remote deployment pitfalls (RTX 3090, CUDA 13.0 legacy build)
- `CUDA_VISIBLE_DEVICES=` (empty string) in `/etc/environment` blocks ALL CUDA programs: `cuInit` returns `CUDA_ERROR_NO_DEVICE`. Fix: set `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6` in the user env file and `~/.bashrc`.
- The ninfer-server wrapper must use `--device 0` (not the physical GPU ID) because `CUDA_VISIBLE_DEVICES` already restricts to one GPU. Passing the physical ID causes "invalid CUDA device id".
- Catalog `server_overrides` keys map 1:1 to CLI flags for the backend. Keys not supported by the built binary (e.g. `gdn_state_fp16`, `derive_session_keys`, `auto_long_anchors`, `vision_residency`, `replicas`, `kv_device_tokens` combined with `kv_capacity`) cause `unknown argument` errors and the route fails to start. Remove unsupported keys from the catalog entry for the target build.
- `kv-dtype` must match GPU compute capability: `rk4v4`/`rk4v4-e8` require CC 8.9+ (RTX 4090). On RTX 3090 (CC 8.6) use `int8` or `fp8`.
- KV dtype availability is **per build, not only per compute capability**: one build rejects `k8v4` on Ampere while another accepts it — measured on a 3090 (sm_86) at `--max-context 263168` with `k8v4`, 22.9 GiB resident and a 202,988-token prompt answered. Read `--kv-dtype` in *that* binary's `serve --help` and prove it with a load; do not infer from CC alone. With 19.3 GiB of weights on a 24 GiB card, bf16 KV cannot reach 263k at all, so the dtype is what makes the window possible.
- `--kv-capacity` and `--kv-device-tokens` cannot be combined.
- `--no-cuda-graph` is a workaround, not a default: on CUDA 13.0 legacy builds `preparing CUDA graphs` can fail at startup, but leaving it set costs ~15% decode (82.8 vs 95.1 tok/s). Remove it as soon as the build starts cleanly.
- The manager-start wrapper must pass `--server-config` explicitly, otherwise `_args_server_config_path` returns None and falls back to a heimdall path.
- `PYTHONPATH` must include the repo dir. The remote may have an old `~/llamacpp_stack/` (underscore) that shadows the new `~/llamacpp-stack/` (hyphen). Always `cd ~/llamacpp-stack` before running.
- After removing heimdall-gateway, symlinks to `/opt/heimdall-gateway/` break. Find alternatives in `~/llmBench/` or `/opt/llamacpp-superserver.pre-heimdall-migration-*/`.
- `get_loaded_model_ids()` does not work with llama-swap v199 (status is None for replicas). Do not rely on it for loaded checks.
- `build_llama_server_command` is reassigned at module load from `server_commands` (line ~26114, wrapped in try/except). If the import fails silently, the `_cli_impl` fallback is used, which does NOT check for ninfer backend. Verify with `cli.build_llama_server_command.__module__`.
- `_normalize_model_backend` must handle `.ninfer` extension; otherwise ninfer models are rendered as `llama-server` with `--ninfer` flag.

## Cross-host spill (federating two gateways)

- **Never claim spill "works" from configuration.** Read the decision events and then trigger the real
  path: N concurrent streams into the entry point clients actually use, a follow-up request through the
  gateway, and the `spill_routed` event with its peer and bytes. Three separate defects in this area
  looked correct in `conf.json` and in the code and only showed up when the path was exercised:
  a fixed prompt cap rejecting every real prompt, an eligibility filter comparing the wrong model, and
  a load signal that counted zero because it watched the other entry point. When the user says "no
  parece estar funcionando", believe the observation and go find the gate, not the config.

- The rule that makes spill safe with prefix caching: spill only when
  `wait_local + service_local > spill_cost + service_peer`, with  `spill_cost ≈ prompt_tokens / peer_prefill_tps + peer_switch_penalty_s` (cold, plus the cost of
  switching node at all — a peer with the model unloaded pays its whole load). It self-limits to short prompts — a 200k prompt is ~50 s of cold prefill on
a 4–5k t/s peer and never crosses the threshold, an 8k one is ~2 s — so the requests that spill are
exactly the ones with no cache to lose. Any rule that ignores the cold prefill will shred the cache
and make latency worse.
- **Never gate spill with a fixed prompt-token cap.** A cap such as `max_prompt_tokens_to_spill: 16000`
  reads as prudent and instead rejects exactly the traffic agents send — 15–18k tokens of prompt per
  turn — before the cost comparison is ever reached: hundreds of decisions a day end in
  `prompt_too_long_to_repfill` while the local queue waits minutes. Set it to `0` (no cap) and let the
  cost rule plus the peer's context be the only gates.
- **Measure load where the traffic enters, or you will measure zero.** The gateway's own counter only
  counts requests that came in through `:11435`; Hermes and the web UI enter through the router
  (`:11436`) and never touch it, so a saturated box reads `load: 0` and nothing spills. The guard wraps
  its proxy, counts in-flight `POST /v1/*completions`, and publishes `GET /guard/load` (`{total, peak}`);
  the gateway decides with `max(own counter, /guard/load)`. Bump the counter in a `try/finally` around a
  thin proxy wrapper (rename the real body to `_proxy_impl`, never re-indent it) — a counter that leaks
  on an early return disables spill for good. Prove it: 3 concurrent streams through `:11436` →
  `/guard/load` reads 3, and the next request through `:11435` logs `load: 3` (it read 0 before).
- Do not trust a bare `in_flight` read for the burst case either: it is incremented *after* the decision
  point, so in a burst every request reads zero and nothing ever spills.
- The peer's window is a hard filter (`prompt + max_tokens <= peer.ctx`). Deriving into a smaller
window is a 400 dressed as load balancing.
- Cross-quant or cross-engine spill changes the answer. Declare an equivalence group per model,
  list each peer's `models`, and never treat the group as a flat pool.
- Ship it in three modes: `off`, `observe` (log `spill_would_route` with cost and chosen peer, move
  nothing), then `on`. In `on`, never retry the peer, that duplicates the generation behind the
  user's back.
- **Fall through to local only while nothing has been written to the client.** Once the relay has
  sent its 200 and the first event, a peer failure cannot "fall back": the local path would try to
  write a second response on the same connection, the connection closes, and the client reports a
  clean cut with no `finish_reason` ("response truncated", "stream ended without finish_reason").
  After the first byte, end the stream yourself: an SSE `error` event plus `data: [DONE]`, and log
  `spill_failed` with an `after_start` flag so the two cases are distinguishable later.
- **Eligibility is decided on the model the client asked for**, not on what the peer publishes.
  Comparing the peer's declared `models` against its own `/v1/models` passes any peer that serves
  anything, so a request for one pack lands on a node with another quantisation and another engine.
  Guard with `if declared_models and requested_model not in declared_models: skip`.
- A peer that answers 503 on load (host RAM exhausted, `RAM ran out loading`) is worse than no peer:
  every request pays a probe plus its fallback. Take it out of `prefer` while it stays declared, and
  say why — the same 503 repeated dozens of times a day is the signature.
- A peer whose router binds `127.0.0.1` (no auth) is still usable: a user unit running
  `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:<port>:127.0.0.1:<port> <user>@<host>` with
  `Restart=always` makes it a normal HTTP peer. Verify with `curl -m 5 -o /dev/null -w %{http_code}`
  through the tunnel before declaring the peer configured.

## Seeing spills (llama-swap cannot)

- The decision belongs to the gateway (`:11435`) and a spilled request **never reaches the router**, so
  llama-swap's Activity page has nothing to show. The `:11436` guard has no federation either: clients
  that enter through it (Hermes, the web UI) are never spilled at all. Say this before hunting for a
  setting in llama-swap.
- `llm-server federation [status|log|all] [--since 2h]` is the source of truth: peers with health,
  context, models and whether they are in `prefer`; window counters (routed / rejected / failed /
  evaluated); the reason histogram (`no_eligible_peer`, `below_high_water`, `prompt_too_long_to_repfill`,
  `would_spill`); and the last spills with cost versus local wait.
- `/federation` (HTML, refreshes every 3 s) and `/federation/api?since=…` (JSON) are served by the
  gateway; the guard proxies those two paths so `:11436/federation` works from the port you already
  watch. When proxying from the guard, target the API port (`LLM_SERVER_API_PORT`, 11435): the router
  unit's `LLM_SERVER_PUBLIC_HOST/PORT` point at the router itself and the proxy loops.
- Read the numbers before declaring it works: **spilled streams write no `openai_chat_total`**, so a
  zero-truncation census says nothing until you cross-check `spill_routed` (with `stream: true`) and
  `spill_failed` for the same window. Event `prompt_tokens` is worth logging on `spill_routed` too, or
  the history reads as dashes.
- To prove the panel actually paints, read its rendered text instead of a screenshot: the headless
  lightpanda browser (`goto` then `eval` with `script: document.body.innerText`) returns the counters
  and tables as text, which also tells you whether the JSON poll is reaching the gateway.
- llama-swap's UI is a compiled SPA with no extension point, so the panel is not a tab you can add: put
  the link in the gateway landing page **and** inject a floating anchor into the proxied HTML
  (`</body>` → `<a data-… href="/federation">…</a></body>`, idempotent via the marker attribute). Limit
  the injection to `text/html` responses with `Content-Length` on the document paths (`/`, `/index.html`)
  so assets and SSE streams are never buffered.
- Since the guard holds one long-lived SSE connection per client, raise its fd limit: the systemd
  default of 1024 runs out with a few agents plus the UI. A drop-in with `LimitNOFILE=65536` survives
  installer regeneration of the unit, unlike editing the unit itself.
- Peer health is not the same as a peer able to load: `/v1/models` answers 200 while the host has no RAM
  and every real request returns `503 RAM ran out loading`. Show it as "responde" rather than "ok" and
  count `spill_rejected_by_peer` statuses in the window before believing a peer is usable.

## Related design notes
- Cache warming (idle replica prefill): `references/cache-warming-design.md`.
- Cross-host spill: claves de `federation`, orden de decisión, vocabulario de motivos y receta de
  verificación en vivo: `references/cross-host-spill-config.md`.
