# Cache warming design (idle replica prefill)

## Idea
Warm an idle replica with the active conversation's prefix so that a later
spill lands on a target that already has KV cache, avoiding a full re-prefill.

## Constraints (why it is not trivial)
- KV cache is per-instance. Neither llama.cpp nor ninfer exposes an API to
  export/import KV state between processes. The only way to populate a replica's
  cache is to send it the prompt.
- The gateway does not store conversation history. It routes and forgets the
  body. Warming requires capturing the latest payload per affinity key and
  replaying it in the background.
- With prefix caching (llama.cpp `--cache-reuse`, ninfer `--derive-session-keys`),
  after the initial full prefill only the new suffix needs processing on
  subsequent turns. Without prefix caching, every warm-up is a full prefill.
- Warming is not a one-time cost. To keep the replica current, every turn must
  be replayed to it. That is continuous dual-compute while the conversation is
  active, not a single duplicated request.
- Even if the partial cache is invalidated between turns, warming is still
  worthwhile: a replica with warm model weights and a partial prefix is faster
  to bring up than a completely cold one. The cost of a partial prefill is
  always less than a full cold load.
- The idle replica must stay alive during warming (extend `max_idle_s` or mark
  it as `warming` so the reaper does not retire it mid-prefill).
- A spill must prefer an already-warmed replica over a cold one.

## Existing infrastructure
- `idle_gpu_warmer` keeps model weights resident with a fixed prompt, but does
  not carry conversation KV.
- Affinity keys and spill-by-concurrency logic already exist in the NInfer
  static path.

## Implementation (core, non-experimental)

Code added to `ReplicaRouterState`:
- `warmed_replicas`: dict[affinity_key, dict[replica_id, last_warmed_monotonic]]
- `last_payload`: dict[affinity_key, payload] — stored on every selection
- `record_payload()`, `is_warmed()`, `mark_warmed()`, `warm_replica_async()` methods

Code added to `select_replica_for_request`:
- Records the payload per affinity_key on every call
- In the sticky path (no spill), fires a background warming thread to an idle
  replica (>=60s idle) if one exists and is not already warmed within 60s
- Spill logic sorts candidates with warmed replicas first

Warming is fire-and-forget: sends the conversation prompt to the idle replica
in a background thread; response discarded; only the KV cache side effect matters.
The warm-up request sets max_tokens=1 and stream=False to minimize cost.

Warming thread is daemon=True (dies with process). Prefix caching on the backend
means only the delta is processed after the initial full prefill.

## Implementation details (discovered during deployment)

### Loaded-replica check (REMOVED in final version)
Warming targets ANY idle replica, including cold ones. A cold replica triggers a
full model load (handled by llama-swap), which is acceptable: having the model
loaded and a partial KV cache is always better than a completely cold replica
when a spill happens. The is_warmed check (60s TTL) prevents repeated warming.

Do NOT use get_loaded_model_ids() for loaded checks — it does not work with
llama-swap v199 (status is None for replicas). The records[replica_id].last_used
check was also removed because warming should target cold replicas too.

### When warming triggers (and when it does not)
- Warming is ONLY in the sticky path (no spill). For new conversations (round-robin
  path), warming does not trigger. When there is a spill, the spill request itself
  warms the target replica.
- The warming thread is daemon=True and fire-and-forget: it sends the conversation
  prompt with max_tokens=1, stream=False. The response is discarded; only the KV
  cache side effect matters.
- Prefix caching on the backend means only the delta is processed after the
  initial full prefill on subsequent turns.
- The is_warmed check uses a 60s TTL to avoid re-warming the same replica too
  frequently.
- Warming skips replicas that have recent requests in the 600s window (to avoid
  warming a busy replica). However, this check was removed in the final version
  because it was too conservative — a replica that served a request 5 minutes ago
  is still idle enough to warm.

### Verified behavior
- The replica_cache_warmed event appears in api-requests.log after the second
  request to the same conversation (sticky path, no spill).
- The warming thread sends the full conversation prompt to the idle replica.
- The is_warmed TTL (60s) prevents repeated warming of the same replica.
- Spill prefers warmed replicas (sorted with warmed first).

### Remote deployment pitfalls (RTX 3090, CUDA 13.0 legacy build)
- `CUDA_VISIBLE_DEVICES=` (empty string) in `/etc/environment` blocks ALL CUDA
  programs: `cuInit` returns `CUDA_ERROR_NO_DEVICE`. Fix: set
  `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6` in the user env file and `~/.bashrc`.
- The ninfer-server wrapper must use `--device 0` (not the physical GPU ID)
  because `CUDA_VISIBLE_DEVICES` already restricts to one GPU. Passing the
  physical ID causes "invalid CUDA device id".
- Catalog `server_overrides` keys map 1:1 to CLI flags for the backend. Keys not
  supported by the built binary (e.g. `gdn_state_fp16`, `derive_session_keys`,
  `auto_long_anchors`, `vision_residency`, `replicas`, `kv_device_tokens` combined
  with `kv_capacity`) cause `unknown argument` errors and the route fails to start.
  Remove unsupported keys from the catalog entry for the target build.
- `kv-dtype` must match GPU compute capability: `rk4v4`/`rk4v4-e8` require CC 8.9+
  (RTX 4090). On RTX 3090 (CC 8.6) use `int8` or `fp8`.
- `k8v4` requires SM120 (Blackwell). On Ampere use `int8`.
- `--kv-capacity` and `--kv-device-tokens` cannot be combined.
- `--no-cuda-graph` needed on some builds (CUDA 13.0 legacy on Ampere).
- The manager-start wrapper must pass `--server-config` explicitly, otherwise
  `_args_server_config_path` returns None and falls back to a heimdall path.
- `PYTHONPATH` must include the repo dir. The remote may have an old
  `~/llamacpp_stack/` (underscore) that shadows the new `~/llamacpp-stack/`
  (hyphen). Always `cd ~/llamacpp-stack` before running.
- After removing heimdall-gateway, symlinks to `/opt/heimdall-gateway/` break.
  Find alternatives in `~/llmBench/` or `/opt/llamacpp-superserver.pre-heimdall-migration-*/`.
- `build_llama_server_command` is reassigned at module load from `server_commands`
  (line ~26114, wrapped in try/except). If the import fails silently, the
  `_cli_impl` fallback is used, which does NOT check for ninfer backend.
  Verify with `cli.build_llama_server_command.__module__`.
- `_normalize_model_backend` must handle `.ninfer` extension; otherwise ninfer
  models are rendered as `llama-server` with `--ninfer` flag.
- `render_llamaswap_config` calls `build_llama_server_command` which is reassigned
  at module load from `server_commands`. If the import fails, the `_cli_impl`
  fallback is used, which does NOT check for ninfer backend.

## Status
Implemented as core (non-experimental) feature in `_cli_impl.py`.
All 182 replica tests pass after the change.
