---
name: llm-server-fleet-rollout
description: "Use when deploying an llm-server fix to every host."
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [llm-server, deploy, fleet, rollout, systemd, rsync]
    related_skills: [llm-server-remote-deploy, llm-server-client-incidents]
---

# Rolling a code change out to every llm-server host

## When to use

- User says "despliega en todos sitios", "en todos los hosts", "en el rig tambien", "sincroniza el fix"
  after a change under `llamacpp_stack/` (gateway `:11435`, guard `:11436`, CLI).
- You need to prove the running service loads the copy you edited (a file grep does not prove it).

Project-tier `llm-server-remote-deploy` has the SSH/installation detail for `.41`; project-tier
`llm-server-client-incidents` has the incident forensics that usually precedes a fix. This skill is
the cross-host sequence.

## Host inventory — discover the runtime path, never assume the repo

| Host | SSH | Code the service loads (`LLM_SERVER_PYTHONPATH`) | Python for probes |
|---|---|---|---|
| local | — | `/home/martin/.local/opt/llm-server/python` (NOT the repo checkout) | the project venv python (e.g. `.../OpenCodeAutoModelDiscover/.venv/bin/python`) |
| `.41` `sing-mgpu04` 2× Ada | `mpperez3@192.168.110.41` | `/home/mpperez3/.local/opt/llm-server/python` | `~/.local/opt/llm-server/venv/bin/python` |
| `.50` `sing-gpus-1` 7× 3090 (rig) | `mpperez3@192.168.110.50` | `/home/mpperez3/llamacpp-stack` (the checkout) | `~/llamacpp-stack/.venv/bin/python` |

Read `grep LLM_SERVER_PYTHONPATH ~/.config/llm-server/llm-server.env` on each host before deploying;
that is the source of truth, the table is only the current reading.

`poly-nas` (`nas_admin@192.168.1.254`, key `~/.ssh/id_ed25519`) has **no llm-server units**: it is a
Hermes client whose primary points at our gateway (`provider: custom:lab33`, `https://<public-ip>:11435/v1`).
A gateway-side fix does not get deployed there — say so instead of attempting an rsync.

## Procedure

1. **Commit and push first** (`git add -A && git commit && git push origin main`). Every host gets
   the same commit; the local installed copy and the remotes must not diverge.
2. **Local**: copy `llamacpp_stack/` (or the changed file, if `diff -rq --exclude=__pycache__ llamacpp_stack ~/.local/opt/llm-server/python/llamacpp_stack` shows only that file) into
   `~/.local/opt/llm-server/python/llamacpp_stack/`, then
   `systemctl --user restart llm-server-manager llm-server-router`, wait ~8-10 s.
3. **Each remote**: rsync the whole package unless you know the trees are at the same commit:
   `rsync -a --exclude='__pycache__' --exclude='*.pyc' llamacpp_stack/ mpperez3@<host>:<LLM_SERVER_PYTHONPATH>/llamacpp_stack/`
   (a host stuck on an older commit is missing new modules such as `cli/federation.py`, and the
   runtime will fail to import even though the edited file arrived). On `.41` also rsync the stale
   `~/llamacpp-stack/llamacpp_stack/` copy for consistency; the runtime stays the opt path.
4. **Restart and check services on each host**:
   `systemctl --user restart llm-server-manager llm-server-router; sleep 10;`
   `systemctl --user is-active llm-server-manager llm-server-router` → both `active`;
   `curl -s -o /dev/null -w '%{http_code}' localhost:11436/v1/models` → `200`.
5. **Behaviour probe, not grep**: run the changed function with the host's own interpreter and
   `PYTHONPATH`, then compare the output with the expected value.

```python
# /tmp/clamp_probe.py — example: max_tokens clamp of the guard
import json
from llamacpp_stack._cli_impl import _rewrite_engine_compat_body, _ctx_ceiling_for_model
body = {"model": "Qwen4-35B-A3B-Basalt", "max_tokens": 400000, "thinking_budget_tokens": 8192,
        "messages": [{"role": "user", "content": "x" * 4000}]}
out = json.loads(_rewrite_engine_compat_body(json.dumps(body).encode()))
print(_ctx_ceiling_for_model("Qwen4-35B-A3B-Basalt"), "->", out["max_tokens"])
```

```
local  PYTHONPATH=$PWD <project-venv>/bin/python /tmp/clamp_probe.py   -> 376832 -> 366449
.41    PYTHONPATH=/home/mpperez3/.local/opt/llm-server/python ~/.local/opt/llm-server/venv/bin/python /tmp/clamp_probe.py -> 376832 -> 366449
.50    PYTHONPATH=/home/mpperez3/llamacpp-stack ~/llamacpp-stack/.venv/bin/python /tmp/clamp_probe.py -> 245760 -> 235377
```

6. **End-to-end smoke**: one small real request through `:11435` (e.g. `Di OK`, `max_tokens` small)
   returning 200 with `choices[0].finish_reason` set; then report commit, hosts, files synced and probe
   outputs.

## Rolling out a new engine build (not just `llamacpp_stack/`)

An engine fork's binary needs the matching Python `serve/` tree, interpreter and CUDA libs on the
host, not only the binary:

1. Sync the **repo tree at the built tag** (ships `uv.lock`, `pyproject.toml`, `serve/`):
   `git -C <repo> archive <tag> | ssh host 'tar -x -C <repo>'`; then `rsync -az --exclude=__pycache__
   .venv serve host:<repo>/`, copy `bin/<engine>` (keep `bin/<engine>.old-<prev>`) and the new CUDA
   runtime libs beside the old ones (`cuda12libs/libcublas.so.13`, `libcublasLt.so.13`,
   `libcudart.so.13`; old binaries keep using the `.12` set).
2. Apply the catalog override keys **on that host** (`kv`, `max_context`, `max_running`,
   `kv_resident`, `ple_io`, `ablate`, `reasoning_budget_tokens`, `ctx_size`), backup the catalog
   first, then `~/.local/bin/llm-server update` and `systemctl --user restart
   llm-server-manager llm-server-router`. Wrapper paths differ per host (`~/.local/bin/ninfer-server`
   dispatch: `*.basalt` → basalt, anything else → ninfer).
3. One real request through the router, then verify the startup line of the container:
   `docker|podman logs <name> | grep -E 'ctx=.*kv='` (see `ctx=... kv=... ablate=... kv-resident=...`);
   the rendered `config.yaml` alone proves nothing.
4. Check host RAM first: an engine host with MemAvailable near zero refuses with
   `RAM ran out loading (N MiB free)` even when the model fits VRAM. `free -m` plus per-cgroup
   `memory.current` tells whether a process owns it; if no process does, the host needs a reboot
   (not possible without sudo — hand it to the user).

## Federation and client pins: how to verify

- `llm-server federation status` shows the peer table (estado/ctx/modelos), counters
  `derivadas / rechazadas por el peer / fallidas` and recent evaluations with reasons.
  Per-event truth is in `api-requests.log`: `spill_routed`, `spill_rejected_by_peer`
  (with `status`), `spill_failed` (with `error`). **Check timestamps before blaming the
  mechanism**: rejections cluster in the windows when the peer was loading/restarting its
  model (400/503/500) or mis-configured. A spilled request does not produce
  `openai_chat_total` in the gateway log (only `spill_routed`), so its absence is not a
  failure — confirm completion in the peer's journal (`s1 done pp=… tg=…`).
- Peer config lives in `conf.json → federation.groups[].peers[]` (`models`, `context_length`,
  `url`); the gateway re-reads it with a ~10 s TTL (no restart). `prefer` orders candidates;
  non-preferred peers are used only when eligible. A peer exposed through an SSH tunnel
  (`http://127.0.0.1:18050`) needs the tunnel alive: `ss -ltn | grep 18050`.
- **A model the user did not ask for may be pinned in the Hermes client config, not in
  llm-server.** In `~/.hermes/config.yaml`, `custom_providers[]` → `model:` is that provider's
  default (pin), and `providers.*.default_model` is the gateway provider default. A
  `Local (127.0.0.1:11435)` entry with `model: qwen3.8-27b-EXL3` makes that client load the
  EXL3 27B even when the server serves something else; check there together with the catalog,
  `router_warmup` and per-model `ttl` before blaming a warmup. Change the pin to the served id;
  the gateway reads the YAML at start (`hermes gateway restart` from another shell — it cannot
  restart from inside the gateway process).

## Pitfalls

- **The repo checkout is not what runs** on local or `.41` (the installed copy under
  `~/.local/opt/llm-server/python` is). On `.50` it is the checkout. Copying into the wrong tree changes
  nothing and leaves no error.
- **Syncing only the edited file into a host that is behind leaves it broken**: new imports fail
  (`ModuleNotFoundError: llamacpp_stack.cli.federation`), which looks like the fix regressed. Sync the
  whole package when the trees are not known to match.
- **Use the host's venv interpreter for probes.** A bare `python3` lacks `requests`/`yaml` and the
  import prints `Error: Missing dependencies. Run: pip install requests pyyaml huggingface_hub` — that
  is an environment gap, not a missing patch. In this box `uv run` inside the repo can fail on `.venv`
  permissions; call the venv's `bin/python` directly.
- **A grep of the deployed file proves nothing** about what the process loaded (`.pyc` cache, wrong
  tree, service not restarted). Restart, wait, then run the behaviour probe.
- **`systemctl --user` units must be restarted on every host** after the rsync; the parser/code is
  read at process start. Check `is-active` for BOTH `llm-server-manager` and `llm-server-router`.
- **Do not deploy to `poly-nas`**: no llm-server units there; it is a client.
- **CI green on one host is not fleet green**: the same probe on each host is the acceptance test; the
  ceilings differ by host (e.g. 376832 on local/`.41`, 245760 on `.50`), so compare the *clamped*
  output with the host's expected value rather than assuming identical numbers.
- **A code sync is not a config rollout.** `llamacpp_stack/` can be identical on every host while
  each host's `catalog.json` renders different flags: local may run `kv nvfp4`, `max_context
  1048576`, `max_running 2`, `kv_resident 131072`, `ple_io ram`, `ablate`, `ctx_size 1032192` while
  a remote still renders `kv k8v4`/`kv int8`, a smaller `max_context` and no `kv_resident`. After any
  "deploy everything", list the override keys + `ctx_size` per host (see `llm-server-remote-deploy`
  for `.41`) and say which levers are still local-only instead of claiming parity. Partial
  replication leaves a host at a lower ceiling: with `--kv int8` and no `kv-resident` a 24 GB card
  stopped at ~262k while local ran 1M with `--kv nvfp4 --kv-resident 131072`; the same full recipe
  (including `kv-resident`) also worked on the 3090 once Basalt-Ampere was installed there.
- **The rig (`.50`, 7×3090) runs Basalt too, via `dunkman/Basalt-Ampere` (sm_86 fork) in
  `~/llm-tests/basalt-ampere`**; its `~/.local/bin/ninfer-server` dispatches `*.basalt` to
  `basalt serve` (venv + `serve/` from the release tarball) and leaves NInfer for the rest. On that
  host `llm-server update` prints `Could not restart llamaswap: Unit llamaswap.service not found`
  and can leave the router stopped: ignore it and run `systemctl --user restart
  llm-server-manager llm-server-router`, then verify `is-active` + the engine startup line.
- **Renaming a model in a host's catalog breaks federation peers that still name the old id.**
  When `.50` changed `Qwen4-35B-A3B-UD-IQ4_XS` → `Qwen4-35B-A3B-Basalt`, the local conf's
  `federation.groups[].peers[]` still listed the old name and `context_length 263168`. Update
  `models` and `context_length` in the peer entry, wait ~10 s (config ttl, no restart), and confirm
  with `llm-server federation status` that the peer appears as `responde` with the new ctx.
- **An engine fork's serve layer is at the tag, not in the binary.** Missing pieces show up as
  `basalt serve: error: /b/.venv/bin/python did not run serve/doctor.py (exit code 1)` (no `.venv`
  or stale `serve/`) or `/b/uv.lock cannot be read` (repo tree isn't at the built tag). Ship
  `serve/`, `.venv`, `uv.lock`/`pyproject.toml` together with the binary.
- **`.venv/bin/python` in the engine repo is an absolute symlink to `/home/martin/...`.** On a host
  whose user is `mpperez3` it looks dangling in a host shell (`No such file or directory`), but the
  wrapper bind-mounts that host's `~/.local/share/uv/python` at `/home/martin/.local/share/uv/python`,
  so it resolves inside the container. Do not rewrite the symlink; verify by making a real request,
  or confirm the uv python dir has the matching `cpython-3.X...` entry.
- **A config change is catalog override → `llm-server update` → verify the container, not the YAML.**
  `server_overrides.<backend>` keys render as `--kebab-case` flags; `llm-server update` regenerates
  `config.yaml` and restarts the router on its own (`Restarting llm-server-router.service to free
  VRAM...`); the model container is recreated by the wrapper (`docker rm -f basalt-<port>`) only when
  its route receives a request, so grep the flag in `docker logs basalt-<port>` (startup line) after
  one real request — config.yaml alone proves nothing. A companion file passed by flag (e.g. a
  controlvector bank for `--ablate`) must live in the artifact's directory so the wrapper maps it
  to `/models/<file>`.
