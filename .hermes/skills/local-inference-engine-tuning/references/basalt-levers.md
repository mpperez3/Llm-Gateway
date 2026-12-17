# Basalt: levers and measured ceilings (1× RTX 4090, Qwen4-35B-A3B)

Same method every row: engine `timings`, cold cache forced with a per-request nonce, 3
repetitions, medians with ranges, ~80k-token prompt unless stated.

## Compute requirements: upstream is sm_120, Basalt-Ada is sm_89, and there IS an sm_86 fork

Upstream Basalt targets Blackwell (sm_120/sm_121); Basalt-Ada is the sm_89 fork. In both trees
Qwen4's expert path is FP8 MMA (`fp8_tma`, `model_qwen4exp_hc_fp8_mix`) and `ptxas` refuses it
below sm_89: `Feature 'mma with FP8 floating point type' requires .target sm_89 or higher`; the
Ada tree's `cmake/target_arch.cmake` accepts only `89|120|121`. That is a property of those two
trees, NOT of the GPU: **`dunkman/Basalt-Ampere` is a standalone sm_86 fork** (v0.7.2-ampere.1,
rebased on Basalt-Ada v0.7.2-ada.6) with a prebuilt linux-x64 tarball that runs Qwen4-35B-A3B on
RTX 3090s; `alesha-pro/Strata` is another sm_86 fork. Search GitHub for `<engine> sm_86 <gpu> fork`
before telling the user a 30-series card cannot run the engine. Check a binary's archs with
`cuobjdump --list-elf bin/basalt | grep -oE 'sm_[0-9]+' | sort -u`.

### Basalt-Ampere on RTX 3090 (sm_86): the working recipe

- **Engine**: unpack the release tarball `v0.7.2-ampere.1` into `~/llm-tests/basalt-ampere`,
  then `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` (numpy, jinja2,
  pyyaml, pillow, regex, tqdm, pypdf, psutil). Needs glibc >= 2.38 (Ubuntu 24.04+), CUDA 13 libs
  on `LD_LIBRARY_PATH` (`libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13`), driver R580+.
  `serve` contract: `basalt serve MODEL.basalt [--python PY] [server args]`; server flags
  (`--alias`, `--max-running`, `--vision`, `--fit-max-tokens`, `--answer-room`,
  `--reasoning-budget-tokens`, `--thinking-loop-tokens`) and engine flags (`--max-context`,
  `--kv`, `--kv-resident N`, `--spec`, `--drafter`, `--ple-io`, `--resident-experts`) go on the
  same command line.
- **Wrapper**: dispatch `*.basalt` artifacts to `<root>/bin/basalt serve <pack> --python
  <root>/.venv/bin/python --host 0.0.0.0 --port $PORT --alias <model-id> <flags>` (the llama-swap
  wrapper consumes `--model-id/--alias` into `--alias`); leave other artifacts on the old engine.
  `CUDA_VISIBLE_DEVICES` pins the card, so the in-process GPU index is 0.
- **Pack**: convert the GGUF (shard1 + the ngram Q8_0 as a `-00002-of-00002` symlink; verify both
  against the Hub `lfs.sha256`) with that tree's `tools/convert/convert.py --gguf <shard1> --mmproj
  <mmproj-BF16.gguf> --compat-bf16 --name ... --out pack.basalt --force` (~70 s for 38 GiB on 32
  cores). `--compat-bf16` emits the `hc8` section (int8 hyper-connections) sm_86 needs. Packs that
  ship `hc_fp8` (official NVFP4/MXFP8 packs) abort in prefill with `fp8_a8_gemm requires sm_89 or
  higher`; only GGUF-converted (hc8) packs work.
- **Drafter**: do NOT use `tools/convert/mtp_fetch.py` for Qwen4 — its REPO is
  `Qwen/Qwen3.8-Flash-Next` and the MTP tensors come out 320×10240 instead of Qwen4's 256×8192,
  failing at load with `mtp: no 8-bit copy of attn_hyper_connection.input_mix_weight_down.weight`.
  Attach RadixArk's DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, ~790 MB) to the converted pack:
  `convert.py --drafter <dir> --into pack.basalt --undo-dir <dir>`; the block drafter is then the
  default (or name it `--drafter dflash2`).
- **Flags that worked on a 3090 (24 GB)** — the same recipe as Ada: `--max-context 1048576 --kv
  nvfp4 --kv-resident 131072 --max-running 1 --spec 8 --vision dynamic --resident-experts
  --fit-max-tokens --answer-room auto --reasoning-budget-tokens 8192 --ple-io ram`, published
  `ctx_size 1032192`. Startup: `loaded 34.2GiB 89-99s cuda0=13.0GiB ram=0.9GiB n-gram
  table=20.3GiB`, `kv 0.8/2.3GiB cuda0 elastic slots=1 ceiling=1048576`, VRAM GPU0 19-21 GiB.
  `--kv nvfp4 --kv-resident` works on sm_86 — do not assume the Ada KV dtype is Ada-only.
- **`--ple-io ram` is mandatory here**: with `direct` (ngram rows from SSD) decode read 71 t/s;
  with `ram` 214-234 t/s on high-acceptance prompts and 80-113 t/s on real prose, prefill
  2.5-3.1k t/s (vs 11.7k on a 4090). Cost: 20.3 GiB of host RAM for the table.
- **`--max-running 2` + DFlash2 fails to load on the 3090**: `dflash2: the weights do not fit on
  the device`; keep `max_running 1` there (the 4090 runs 2 slots with its MTP drafter).
- **Capacity proof**: a 298,354-token prompt through the router answered `finish=stop` (prefill
  2,528 t/s, 118 s); a real 378,715-token prompt prefilled 2,479 t/s and decoded 113 t/s at
  `acc=80 %`. `/v1/models` publishes 1,032,192.
- **Stale-RAM hosts**: with `MemAvailable` under 1 GiB and no process RSS behind it, the engine
  stops at `RAM ran out loading (N MiB free)`; that host needs a reboot, not a flag.
- **Where the doc leads you astray**: the Ampere README benchmark recipe is 65K context with
  `--kv int8`, and following only that caps a 24 GB card at ~262k. `--kv int8` + VRAM-only KV
  is the limit there; `nvfp4 + kv-resident` is what unlocks 1M on the same 3090.

## Current production config (the baseline to beat)

GSQ-RCO IQ3_XXS pack (3.25 bpw per tensor, 13.3 GiB of weights), `--max-context 1048576`,
`--kv nvfp4 --kv-resident 131072 --max-running 2`, `--spec 6`, vision dynamic,
`--fit-max-tokens`, `--answer-room auto`, `--ple-io ram`, `--ablate cvec-nht.gguf`. Published
`ctx_size` 1,032,192 (= engine context − 16,384 draft reserve). Startup: `kv 0.8/4.5GiB cuda0
elastic slots=2 ceiling=2097152`, ~17.1→18.4 GiB VRAM of 24.5 with a 1M prompt, host RAM per
engine 40.6→46 GiB.

Earlier baseline (kept for A/B): `--max-context 393216 --kv k8v4 --spec 6`, published
`ctx_size` 376,832 → 80k tokens prefill 9,758 / decode 238 t/s; 339k-token single document
251.5 t/s with the needle found; vision transcribed a generated table and the computed mean
was correct; 0/4 repetition loops across prose, code, JSON and chain-of-thought. `k8v4` was
the ceiling because 10.9-11.8 KiB/token × 393k ≈ 4.4 GiB ate the whole ~4.5 GiB VRAM KV
budget; with `nvfp4` (7.0 KiB/token) + `kv-resident` the native 1,048,576 fits. The binary
before v0.7.3-ada.5 refuses the combination — its `--help` says `--kv nvfp4 … one card, not
with --kv-resident` — so a host on that build cannot run 1M. Qwen4-35B-A3B's native context
is 1,048,576 (engine doc, Architecture); a "~300K" ceiling belongs to a config, not the
model — when explaining a ceiling say which of the three it is: model native, engine
version, or VRAM/config. Hermes clients auto-detect the published window from `/v1/models`
`context_length` (custom provider, no pin): their `~/.hermes/cache/endpoint_model_metadata.json`
shows the value after the next probe; already-open sessions keep the old context until a new
session or model switch.

## Speculative decoding (`--spec N`)

The engine documents it in its own `serve --help`:

> 0 or 1 = no speculation (default: the pack's drafter decides, **8 with an MTP drafter and
> 6 with a DSpark or DFly2 one**; 0 without a drafter)

So the number is tied to the drafter the pack carries. Read it from the `--spec` help (or
`strings bin/basalt | grep -i dflash`) before assuming 8 is right.

| config | decode @80k | drafts / accepted |
|---|---|---|
| `--spec 8` (we had been forcing it) | 243.7 | 183 / 70 (38%) |
| `--spec 6` (DFly2/DSpark default) | **251.6** | 165 / 68 (41%) |
| `--spec 0` | 160.8 | — |
| `--spec 6 --relaxed-drafting 0.5` | 234.1 | 110 / 44 |

Conclusions: speculation is worth ~+56%; the pack's own draft count beats a forced 8 by
~3%; `--relaxed-drafting` was slower here *and* leaves exact sampling behind, so it needs a
quality argument before use. `--draft-experts N` is not in every build: this binary rejects
it with `unknown argument: --draft-experts` even though newer help text documents it — grep
the installed binary's help before planning a sweep around a flag.

## KV dtype → context ceiling

The binary lists its own options when given an invalid one (`--kv foo`):
`fp16`, `int8`, `q4_0`, `k8v4`.

The binding constraint at large context is **not** the KV pool: it is the vision encoder
warm-up (`the image encoder warm-up: out of device memory`).

| KV | vision | max-context that loads | notes |
|---|---|---|---|
| int8 | dynamic | 262,144 | baseline |
| k8v4 | dynamic | **393,216** | production config; +50% over int8. An earlier reading of 294,912 for this row was taken while a stale container was still holding the card — see the placement section |
| k8v4 | cpu | 393,216 | encoder off the card, slower per image |
| q4_0 | dynamic | 393,216 | both K and V at 4 bits; biggest quality cost, no extra window over k8v4 |

**Load-tests are placement tests too.** Every "max-context that loads" cell was measured with a
clean card; a cell measured while a previous container still held VRAM reads lower and looks
like a hard ceiling. Before publishing a ceiling from this table, re-run it on an empty card.

When you publish a raised window, publish `ctx_size` = engine context − draft reserve
(16,384 here) and keep `max_context` at the logical value in the engine flags.

Per-token KV cost, read off the startup `kv` line: int8 at 262,144 = 3.0 GiB = 12.00 KiB/token;
k8v4 at 294,912 = 2.8 GiB = 9.96 KiB/token. So k8v4 is ~17% cheaper per token, and the same
3 GiB budget would hold ~315k tokens. Quote the KiB/token figure when proposing a window, so
the arithmetic is auditable instead of hand-waved.

## Placement decides the speed, and placement is not deterministic

Same artifact, same flags, same `--max-context`, two loads minutes apart:

| placement line | KV | warning | decode @~290k |
|---|---|---|---|
| `placed ram 0.9GiB · cuda0 13.3GiB` | 4.1 GiB | *every expert is resident* | **252 t/s** |
| `placed ram 6.9GiB · cuda0 7.3GiB` | 4.1 GiB | *an expert format the kernels do not cover* | 83–93 t/s |

The planner sizes the plan from free VRAM **at load time**, so a container from the previous
test that has not released its memory yet makes it ship ~7 GiB of experts to host RAM, where
they are fetched over PCIe every token (`pcie=13-19%`, expert-cache hit 36-59%). The engine
never goes back and re-plans. Consequences for measurement: wait until `nvidia-smi` reports
the card empty (<200 MiB) before starting, and grep the `placed` / `resident` lines of every
run before believing any tok/s number — a "cliff at 300k tokens" can be nothing but a
degenerate placement at 290k.

## Is a smaller quant a context lever? Yes — if the placement stays healthy

A 3.25 bpw per-tensor pack (GSQ-RCO IQ3_XXS, 13.3 GiB of weights vs 19.1 GiB for IQ4_XS) at
the same `k8v4` KV gives the same speed and quality with ~6 GiB less VRAM: 253.3 vs 250.0
t/s @80k, 5/5 on a small arithmetic battery, vision intact (table transcribed, mean correct).

With a **clean** card the freed VRAM does buy window. Measured on that pack at
`--max-context 393216`, placement `every expert is resident`:

| prompt | prefill | decode | needle at depth |
|---|---|---|---|
| 339k tokens (single real document) | 9,175 | **251.5** | found |
| 364k tokens (repeated corpus) | 9,077 | 211.7 | not found on duplicated text |
| 484k tokens (repeated corpus, ctx 524288) | 545 | 83.7 | found, 931 s wall |

So ~364k tokens still runs at ~212 t/s; only past ~450k does it collapse. The earlier
"83 t/s above 300k" reading came from degenerate placements, not from prompt size — see the
section above. Publish `ctx_size` = engine context − 16,384 reserve (376,832 for 393,216).

Even a healthy-placement pack still ships ~0.9 GiB of experts to host RAM, so read the
`placed` line rather than assuming zero.

## Guarding the placement in production

Because a degraded load is permanent for that process and looks identical from the outside,
run a check after load (and periodically): read the container log, and if it says
`an expert format the kernels do not cover` or `placed ram` > ~2 GiB, stop the container so
the supervisor reloads it on a free card. A ~100-line script plus a `systemd --user` timer
every 5 minutes is enough; verify it classifies both a known-good and a known-bad log before
enabling it.

## Engine-side request handling

- `--fit-max-tokens` — clamps `max_tokens` to the remaining context instead of a 400. Use
  it; then a hand-rolled clamp in the gateway only needs to cover stale client windows.
- `--answer-room auto` — keeps output room to close the thinking and answer.
- `--reasoning-budget-tokens N` — a global default budget; see the SKILL pitfall, it can
  turn a tiny request into a two-minute one.

## Things that are *not* levers here

- `--parallel 2` at full context with vision: fails to start (encoder stream or KV pools).
- `--model-cache-mib`: inert while llama-swap owns start/stop.
- The n-gram table: Basalt loads it itself (`placed n-gram table 10.7GiB`), no flag needed.
- Cold load through the supervisor is ~19-43 s including container start — budget the wait,
  and make any "wait for the load" path longer than that.

## Building the Ada fork from source (sm_89, CUDA 13 from pip wheels)

The CUDA toolkit wheels on PyPI changed name: use `nvidia-cuda-nvcc`, `nvidia-cuda-runtime`,
`nvidia-cuda-crt`, `nvidia-cuda-cublas` — **without** the `-cu13` suffix, which now resolves
only to a `0.0.1` stub. Pin **13.5.x** (e.g. `nvidia-cuda-nvcc==13.5.79`): with 13.4.92 the
bundled `ptxas` rejects the PTX 9.5 that its own `cicc` emits (`Unsupported .version 9.5;
current version is '9.4'`, even when called directly on the generated `.ptx`). Also install
`nvidia-cuda-cccl`: the cccl headers live under the CUDA include dir and
`find_package(CUDAToolkit)` fails on the missing `include/cccl` path without them.

CMake then finds the **system** CUDA 12.4 headers/libs first and mixes them with 13.x headers
(`use of enum 'cudaAtomicOperation' without previous declaration` coming from
`/usr/include/cublas_api.h`). Point it explicitly at the wheel toolkit:

```bash
CH=/tmp/basaltcuda/lib/python3.12/site-packages/nvidia/cu13
PATH=$CH/bin:$PATH CUDACXX=$CH/bin/nvcc cmake -S . -B build-ada \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBASALT_MODELS="qwen4exp" -DCMAKE_CUDA_COMPILER=$CH/bin/nvcc \
  -DCUDAToolkit_ROOT=$CH \
  -DCUDA_cublas_LIBRARY=$CH/lib/libcublas.so \
  -DCUDA_cublasLt_LIBRARY=$CH/lib/libcublasLt.so
PATH=$CH/bin:$PATH cmake --build build-ada -j8
```

New builds link `libcudart.so.13`, `libcublas.so.13` and `libcublasLt.so.13` (`ldd bin/basalt`):
copy them next to the old `.so.12` files in the directory mounted as the container's CUDA lib
path; old binaries keep working off the `.12` set.

`ptxas` for these kernels peaks above 1 GiB per process. Run from the agent terminal the build
runs in a cgroup with `memory.max = 4 GiB` and is killed with `Terminated` (rc 143) even at
`-j4`: launch it as a transient user unit with real memory instead, then poll its log:

```bash
systemd-run --user --unit=basalt-build --collect -p MemoryMax=32G /bin/bash -c \
  'cd .../basalt-ada && PATH=$CH/bin:$PATH cmake --build build-ada -j8 > /tmp/build.log 2>&1; echo rc=$? >> /tmp/build.log'
```

## Comparing two engine builds on the same host (fair A/B)

Keep the old binary as `bin/basalt.old-<commit>`, install the new one as `bin/basalt` (the
container bind-mounts the repo at `/b`), then `docker restart basalt-<port>` **one** container
so the other card keeps the old build for a live A/B. Verify what is running before measuring:

- identical argv: `docker inspect <c> --format '{{join .Config.Cmd " "}}'` on both,
- the restarted container really loads the new file: `docker exec <c> md5sum /b/bin/basalt`
  vs `md5sum bin/basalt` on the host.

Then warm up and alternate rounds old/new (≥3 each), comparing **prefill and decode separately**:
a version can gain +15 % prefill with decode unchanged. Never compare one cold take after a
restart with a warm incumbent — an idle 4090 sits at ~210 MHz and reads 30-40 % low on decode
until the clocks ramp.

## VRAM budget: what the ~8 GiB headroom does and does not buy

Steady state at `--max-context 393216`, `--kv k8v4`, all experts resident: 16.2–16.4 GiB used of
a 24.5 GiB 4090 (≈7.8 GiB free). Breakdown:

| item | size |
|---|---|
| weights (`placed cuda0`) | 13.3 GiB (+0.9 GiB in host RAM) |
| KV elastic pool, `k8v4` | 0.5–4.1 GiB (ceiling 393,216 cells ≈ 10.9 KiB/token) |
| CUDA context/buffers | ~0.6 GiB |
| n-gram table | 10.7 GiB in **host RAM** (RSS ~26 GB per process), not VRAM |

Startup logs `9124 MiB of VRAM free with everything loaded`. A one-off reading near 21 GiB on a
card serving a ~200k-token prompt is transient prompt buffers — it drops back when the request
ends; not a leak. So ">16 GiB used" is the expected cost of resident experts + max context;
never "fix" it by cutting quant or context (invariants).

Headroom pays for capacity, not speed — with every expert resident, a single request is
bandwidth-bound and extra VRAM adds no tok/s:

- **More context:** model is native to 1,048,576 (`--max-context`, default 8,192). `k8v4`
  ≈10.9 KiB/token → 1M ≈ 10.7 GiB KV, 13.3+10.7+0.6 > 24.5 GiB: does not fit. 524,288 with
  `k8v4` ≈5.7 GiB fits (~19.6 GiB total). `--kv nvfp4` ≈7.0 KiB/token (doc: opt-in, not
  measured on this model) → 1M ≈7.0 GiB, total ~20.9 GiB fits. Raising the window also means
  raising catalog `ctx_size` (published = engine ctx − 16,384 reserve) or the gateway clamp
  keeps using the old ceiling.
- **Concurrency:** `--max-running N` (1..64, default 1) gives N continuous-batching slots on one
  GPU; two full 393k conversations = 8.2 GiB KV → ~22.1 GiB total (tight but fits). Batch
  windows are sized for N at start, so more costs more memory. `--spec` stays at the pack
  default (6 for DFlash2 here). **Measured: the slots only batch with `--kv nvfp4`**; with
  `--kv k8v4` and N>1 the engine warns `--kv k8v4 with 2 slots: the slots take turns (no
  batch kernels for this K/V)` and there is no batch gain. With nvfp4 + `--max-running 2`
  (4090, 2 × 512-token requests at once): wall 7.4 s → 3.3 s, aggregate ~140 → ~300-310 tok/s;
  a single request stays ~218-223 tok/s. 3 concurrent with 2 slots ~275-281 tok/s aggregate.
  `--kv nvfp4` costs +0.004..0.008 KLD vs int8 (doc).
- **More context using host RAM:** `--max-context 1048576 --kv nvfp4 --kv-resident 131072`
  (N cells per slot in VRAM, the rest of the KV in pinned RAM; min 20,480). With
  `--max-running 2` it starts as `kv 0.8/4.5GiB cuda0 elastic slots=2 ceiling=2097152`,
  ~17.1 GB VRAM used, and a 420,046-token prompt answered 200 (prefill 10,337 t/s, 40.6 s,
  ~16 output tokens). `ctx_size` in catalog set to 1,032,192 so `/v1/models` and the gateway
  clamp use the new window. Without `--kv-resident` 1M only fits with 1 slot (~21 GiB).
- **`--ple-io ram`** (no separate flag needed for the table itself): locks the 10.7 GiB n-gram
  table in host RAM (`loaded 24.9GiB cuda0=13.3GiB ram=0.9GiB n-gram table=10.7GiB`). On NVMe
  it measured no gain: prefill 12,480 vs 12,448 t/s and decode within noise; it costs 10.7 GiB
  RAM per process and only helps if the table sits on a slow disk.

## Full 1M context: measured, and where the gateway stops you

On the 4090 with `--max-context 1048576 --kv nvfp4 --kv-resident 131072 --max-running 2`
(catalog `ctx_size` 1,032,192), a real 1,023,534-token prompt sent direct to the engine's own
port answered `finish=stop`:

| metric | value |
|---|---|
| prompt tokens (usage) | 1,023,534 |
| prefill | 8,196 t/s (124.9 s); repeat 8,390 t/s (122.0 s) |
| VRAM per card | 17.1 / 18.4 GiB of 24.5 (`kv 0.8/4.5GiB cuda0 elastic slots=2 ceiling=2097152`) |
| host RAM per engine process | 40.6 → 46 GiB (KV beyond kv-resident sits in RAM) |

Build the stress prompt by repeating generated words and read the real token count from
`usage.prompt_tokens` on a small sample first (this corpus came out at 4.27 chars/token, not the
gateway's 3.6). Set `chat_template_kwargs.enable_thinking=false` to test the window without
thinking tokens, and `cache_prompt=true` if a repeat should reuse the prefix — a direct request
without it re-prefilled the whole 1M in 122 s (`cached_tokens: 0`).

Decode speed vs prompt size, measured with ONE prompt template in every point (list 1..60,
`acc≈100 %`), 80 output tokens, thinking off, 1 slot, polling `/slots` every 100 ms and
repeating any point where another slot was processing during decode (so acceptance and GPU
contention cannot masquerade as a context effect):

| prompt tokens | prefill tok/s | decode tok/s |
|---|---:|---:|
| 15,891 | 11,498 | 467 |
| 65,081 | 11,731 | 475 |
| 130,161 | 11,246 | 410 |
| 260,318 | 10,254 | 412 |
| 390,478 | 10,500 | 390 |
| 520,636 | 10,012 | 365 |
| 650,793 | 9,465 | 377 |
| 780,950 | 8,926 | 339 |
| 911,108 | 8,737 | 348 |
| 1,015,870 | 8,455 | 314 |

No cliff: decode falls ~34 % smoothly from 65k to 1M and 1M still reads ~314 tok/s (TTFT ~120 s
is the 1M prefill). Two earlier figures were artefacts, not context: "65.4 tok/s at 1.02M" was
a 30-token prose answer with `acc=60 % dl=1.9` (and a first test with a 2-token answer read 69
t/s), and "4.6 tok/s at 1.015M" overlapped three other requests in the other slot of the same
gPU. Prose at short context reads ~195 t/s vs ~475 for the list prompt with the same flags —
acceptance, not context. Do not lower `max_context` from a single point; check for a step.

**The gateway caps usable context far below the published window.** `estimate_prompt_tokens`
counts `chars / 3.6` (`CHARS_PER_TOKEN`), and the max_tokens clamp subtracts
`1024 + thinking reserve (8192) + estimate//20`:
- prose tokenizes at ~4.3 chars/token, so the estimate overstates tokens ~19 % and the 5 % pad
  adds more → with `ctx_size` 1,032,192 the largest prompt that still gets a usable
  `max_tokens` is ~815,000 tokens;
- above that the clamp lands on `max(1, …)`: a 994,425-token prompt through `:11435` logged
  `max_tokens_clamped asked=64 budget=1 entry=gateway` and returned exactly 1 token
  (`finish=length`, content "OK") — looks like a broken model, it is the estimator.
To let clients use the whole window, count with the engine's `/tokenize` endpoint (or use a
measured chars/token ratio and drop the 5 % pad for prose); raising `ctx_size` alone does not.

## Uncensoring lever: refusal-direction bank (`--ablate`)

Basalt has no LoRA loading, so the llama.cpp adapter (`--lora`, e.g. the Heretic rank-2 LoRA) is
not usable. Its equivalent is an engine flag: `--ablate FILE` loads a controlvector GGUF and
projects the post-MoE residual stream away from it (`h ← h − (h·v)v`) on layers 1..last.
Validation: `general.architecture = controlvector`, `controlvector.model_hint = qwen4exp` when
present, tensors `direction.<layer>` as F32 of the model width (2048) for layers 1..last.

A matching bank for the GSQ-RCO Qwen4 pack is `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`
→ `qwen4-35b-a3b-cvec-nht.gguf` (0.3 MB, 39 tensors `direction.1..39`; its README reports
refusals 96.9 % → 0 % on harmful-train, 81.7 % → 1.2 % on JailbreakBench, 0/32 harmless).

The file must sit in the artifact's directory (the wrapper rewrites host paths there to
`/models/<file>`). Enable: add `"ablate": "/abs/dir/qwen4-35b-a3b-cvec-nht.gguf"` to
`server_overrides.ninfer` in catalog.json (snake_case keys render as `--kebab-case` flags),
then `llm-server update` (regenerates config.yaml and restarts the router); the next request
recreates the container. Verify in the container's startup line (`ablate=/models/...`) and the
engine log (`refusal direction: site=stream_moe layers=1..39 steered=39 (unit directions)`).
It changes model outputs (safety behaviour) and only loads when the flag is passed; revert by
removing the key and running update + restart.
