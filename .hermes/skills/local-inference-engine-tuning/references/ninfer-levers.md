# NInfer lever matrix on 24 GiB Ada (measured)

Host: 2x RTX 4090 24 GiB (sm_89), Ryzen 9 7950X3D, 187 GiB RAM, PCIe 4.0 x16.
Numbers below were measured on this box, same prompt set, greedy, 1024 output tokens. They age:
re-measure before quoting them to the user.

## Companion artifacts (the "attached file" pattern)

Newer engines split a model across several files; the main artifact alone is incomplete.

| File | Role | How to attach |
|---|---|---|
| main `.ninfer` (~20 GiB for a 35B A3B at IQ4_XS) | weights + inline MTP block + proposal head + vision tower | base artifact |
| n-gram table (~10.7 GiB IQ4_NL, ~20 GiB Q8_0) | PLE / context-lookup rows, **not** inside the artifact | `--ngram-table PATH --ngram-residency ram [--ngram-lock]` |
| external drafter (DFlash2, ~0.75 GiB safetensors) | must be *injected* into the artifact first | `scripts.pods.attach_dflash2 --base ... --safetensors ... --config ... --matrix-format q8_0 --output ...` |
| loop adapter | depth-recurrence overlay: core layers run 3x per token (72 layer visits vs 40) | `--loop-adapter PATH` — measured here at max context: −40% code, −43% real prompts, −42% decode at 165 k, −52% prefill. Its measured quality gain on this artifact is 0.13% NLL; treat it as a quality curiosity, not a lever |

Rules that generalise:

- The artifact **names** its table format. A Q8_0 table will not substitute for an IQ4_NL one; check the format before downloading 20 GiB.
- `--ngram-residency ram-hot` needs a hot profile (`ninfer-ngram-profile`); without it startup fails. Plain `ram` + `--ngram-lock` is the safe choice.
- The injection script needs `numpy`, `torch` and `gguf`; a container image without them is not enough, so build a scratch venv (see `python-env-radar`) and run it from a sparse clone of the engine repo — it imports `scripts.pods.*` and `tools.*` from the source tree.
- Companion files often live outside the model directory. A supervisor wrapper must mount them and rewrite host paths to in-container paths, or the flag points at nothing.
- A released fetch/convert helper can target the **wrong checkpoint**: one shipped `mtp_fetch` hardcoded the predecessor's repo, so the documented command would have injected another model's drafter. Before trusting a companion artifact, print the tool's source repo and the fetched manifest's tensor geometry, and patch the repo constant in a scratch clone rather than the binary.

## Levers that paid off

| Lever | Effect measured |
|---|---|
| `--prefill-chunk 4096` | +21% prefill at 165 k context, +27% at 244 k vs 1024. Above 4096 the engine caps (identical numbers and identical free VRAM at 8192). |
| automatic MTP drafting + `--lookup-ngram 15` | acceptance 0.66 → 0.68; enables n-gram copy proposals on top of the draft block |
| `--kv-dtype rk8v4` + explicit `--kv-resident 81920` | ~700 MiB more KV blocks on the GPU than `auto` (280 MiB), +2.4% decode at 165 k. Capped by free VRAM, not by the flag. |
| `--derive-session-keys` + `--auto-long-anchors` | second turn over 35 k of context: 51 new tokens, 35,242 cached, wall time 5.7 s → 1.7 s |
| KV dtype `int8` → `rk8v4` | frees ~0.7 GiB of KV at 262 k, decode unchanged |

## Levers that fail on this card (with the failure, not a theory)

| Lever | Result |
|---|---|
| `--kv-resident all` at 262,144 | `cudaMalloc failed: cudaErrorMemoryAllocation` even with rk8v4, chunk 512 and state slots 0 |
| injected DFlash2 drafter at 262,144 | OOM at CUDA-graph prep (`cublasCreate failed`), also with chunk 1024 + `--device-state-slots 0` |
| `--spec mtp --draft-tokens 3` | slower than automatic 2 drafts (317 vs 329 tok/s) and it disables n-gram proposals |
| `--draft-min-p 0.5` without `--spec` | no-op: identical throughput and acceptance |
| `--device-state-slots 2` | does not fit (781 MiB each) with a 20 GiB model at 262 k |
| `--expert-residency host` | fits 1 M context but decodes at roughly half the speed — only for context-first use |

## Bring-up: prebuilt engine binary on this host (Halocline worked example)

Order that works, and the failure each step removes:

1. Extract the tarball; `bin/<engine> --version` needs the project CUDA runtime: `LD_LIBRARY_PATH=~/.local/opt/llm-server/cuda/lib64:…/cuda/lib` (the host ships only the driver).
2. Its Python server wants a venv: `uv venv lib/<engine>/.venv --python 3.11 && uv pip install -r lib/<engine>/requirements.txt`.
3. Run it in a container, not on the host: the binary demanded **glibc 2.43** (host has it, the inference image does not) and needs `--ulimit memlock=-1` (host hard limit is 8 MiB → the engine reports `RAM ran out loading` with 40 GB free). Recipe: base `ubuntu:26.04`, mount the extracted tree and the project `cuda/lib64` as `/cuda`, `-e LD_LIBRARY_PATH=/cuda`, `-e CUDA_VISIBLE_DEVICES=<n>`, `--gpus device=<n> --ipc=host`, and point `--python` at the venv inside the mount.
4. Pass the RAM escape hatch: `--mmap-experts` (default is a page-locked resident copy of the experts, which is what the memlock error is about).
5. Serve from **NVMe**: `--ple-io direct` (default) reads the n-gram table in 4 KiB random reads, which on a rotational disk cost ~15x decode.
6. Bench with the stream method below, not `timings` (this engine returns only `usage`).

## Storage tier (measured)

Same NInfer artifact and table, same flags, only the disk changed:

| | HDD (`/home`, rotational) | NVMe |
|---|--:|--:|
| model load | 1m51s (193 MB/s) | 6.4 s (3.13 GB/s) |
| engine ready | 2m05 | 16.9 s |
| code / 8 prompts / 165 k decode | 350.6 / 333.1 / 285.6 | 351.2 / 332.4 / 284.6 |

So: no decode difference (the table is `mlock`ed, it never touches disk mid-run), a 7.4x startup gain, and — for engines that do read their table per prompt — a catastrophic loss on rotational media. Point catalog entries at the NVMe copy once it exists.

## Cross-engine measurement

Not every engine returns a `timings` block (Halocline returns only `usage`). To compare engines the number
must come from the same place on both sides, so measure the stream: TTFT from the first token-bearing delta,
and decode t/s as `(completion_tokens - 1) / (t_last - t_first)` using the server's own token count.

- **Stream chunks are not tokens.** With speculative decoding one delta carries several verified tokens;
  counting chunks under-reports decode by the tokens-per-chunk factor (measured here: 144 vs 329 tok/s on the
  same run, 2.3 tokens per chunk). Always prefer `usage.completion_tokens` over a chunk count, and say which
  basis a number came from.
- Validate the client-side number against an engine that *does* report timings before using it on one that
  does not: agreement within noise (350.6 vs 350.6, 333 vs 329 here) is the calibration.

## Assumed-vs-measured ceiling

Configured `max-context 262144` but the engine reserves a draft pool (16,384 positions), so usable
input is ~244.5 k tokens. Beyond that it does not error: it truncates and serves the **tail**,
reporting only the remainder in `prompt_n`/`usage`. Probe the ceiling by sending growing prompts of
real text and watching `prompt_n`, never by trusting the configured value.

## Engine selection for Qwen4-class models

- Engines gated on a compute capability (e.g. Blackwell-only sm_120) will not run on Ada sm_89, whatever their published tok/s; check the requirement line before downloading a quant pack.
- The Ada-capable alternatives are forks pinned to an older engine version — their numbers do not transfer from the newer release they forked from.
- Mainline llama.cpp absorbing the architecture is the fallback yardstick: community 4090 figures for the same model were roughly half of what the tuned engine gave here.

### Roster for sm_89 (checked 2026-12)

| Engine | Ada (sm_89)? | How you get it | Published 4090 decode |
|---|---|---|---|
| Basalt | no — sm_120 only, Ada only as an expert-tier peer behind a Blackwell main card | — | not runnable |
| **Halocline** (`T-Crypt/halocline`, fork of Basalt v0.4.1, sm_89-only kernels) | yes | **prebuilt** linux-x64 tarball 48 MB per release; `halocline serve PACK.halo`; needs a GGUF→`.halo` conversion; packs 31.5 GiB (IQ4_XS) / 50 GiB (Q6_K_XL) | author: UD-IQ4_XS **208/246/198** tok/s on its three fixtures, prefill 11.5-12.1k, int8 KV, `--spec 8`, at 262,144. **Measured here on UD-Q6_K_XL: 165.6 real prompts / 154.8 code / 150.1 at 165 k / 188.2 at 244 k / 200.8 second turn / vision 1.5 s** — loses to NInfer everywhere except prefilling 244 k (tie) |
| **Basalt-Ada** (`KurrynDev13/Basalt-Ada`, 75 commits ahead of upstream 0.7.0 line) | yes | build from source (C++/CUDA, cmake) with `-DBASALT_MODELS=qwen4exp`; convert GGUF→`.basalt` with `--compat-bf16`, then `--into` + `--dflash2` to attach the drafter | **measured here at UD-IQ4_XS, 262,144: 344.0 tok/s real prompts (3 passes, range ±0.4), 267.8 at 165 k, 244.4 at 244 k, prefill 11.2k/11.1k, TTFT 14.8 s/22.1 s, vision 0.46 s, 20.3 GB VRAM** |
| Strata `qwen4exp` | yes, but only on an **unmerged PR head** | build that branch | 257.5 tok/s with MTP but at **UD-IQ3_XXS** (lower quant), 13.2 GiB experts |
| llama.cpp master | yes | `model: qwen4` merged | ~158 tok/s with MTP, 32K ctx |

Lessons from the scan:

- Forum claims worth ignoring: engine-unknown "1,300 tok/s" prose claims, and any row without its quant + context + flags.
- The quality lever that does exist on Ada is Halocline's **UD-Q6_K_XL at 262,144** (177-207 tok/s, KLD 0.027 vs 0.066 for IQ4_XS): a real upgrade over IQ4_XS on the same card, bought with ~40% of the speed. Under NInfer that quant does not fit with device experts.
- Engines that gate on a newer compute capability advertise the best numbers and are the ones you cannot run; check the gate first, then compare.
- Forum "experimental engine" posts are worth mining for *levers* even when the engine itself is unusable: e.g. W4A4 activations only for prefill (decode at 16-bit) because 4-bit activations hurt accuracy; engrma/table-on-SSD only matters when VRAM cannot hold it; decode is bandwidth-starved, so memory clock beats core clock.

## Two engines, same quant, same card: what actually separates them

Qwen4-35B-A3B UD-IQ4_XS, one 4090, 262,144, 3 passes per engine on the project's 8 real prompts
(per-engine spread <0.5%, so the deltas below are real):

| Metric | NInfer-all | Basalt-Ada |
|---|--:|--:|
| decode, 8 real prompts | 333.2 | **344.0** |
| decode at 165 k | **285.1** | 267.8 |
| decode at 244 k | 238.9 | **244.4** |
| prefill at 165 k | 7.6 k | **11.2 k** |
| prefill at 244 k | 7.1 k | **11.1 k** |
| TTFT 165 k / 244 k | 21.6 s / 34.5 s | **14.8 s / 22.1 s** |
| vision, 640×360 | 0.40 s | 0.46 s |
| VRAM | 23.9 GB | **20.3 GB** |

Reading it:

- **Decode is a wash (±3-6%); prefill is 45-56% apart.** For agentic traffic the prefill wins the turn:
  prompt 244 k + 256 tokens out is 23.2 s on the fast-prefill engine vs 35.6 s — 35% less wall clock.
- Never quote one workload's best case as "the engine's speed": the same Basalt build reads 489 tok/s on a
  short single prompt (75-80% draft acceptance) and 344 on the real set.
- The fork that ports the kernels to the target arch is worth 55% over the other port of the same engine
  family; two "Basalt for sm_89" builds are not interchangeable.
- Publish both and route by need rather than picking one: the fast-prefill engine for long prompts, the
  other for short-context decode and as the warm fallback. Deployment recipe: `references/multi-engine-publish.md`.
