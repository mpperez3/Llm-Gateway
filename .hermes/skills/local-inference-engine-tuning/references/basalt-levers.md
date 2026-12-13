# Basalt: levers and measured ceilings (1× RTX 4090, Qwen4-35B-A3B)

Same method every row: engine `timings`, cold cache forced with a per-request nonce, 3
repetitions, medians with ranges, ~80k-token prompt unless stated.

## Hardware requirement: Ada or Blackwell, never Ampere

The Qwen4 expert path is FP8 MMA (`fp8_tma`, `model_qwen4exp_hc_fp8_mix`) and `ptxas` refuses it
below sm_89: `Feature 'mma with FP8 floating point type' requires .target sm_89 or higher`. The
project's `cmake/target_arch.cmake` says the same structurally — it accepts only `89|120|121` and
`FATAL_ERROR`s on anything else — so a 3090 (sm_86) can neither run nor build Basalt, whatever
flags you pass. Check before promising the engine on a host:

```bash
cuobjdump --list-elf bin/basalt | grep -oE 'sm_[0-9]+' | sort -u   # one sm_89 = Ada only
```

A single `sm_89` line means every card in the fleet must be Ada or newer; there is no fallback
expert path to switch on.

## Current production config (the baseline to beat)

GSQ-RCO IQ3_XXS pack (3.25 bpw per tensor, 13.3 GiB of weights), `--max-context 393216`,
`--kv k8v4`, `--spec 6`, vision dynamic, `--fit-max-tokens`, `--answer-room auto`. Published
`ctx_size` 376,832. Verified after promotion through the public gateway: 80k tokens → prefill
9,758 / decode 238 t/s; 339k-token single document → 251.5 t/s with the needle found; vision
transcribed a generated table and the computed mean was correct; 0/4 repetition loops across
prose, code, JSON and chain-of-thought. Weights occupy 14.8 GB of the card, which is what
makes the larger window possible at all.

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
