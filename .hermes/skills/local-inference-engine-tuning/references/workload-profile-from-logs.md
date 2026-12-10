# Choosing an engine from the real traffic, not from the benchmark

A tok/s table does not answer "which engine". The request log does. Do this before recommending a
switch; it takes minutes and it has decided the question every time.

## Where the data is

- `api-requests.log.YYYY-MM-DD[.partN]` next to the runtime config. The symlink can point at an old
  part after a rotation; the active file is the newest by mtime.
- The raw ring (`api-raw-requests.log`) holds the last few **full** payloads — useful for prompt
  text, useless for volume.

## Events worth reading (one JSON object per line)

| `kind` | Fields that matter |
|---|---|
| `openai_chat_request` | `payload.model`, `payload.tools_count`, `payload.stream` — the message bodies are usually stripped, so do not try to size the prompt from characters |
| `openai_chat_first_chunk` | `first_chunk_ms` = TTFT |
| `openai_chat_total` | `total_ms`, `reasoning_len`, `visible_content_len`, `finish_reason` |
| `ninfer_default_output_limit_applied` | `max_tokens` — this is the remaining context |
| `model_activity` | coarse phase transitions, useful to pair requests |

## Recovering prompt size without the bodies

When the engine defaults `max_tokens` to the remaining context, the prompt is
`configured_ctx − max_tokens`. That single subtraction gives the whole distribution:

```python
prompt_tokens = ctx - max_tokens   # e.g. 262144 - 142922 = 119,222
```

Bucket it (`<16k`, `16-64k`, `64-128k`, `128-200k`, `>200k`) and bucket TTFT too
(`<1 s` = cache hit, `1-5 s`, `5-15 s`, `15-40 s`, `>40 s`). The two histograms together are the
profile you need.

## The decision rules that came out of it

- **Cache hits dominate many workloads.** If most turns are sub-second TTFT, neither engine matters
  for them; optimise the cold ones.
- **Prefill decides long-prompt traffic.** When the median prompt is tens of thousands of tokens and a
  fifth or more of the turns sit 15-40 s in TTFT, the engine with 45-56% faster prefill cuts more wall
  clock than any decode difference: compute `prompt/prefill_tps + out/decode_tps` per engine for the
  p50 and p90 prompt and compare the totals, not the tok/s.
- **Decode decides short prompts.** With a few-thousand-token prompt the prefill advantage is noise
  and the decode leader wins.
- **Report the trade in seconds per turn**, which is what the user feels, and say which share of
  turns is affected.

## Pitfalls

- Reasoning-heavy, tool-calling traffic inflates `completion_tokens` far above `visible_content_len`;
  size expectations from `reasoning_len` (p90 can be ~10x the median) or the timeout math will be wrong.
- A day of log with no real traffic (only unload/health events) says nothing — check for actual
  completion events before quoting a profile.
