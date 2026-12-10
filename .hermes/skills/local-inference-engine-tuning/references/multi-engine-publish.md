# Publishing a second engine next to the existing one

Goal: two engines serving the same model, one per card, both reachable through the supervisor
(`llama-swap`) under their own model ids, with the winner as the default alias. Applies to any
container-family engine that takes `--port/--artifact/--gpu` plus engine flags.

## 1. Wrapper: pick the engine from the artifact, not from the catalog

Add one dispatch at the TOP of the existing container wrapper, before it parses arguments:

```bash
for a in "$@"; do
  if [[ "$a" == *.basalt ]]; then exec /path/to/other-engine-server "$@"; fi
done
set -euo pipefail   # ... then the normal parse
```

- It must run **before** the argument loop. After the loop `"$@"` has been shifted away and the
delegate receives an empty command line (`--port and --artifact are required`).
- The artifact extension then *is* the engine selector, so no new backend has to be added to the
project's renderer.
- If the renderer does support a `wrapper` key in the model overrides, that also works — but only
after the deployed copy of the package is updated (see §4).

## 2. Catalog entry shape

Same fields as the incumbent model; only the override block changes:

```json
"backend": "ninfer",
"server_overrides": {"replicas": 0, "ninfer": {
   "gpu": 0, "model_id": "qwen4",
   "max_context": 262144, "kv": "int8", "spec": 8,
   "vision": "dynamic", "resident_experts": true}}
```

- **Do not pin `gpu` in the entry.** A hard pin defeats placement: the renderer already publishes a
  route variant per card and the gateway sends the request to the free one. With two packs of ~20-24
  GiB the two engines cannot share a 24 GiB card, so "one model per card" is physics, not a layout
  decision — when both are warm they sit one per card, and the idle TTL frees the card afterwards.
  If the user asks why each card shows a different model, that is the answer; pin only when a model
  must never move.
- Put the plain alias (`qwen4`) on the engine you want clients to get by default, and a
  distinguishing alias (`qwen4-ninfer`) on the fallback.
- **Engine flags are not portable.** Copying the incumbent's `max_pending_requests` /
  `pending_timeout_ms` into a different engine aborts its start with
  `command line: --X is not an engine flag`. Keep only what that engine's `serve --help` lists.
- `model_id` in the override block is what the supervisor rewrites `model` to; without it the engine
  answers with its own default name.

## 3. Publish sequence

1. Snapshot catalog + settings + runtime config.
2. Merge the entry by `model_id` (never rewrite the file).
3. Regenerate, restart the router, wait for `/v1/models`.
4. Verify **per model**: a real completion through the public port, the context the gateway reports,
   and one image request (vision is a capability, not a checkbox — an empty answer at a low
   `max_tokens` is the thinking budget, not a broken projector).
5. Preload both so the fallback is warm, then confirm which container sits on which card.

## 4. The pitfall that eats an hour

`llm-server` imports the **installed copy** of its own package (`LLM_SERVER_PYTHONPATH`, typically
`~/.local/opt/llm-server/python/llamacpp_stack/`), not the repo you are editing. A patched renderer
in the repo changes nothing: the regenerated runtime config keeps the old command. Either replicate
the patch in the installed copy or re-run the installer, then re-read the generated `config.yaml` and
verify the command line changed before diagnosing anything else.

Secondary: the wrapper must not depend on `$HOME` or on `docker` being on a short `PATH` if the
supervisor sanitizes the environment — resolve the cache dir with a default and call docker by
absolute path.

## 5. Auth and exposure, verify before claiming

- The gateway trusts **loopback**: requests from 127.0.0.1 skip the API key, remote ones get 401.
  A local `curl` returning 200 proves nothing about remote clients — read the auth gate in the code
  or test from another host before telling the user "the service is open but protected".
- The router port (what desktop clients use) is a separate entry point with its own exposure; say
  which of the two you opened.

## 6. Client↔engine format compatibility (this breaks first)

Real traffic is shaped by the client, not by the engine. Before calling an engine good, replay it:

- **Reasoning effort, in three shapes.** Captured agent traffic sends `reasoning.effort: "medium"`, but the flat OpenAI-SDK form `reasoning_effort: "medium"` and `chat_template_kwargs: {reasoning_effort: "medium"}` reach the engine the same way. Qwen4 templates accept only `xhigh/high/low/off` and answer `400 Unexpected reasoning effort medium`; remap `medium → high` for that family only, across all three shapes, and log the rewrite with the shape it came from. Fixing only the nested form looks correct in the logs and leaves the real client failing.
- **Confirm with the client, not only with curl.** Agent clients cache a per-session `model_override` (`{model, provider, base_url}`) and fall back to a different model on a rejected format; they will keep reporting the old failure after the server is fixed. Ask the peer which `base_url` and model it has cached, have it retry against the real endpoint and quote the exact JSON it sends. A server-side 200 from your own shell does not close that loop. Keep each message to **one** question: a multi-part debate prompt to a peer agent tends to exceed the call timeout, while a single factual ask comes back in seconds — a timeout there is not proof the peer is down.
- **Fix every entry point.** The policy gateway and the router guard are different processes: patch
  one and the other keeps answering 400, after which the client silently falls back to another model
  ("Model fallback: … request format rejected"). Either fix both or tell the user which port is fixed.
- **The guard exists twice.** `cli/gateway.py` and `_cli_impl.py` both define `GuardHandler._proxy`
  and the CLI dispatches to the second one; patching the first changes nothing observable. Prove the
  new path ran with a log event, never by reading your own diff.
- **Tool types are a capability gate.** NInfer rejects `tool type 'custom'` (`tool_type_not_supported`),
  so a client that sends custom tools can only use the engine that declares them. Read the tools of
  the captured request, not the sample in the docs.

## 7. Choosing the engine per request instead of pinning an alias

An alias binds a name to one engine forever. To let the supervisor choose, add a *model group* in the
settings (`experimental.model_groups`) and pick the member per request:

1. **Capability filter** — drop members whose declared `tool_types` cannot serve the request's tools.
2. **Predicted latency** — `prompt_tokens / prefill_tps + output_tokens / decode_tps`, with the rates
   measured here and stored per member. Keep `decode_tps_cached` separate (a continuation is served
   from the context cache, so its prompt read is ~0) and `decode_tps_long` (decode degrades past ~140k).
3. Skip unavailable members and log the decision (`model_group_selected` with the reason) so the
   choice is auditable.

Caveat: a policy in the gateway only covers clients that use it. Agent clients that hit the router
port bypass it and keep the static alias, which then has to point at the engine you would pick
anyway.

## 8. Validate quality on the captured real conversations

The repo keeps real payloads under `tests/fixtures/gateway_raw_examples/` (Responses-API shape, ~28
tools). Replay them through the public path and check what a hallucination would look like:

- every `function_call` name is in the request's `tools`, every `arguments` string parses as JSON
- paths quoted in the answer exist in the repo (regex `(?:[\w.-]+/)+[\w.-]+\.(py|md|json|yaml|toml)`)
- the answer continues the real handoff instead of inventing tasks

Read `prompt_n` first: a captured conversation can be much larger than the served context (one here
was 563k tokens against a 262k window) and then it is a context limit, not a quality problem. Report
"could not accept the request" separately from "answered badly".

## 9. Publish the *usable* window, and clamp what clients ask for

A model whose engine reserves positions (draft pool, checkpoints) has a usable input smaller than its
configured context, and clients compute `max_tokens = window − prompt` from whatever number they hold.
Left alone this produces a 400 the client reports as an engine failure
(`request exceeds the context window: prompt (X tokens) + max tokens (Y) exceeds the context (Z)`).

Two changes, both cheap, and you want both:

1. **Advertise the usable number.** Keep the engine at its logical maximum through the override
   (`server_overrides.<engine>.max_context`) and set the catalog's `ctx_size` to
   `max_context − reserve` (e.g. 262144 → 245760). The gateway publishes `ctx_size`; the router port
   publishes **no context at all**, so a client reading models there has nothing to discover.
2. **Clamp in the request path.** In the same compat shim that remaps engine-rejected fields, clamp
   `max_tokens` / `max_output_tokens` / `max_completion_tokens` to
   `usable − estimated_prompt − safety` and log `max_tokens_clamped`. A stale client then gets a
   shortened answer instead of a hard failure, which is what "it should detect it by itself" means
   in practice: the client cannot be relied on to refresh, and a global `model.context_length` pin
   in its config beats live discovery.

Verify with the shape that failed: a ~160k-token prompt plus `max_tokens` at the old ceiling must
return 200 on **both** entry points, and a normal short request must come back untouched (the clamp
must not fire).

**The clamp is a soft net, not the fix.** The prompt estimator reads only
`messages`/`instructions`/`input`; **tool schemas are not in any of them**, and real agent traffic
carries 20-30 tools whose JSON runs to hundreds of KB. The estimate then under-counts by tens of
thousands of tokens, the clamp fires and looks correct in the log, and the engine still answers 400.
Symptom to recognise: `max_tokens_clamped` is present **and** the request failed.

The exact net is the engine's own count. Its refusal quotes it: `prompt (175865 tokens) + max tokens
(106147)`. Parse that number out of the 400 body and re-send the same request once with
`max_tokens = usable − N` (cap it at the client's value, never raise it), logging
`max_tokens_reclamped_from_engine` with `engine_prompt_tokens`. That number is exact, already
includes the tools and any images, and needs no estimate at all — so it also covers prompts whose
chars-per-token ratio differs from the one the estimator assumes (agent traffic measured 4.5
chars/token against an estimator built on 3.6, which is why over-counting is the safe direction for
the clamp and the engine count is the safe direction for the retry).

Adversarial shape worth keeping as the regression case: big prompt **plus** 200 KB+ of tool schemas
**plus** `max_tokens` at the old ceiling. It must end in 200 after the retry, with the reclamp event
showing the real prompt size — and if it 400s, the retry is not wired into the entry point you think
it is (the guard exists twice, §6).

## 10. Tests when the project venv is unusable

If `uv run pytest` fails because the project `.venv` is not writable, point uv at a scratch
environment instead of touching the repo:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/llm-test-venv uv run --python 3.12 pytest -q <relevant test files>
```

Add one test per behavior you introduced (wrapper default, override wins, override not rendered as a
flag) and run the routing/rendering tests next to it.
