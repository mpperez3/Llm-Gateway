# Replica routing diagnostics

Run from the llamacpp-stack project root.

## Recent route decisions

```bash
python3 - <<'PY'
import json
p="~/.local/state/llm-server/api-requests.log"
p=p.replace("~", __import__("os").path.expanduser("~"))
rows=[json.loads(l) for l in open(p) if '"openai_chat_route_decision"' in l]
for r in rows[-10:]:
    print(r.get("ts"), r.get("request_id"), r.get("upstream_model"), r.get("affinity_key"))
PY
```

## Live replica state

```bash
curl -s http://127.0.0.1:11435/api/replicas | jq '.configured[] | select(.model|contains("IQ3S"))'
```

## Rendered capacity

```bash
python3 - <<'PY'
import yaml
p=__import__("os").path.expanduser("~/.local/state/llm-server/config.yaml")
d=yaml.safe_load(open(p))
for k,v in (d.get("models") or {}).items():
    if "IQ3S-NInfer" in k:
        print(k, "->", v.get("cmd"))
PY
```

## Spill and round-robin events

```bash
grep -h "replica_spill_concurrent\|replica_round_robin" ~/.local/state/llm-server/api-requests.log* | tail -20
```

## Interpretation

- Same `affinity_key` means the requests are treated as one conversation.
- `upstream_model` staying on the owner with active count below capacity is expected.
- Spill only appears when the owner has no free lane.
- If a ninfer model renders as `llama-server` instead of `ninfer-server` in the config, check `_normalize_model_backend` for `.ninfer` extension handling and verify the catalog `backend` field is `"ninfer"`.
- If `render_llamaswap_config` uses `build_llama_server_command` from `_cli_impl` instead of `server_commands`, the ninfer check is missing. Verify the import at line ~26114 succeeded (wrapped in try/except).
- If the rendered command uses `--ninfer` flag with llama-server, the config renderer is using the wrong code path. The `build_llama_server_command` in `server_commands.py` checks `if _model_backend(model) == "ninfer"` and delegates to `build_ninfer_server_command`.
- After a heimdall-to-llm-server migration, the `build_llama_server_command` import may fail silently if `server_commands` has a missing dependency. Check `python -c "from llamacpp_stack.cli.server_commands import build_llama_server_command; print('ok')"`.
- Verify the remote is using the deployed code, not a stale `~/llamacpp_stack/` (underscore) directory. The .venv editable finder maps to `~/llamacpp-stack/llamacpp_stack/`, but `python -m llamacpp_stack.cli` resolves from the current working directory first. Always `cd ~/llamacpp-stack` before running.
