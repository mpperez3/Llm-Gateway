"""The containerised-engine renderer must honor a per-model wrapper selection.

A Qwen4 model can be served by Basalt-Ada instead of NInfer: same catalog shape
(container wrapper + flags), different shim. `server_overrides.ninfer.wrapper`
picks the shim and must not be rendered as an engine flag.
"""
from __future__ import annotations

import os
import shlex

import pytest

from llamacpp_stack.cli.models import ManagedModel
from llamacpp_stack.cli.server_commands import build_ninfer_server_command


def _model(**overrides) -> ManagedModel:
    payload = {
        "model_id": "Qwen4-35B-A3B-Basalt",
        "repo_id": "local/qwen4-basalt",
        "quant": "ud-iq4_xs",
        "filename": "Qwen4-35B-A3B-UD-IQ4_XS.basalt",
        "local_path": "/models/Qwen4-35B-A3B-UD-IQ4_XS.basalt",
        "backend": "ninfer",
        "ctx_size": 262144,
        "server_overrides": {"replicas": 0, "ninfer": dict(overrides)},
    }
    return ManagedModel(**payload)


def test_wrapper_defaults_to_ninfer_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NINFER_SERVER_BIN", raising=False)
    cmd = build_ninfer_server_command(_model(max_context=262144, kv="int8"), port="18090")
    argv = [os.path.basename(part) for part in cmd]
    assert shlex.split(" ".join(shlex.quote(p) for p in cmd))[0].endswith("ninfer-server")
    assert argv[0] == "ninfer-server"
    assert "--wrapper" not in cmd


def test_wrapper_override_selects_basalt_and_is_not_a_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NINFER_SERVER_BIN", raising=False)
    cmd = build_ninfer_server_command(
        _model(wrapper="basalt-server", model_id="qwen4", max_context=262144, kv="int8", spec=8),
        port="18099",
    )
    assert os.path.basename(cmd[0]) == "basalt-server"
    assert "wrapper" not in cmd
    assert "--wrapper" not in cmd
    assert "--model-id" in cmd and cmd[cmd.index("--model-id") + 1] == "qwen4"
    assert "--artifact" in cmd
    assert cmd[cmd.index("--artifact") + 1] == "/models/Qwen4-35B-A3B-UD-IQ4_XS.basalt"
    assert "--kv" in cmd and cmd[cmd.index("--kv") + 1] == "int8"
    assert "--spec" in cmd and cmd[cmd.index("--spec") + 1] == "8"


def test_wrapper_override_wins_over_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NINFER_SERVER_BIN", "ninfer-server")
    cmd = build_ninfer_server_command(_model(wrapper="basalt-server"), port="18099")
    assert os.path.basename(cmd[0]) == "basalt-server"
