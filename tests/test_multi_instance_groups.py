"""Opt-in multi-instance groups: several routes of one model loaded at once.

llama-swap stops the serving route as soon as a sibling route is requested unless
the members share a group with ``swap: false``. That made a KV warm-up evict the
live route, so every switch paid a full weight reload. These tests pin the group
that fixes it: membership derived from the routes actually written, the switch
read at write time, and no group at all when the opt-in is off.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from llamacpp_stack import _cli_impl
from llamacpp_stack.cli import replica as R

BASE = "Qwen3.8-27B-IQ3S-NInfer"


def _write(path: Path, data: dict, *, allow_shrink: bool = True) -> None:
    R._write_config_atomic(path, data, allow_shrink=allow_shrink)


def _models(*route_ids: str) -> dict:
    return {
        str(rid): {"cmd": "llama-server --model x", "checkEndpoint": "/health", "ttl": 60}
        for rid in route_ids
    }


class PoolStemTests(unittest.TestCase):
    def test_strips_the_gpu_variant_suffix(self):
        self.assertEqual(R.pool_stem(f"{BASE}__gpu3"), BASE)

    def test_strips_the_replica_suffix(self):
        self.assertEqual(R.pool_stem(f"{BASE}__replica_1"), BASE)

    def test_leaves_a_plain_route_untouched(self):
        self.assertEqual(R.pool_stem(BASE), BASE)

    def test_the_router_helper_agrees_with_the_writer_helper(self):
        for route_id in (BASE, f"{BASE}__gpu0", f"{BASE}__replica_1"):
            self.assertEqual(_cli_impl._route_pool_stem(route_id), R.pool_stem(route_id))


class RefreshGroupsTests(unittest.TestCase):
    def test_no_group_when_the_opt_in_is_off(self):
        data = {"models": _models(BASE, f"{BASE}__gpu0")}
        with mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=False):
            R.refresh_multi_instance_groups(data)
        self.assertNotIn("groups", data)

    def test_group_disappears_when_the_opt_in_is_turned_off(self):
        data = {
            "models": _models(BASE, f"{BASE}__gpu0"),
            "groups": {"stale__pool": {"swap": True, "members": [BASE]}},
        }
        with mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=False):
            R.refresh_multi_instance_groups(data)
        self.assertNotIn("groups", data)

    def test_group_keeps_every_route_of_the_same_model(self):
        data = {"models": _models(BASE, f"{BASE}__gpu0", f"{BASE}__gpu1", f"{BASE}__replica_0")}
        with mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=True):
            R.refresh_multi_instance_groups(data)
        group = data["groups"][f"{BASE}__pool"]
        self.assertFalse(group["swap"])
        self.assertFalse(group["exclusive"])
        self.assertEqual(
            sorted(group["members"]),
            sorted([BASE, f"{BASE}__gpu0", f"{BASE}__gpu1", f"{BASE}__replica_0"]),
        )

    def test_a_lone_route_gets_no_group(self):
        data = {"models": _models(BASE)}
        with mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=True):
            R.refresh_multi_instance_groups(data)
        self.assertNotIn("groups", data)

    def test_two_models_get_one_group_each(self):
        other = "Other-Model"
        data = {"models": _models(BASE, f"{BASE}__gpu0", other, f"{other}__gpu0")}
        with mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=True):
            R.refresh_multi_instance_groups(data)
        self.assertEqual(sorted(data["groups"]), sorted([f"{BASE}__pool", f"{other}__pool"]))


class WrittenConfigTests(unittest.TestCase):
    """The group has to reach disk through the writer every code path uses."""

    def test_writer_emits_the_group_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            with mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=True):
                _write(path, {"models": _models(BASE, f"{BASE}__gpu0")})
            written = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertIn(f"{BASE}__pool", written["groups"])
        self.assertFalse(written["groups"][f"{BASE}__pool"]["swap"])

    def test_writer_leaves_the_file_without_groups_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            with mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=False):
                _write(path, {"models": _models(BASE, f"{BASE}__gpu0")})
            written = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertNotIn("groups", written)

    def test_a_single_route_keep_writer_does_not_add_a_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            with mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=True):
                _write(path, {"models": _models(BASE)}, allow_shrink=False)
                _write(
                    path,
                    {"models": _models(BASE, f"{BASE}__gpu0")},
                    allow_shrink=False,
                )
            written = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertIn(f"{BASE}__pool", written["groups"])


class WarmTargetCardTests(unittest.TestCase):
    """A spare only helps on cards the owner does not already fill."""

    def test_reads_the_card_set_of_each_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            data = {
                "models": {
                    BASE: {"cmd": "/usr/bin/env CUDA_VISIBLE_DEVICES=0 ninfer-server --port ${PORT}"},
                    f"{BASE}__gpu3": {"cmd": "/usr/bin/env CUDA_VISIBLE_DEVICES=3 ninfer-server --port ${PORT}"},
                    f"{BASE}__gpu45": {"cmd": "/usr/bin/env CUDA_VISIBLE_DEVICES=4,5 vllm-server --port ${PORT}"},
                }
            }
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            sets = _cli_impl._route_cuda_gpu_sets(path)
        self.assertEqual(sets[BASE], {0})
        self.assertEqual(sets[f"{BASE}__gpu3"], {3})
        self.assertEqual(sets[f"{BASE}__gpu45"], {4, 5})

    def test_a_route_without_the_env_prefix_is_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(
                yaml.safe_dump({"models": {BASE: {"cmd": "llama-server --port ${PORT}"}}}),
                encoding="utf-8",
            )
            sets = _cli_impl._route_cuda_gpu_sets(path)
        self.assertEqual(sets, {})

    def test_a_missing_config_is_not_an_error(self):
        self.assertEqual(_cli_impl._route_cuda_gpu_sets("/nonexistent/config.yaml"), {})


class WarmSpareTests(unittest.TestCase):
    """Which sibling route gets the warm copy, and when it is skipped."""

    PAYLOAD = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hola"},
        ]
    }

    def setUp(self):
        _cli_impl._SPARE_WARM_LAST.clear()

    def _model(self):
        return _cli_impl.ManagedModel(
            model_id=BASE,
            repo_id="local/Qwen3.8-27B-IQ3S",
            quant="IQ3_S",
            filename="model.ninfer",
            local_path="/models/Qwen3.8-27B-IQ3S",
            ctx_size=262144,
            tensor_split="",
            server_overrides={"engine": "ninfer", "gpu": 0},
        )

    def _ports(self):
        return {BASE: 18080, f"{BASE}__gpu0": 18081, f"{BASE}__gpu1": 18082}

    def _gpus(self):
        return {BASE: {0}, f"{BASE}__gpu0": {0}, f"{BASE}__gpu1": {1}}

    def test_skips_the_spare_pinned_to_the_owner_card(self):
        with (
            mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=True),
            mock.patch.object(_cli_impl, "get_config_model_port_map", return_value=self._ports()),
            mock.patch.object(_cli_impl, "_route_cuda_gpu_sets", return_value=self._gpus()),
            mock.patch.object(_cli_impl.REPLICA_ROUTER_STATE, "warm_replica_async") as warm,
        ):
            warmed = _cli_impl._warm_spare_for_base(self._model(), self.PAYLOAD, {}, swap_port=11436)
        self.assertEqual(warmed, f"{BASE}__gpu1")
        self.assertEqual(warm.call_count, 1)
        self.assertEqual(warm.call_args[0][1], f"{BASE}__gpu1")
        self.assertEqual(warm.call_args[1]["port"], 11436)
        self.assertTrue(warm.call_args[1]["rewrite_model"])

    def test_a_first_turn_is_not_worth_warming(self):
        with (
            mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=True),
            mock.patch.object(_cli_impl, "get_config_model_port_map", return_value=self._ports()),
            mock.patch.object(_cli_impl.REPLICA_ROUTER_STATE, "warm_replica_async") as warm,
        ):
            warmed = _cli_impl._warm_spare_for_base(
                self._model(), {"messages": [{"role": "user", "content": "solo"}]}, {}
            )
        self.assertIsNone(warmed)
        self.assertEqual(warm.call_count, 0)

    def test_nothing_happens_when_the_opt_in_is_off(self):
        with (
            mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=False),
            mock.patch.object(_cli_impl.REPLICA_ROUTER_STATE, "warm_replica_async") as warm,
        ):
            warmed = _cli_impl._warm_spare_for_base(self._model(), self.PAYLOAD, {})
        self.assertIsNone(warmed)
        self.assertEqual(warm.call_count, 0)

    def test_the_same_spare_is_not_warmed_twice_within_the_cooldown(self):
        with (
            mock.patch.object(_cli_impl, "_multi_instance_groups_enabled", return_value=True),
            mock.patch.object(_cli_impl, "get_config_model_port_map", return_value=self._ports()),
            mock.patch.object(_cli_impl, "_route_cuda_gpu_sets", return_value=self._gpus()),
            mock.patch.object(_cli_impl.REPLICA_ROUTER_STATE, "warm_replica_async") as warm,
        ):
            first = _cli_impl._warm_spare_for_base(self._model(), self.PAYLOAD, {})
            second = _cli_impl._warm_spare_for_base(self._model(), self.PAYLOAD, {})
        self.assertEqual(first, f"{BASE}__gpu1")
        self.assertIsNone(second)
        self.assertEqual(warm.call_count, 1)


class WarmFailureTests(unittest.TestCase):
    """A warm-up that never reached the spare must not count as warm."""

    def test_a_failed_warm_request_does_not_mark_the_route_warmed(self):
        import threading
        import urllib.request

        state = _cli_impl.REPLICA_ROUTER_STATE
        state.warmed_replicas.clear()
        with mock.patch.object(urllib.request, "urlopen", side_effect=OSError("no route")):
            state.warm_replica_async(
                "conv-1", f"{BASE}__gpu1", {"messages": [{"role": "user", "content": "x"}]},
                host="127.0.0.1", port=18082,
            )
            for thread in threading.enumerate():
                if thread.name.startswith("warm-"):
                    thread.join(timeout=5.0)
        self.assertFalse(state.is_warmed("conv-1", f"{BASE}__gpu1", ttl_s=600.0))


if __name__ == "__main__":
    unittest.main()
