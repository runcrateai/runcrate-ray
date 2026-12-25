"""End-to-end unit & integration tests for RuncrateNodeProvider against real Ray V1 & V2."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml
from ray.autoscaler._private.commands import _set_up_config_for_head_node
from ray.autoscaler._private.providers import _clear_provider_cache, _get_node_provider
from ray.autoscaler._private.util import hash_launch_conf, prepare_config, validate_config
from ray.autoscaler.node_launch_exception import NodeLaunchException
from ray.autoscaler.tags import (
    NODE_KIND_HEAD,
    NODE_KIND_WORKER,
    STATUS_SETTING_UP,
    STATUS_UNINITIALIZED,
    STATUS_UP_TO_DATE,
    TAG_RAY_CLUSTER_NAME,
    TAG_RAY_LAUNCH_CONFIG,
    TAG_RAY_LAUNCH_REQUEST,
    TAG_RAY_NODE_KIND,
    TAG_RAY_NODE_STATUS,
    TAG_RAY_RUNTIME_CONFIG,
    TAG_RAY_USER_NODE_TYPE,
)
from ray.autoscaler.v2.instance_manager.config import FileConfigReader
from ray.autoscaler.v2.instance_manager.node_provider import NodeProviderAdapter

from runcrate_ray import RuncrateNodeProvider
from runcrate_ray.client import HEAD_ENV_API_KEY_NAME
from runcrate_ray.node_provider import (
    _RUNCRATE_BASE_READY_CHECK,
    RuncrateDockerCommandRunner,
    RuncrateSSHCommandRunner,
    _canonicalize_firewall_sources,
    _cap_expected_hourly_rate,
    runcrate_gpu_to_ray_accelerator_type,
)
from tests.fake_runcrate_server import FakeRuncrateServer


def _base_cluster_config(server: FakeRuncrateServer, tmp_path: Path) -> dict[str, Any]:
    key_file = tmp_path / "runcrate_api_key"
    if not key_file.exists():
        key_file.write_text(server.state.api_key + "\n", encoding="utf-8")
    return {
        "cluster_name": "test-runcrate",
        "max_workers": 4,
        "provider": {
            "type": "external",
            "module": "runcrate_ray.RuncrateNodeProvider",
            "api_url": server.api_url,
            "api_key_file": str(key_file),
            "region": "us-east",
            "tag_cache_path": str(tmp_path / "tags.json"),
            "status_poll_interval": 0.0,
            "manage_firewall": True,
        },
        "auth": {
            "ssh_user": "root",
            "ssh_private_key": str(tmp_path / "cluster.pem"),
        },
        "head_node_type": "ray_head",
        "available_node_types": {
            "ray_head": {
                "resources": {},
                "node_config": {
                    "gpu_type": "L40S",
                    "gpu_count": 1,
                },
            },
            "gpu_worker": {
                "min_workers": 0,
                "max_workers": 4,
                "resources": {},
                "node_config": {
                    "gpu_type": "H100",
                    "gpu_count": 1,
                },
            },
        },
        "file_mounts": {},
        "cluster_synced_files": [],
        "file_mounts_sync_continuously": False,
        "initialization_commands": [],
        "setup_commands": [],
        "head_setup_commands": [],
        "worker_setup_commands": [],
    }


def test_ray_loader_canonical_accelerator_types_min_cpu_and_zone_eea(
    tmp_path: Path,
) -> None:
    _clear_provider_cache()
    assert runcrate_gpu_to_ray_accelerator_type("H200_nvl") == "H200"
    assert runcrate_gpu_to_ray_accelerator_type("A100_80G") == "A100"
    assert runcrate_gpu_to_ray_accelerator_type("RTXPro6000") == "RTX-PRO-6000"
    assert runcrate_gpu_to_ray_accelerator_type("RTX6000Ada") == "RTX-6000"
    assert runcrate_gpu_to_ray_accelerator_type("RTX4000Ada") == "RTX-4000"
    assert runcrate_gpu_to_ray_accelerator_type("RTX6000") == "RTX-6000"
    assert runcrate_gpu_to_ray_accelerator_type("GAUDI3") == "Intel-GAUDI3"
    assert runcrate_gpu_to_ray_accelerator_type("A6000") == "RTX-A6000"
    assert runcrate_gpu_to_ray_accelerator_type("A5000") == "RTX-A5000"
    assert runcrate_gpu_to_ray_accelerator_type("A4000") == "RTX-A4000"
    assert runcrate_gpu_to_ray_accelerator_type("RTX5090") == "GeForce-RTX-5090"
    assert runcrate_gpu_to_ray_accelerator_type("MI300X") == "AMD-Instinct-MI300X-OAM"
    assert runcrate_gpu_to_ray_accelerator_type("MI300XHF") == "AMD-Instinct-MI300X-HF"
    assert runcrate_gpu_to_ray_accelerator_type("MI300A") == "AMD-Instinct-MI300A"
    assert runcrate_gpu_to_ray_accelerator_type("MI308X") == "AMD-Instinct-MI308X-OAM"
    assert runcrate_gpu_to_ray_accelerator_type("MI325X") == "AMD-Instinct-MI325X-OAM"
    assert runcrate_gpu_to_ray_accelerator_type("MI350X") == "AMD-Instinct-MI350X-OAM"
    assert runcrate_gpu_to_ray_accelerator_type("MI355X") == "AMD-Instinct-MI355X-OAM"
    assert runcrate_gpu_to_ray_accelerator_type("MI250X") == "AMD-Instinct-MI250X"
    assert runcrate_gpu_to_ray_accelerator_type("MI210") == "AMD-Instinct-MI210"
    assert runcrate_gpu_to_ray_accelerator_type("MI100") == "AMD-Instinct-MI100"

    with FakeRuncrateServer() as server:
        raw_cfg = _base_cluster_config(server, tmp_path)
        raw_cfg["available_node_types"]["h200_worker"] = {
            "min_workers": 0,
            "max_workers": 2,
            "resources": {},
            "node_config": {"gpu_type": "H200", "gpu_count": 1, "region": "de/fra"},
        }
        raw_cfg["available_node_types"]["a100_worker"] = {
            "min_workers": 0,
            "max_workers": 2,
            "resources": {},
            "node_config": {"gpu_type": "A100_80G", "gpu_count": 1},
        }
        raw_cfg["available_node_types"]["rtxpro_worker"] = {
            "min_workers": 0,
            "max_workers": 2,
            "resources": {},
            "node_config": {"gpu_type": "RTXPro6000", "gpu_count": 1},
        }
        raw_cfg["available_node_types"]["mi300x_worker"] = {
            "min_workers": 0,
            "max_workers": 2,
            "resources": {},
            "node_config": {"gpu_type": "MI300X", "gpu_count": 1},
        }
        raw_cfg["available_node_types"]["a6000_worker"] = {
            "min_workers": 0,
            "max_workers": 2,
            "resources": {},
            "node_config": {"gpu_type": "A6000", "gpu_count": 1},
        }
        raw_cfg["available_node_types"]["gaudi3_worker"] = {
            "min_workers": 0,
            "max_workers": 2,
            "resources": {},
            "node_config": {"gpu_type": "GAUDI3", "gpu_count": 1},
        }
        # Zone-only EEA location ("Norway 3") must be recognized by eea_only autodetect!
        raw_cfg["available_node_types"]["eea_no_worker"] = {
            "min_workers": 0,
            "max_workers": 2,
            "resources": {},
            "node_config": {"gpu_type": "H100", "gpu_count": 1, "region": "no-3", "eea_only": True},
        }

        prepared = prepare_config(raw_cfg)
        filled = RuncrateNodeProvider.fillout_available_node_types_resources(prepared)
        validate_config(filled)

        assert filled["available_node_types"]["ray_head"]["resources"] == {
            "CPU": 8,
            "GPU": 1,
            "accelerator_type:L40S": 1,
        }
        # Two us-east H100 fallback offers have 16 and 12 CPUs -> conservative min(16, 12) = 12!
        assert filled["available_node_types"]["gpu_worker"]["resources"] == {
            "CPU": 12,
            "GPU": 1,
            "accelerator_type:H100": 1,
        }
        # Canonical Ray accelerator_type labels (not H200_nvl / A100_80G / RTXPro6000):
        assert filled["available_node_types"]["h200_worker"]["resources"] == {
            "CPU": 24,
            "GPU": 1,
            "accelerator_type:H200": 1,
        }
        assert filled["available_node_types"]["a100_worker"]["resources"] == {
            "CPU": 16,
            "GPU": 1,
            "accelerator_type:A100": 1,
        }
        assert filled["available_node_types"]["rtxpro_worker"]["resources"] == {
            "CPU": 16,
            "GPU": 1,
            "accelerator_type:RTX-PRO-6000": 1,
        }
        assert filled["available_node_types"]["mi300x_worker"]["resources"] == {
            "CPU": 20,
            "GPU": 1,
            "accelerator_type:AMD-Instinct-MI300X-OAM": 1,
        }
        assert filled["available_node_types"]["a6000_worker"]["resources"] == {
            "CPU": 8,
            "GPU": 1,
            "accelerator_type:RTX-A6000": 1,
        }
        assert filled["available_node_types"]["gaudi3_worker"]["resources"] == {
            "CPU": 16,
            "HPU": 1,
            "accelerator_type:Intel-GAUDI3": 1,
        }
        assert filled["available_node_types"]["eea_no_worker"]["resources"] == {
            "CPU": 16,
            "GPU": 1,
            "accelerator_type:H100": 1,
        }

        bootstrapped = RuncrateNodeProvider.bootstrap_config(filled)
        assert bootstrapped["auth"]["ssh_user"] == "root"
        assert bootstrapped["provider"]["ssh_key_id"].startswith("key-")
        assert Path(bootstrapped["auth"]["ssh_private_key"]).exists()

        provider = _get_node_provider(
            bootstrapped["provider"], bootstrapped["cluster_name"], use_cache=False
        )
        assert isinstance(provider, RuncrateNodeProvider)


def test_bootstrap_and_fillout_refuse_plaintext_inline_api_key(tmp_path: Path) -> None:
    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["api_key"] = server.state.api_key
        with pytest.raises(ValueError, match="Refusing plaintext provider.api_key"):
            RuncrateNodeProvider.fillout_available_node_types_resources(cfg)
        assert server.state.requests_log == []
        with pytest.raises(ValueError, match="Refusing plaintext provider.api_key"):
            RuncrateNodeProvider.bootstrap_config(cfg)
        with pytest.raises(ValueError, match="Refusing plaintext provider.api_key"):
            RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        # Pinning ssh_key_id or skip_ssh_key_upload without auth.ssh_private_key fails fast
        # instead of inventing a nonexistent ~/.runcrate/ray-<hash>.pem path.
        cfg_pinned = _base_cluster_config(server, tmp_path)
        cfg_pinned["auth"].pop("ssh_private_key")
        cfg_pinned["provider"]["ssh_key_id"] = "key-existing-123"
        with pytest.raises(ValueError, match="auth.ssh_private_key is required"):
            RuncrateNodeProvider.bootstrap_config(cfg_pinned)

        cfg_skip = _base_cluster_config(server, tmp_path)
        cfg_skip["auth"].pop("ssh_private_key")
        cfg_skip["provider"]["skip_ssh_key_upload"] = True
        with pytest.raises(ValueError, match="auth.ssh_private_key is required"):
            RuncrateNodeProvider.bootstrap_config(cfg_skip)


def test_full_lifecycle_real_ray_hash_cidrs_cold_discovery_and_teardown(
    tmp_path: Path,
) -> None:
    with FakeRuncrateServer() as server:
        cfg = RuncrateNodeProvider.bootstrap_config(_base_cluster_config(server, tmp_path))
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])
        launch_hash = hash_launch_conf(
            cfg["available_node_types"]["ray_head"]["node_config"], cfg["auth"]
        )
        assert len(launch_hash) == 52

        head_tags = {
            TAG_RAY_NODE_KIND: NODE_KIND_HEAD,
            TAG_RAY_USER_NODE_TYPE: "ray_head",
            TAG_RAY_LAUNCH_CONFIG: launch_hash,
            TAG_RAY_NODE_STATUS: STATUS_UNINITIALIZED,
        }
        created = provider.create_node(
            cfg["available_node_types"]["ray_head"]["node_config"], head_tags, 1
        )
        assert created is not None and len(created) == 1
        head_id = next(iter(created))
        head_env = server.state.instances[head_id]["_launch_body"].get("env_vars", [])
        assert {"key": HEAD_ENV_API_KEY_NAME, "value": server.state.api_key} in head_env
        assert all(not e["key"].startswith("RUNCRATE_") for e in head_env)

        server.state.status_polls_until_running = 2
        assert provider.is_running(head_id) is False
        assert provider.is_terminated(head_id) is False

        assert provider.is_running(head_id) is True
        head_ip = provider.external_ip(head_id)
        assert head_ip is not None
        assert provider.internal_ip(head_id) == head_ip
        assert provider.get_node_id(head_ip, use_internal_ip=True) == head_id
        assert provider.get_node_id(head_ip, use_internal_ip=False) == head_id

        assert len(server.state.firewall_rules) == 2
        ports_seen = sorted(
            (r["port_from"], r["port_to"], r["sources"])
            for r in server.state.firewall_rules.values()
        )
        assert ports_seen == [
            (6379, 6385, [f"{head_ip}/32"]),
            (23000, 23999, [f"{head_ip}/32"]),
        ]

        patch_before = sum(1 for m, _, _ in server.state.requests_log if m == "PATCH")
        provider._apply_firewall_rules([head_ip])
        patch_after = sum(1 for m, _, _ in server.state.requests_log if m == "PATCH")
        assert patch_after == patch_before

        provider.set_node_tags(head_id, {TAG_RAY_NODE_STATUS: STATUS_SETTING_UP})
        provider.set_node_tags(
            head_id,
            {TAG_RAY_NODE_STATUS: STATUS_UP_TO_DATE, TAG_RAY_RUNTIME_CONFIG: "rt-hash-1"},
        )
        tags = provider.node_tags(head_id)
        assert tags[TAG_RAY_NODE_STATUS] == STATUS_UP_TO_DATE
        assert tags[TAG_RAY_RUNTIME_CONFIG] == "rt-hash-1"
        assert tags[TAG_RAY_LAUNCH_CONFIG] == launch_hash
        assert tags[TAG_RAY_USER_NODE_TYPE] == "ray_head"

        server.state.status_polls_until_running = 1
        worker_lh = hash_launch_conf(
            cfg["available_node_types"]["gpu_worker"]["node_config"], cfg["auth"]
        )
        types_calls_before = sum(
            1 for m, p, _ in server.state.requests_log if m == "GET" and p.endswith("/types")
        )
        worker_created = provider.create_node(
            cfg["available_node_types"]["gpu_worker"]["node_config"],
            {
                TAG_RAY_NODE_KIND: NODE_KIND_WORKER,
                TAG_RAY_USER_NODE_TYPE: "gpu_worker",
                TAG_RAY_LAUNCH_CONFIG: worker_lh,
                TAG_RAY_NODE_STATUS: STATUS_UNINITIALIZED,
            },
            2,
        )
        types_calls_after = sum(
            1 for m, p, _ in server.state.requests_log if m == "GET" and p.endswith("/types")
        )
        assert types_calls_after == types_calls_before + 1
        assert worker_created is not None and len(worker_created) == 2
        worker_ids = list(worker_created.keys())

        for wid in worker_ids:
            launch_body = server.state.instances[wid]["_launch_body"]
            assert launch_body["instance_type_id"] == "h100-1x-us-east-1"
            assert launch_body["expected_hourly_rate"] == 2.40
            env_keys = [e["key"] for e in launch_body.get("env_vars", [])]
            assert HEAD_ENV_API_KEY_NAME not in env_keys
            assert "RUNCRATE_API_KEY" not in env_keys

        for wid in worker_ids:
            assert provider.is_running(wid) is True
        expected_cidrs = sorted(
            [f"{head_ip}/32"] + [f"{provider.internal_ip(wid)}/32" for wid in worker_ids]
        )
        assert len(server.state.firewall_rules) == 2
        for rule in server.state.firewall_rules.values():
            assert rule["sources"] == expected_cidrs

        cold_provider = RuncrateNodeProvider(
            {**cfg["provider"], "tag_cache_path": str(tmp_path / "cold-tags.json")},
            cfg["cluster_name"],
        )
        heads = cold_provider.non_terminated_nodes({TAG_RAY_NODE_KIND: NODE_KIND_HEAD})
        workers = cold_provider.non_terminated_nodes({TAG_RAY_NODE_KIND: NODE_KIND_WORKER})
        assert heads == [head_id]
        assert set(workers) == set(worker_ids)
        cold_head_tags = cold_provider.node_tags(head_id)
        assert cold_head_tags[TAG_RAY_USER_NODE_TYPE] == "ray_head"
        assert cold_head_tags[TAG_RAY_LAUNCH_CONFIG] == launch_hash
        assert cold_head_tags[TAG_RAY_CLUSTER_NAME] == cfg["cluster_name"]
        assert cold_head_tags[TAG_RAY_NODE_STATUS] == STATUS_UP_TO_DATE

        provider.terminate_nodes([head_id, *worker_ids])
        assert provider.non_terminated_nodes({}) == []
        assert provider.is_terminated(head_id) is True
        assert len(server.state.firewall_rules) == 0

        # Paused instances returned by GET /instances are treated as terminated.
        p_created = provider.create_node(
            {"instance_type_id": "l40s-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
            1,
        )
        assert p_created is not None
        pid = next(iter(p_created))
        server.state.instances[pid]["status"] = "paused"
        assert provider.non_terminated_nodes({}) == []
        assert provider.is_terminated(pid) is True

        # Externally terminated running node is detected promptly by is_terminated()
        # without requiring non_terminated_nodes() (prevents 900s NodeUpdater.wait_ready stall).
        ext_created = provider.create_node(
            {"instance_type_id": "l40s-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
            1,
        )
        assert ext_created is not None
        ext_id = next(iter(ext_created))
        assert provider.is_running(ext_id) is True
        assert provider.is_terminated(ext_id) is False
        server.state.instances[ext_id]["status"] = "terminated"
        assert provider.is_terminated(ext_id) is True


def test_real_ray_head_config_setup_strips_custom_dir_synced_secrets_and_v2_double_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with FakeRuncrateServer() as server:
        key_file = tmp_path / "secrets" / "rc.key"
        key_file.parent.mkdir(parents=True)
        key_file.write_text(server.state.api_key + "\n", encoding="utf-8")
        symlink_key = tmp_path / "link_to_key"
        symlink_key.symlink_to(key_file)
        app_dir = tmp_path / "app"
        app_dir.mkdir(parents=True)
        monkeypatch.chdir(tmp_path)

        raw = _base_cluster_config(server, tmp_path)
        raw["provider"]["api_key_file"] = str(key_file)
        raw["setup_commands"] = ["echo install-ray"]
        raw["file_mounts"] = {
            "~/.runcrate/api_key": str(key_file),
            "/root/custom-rc.key": str(key_file),
            "/opt/creds/key": str(key_file),
            "/root/rel-rc.key": "secrets/rc.key",
            "/root/sym-rc.key": str(symlink_key),
            "~/.runcrate": "~/.runcrate",
            "/root/parent-of-secret": str(tmp_path),
            "/root/ssh-copy": raw["auth"]["ssh_private_key"],
            "/root/app": str(app_dir),
        }
        raw["cluster_synced_files"] = [
            "~/.runcrate/api_key",
            "/root/.runcrate",
            "~root/.runcrate",
            "~root/ray_bootstrap_key.pem",
            "/home/ray/ray_bootstrap_key.pem",
            "/home/ray/.runcrate",
            ".runcrate/api_key",
            "ray_bootstrap_key.pem",
            ".ssh",
            "/etc/runcrate/secrets.env",
            "/etc/runcrate",
            "/etc/runcrate-storage.env",
            "/usr/local/bin/runcrate-launch.sh",
            "/usr/local/bin",
            "/usr/local/bin/mytool",
            "~/ray_bootstrap_key.pem",
            "~/.ssh",
            "/opt/creds/key/",
            "/opt/creds",
            "/opt/other",
            "/root/shared-data",
        ]

        cfg = prepare_config(raw)
        cfg = RuncrateNodeProvider.bootstrap_config(cfg)
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        updated_cfg, remote_cfg_file = _set_up_config_for_head_node(
            cfg, provider, no_restart=False, map_head_auth_token=False
        )
        try:
            remote_yaml = yaml.safe_load(Path(remote_cfg_file.name).read_text(encoding="utf-8"))
        finally:
            remote_cfg_file.close()

        # All secret mounts (API keys, relative/symlink sources, /etc/runcrate, SSH keys,
        # relative remote paths, laptop tag_cache_path) are stripped!
        assert "api_key" not in remote_yaml["provider"]
        assert "tag_cache_path" not in remote_yaml["provider"]
        assert "_stripped_head_mounts" not in remote_yaml["provider"]
        remote_mounts = remote_yaml.get("file_mounts", {})
        for forbidden in (
            "~/.runcrate/api_key",
            "/root/custom-rc.key",
            "/opt/creds/key",
            "/root/rel-rc.key",
            "/root/sym-rc.key",
            "~/.runcrate",
            "/root/parent-of-secret",
            "/root/ssh-copy",
        ):
            assert forbidden not in remote_mounts
        assert "/root/app" in remote_mounts
        assert remote_yaml["cluster_synced_files"] == [
            "/usr/local/bin/mytool",
            "/opt/other",
            "/root/shared-data",
        ]

        # Ray V2 FileConfigReader runs prepare_config() again on remote_yaml ->
        # setup_commands was cleared so worker_setup_commands does NOT duplicate it!
        assert remote_yaml["setup_commands"] == []
        reprepared = prepare_config(remote_yaml)
        assert reprepared["worker_setup_commands"] == ["echo install-ray"]
        assert "~/ray_bootstrap_config.yaml" in updated_cfg["file_mounts"]


def test_real_ray_v2_node_provider_adapter_preserves_launch_request_tag(tmp_path: Path) -> None:
    with FakeRuncrateServer() as server:
        # Use the REAL default status_poll_interval (5.0s, NOT 0.0) so we prove
        # non_terminated_nodes() never starves GET /instances/{id}/status on V2 ticks!
        raw_cfg = _base_cluster_config(server, tmp_path)
        raw_cfg["provider"].pop("status_poll_interval", None)
        cfg = prepare_config(raw_cfg)
        cfg = RuncrateNodeProvider.fillout_available_node_types_resources(cfg)
        cfg = RuncrateNodeProvider.bootstrap_config(cfg)

        cfg_path = tmp_path / "ray_bootstrap_config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])
        assert provider._status_poll_min_interval == 5.0
        reader = FileConfigReader(str(cfg_path))
        reader.refresh_cached_autoscaling_config()
        adapter = NodeProviderAdapter(provider, reader)

        adapter.launch({"gpu_worker": 1}, "v2-req-001")
        deadline = time.monotonic() + 5.0
        instances = {}
        while time.monotonic() < deadline:
            instances = adapter.get_non_terminated()
            if instances and next(iter(instances.values())).is_running:
                break
            time.sleep(0.05)

        assert adapter.poll_errors() == []
        assert len(instances) == 1
        cid, cinst = next(iter(instances.items()))
        assert cinst.is_running is True
        assert cinst.request_id == "v2-req-001"
        assert cinst.node_type == "gpu_worker"
        assert provider.node_tags(cid)[TAG_RAY_LAUNCH_REQUEST] == "v2-req-001"

        # Subsequent V2 reconcile ticks on a healthy running node incur ZERO extra /status calls!
        status_before = sum(
            1 for m, p, _ in server.state.requests_log if m == "GET" and p.endswith("/status")
        )
        assert adapter.get_non_terminated()[cid].is_running is True
        assert adapter.get_non_terminated()[cid].is_running is True
        status_after = sum(
            1 for m, p, _ in server.state.requests_log if m == "GET" and p.endswith("/status")
        )
        assert status_after == status_before

        # Interleaved non_terminated_nodes() calls MUST NOT starve is_terminated() /status polling!
        provider._status_poll_min_interval = 0.05
        time.sleep(0.06)
        provider.non_terminated_nodes({})
        server.state.instances[cid]["status"] = "terminated"
        assert provider.is_terminated(cid) is True

        # Recreate a worker to verify V2 terminate path end-to-end as well.
        adapter.launch({"gpu_worker": 1}, "v2-req-002")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            instances = adapter.get_non_terminated()
            if instances and next(iter(instances.values())).is_running:
                break
            time.sleep(0.05)
        cid2 = next(iter(instances))
        adapter.terminate([cid2], "v2-term-001")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not adapter.get_non_terminated() and not server.state.firewall_rules:
                break
            time.sleep(0.05)
        adapter._main_executor.shutdown(wait=True)
        assert adapter.get_non_terminated() == {}
        assert server.state.firewall_rules == {}
        assert adapter.poll_errors() == []


def test_stale_and_sensitive_secrets_failover_eea_max_rate_cap_and_storage(
    tmp_path: Path,
) -> None:
    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        # 1. Stale cheapest slug + storage forwarded even with pinned instance_type_id.
        server.state.stale_offer_ids.add("h100-1x-us-east-1")
        created = provider.create_node(
            {"gpu_type": "H100", "gpu_count": 1, "storage": 450},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER, TAG_RAY_USER_NODE_TYPE: "gpu_worker"},
            1,
        )
        assert created is not None
        nid = next(iter(created))
        launch_body = server.state.instances[nid]["_launch_body"]
        assert launch_body["instance_type_id"] == "h100-1x-us-east-2"
        assert launch_body["storage"] == 450

        # Explicit pinned instance_type_id also forwards resized storage (> default 500GB).
        resized = provider.create_node(
            {"instance_type_id": "h100-1x-us-east-2", "storage": 900},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER, TAG_RAY_USER_NODE_TYPE: "gpu_worker"},
            1,
        )
        assert resized is not None
        rid = next(iter(resized))
        assert server.state.instances[rid]["_launch_body"]["storage"] == 900

        # 2. 409 sensitive-secret conflict on candidate 0 fails over to candidate 1!
        server.state.stale_offer_ids.clear()
        server.state.sensitive_secret_refused_offer_ids.add("h100-1x-us-east-1")
        created2 = provider.create_node(
            {"gpu_type": "H100", "gpu_count": 1},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER, TAG_RAY_USER_NODE_TYPE: "gpu_worker"},
            1,
        )
        assert created2 is not None
        nid2 = next(iter(created2))
        assert server.state.instances[nid2]["_launch_body"]["instance_type_id"] == (
            "h100-1x-us-east-2"
        )

        # 3. eea_only=True keeps catalog selection active so cheaper EEA port-mapped
        # ($2.10) and minimum-billed ($2.30) offers are filtered out, while still sending
        # eea_only=True to POST /api/v1/instances for server-side RIR verification!
        cfg_eea = _base_cluster_config(server, tmp_path)
        cfg_eea["provider"].pop("region", None)
        cfg_eea["provider"]["eea_only"] = True
        cfg_eea["provider"]["max_hourly_rate"] = 2.50
        cfg_eea["provider"]["skip_ssh_key_upload"] = True
        provider_eea_cap = RuncrateNodeProvider(cfg_eea["provider"], "eea-cap-cluster")

        # Cheapest eligible non-port-mapped non-minbilled EEA H100 is Norway 3 ($2.75) ->
        # rejected cleanly during catalog selection as no_capacity before calling POST!
        with pytest.raises(NodeLaunchException) as exc_cap:
            provider_eea_cap.create_node(
                {"gpu_type": "H100", "gpu_count": 1},
                {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
                1,
            )
        assert exc_cap.value.category == "no_capacity"

        # When select_from_catalog=False, server-side auto-select still enforces max_hourly_rate
        # via expected_hourly_rate (cheapest EEA offer is $2.10 > $2.00 cap -> 409 price_changed),
        # and fillout_available_node_types_resources aligns with server-side offer pool!
        cfg_nocateea = _base_cluster_config(server, tmp_path)
        cfg_nocateea["provider"].pop("region", None)
        cfg_nocateea["provider"]["eea_only"] = True
        cfg_nocateea["provider"]["select_from_catalog"] = False
        cfg_nocateea["provider"]["max_hourly_rate"] = 2.00
        cfg_nocateea["provider"]["skip_ssh_key_upload"] = True
        provider_nocat = RuncrateNodeProvider(cfg_nocateea["provider"], "eea-nocat-cluster")
        with pytest.raises(NodeLaunchException) as exc_nocat:
            provider_nocat.create_node(
                {"gpu_type": "H100", "gpu_count": 1},
                {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
                1,
            )
        assert exc_nocat.value.category == "price_changed"

        cfg_nocat_fill = _base_cluster_config(server, tmp_path)
        cfg_nocat_fill["provider"].pop("region", None)
        cfg_nocat_fill["provider"]["select_from_catalog"] = False
        cfg_nocat_fill["available_node_types"] = {
            "eea_nocat": {
                "resources": {},
                "node_config": {
                    "gpu_type": "H100",
                    "gpu_count": 1,
                    "region": "no-3",
                    "eea_only": True,
                },
            }
        }
        filled_nocat = RuncrateNodeProvider.fillout_available_node_types_resources(cfg_nocat_fill)
        # Server auto-select includes 8-CPU port-mapped Norway 3 -> conservative min CPU is 8!
        assert filled_nocat["available_node_types"]["eea_nocat"]["resources"]["CPU"] == 8

        # Exact micro-dollar caps across cent prices including $3.25/$2.74/$1.72/$0.70 and 1.000084!
        import math

        for exact_cap in (0.70, 1.000084, 1.50, 1.72, 2.00, 2.50, 2.74, 2.75, 3.25, 4.00):
            shown = _cap_expected_hourly_rate(exact_cap)
            cap_micro = math.floor(exact_cap * 1_000_000.0 + 0.5)
            shown_ceil = math.floor(shown * 1.02 * 1_000_000.0 + 0.5)
            assert shown_ceil == cap_micro
            assert math.floor((exact_cap + 0.000002) * 1_000_000.0 + 0.5) > shown_ceil

        # Exact $1.50 cap on $1.50 A6000 offer succeeds!
        a6000_exact = provider.create_node(
            {"gpu_type": "A6000", "gpu_count": 1, "max_hourly_rate": 1.50},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
            1,
        )
        assert a6000_exact is not None and len(a6000_exact) == 1

        cfg_eea["provider"]["max_hourly_rate"] = 2.75
        provider_eea_ok = RuncrateNodeProvider(cfg_eea["provider"], "eea-ok-cluster")
        eea_created = provider_eea_ok.create_node(
            {"gpu_type": "H100", "gpu_count": 1},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER, TAG_RAY_USER_NODE_TYPE: "gpu_worker"},
            1,
        )
        assert eea_created is not None
        eea_id = next(iter(eea_created))
        eea_body = server.state.instances[eea_id]["_launch_body"]
        assert eea_body["instance_type_id"] == "h100-1x-no-3"
        assert eea_body["eea_only"] is True
        assert round(eea_body["expected_hourly_rate"] * 1.02 * 1_000_000) <= round(2.75 * 1_000_000)
        assert server.state.instances[eea_id]["region"] == "Norway 3"

        # 4. EEA + storage_id fails over cleanly past the 3-attempt capacity budget when
        # earlier EEA offers fail fast with HTTP 400 EEA volume refusal, and storage_id
        # fails over on volume network-speed refusal!
        extra_eea_offers = [
            {
                "id": "h100-1x-fi-1",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "fi-1",
                "location": "Helsinki, Finland",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 2.85,
            },
            {
                "id": "h100-1x-nl-1",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "nl-1",
                "location": "Amsterdam, Netherlands",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 2.90,
            },
        ]
        server.state.offers.extend(extra_eea_offers)
        server.state.eea_volume_refused_offer_ids.update(
            {"h100-1x-no-3", "h100-1x-eu-west-1", "h100-1x-fi-1"}
        )
        cfg_eea_vol = _base_cluster_config(server, tmp_path)
        cfg_eea_vol["provider"].pop("region", None)
        cfg_eea_vol["provider"]["eea_only"] = True
        cfg_eea_vol["provider"]["skip_ssh_key_upload"] = True
        provider_eea_vol = RuncrateNodeProvider(cfg_eea_vol["provider"], "eea-vol-cluster")
        eea_vol_created = provider_eea_vol.create_node(
            {"gpu_type": "H100", "gpu_count": 1, "storage_id": "vol-123"},
            {TAG_RAY_NODE_KIND: NODE_KIND_HEAD},
            1,
        )
        assert eea_vol_created is not None
        eea_vol_id = next(iter(eea_vol_created))
        assert (
            server.state.instances[eea_vol_id]["_launch_body"]["instance_type_id"]
            == "h100-1x-nl-1"
        )
        server.state.eea_volume_refused_offer_ids.clear()
        server.state.offers = [
            o for o in server.state.offers if o["id"] not in ("h100-1x-fi-1", "h100-1x-nl-1")
        ]

        server.state.slow_volume_nic_offer_ids.add("h100-1x-us-east-1")
        fast_vol_created = provider.create_node(
            {"gpu_type": "H100", "gpu_count": 1, "storage_id": "vol-big"},
            {TAG_RAY_NODE_KIND: NODE_KIND_HEAD},
            1,
        )
        assert fast_vol_created is not None
        fast_vol_id = next(iter(fast_vol_created))
        assert (
            server.state.instances[fast_vol_id]["_launch_body"]["instance_type_id"]
            == "h100-1x-us-east-2"
        )
        server.state.slow_volume_nic_offer_ids.clear()


def test_command_runners_ssh_port_boot_readiness_rsync_node_ip_and_docker_head_secrets(
    tmp_path: Path,
) -> None:
    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        # Launch a direct-IP VM head (port 22) + a port-mapped container worker (port 40022).
        direct_c = provider.create_node(
            {"instance_type_id": "l40s-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_HEAD, TAG_RAY_USER_NODE_TYPE: "ray_head"},
            1,
        )
        server.state.default_ssh_port = 40022
        portmapped_c = provider.create_node(
            {"instance_type_id": "h100-1x-portmapped"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER, TAG_RAY_USER_NODE_TYPE: "gpu_worker"},
            1,
        )
        assert direct_c is not None and portmapped_c is not None
        head_id = next(iter(direct_c))
        worker_id = next(iter(portmapped_c))
        assert provider.is_running(head_id) is True
        assert provider.is_running(worker_id) is True
        head_ip = provider.internal_ip(head_id)
        worker_ip = provider.internal_ip(worker_id)
        assert head_ip is not None and worker_ip is not None
        assert provider.ssh_port(head_id) == 22
        assert provider.ssh_port(worker_id) == 40022
        assert provider.is_port_mapped_node(head_id) is False
        assert provider.is_port_mapped_node(worker_id) is True

        # Firewall MUST include only the direct-IP VM and NEVER the port-mapped shared host IP!
        assert len(server.state.firewall_rules) == 2
        for rule in server.state.firewall_rules.values():
            assert rule["sources"] == [f"{head_ip}/32"]
            assert f"{worker_ip}/32" not in rule["sources"]

        captured_cmds: list[list[str]] = []

        class _FakeProcRunner:
            def check_call(self, cmd: list[str], **kwargs: Any) -> int:
                captured_cmds.append(list(cmd))
                return 0

            def check_output(self, cmd: list[str], **kwargs: Any) -> bytes:
                captured_cmds.append(list(cmd))
                joined = " ".join(cmd)
                # Every with_output=True call MUST use ssh -T and non-login bash -c
                # (never -tt, never --login, never -i) with >/dev/null 2>&1 profile sourcing
                # so unguarded /etc/profile.d/*.sh banners never corrupt structured stdout.
                assert "-T" in cmd and "-tt" not in cmd
                bash_args = cmd[cmd.index("bash") :]
                assert bash_args[:2] == ["bash", "-c"]
                assert "--login" not in bash_args and "-i" not in bash_args
                assert ">/dev/null 2>&1;" in joined
                # Container with_output=True commands MUST NOT use `docker exec -it`!
                if "docker exec" in joined:
                    assert "docker exec -it" not in joined
                if "RUNCRATE_HEAD_ENV_WRITTEN=1" in joined:
                    payload = shlex.split(bash_args[2])[0]
                    assert "not in val" in payload
                    return b"RUNCRATE_HEAD_ENV_WRITTEN=1\n"
                if "printenv HOME" in joined:
                    return b"/home/ray\n"
                if "docker inspect" in joined and "Config.Env" in joined:
                    return b'["HOME=/root"]\n'
                if "docker inspect" in joined and "State.Running" in joined:
                    return b"false\n"
                if "command -v docker" in joined:
                    return b"/usr/bin/docker\n"
                return b"ok"

        # Key path with a space verifies shlex.quote in remote_shell_command_str().
        spaced_key = str(tmp_path / "my keys" / "k.pem")
        auth_cfg = {
            "ssh_user": "root",
            "ssh_private_key": spaced_key,
            "ssh_proxy_use_node_id": True,
        }
        head_runner = provider.get_command_runner(
            log_prefix="head: ",
            node_id=head_id,
            auth_config=auth_cfg,
            cluster_name=cfg["cluster_name"],
            process_runner=_FakeProcRunner(),  # type: ignore[arg-type]
            use_internal_ip=False,
        )
        worker_runner = provider.get_command_runner(
            log_prefix="worker: ",
            node_id=worker_id,
            auth_config=auth_cfg,
            cluster_name=cfg["cluster_name"],
            process_runner=_FakeProcRunner(),  # type: ignore[arg-type]
            use_internal_ip=False,
        )
        assert isinstance(head_runner, RuncrateSSHCommandRunner)
        assert isinstance(worker_runner, RuncrateSSHCommandRunner)
        assert "-p 40022" in worker_runner.remote_shell_command_str()
        assert f"'{spaced_key}'" in worker_runner.remote_shell_command_str()
        assert "-p " not in head_runner.remote_shell_command_str()

        # 0. Real bash execution proof: unguarded profile stdout is suppressed while
        # exported environment variables from the profile remain visible to the command!
        fake_home = tmp_path / "noisy_home"
        fake_home.mkdir()
        (fake_home / ".profile").write_text(
            'echo "UNGUARDED AMD/TEMPLATE BANNER"\nexport RC_PROFILE_TEST="clean-export"\n',
            encoding="utf-8",
        )
        captured_cmds.clear()
        head_runner.run(
            'printf \'{"home":"%s","val":"%s"}\\n\' "$HOME" "$RC_PROFILE_TEST"',
            with_output=True,
        )
        bash_idx = captured_cmds[-1].index("bash")
        bash_payload = shlex.split(captured_cmds[-1][bash_idx + 2])[0]
        real_env = {**os.environ, "HOME": str(fake_home)}
        real_out = subprocess.check_output(["bash", "-c", bash_payload], env=real_env, text=True)
        parsed_out = json.loads(real_out)
        assert parsed_out == {"home": str(fake_home), "val": "clean-export"}

        # 1. Head wait_ready("uptime") checks setup-complete, runcrate-launch.service,
        # /.dockerenv, and secrets.env (without any [ ! -d /var/lib/runcrate ] bypass).
        head_runner.run("uptime", timeout=10, run_env="host")
        head_ready_cmd = " ".join(captured_cmds[-1])
        assert "/etc/runcrate/secrets.env" in head_ready_cmd
        assert "/var/lib/runcrate/setup-complete" in head_ready_cmd
        assert "/etc/systemd/system/runcrate-launch.service" in head_ready_cmd
        assert "[ ! -d /var/lib/runcrate ]" not in head_ready_cmd

        # Worker wait_ready("uptime") checks setup-complete but NOT secrets.env!
        worker_runner.run("uptime", timeout=10, run_env="host")
        worker_ready_cmd = " ".join(captured_cmds[-1])
        assert "/etc/runcrate/secrets.env" not in worker_ready_cmd
        assert "/var/lib/runcrate/setup-complete" in worker_ready_cmd
        assert "/etc/systemd/system/runcrate-launch.service" in worker_ready_cmd

        # 2. First run_rsync_up installs/checks rsync once, then rsyncs; run_rsync_down on
        # a fresh port-mapped worker runner ALSO ensures remote rsync first with Port=40022!
        captured_cmds.clear()
        head_runner.run_rsync_up("/tmp/src", "/tmp/dst")
        head_runner.run_rsync_up("/tmp/src2", "/tmp/dst2")
        assert len(captured_cmds) == 3  # 1x ensure rsync + 2x rsync
        assert "command -v rsync" in " ".join(captured_cmds[0])

        captured_cmds.clear()
        worker_runner.run_rsync_down("/tmp/remote", "/tmp/local")
        assert len(captured_cmds) == 2  # 1x ensure rsync + 1x rsync_down
        assert "command -v rsync" in " ".join(captured_cmds[0])
        assert "Port=40022" in " ".join(captured_cmds[1])

        # 3. Direct-IP VM run() injects RUNCRATE_NODE_IP; port-mapped worker does NOT!
        # Port=40022 is preserved across ssh_options_override_ssh_key!
        captured_cmds.clear()
        head_runner.run("echo hi", ssh_options_override_ssh_key=str(tmp_path / "override.pem"))
        assert f"RUNCRATE_NODE_IP={head_ip}" in " ".join(captured_cmds[0])

        captured_cmds.clear()
        worker_runner.run("echo hi", ssh_options_override_ssh_key=str(tmp_path / "override.pem"))
        assert worker_runner.ssh_options.arg_dict.get("Port") == "40022"
        assert "RUNCRATE_NODE_IP=" not in " ".join(captured_cmds[0])
        assert "Port=40022" in " ".join(captured_cmds[0])

        # 4. DockerCommandRunner:
        # - Head passes ONLY RC_RAY_API_KEY via ephemeral 0600 --env-file and deletes temp file
        # - Worker NEVER gets --env-file or /etc/runcrate/secrets.env
        # - with_output=True container commands run `docker exec` WITHOUT `-it` / `--login -c -i`
        #   and WITH quiet profile sourcing (works over ssh -T!)
        # - Explicit run_env="docker" with docker-prefixed command still injects RUNCRATE_NODE_IP!
        docker_cfg = {
            "container_name": "ray_container",
            "image": "rayproject/ray:latest",
            "pull_before_run": False,
        }
        docker_head = provider.get_command_runner(
            log_prefix="docker-head: ",
            node_id=head_id,
            auth_config={"ssh_user": "root", "ssh_private_key": spaced_key},
            cluster_name=cfg["cluster_name"],
            process_runner=_FakeProcRunner(),  # type: ignore[arg-type]
            use_internal_ip=False,
            docker_config=docker_cfg,
        )
        assert isinstance(docker_head, RuncrateDockerCommandRunner)
        assert isinstance(docker_head.ssh_command_runner, RuncrateSSHCommandRunner)

        captured_cmds.clear()
        docker_head.run("ls -l ~/data && whoami", with_output=True)
        # First call expands `~` via `docker exec ray_container printenv HOME`, second runs cmd!
        assert any("printenv HOME" in " ".join(c) for c in captured_cmds)
        docker_exec_cmd = " ".join(captured_cmds[-1])
        assert "docker exec" in docker_exec_cmd
        assert "docker exec -it" not in docker_exec_cmd
        assert "/home/ray/data" in docker_exec_cmd
        assert f"RUNCRATE_NODE_IP={head_ip}" in docker_exec_cmd
        assert "--login" not in docker_exec_cmd

        # Explicit run_env="docker" on a `docker`-prefixed cmd still injects RUNCRATE_NODE_IP!
        captured_cmds.clear()
        docker_head.run("docker --version", with_output=True, run_env="docker")
        explicit_docker_cmd = " ".join(captured_cmds[-1])
        assert "docker exec" in explicit_docker_cmd
        assert "docker exec -it" not in explicit_docker_cmd
        assert f"RUNCRATE_NODE_IP={head_ip}" in explicit_docker_cmd

        captured_cmds.clear()
        docker_head.run_init(as_head=True, file_mounts={}, sync_run_yet=True)
        docker_run_cmds = [" ".join(c) for c in captured_cmds if "docker run" in " ".join(c)]
        assert len(docker_run_cmds) == 1
        assert "--env-file /tmp/runcrate-ray-head-" in docker_run_cmds[0]
        assert "-v /etc/runcrate/secrets.env" not in docker_run_cmds[0]
        assert any("rm -f /tmp/runcrate-ray-head-" in " ".join(c) for c in captured_cmds)

        docker_worker = provider.get_command_runner(
            log_prefix="docker-worker: ",
            node_id=worker_id,
            auth_config={"ssh_user": "root", "ssh_private_key": spaced_key},
            cluster_name=cfg["cluster_name"],
            process_runner=_FakeProcRunner(),  # type: ignore[arg-type]
            use_internal_ip=False,
            docker_config=docker_cfg,
        )
        assert isinstance(docker_worker, RuncrateDockerCommandRunner)
        assert "-p 40022" in docker_worker.remote_shell_command_str()
        captured_cmds.clear()
        docker_worker.run_init(as_head=False, file_mounts={}, sync_run_yet=True)
        worker_run_cmds = [" ".join(c) for c in captured_cmds if "docker run" in " ".join(c)]
        assert len(worker_run_cmds) == 1
        assert "--env-file" not in worker_run_cmds[0]
        assert "/etc/runcrate/secrets.env" not in worker_run_cmds[0]

        # Fresh DockerCommandRunner.run_rsync_down ensures host rsync BEFORE invoking
        # `rsync -e 'docker exec -i'` on the host, and checks only once!
        docker_rsync_runner = provider.get_command_runner(
            log_prefix="docker-rsync: ",
            node_id=worker_id,
            auth_config={"ssh_user": "root", "ssh_private_key": spaced_key},
            cluster_name=cfg["cluster_name"],
            process_runner=_FakeProcRunner(),  # type: ignore[arg-type]
            use_internal_ip=False,
            docker_config=docker_cfg,
        )
        assert isinstance(docker_rsync_runner, RuncrateDockerCommandRunner)
        captured_cmds.clear()
        docker_rsync_runner.run_rsync_down("/tmp/remote", "/tmp/local")
        cmd_strings = [" ".join(c) for c in captured_cmds]
        ensure_indices = [i for i, s in enumerate(cmd_strings) if "command -v rsync" in s]
        docker_rsync_indices = [
            i for i, s in enumerate(cmd_strings) if "rsync -e" in s and "docker exec -i" in s
        ]
        assert len(ensure_indices) == 1
        assert len(docker_rsync_indices) == 1
        assert ensure_indices[0] < docker_rsync_indices[0]

        # 5. End-to-end tunnel VM transition WITHOUT mutating provider._nodes:
        # - While status == "deploying" (even if status API pre-populates shared gateway IP),
        #   external_ip() returns None and firewall NEVER opens Ray ports to the gateway IP!
        # - Once running, SSH connects to ssh_host + ssh_port (both use_internal_ip=False/True),
        #   is_port_mapped_node() is True, RUNCRATE_NODE_IP is NEVER exported (never bricks
        #   runcrate-tunnel.service!), and shared gateway IP is NEVER added to firewall rules!
        server.state.status_polls_until_running = 2
        server.state.assign_ip_while_deploying = True
        server.state.tunnel_ssh_host = "gw.iad-1.runcrate.ai"
        tunnel_c = provider.create_node(
            {"instance_type_id": "h100-1x-tunnel-vm"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER, TAG_RAY_USER_NODE_TYPE: "gpu_worker"},
            1,
        )
        assert tunnel_c is not None
        tunnel_id = next(iter(tunnel_c))
        v1_tunnel_runner = provider.get_command_runner(
            log_prefix="t-v1: ",
            node_id=tunnel_id,
            auth_config={"ssh_user": "root", "ssh_private_key": spaced_key},
            cluster_name=cfg["cluster_name"],
            process_runner=_FakeProcRunner(),  # type: ignore[arg-type]
            use_internal_ip=False,
        )
        v2_tunnel_runner = provider.get_command_runner(
            log_prefix="t-v2: ",
            node_id=tunnel_id,
            auth_config={"ssh_user": "root", "ssh_private_key": spaced_key},
            cluster_name=cfg["cluster_name"],
            process_runner=_FakeProcRunner(),  # type: ignore[arg-type]
            use_internal_ip=True,
        )
        assert isinstance(v1_tunnel_runner, RuncrateSSHCommandRunner)
        assert isinstance(v2_tunnel_runner, RuncrateSSHCommandRunner)
        # Poll 1: still deploying even though gateway IP is populated -> external_ip is None!
        assert provider.external_ip(tunnel_id) is None
        assert server.state.instances[tunnel_id]["ip"] == server.state.tunnel_gateway_ip
        assert provider.internal_ip(tunnel_id) == server.state.tunnel_gateway_ip
        assert provider.is_port_mapped_node(tunnel_id) is True
        # Poll 2: transitions to running -> fetches GET /instances/{id} -> ssh_host populated!
        assert provider.external_ip(tunnel_id) == "gw.iad-1.runcrate.ai"
        assert provider.ssh_port(tunnel_id) == 40022
        assert provider.is_port_mapped_node(tunnel_id) is True
        assert v1_tunnel_runner._get_node_ip() == "gw.iad-1.runcrate.ai"
        assert v2_tunnel_runner._get_node_ip() == "gw.iad-1.runcrate.ai"
        assert provider.internal_ip(tunnel_id) == server.state.tunnel_gateway_ip
        # Tunnel VM MUST NOT receive RUNCRATE_NODE_IP and MUST NOT enter firewall CIDRs!
        captured_cmds.clear()
        v1_tunnel_runner.run("ip addr show")
        assert "RUNCRATE_NODE_IP=" not in " ".join(captured_cmds[-1])
        for rule in server.state.firewall_rules.values():
            assert f"{server.state.tunnel_gateway_ip}/32" not in rule["sources"]
            assert rule["sources"] == [f"{head_ip}/32"]

        # 6. Docker run_init does NOT false-positive when stdout lacks sentinel, AND still
        # executes rm -f cleanup if SSH drops mid-extraction!
        class _MotdYesNoSentinel(_FakeProcRunner):
            def check_output(self, cmd: list[str], **kwargs: Any) -> bytes:
                captured_cmds.append(list(cmd))
                joined = " ".join(cmd)
                if "RUNCRATE_HEAD_ENV_WRITTEN=1" in joined:
                    return b"Instance: ray-bayes-yes-opt\n"
                return super().check_output(cmd, **kwargs)

        docker_no_key = provider.get_command_runner(
            log_prefix="docker-nokey: ",
            node_id=head_id,
            auth_config={"ssh_user": "root", "ssh_private_key": spaced_key},
            cluster_name=cfg["cluster_name"],
            process_runner=_MotdYesNoSentinel(),  # type: ignore[arg-type]
            use_internal_ip=False,
            docker_config=docker_cfg,
        )
        assert isinstance(docker_no_key, RuncrateDockerCommandRunner)
        captured_cmds.clear()
        docker_no_key.run_init(as_head=True, file_mounts={}, sync_run_yet=True)
        nokey_run_cmds = [" ".join(c) for c in captured_cmds if "docker run" in " ".join(c)]
        assert len(nokey_run_cmds) == 1
        assert "--env-file" not in nokey_run_cmds[0]

        class _DropMidExtract(_FakeProcRunner):
            def check_output(self, cmd: list[str], **kwargs: Any) -> bytes:
                captured_cmds.append(list(cmd))
                joined = " ".join(cmd)
                if "RUNCRATE_HEAD_ENV_WRITTEN=1" in joined:
                    raise RuntimeError("ssh dropped after file creation")
                return super().check_output(cmd, **kwargs)

        docker_drop = provider.get_command_runner(
            log_prefix="docker-drop: ",
            node_id=head_id,
            auth_config={"ssh_user": "root", "ssh_private_key": spaced_key},
            cluster_name=cfg["cluster_name"],
            process_runner=_DropMidExtract(),  # type: ignore[arg-type]
            use_internal_ip=False,
            docker_config=docker_cfg,
        )
        assert isinstance(docker_drop, RuncrateDockerCommandRunner)
        captured_cmds.clear()
        docker_drop.run_init(as_head=True, file_mounts={}, sync_run_yet=True)
        assert any("rm -f /tmp/runcrate-ray-head-" in " ".join(c) for c in captured_cmds)


def test_paid_window_202_converges_ray_down_and_launch_error_mapping(tmp_path: Path) -> None:
    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        created = provider.create_node(
            {"instance_type_id": "h100-1x-minbilled"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER, TAG_RAY_USER_NODE_TYPE: "gpu_worker"},
            1,
        )
        assert created is not None
        nid = next(iter(created))
        assert provider.is_running(nid) is True
        server.state.paid_window_ids.add(nid)

        term_meta = provider.terminate_node(nid)
        assert term_meta is not None
        assert term_meta[nid]["code"] == "PAID_WINDOW"
        assert server.state.instances[nid]["status"] == "running"
        assert provider.is_terminated(nid) is True
        assert provider.non_terminated_nodes({}) == []

        provider2 = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])
        assert provider2.non_terminated_nodes({}) == []

        cases: list[tuple[int, str, dict[str, Any] | None, str]] = [
            (402, "insufficient_credits", None, "insufficient_credits"),
            (402, "BUDGET_REACHED", None, "budget_reached"),
            (402, "PAYMENT_HOLD", None, "payment_hold"),
            (409, "conflict", {"reason": "price_changed"}, "price_changed"),
            (409, "conflict", {"reason": "term_required"}, "term_required"),
            (
                409,
                "conflict",
                {"reason": "sensitive_secrets_on_community_host"},
                "sensitive_secrets",
            ),
            (422, "validation_error", None, "invalid_config"),
            (503, "service_unavailable", None, "no_capacity"),
            (502, "launch_refused", None, "launch_refused"),
        ]
        for status_code, api_code, details, expected_cat in cases:
            server.state.faults.append(
                (
                    "POST",
                    "/api/v1/instances",
                    status_code,
                    api_code,
                    f"err-{api_code}",
                    {},
                    details,
                )
            )
            with pytest.raises(NodeLaunchException) as exc_info:
                provider.create_node(
                    {"instance_type_id": "h100-1x-us-east-1"},
                    {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
                    1,
                )
            assert exc_info.value.category == expected_cat

        with pytest.raises(NodeLaunchException) as exc_env:
            provider.create_node(
                {
                    "instance_type_id": "h100-1x-us-east-1",
                    "env_vars": {"RUNCRATE_FOO": "bar"},
                },
                {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
                1,
            )
        assert exc_env.value.category == "invalid_config"

        # Pinned term_only offer returns 409 TERM_REQUIRED -> term_required!
        with pytest.raises(NodeLaunchException) as exc_term:
            provider.create_node(
                {"instance_type_id": "h100-1x-term-only"},
                {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
                1,
            )
        assert exc_term.value.category == "term_required"

        # Unknown or non-included community pinned slug -> 400 invalid_config!
        for bad_slug in ("nonexistent-slug", "h100-1x-community"):
            with pytest.raises(NodeLaunchException) as exc_slug:
                provider.create_node(
                    {"instance_type_id": bad_slug},
                    {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
                    1,
                )
            assert exc_slug.value.category == "invalid_config"

        # Booleans, floats, non-finite rates, and string startup_commands are rejected!
        for bad_cfg in (
            {"instance_type_id": "h100-1x-us-east-1", "startup_commands": "pip install foo"},
            {"gpu_type": "H100", "gpu_count": True},
            {"instance_type_id": "h100-1x-us-east-1", "max_runtime_minutes": 12.5},
            {"instance_type_id": "h100-1x-us-east-1", "idle_shutdown_minutes": False},
        ):
            with pytest.raises(NodeLaunchException) as exc_bad_cfg:
                provider.create_node(bad_cfg, {TAG_RAY_NODE_KIND: NODE_KIND_WORKER}, 1)
            assert exc_bad_cfg.value.category == "invalid_config"

        for bad_rate in (True, False, float("nan"), float("inf"), 0, -2.5):
            with pytest.raises(NodeLaunchException) as exc_rate:
                provider.create_node(
                    {"gpu_type": "H100", "max_hourly_rate": bad_rate},
                    {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
                    1,
                )
            assert exc_rate.value.category == "invalid_config"
            with pytest.raises(NodeLaunchException) as exc_exp:
                provider.create_node(
                    {"instance_type_id": "h100-1x-us-east-1", "expected_hourly_rate": bad_rate},
                    {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
                    1,
                )
            assert exc_exp.value.category == "invalid_config"


def test_partial_stored_tags_still_include_ray_node_status(tmp_path: Path) -> None:
    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        created = provider.create_node(
            {"instance_type_id": "l40s-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_HEAD, "custom-tag": "v1"},
            1,
        )
        assert created is not None
        nid = next(iter(created))
        tags = provider.node_tags(nid)
        assert TAG_RAY_NODE_STATUS in tags
        assert tags[TAG_RAY_NODE_STATUS] == STATUS_UNINITIALIZED


def test_firewall_strict_cidr_dedup_cold_hydration_labels_and_chunking(tmp_path: Path) -> None:
    # Strict CIDR refuses non-zero host bits instead of widening to /8!
    with pytest.raises(ValueError, match="Invalid firewall source"):
        _canonicalize_firewall_sources(["203.0.113.42/8"])
    assert _canonicalize_firewall_sources(["203.0.113.42"]) == ["203.0.113.42/32"]

    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        cfg["provider"]["firewall_extra_sources"] = ["198.51.100.77"]
        p1 = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        c = p1.create_node(
            {"instance_type_id": "h100-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
            2,
        )
        assert c is not None
        n1, n2 = list(c.keys())
        assert p1.is_running(n1) and p1.is_running(n2)
        ip2 = p1.internal_ip(n2)
        assert ip2 is not None

        # Inject duplicate cross-process firewall rules with identical description ->
        # next sync MUST deduplicate them cleanly!
        first_rule = next(iter(server.state.firewall_rules.values()))
        dup_id = "11111111-2222-4333-8444-555555555555"
        server.state.firewall_rules[dup_id] = {**first_rule, "id": dup_id}
        assert len(server.state.firewall_rules) == 3

        # Cold provider hydrates before terminating n1 so n2's IP is kept AND duplicate deleted!
        cold = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])
        cold.terminate_node(n1)
        assert len(server.state.firewall_rules) == 2
        for rule in server.state.firewall_rules.values():
            assert f"{ip2}/32" in rule["sources"]
            assert "198.51.100.77/32" in rule["sources"]

        # Cold provider instantiated BEFORE another process marks n2 deferred-terminated
        # still refreshes TagStore deferred terminations on cold firewall hydration!
        cold_stale_init = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])
        server.state.paid_window_ids.add(n2)
        cold.terminate_node(n2)
        assert server.state.instances[n2]["status"] == "running"
        assert len(server.state.firewall_rules) == 0
        # Trigger cold hydration on cold_stale_init -> n2 must NOT re-add firewall rules!
        cold_stale_init._maybe_sync_firewall(force=True)
        assert len(server.state.firewall_rules) == 0

    # Chunking over 20 sources including "anywhere" expansion (2 CIDRs).
    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        sources = [f"198.51.100.{i}" for i in range(1, 20)] + ["anywhere"]
        provider._apply_firewall_rules(sources)
        assert len(server.state.firewall_rules) == 4
        for rule in server.state.firewall_rules.values():
            assert len(rule["sources"]) <= 20

        provider._apply_firewall_rules(sources[:3])
        assert len(server.state.firewall_rules) == 2

    # 403 disables gracefully; reserved ports and bad/duplicate labels rejected.
    with FakeRuncrateServer() as server:
        server.state.firewall_forbidden = True
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])
        created = provider.create_node(
            {"instance_type_id": "l40s-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_HEAD},
            1,
        )
        assert created is not None
        assert provider.is_running(next(iter(created))) is True
        assert provider._firewall_disabled is True

    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        cfg["provider"]["firewall_ports"] = [[10002, 10999]]
        with pytest.raises(ValueError, match="overlaps a reserved Runcrate port"):
            RuncrateNodeProvider.bootstrap_config(cfg)

        cfg["provider"]["firewall_ports"] = [
            {"label": "dup", "port_from": 6379, "port_to": 6385},
            {"label": "dup", "port_from": 23000, "port_to": 23999},
        ]
        with pytest.raises(ValueError, match="Duplicate firewall_ports label"):
            RuncrateNodeProvider.bootstrap_config(cfg)

        cfg["provider"]["firewall_ports"] = [
            {"label": "bad\nlabel", "port_from": 6379, "port_to": 6385},
        ]
        with pytest.raises(ValueError, match="single-line printable ASCII"):
            RuncrateNodeProvider.bootstrap_config(cfg)

        cfg["provider"].pop("firewall_ports")
        cfg["provider"]["firewall_extra_sources"] = ["203.0.113.42/8"]
        with pytest.raises(ValueError, match="Invalid firewall source"):
            RuncrateNodeProvider.bootstrap_config(cfg)

        # When manage_firewall is False, firewall fields are not enforced at bootstrap.
        cfg["provider"]["manage_firewall"] = False
        bootstrapped_nofw = RuncrateNodeProvider.bootstrap_config(cfg)
        assert bootstrapped_nofw["provider"]["manage_firewall"] is False

        # Boolean max_hourly_rate is also refused eagerly at bootstrap_config().
        cfg["provider"]["max_hourly_rate"] = True
        with pytest.raises(ValueError, match="positive finite number"):
            RuncrateNodeProvider.bootstrap_config(cfg)


def test_stale_snapshot_race_guards_between_list_create_and_terminate(tmp_path: Path) -> None:
    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        seed = provider.create_node(
            {"instance_type_id": "h100-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
            1,
        )
        assert seed is not None
        old_id = next(iter(seed))
        assert provider.is_running(old_id) is True

        list_read_done = threading.Event()
        mutations_done = threading.Event()
        hook_fired = False

        def _after_list() -> None:
            nonlocal hook_fired
            if hook_fired:
                return
            hook_fired = True
            list_read_done.set()
            mutations_done.wait(timeout=5.0)

        server.state.after_list_instances_hook = _after_list

        list_result: list[str] = []

        def _run_list() -> None:
            list_result.extend(provider.non_terminated_nodes({}))

        t_list = threading.Thread(target=_run_list)
        t_list.start()
        assert list_read_done.wait(timeout=5.0)

        new_created = provider.create_node(
            {"instance_type_id": "h100-1x-us-east-1"},
            {
                TAG_RAY_NODE_KIND: NODE_KIND_WORKER,
                TAG_RAY_LAUNCH_REQUEST: "race-req-99",
            },
            1,
        )
        assert new_created is not None
        new_id = next(iter(new_created))
        provider.terminate_node(old_id)

        mutations_done.set()
        t_list.join(timeout=5.0)

        assert new_id in list_result
        assert old_id not in list_result
        assert provider.node_tags(new_id)[TAG_RAY_LAUNCH_REQUEST] == "race-req-99"
        assert provider.is_terminated(old_id) is True


def test_refresh_single_node_never_resurrects_terminated_node_and_firewall_dirty_loop(
    tmp_path: Path,
) -> None:
    with FakeRuncrateServer() as server:
        cfg = _base_cluster_config(server, tmp_path)
        cfg["provider"]["skip_ssh_key_upload"] = True
        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])

        c = provider.create_node(
            {"instance_type_id": "h100-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
            2,
        )
        assert c is not None
        n1, n2 = list(c.keys())

        in_status = threading.Event()
        release_status = threading.Event()
        status_hooked = False

        def _before_req(method: str, path: str) -> None:
            nonlocal status_hooked
            if method == "GET" and path == f"/api/v1/instances/{n1}/status" and not status_hooked:
                status_hooked = True
                in_status.set()
                release_status.wait(timeout=5.0)

        server.state.before_request_hook = _before_req
        refresh_result: list[bool] = []
        t_ref = threading.Thread(target=lambda: refresh_result.append(provider.is_running(n1)))
        t_ref.start()
        assert in_status.wait(timeout=5.0)

        provider.terminate_node(n1)
        release_status.set()
        t_ref.join(timeout=5.0)

        assert refresh_result == [False]
        assert provider.is_terminated(n1) is True
        assert n1 not in provider._nodes

        server.state.before_request_hook = None
        assert provider.is_running(n2) is True
        ip2 = provider.internal_ip(n2)
        assert ip2 is not None

        c3 = provider.create_node(
            {"instance_type_id": "h100-1x-us-east-1"},
            {TAG_RAY_NODE_KIND: NODE_KIND_WORKER},
            1,
        )
        assert c3 is not None
        n3 = next(iter(c3))

        in_fw = threading.Event()
        release_fw = threading.Event()
        fw_hooked = False

        def _before_fw(method: str, path: str) -> None:
            nonlocal fw_hooked
            if method == "GET" and path.endswith("/firewall") and not fw_hooked:
                fw_hooked = True
                in_fw.set()
                release_fw.wait(timeout=5.0)

        server.state.before_request_hook = _before_fw
        t_fw = threading.Thread(target=lambda: provider._maybe_sync_firewall(force=True))
        t_fw.start()
        assert in_fw.wait(timeout=5.0)

        assert provider.is_running(n3) is True
        ip3 = provider.internal_ip(n3)
        assert ip3 is not None

        release_fw.set()
        t_fw.join(timeout=5.0)

        expected = sorted([f"{ip2}/32", f"{ip3}/32"])
        assert len(server.state.firewall_rules) == 2
        for rule in server.state.firewall_rules.values():
            assert rule["sources"] == expected


def test_partial_batch_create_raises_for_v2_reconciler_and_concurrent_get_node_id(
    tmp_path: Path,
) -> None:
    with FakeRuncrateServer() as server:
        raw_cfg = _base_cluster_config(server, tmp_path)
        raw_cfg["available_node_types"]["gpu_worker"]["node_config"] = {
            "instance_type_id": "h100-1x-us-east-1"
        }
        cfg = prepare_config(raw_cfg)
        cfg = RuncrateNodeProvider.fillout_available_node_types_resources(cfg)
        cfg = RuncrateNodeProvider.bootstrap_config(cfg)
        cfg_path = tmp_path / "v2_partial.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        provider = RuncrateNodeProvider(cfg["provider"], cfg["cluster_name"])
        reader = FileConfigReader(str(cfg_path))
        reader.refresh_cached_autoscaling_config()
        adapter = NodeProviderAdapter(provider, reader)

        # Launch 3 workers via Ray V2 NodeProviderAdapter where 1 fails with 503 ->
        # 2 created nodes are recorded AND LaunchNodeError is enqueued so V2 Reconciler
        # binds the 2 nodes and immediately retries the 1 remaining shortfall (no 10-min stall).
        server.state.faults.append(
            ("POST", "/api/v1/instances", 503, "service_unavailable", "out of GPUs", {})
        )
        adapter.launch({"gpu_worker": 3}, "v2-partial-req")
        deadline = time.monotonic() + 5.0
        errors = []
        instances = {}
        while time.monotonic() < deadline:
            instances = adapter.get_non_terminated()
            new_errs = adapter.poll_errors()
            errors.extend(new_errs)
            if len(instances) == 2 and len(errors) == 1:
                break
            time.sleep(0.05)
        adapter._main_executor.shutdown(wait=True)

        assert len(instances) == 2
        assert len(errors) == 1
        assert errors[0].request_id == "v2-partial-req"

        live_ids = list(instances.keys())
        for nid in live_ids:
            assert provider.is_running(nid) is True
        ips = [provider.internal_ip(nid) for nid in live_ids]
        assert all(ip is not None for ip in ips)

        def _lookup_loop(idx: int) -> None:
            target_ip = ips[idx % len(ips)]
            assert target_ip is not None
            for _ in range(10):
                if idx % 2 == 0:
                    assert provider.get_node_id(target_ip, use_internal_ip=True) in live_ids
                else:
                    provider.non_terminated_nodes({})

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_lookup_loop, range(6)))


def test_ready_check_matrix_across_vm_container_and_sync_runtime(tmp_path: Path) -> None:
    """Execute the real _RUNCRATE_BASE_READY_CHECK shell expression across all boot states."""

    def _eval_check(
        *,
        has_dockerenv: bool,
        has_launch_unit: bool,
        unit_state: str,
        has_setup_complete: bool,
        has_nvidia_unit: bool = False,
        nvidia_state: str = "inactive",
    ) -> bool:
        case_name = (
            f"case_{has_dockerenv}_{has_launch_unit}_{unit_state}_"
            f"{has_setup_complete}_{has_nvidia_unit}_{nvidia_state}"
        )
        root = tmp_path / case_name
        root.mkdir(parents=True, exist_ok=True)
        bin_dir = root / "bin"
        bin_dir.mkdir(exist_ok=True)
        systemctl = bin_dir / "systemctl"
        systemctl.write_text(
            "#!/bin/bash\n"
            'if [ "$2" = "runcrate-nvidia.service" ]; then '
            f"echo {shlex.quote(nvidia_state)}; "
            f"else echo {shlex.quote(unit_state)}; fi\n",
            encoding="utf-8",
        )
        systemctl.chmod(0o755)

        dockerenv = root / ".dockerenv"
        launch_unit = root / "runcrate-launch.service"
        nvidia_unit = root / "runcrate-nvidia.service"
        setup_complete = root / "setup-complete"
        if has_dockerenv:
            dockerenv.write_text("", encoding="utf-8")
        if has_launch_unit:
            launch_unit.write_text("", encoding="utf-8")
        if has_nvidia_unit:
            nvidia_unit.write_text("", encoding="utf-8")
        if has_setup_complete:
            setup_complete.write_text("", encoding="utf-8")

        rewritten = (
            _RUNCRATE_BASE_READY_CHECK.replace("/.dockerenv", shlex.quote(str(dockerenv)))
            .replace(
                "/etc/systemd/system/runcrate-launch.service",
                shlex.quote(str(launch_unit)),
            )
            .replace(
                "/etc/systemd/system/runcrate-nvidia.service",
                shlex.quote(str(nvidia_unit)),
            )
            .replace("/var/lib/runcrate/setup-complete", shlex.quote(str(setup_complete)))
        )
        env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}
        res = subprocess.run(["bash", "-c", rewritten], env=env, check=False)
        return res.returncode == 0

    # 1. Native cloud-init VM before cloud-final writes unit or setup-complete -> MUST WAIT!
    assert (
        _eval_check(
            has_dockerenv=False,
            has_launch_unit=False,
            unit_state="inactive",
            has_setup_complete=False,
        )
        is False
    )
    # 2. Native VM while runcrate-launch.service is activating -> MUST WAIT!
    assert (
        _eval_check(
            has_dockerenv=False,
            has_launch_unit=True,
            unit_state="activating",
            has_setup_complete=False,
        )
        is False
    )
    # 3a. Native VM with setup-complete while runcrate-nvidia.service is queued (inactive) -> WAIT!
    assert (
        _eval_check(
            has_dockerenv=False,
            has_launch_unit=True,
            unit_state="active",
            has_setup_complete=True,
            has_nvidia_unit=True,
            nvidia_state="inactive",
        )
        is False
    )
    # 3b. Native VM with setup-complete while runcrate-nvidia.service is activating -> MUST WAIT!
    assert (
        _eval_check(
            has_dockerenv=False,
            has_launch_unit=True,
            unit_state="active",
            has_setup_complete=True,
            has_nvidia_unit=True,
            nvidia_state="activating",
        )
        is False
    )
    # 4a. Native VM after both runcrate-launch and runcrate-nvidia complete -> READY!
    assert (
        _eval_check(
            has_dockerenv=False,
            has_launch_unit=True,
            unit_state="active",
            has_setup_complete=True,
            has_nvidia_unit=True,
            nvidia_state="active",
        )
        is True
    )
    # 4b. Native VM when runcrate-nvidia.service reaches terminal failed state -> READY (no hang)!
    assert (
        _eval_check(
            has_dockerenv=False,
            has_launch_unit=True,
            unit_state="active",
            has_setup_complete=True,
            has_nvidia_unit=True,
            nvidia_state="failed",
        )
        is True
    )
    # 5. Native VM without runcrate-nvidia.service after setup completes -> READY!
    assert (
        _eval_check(
            has_dockerenv=False,
            has_launch_unit=True,
            unit_state="active",
            has_setup_complete=True,
        )
        is True
    )
    # 6. Container offer while runcrate-launch.service is activating -> MUST WAIT!
    assert (
        _eval_check(
            has_dockerenv=True,
            has_launch_unit=True,
            unit_state="activating",
            has_setup_complete=False,
        )
        is False
    )
    # 7. Container offer after setup completes -> READY!
    assert (
        _eval_check(
            has_dockerenv=True,
            has_launch_unit=True,
            unit_state="active",
            has_setup_complete=True,
        )
        is True
    )
    # 8. Synchronous container runtime (/.dockerenv present, no launch unit) -> READY!
    assert (
        _eval_check(
            has_dockerenv=True,
            has_launch_unit=False,
            unit_state="inactive",
            has_setup_complete=False,
        )
        is True
    )


def test_example_yamls_parse_and_prepare_cleanly() -> None:
    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    for yaml_path in sorted(examples_dir.glob("*.yaml")):
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        prepared = prepare_config(raw)
        validate_config(prepared)
        assert prepared["provider"]["type"] == "external"
        assert prepared["provider"]["module"] == "runcrate_ray.RuncrateNodeProvider"
        assert "head_node" not in prepared
        assert "worker_nodes" not in prepared
        # Verify fail-fast setup, command -v ip guards, pinned Python/Ray, and python symlink.
        init_cmds = "\n".join(prepared["initialization_commands"])
        head_cmds = "\n".join(prepared["head_start_ray_commands"])
        worker_cmds = "\n".join(prepared["worker_start_ray_commands"])
        setup_cmds = "\n".join(prepared["setup_commands"])
        assert "set -euo pipefail;" in setup_cmds
        assert "command -v ip >/dev/null 2>&1" in init_cmds
        assert "command -v ip >/dev/null 2>&1" in head_cmds
        assert "command -v ip >/dev/null 2>&1" in worker_cmds
        assert '--node-ip-address="$NODE_IP"' in head_cmds
        assert '--node-ip-address="$NODE_IP"' in worker_cmds
        assert "timeout 2 bash -c" in worker_cmds
        assert 'ip -o addr show | grep -Fq " ${RUNCRATE_NODE_IP}/"' in head_cmds
        assert 'ip -o addr show | grep -Fq " ${RUNCRATE_NODE_IP}/"' in worker_cmds
        assert "/opt/runcrate-ray-venv" in setup_cmds
        assert "ray[default]==$RAY_VERSION" in setup_cmds
        assert '--python "$PYTHON_VERSION"' in setup_cmds
        assert "/usr/local/bin/python" in setup_cmds
        assert "/etc/profile.d/runcrate-ray-venv.sh" in setup_cmds
