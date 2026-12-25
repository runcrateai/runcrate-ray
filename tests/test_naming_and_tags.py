"""Unit tests for collision-free naming and thread/process-safe TagStore."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ray.autoscaler._private.util import hash_launch_conf

from runcrate_ray.naming import (
    build_instance_name,
    cluster_hash,
    known_node_type_map,
    parse_instance_name,
)
from runcrate_ray.tag_store import TagStore


def test_instance_name_roundtrip_preserves_real_ray_52char_base32hex_launch_hash(
    tmp_path: Path,
) -> None:
    key_file = tmp_path / "ray.pem"
    key_file.write_text("dummy-private-key\n", encoding="utf-8")
    real_launch_hash = hash_launch_conf(
        {"gpu_type": "H100", "gpu_count": 1, "region": "us-east"},
        {"ssh_user": "root", "ssh_private_key": str(key_file)},
    )
    assert len(real_launch_hash) == 52
    name = build_instance_name(
        cluster_name="prod_cluster-1",
        node_kind="head",
        user_node_type="ray.head.default",
        launch_config_hash=real_launch_hash,
        nonce="abc123",
    )
    parsed = parse_instance_name(name, expected_cluster_name="prod_cluster-1")
    assert parsed is not None
    assert parsed.node_kind == "head"
    assert parsed.user_node_type == "ray.head.default"
    assert parsed.launch_config_hash == real_launch_hash
    assert parsed.nonce == "abc123"


def test_instance_name_roundtrip_also_accepts_legacy_40char_sha1_hash() -> None:
    legacy_hash = hashlib.sha1(b"head-launch-config").hexdigest()
    assert len(legacy_hash) == 40
    name = build_instance_name(
        cluster_name="legacy-cluster",
        node_kind="worker",
        user_node_type="gpu_worker",
        launch_config_hash=legacy_hash,
        nonce="def456",
    )
    parsed = parse_instance_name(name, expected_cluster_name="legacy-cluster")
    assert parsed is not None
    assert parsed.launch_config_hash == legacy_hash


def test_cluster_isolation_prevents_prefix_and_slug_collisions() -> None:
    lh = hash_launch_conf({"gpu_type": "H100"}, {"ssh_user": "root"})
    name_a = build_instance_name("train_a", "worker", "gpu_worker", lh)
    name_b = build_instance_name("train-a", "worker", "gpu_worker", lh)
    name_prefix = build_instance_name("train", "worker", "gpu_worker", lh)
    name_longer = build_instance_name("train-2", "worker", "gpu_worker", lh)

    assert cluster_hash("train_a") != cluster_hash("train-a")
    assert parse_instance_name(name_a, expected_cluster_name="train-a") is None
    assert parse_instance_name(name_b, expected_cluster_name="train_a") is None
    assert parse_instance_name(name_longer, expected_cluster_name="train") is None
    assert parse_instance_name(name_prefix, expected_cluster_name="train") is not None


def test_long_node_type_uses_hash_token_and_decodes_with_map() -> None:
    long_type = "custom_multi_node_gpu_worker_pool_with_very_long_identifier_name_v2"
    name = build_instance_name("my-cluster", "worker", long_type, None)
    assert len(name) < 90
    mapping = known_node_type_map([long_type])
    parsed = parse_instance_name(name, expected_cluster_name="my-cluster", known_node_types=mapping)
    assert parsed is not None
    assert parsed.user_node_type == long_type
    assert parsed.launch_config_hash is None


def test_tag_store_thread_safety_prune_deferred_and_cross_process_guard(tmp_path: Path) -> None:
    tags_path = str(tmp_path / "tags.json")
    store = TagStore(tags_path)

    def writer(idx: int) -> None:
        store.update(f"node-{idx}", {"ray-node-status": "up-to-date", "idx": str(idx)})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(writer, range(32)))

    all_tags = store.get_all()
    assert len(all_tags) == 32
    for i in range(32):
        assert all_tags[f"node-{i}"]["idx"] == str(i)

    # Mark deferred paid-window termination: removes node tags and persists deferred marker.
    store.mark_deferred_termination("node-5", "2026-12-25T08:00:00Z")
    assert "node-5" not in store.get_all()
    assert store.get_deferred_terminations() == {"node-5"}

    # Cross-process prune guard: Process B writes node-fresh AFTER Process A took snapshot_epoch.
    snapshot_epoch = time.time() + 0.01
    time.sleep(0.02)
    other_proc_store = TagStore(tags_path)
    other_proc_store.update("node-fresh", {"ray-launch-request": "proc-b-req"})

    store.prune(
        {"node-0", "node-1"},
        live_api_ids={"node-0", "node-1", "node-5"},
        snapshot_epoch=snapshot_epoch,
    )
    assert set(store.get_all().keys()) == {"node-0", "node-1", "node-fresh"}
    assert store.get("node-fresh")["ray-launch-request"] == "proc-b-req"
    assert store.get_deferred_terminations() == {"node-5"}

    # Once gone from live_api_ids and older than snapshot_epoch, both are pruned cleanly.
    store.prune({"node-0", "node-1"}, live_api_ids={"node-0", "node-1"})
    assert store.get_deferred_terminations() == set()
    assert set(store.get_all().keys()) == {"node-0", "node-1"}

    store.remove("node-0")
    assert set(store.get_all().keys()) == {"node-1"}
