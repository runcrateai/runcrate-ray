"""Unit tests for RuncrateClient auth, retries, timeouts, SSH keys, and URL hardening."""

from __future__ import annotations

import base64
import hashlib
import time
from pathlib import Path
from typing import Any

import pytest

from runcrate_ray import __version__
from runcrate_ray.client import (
    DEFAULT_LAUNCH_TIMEOUT_SECONDS,
    HEAD_ENV_API_KEY_NAME,
    RuncrateAPIError,
    RuncrateClient,
    normalize_api_url,
    resolve_api_key,
    ssh_public_key_fingerprint,
)
from tests.fake_runcrate_server import FakeRuncrateServer


def _make_fake_pubkey(
    seed: bytes, key_type: str = "ssh-ed25519", comment: str = "test@local"
) -> str:
    blob = b"\x00\x00\x00\x0b" + key_type.encode("ascii") + hashlib.sha256(seed).digest()
    return f"{key_type} {base64.b64encode(blob).decode('ascii')} {comment}"


def test_normalize_api_url_enforces_https_and_rejects_credentials_query_fragment() -> None:
    assert normalize_api_url("https://www.runcrate.ai") == "https://www.runcrate.ai/api/v1"
    assert normalize_api_url("https://www.runcrate.ai/api/v1/") == "https://www.runcrate.ai/api/v1"
    assert normalize_api_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080/api/v1"
    with pytest.raises(ValueError, match="Refusing insecure HTTP"):
        normalize_api_url("http://api.example.com/api/v1")
    with pytest.raises(ValueError, match="must not embed credentials"):
        normalize_api_url("https://user:pass@www.runcrate.ai/api/v1")
    with pytest.raises(ValueError, match="path parameters, query parameters, or fragments"):
        normalize_api_url("https://www.runcrate.ai/api/v1?foo=bar")
    with pytest.raises(ValueError, match="path parameters, query parameters, or fragments"):
        normalize_api_url("https://www.runcrate.ai/api/v1#frag")
    with pytest.raises(ValueError, match="path parameters, query parameters, or fragments"):
        normalize_api_url("https://www.runcrate.ai/api/v1;extra=1")


def test_resolve_api_key_precedence_and_machine_secrets_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "api_key"
    key_file.write_text("rc_live_from_file\n", encoding="utf-8")
    secrets_env = tmp_path / "secrets.env"
    secrets_env.write_text(
        f"# head node encrypted env\nexport {HEAD_ENV_API_KEY_NAME}='rc_live_from_secrets_env'\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("RUNCRATE_API_KEY", raising=False)
    monkeypatch.delenv(HEAD_ENV_API_KEY_NAME, raising=False)

    assert (
        resolve_api_key(
            None,
            str(tmp_path / "missing_key"),
            machine_secrets_file=str(secrets_env),
        )
        == "rc_live_from_secrets_env"
    )
    assert (
        resolve_api_key(None, str(key_file), machine_secrets_file=str(secrets_env))
        == "rc_live_from_file"
    )
    monkeypatch.setenv(HEAD_ENV_API_KEY_NAME, "rc_live_from_head_env")
    assert (
        resolve_api_key(None, str(key_file), machine_secrets_file=str(secrets_env))
        == "rc_live_from_head_env"
    )
    monkeypatch.setenv("RUNCRATE_API_KEY", "rc_live_from_env")
    assert resolve_api_key(None, str(key_file)) == "rc_live_from_env"
    assert resolve_api_key("rc_live_explicit", str(key_file)) == "rc_live_explicit"


def test_client_retries_bounded_429_and_fails_fast_on_long_retry_after() -> None:
    with FakeRuncrateServer() as server:
        client = RuncrateClient(
            api_key=server.state.api_key,
            api_url=server.api_url,
            max_retries=3,
            retry_backoff=0.01,
            max_retry_wait=5.0,
        )
        try:
            server.state.faults.append(
                ("GET", "/api/v1/instances", 503, "service_unavailable", "busy", {})
            )
            assert client.list_instances() == []

            server.state.faults.append(
                (
                    "POST",
                    "/api/v1/instances",
                    429,
                    "rate_limited",
                    "slow down",
                    {"Retry-After": "0"},
                )
            )
            created = client.create_instance({"name": "retry-429-ok", "gpu_type": "H100"})
            assert created["id"].startswith("inst-")

            server.state.faults.append(
                (
                    "POST",
                    "/api/v1/instances",
                    429,
                    "rate_limited",
                    "launch backoff",
                    {"Retry-After": "300"},
                )
            )
            t0 = time.monotonic()
            with pytest.raises(RuncrateAPIError) as exc_info:
                client.create_instance({"name": "fail-fast-429", "gpu_type": "H100"})
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0
            assert exc_info.value.status_code == 429
            assert exc_info.value.retry_after == 300

            # 503 with Retry-After exceeding max_retry_wait also fails fast on idempotent GET!
            server.state.faults.append(
                (
                    "GET",
                    "/api/v1/instances",
                    503,
                    "service_unavailable",
                    "maintenance",
                    {"Retry-After": "60"},
                )
            )
            t503 = time.monotonic()
            with pytest.raises(RuncrateAPIError) as exc_503:
                client.list_instances()
            assert time.monotonic() - t503 < 2.0
            assert exc_503.value.status_code == 503
            assert exc_503.value.retry_after == 60

            server.state.faults.append(
                ("POST", "/api/v1/instances", 500, "internal_error", "boom", {})
            )
            post_before = sum(
                1
                for m, p, _ in server.state.requests_log
                if m == "POST" and p.endswith("/instances")
            )
            with pytest.raises(RuncrateAPIError) as exc_500:
                client.create_instance({"name": "no-500-retry", "gpu_type": "H100"})
            assert exc_500.value.status_code == 500
            post_after = sum(
                1
                for m, p, _ in server.state.requests_log
                if m == "POST" and p.endswith("/instances")
            )
            assert post_after == post_before + 1
        finally:
            client.close()


def test_client_rejects_redirects_path_traversal_and_uses_versioned_ua_and_125s_delete() -> None:
    with FakeRuncrateServer() as server:
        with RuncrateClient(api_key=server.state.api_key, api_url=server.api_url) as client:
            # Rejects redirects to protect Authorization header.
            server.state.faults.append(
                (
                    "GET",
                    "/api/v1/instances",
                    302,
                    "redirect",
                    "moved",
                    {"Location": "http://evil.example.com/steal"},
                )
            )
            with pytest.raises(RuncrateAPIError) as exc_redir:
                client.list_instances()
            assert exc_redir.value.status_code == 302
            assert exc_redir.value.code == "unexpected_redirect"

            # Rejects bare ".", "..", embedded slashes, backslashes, and control chars.
            for bad_id in (".", "..", "abc/../ssh-keys", "a\\b", "bad\nid"):
                with pytest.raises(ValueError, match="Invalid"):
                    client.get_instance(bad_id)
                with pytest.raises(ValueError, match="Invalid"):
                    client.delete_firewall_rule(bad_id)

            # delete_instance passes the full 125s launch_timeout and versioned User-Agent.
            seen_timeouts: list[float | None] = []
            seen_ua: list[str] = []
            session = client._get_session()
            orig_send = session.request

            def _spy_session_request(method: str, url: str, **kwargs: Any) -> Any:
                seen_ua.append(str((kwargs.get("headers") or {}).get("User-Agent") or ""))
                if method == "DELETE":
                    seen_timeouts.append(kwargs.get("timeout"))
                return orig_send(method, url, **kwargs)

            session.request = _spy_session_request  # type: ignore[method-assign]
            created = client.create_instance({"name": "del-timeout-check", "gpu_type": "L40S"})
            status_code, _ = client.delete_instance(created["id"])
            assert status_code == 204
            assert seen_timeouts == [DEFAULT_LAUNCH_TIMEOUT_SECONDS]
            assert all(ua == f"runcrate-ray/{__version__}" for ua in seen_ua)


def test_ensure_ssh_key_deduplicates_handles_collision_and_detects_ecdsa() -> None:
    with FakeRuncrateServer() as server:
        client = RuncrateClient(api_key=server.state.api_key, api_url=server.api_url)
        try:
            key1 = _make_fake_pubkey(b"key-one", "ssh-ed25519")
            key2 = _make_fake_pubkey(b"key-two", "ecdsa-sha2-nistp256")

            id1 = client.ensure_ssh_key("ray-cluster", key1)
            assert client.ensure_ssh_key("ray-cluster", key1) == id1
            assert len(server.state.ssh_keys) == 1
            assert server.state.ssh_keys[0]["type"] == "ED25519"

            id2 = client.ensure_ssh_key("ray-cluster", key2)
            assert id2 != id1
            assert len(server.state.ssh_keys) == 2
            assert server.state.ssh_keys[1]["type"] == "ECDSA"
            fp2 = ssh_public_key_fingerprint(key2)
            assert server.state.ssh_keys[1]["name"] == f"ray-cluster-{fp2[7:15]}"
        finally:
            client.close()


def test_ephemeral_thread_sessions_are_not_leaked_and_lazy_init_works() -> None:
    import gc
    import subprocess
    import sys
    import threading

    with FakeRuncrateServer() as server:
        with RuncrateClient(api_key=server.state.api_key, api_url=server.api_url) as client:

            def _worker() -> None:
                assert client.list_instances() == []

            threads = [threading.Thread(target=_worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            threads.clear()
            gc.collect()
            # All 4 exited thread holders must have been garbage-collected (zero leak).
            assert len(client._holders) == 0

        # Cross-thread reuse after client.close() allocates a fresh live finalized session!
        client2 = RuncrateClient(api_key=server.state.api_key, api_url=server.api_url)
        first_sessions: list[object] = []
        second_sessions: list[object] = []
        proceed = threading.Event()
        first_done = threading.Event()

        def _reuse_worker() -> None:
            first_sessions.append(client2._get_session())
            assert client2.list_instances() == []
            first_done.set()
            proceed.wait(timeout=5.0)
            second_sessions.append(client2._get_session())
            assert client2.list_instances() == []

        t = threading.Thread(target=_reuse_worker)
        t.start()
        assert first_done.wait(timeout=5.0)
        client2.close()
        proceed.set()
        t.join(timeout=5.0)
        assert len(first_sessions) == 1 and len(second_sessions) == 1
        assert first_sessions[0] is not second_sessions[0]
        client2.close()

        # Verify FakeRuncrateServer strict validation parity (bool gpu_count, invalid
        # expected_hourly_rate, non-string env_vars, and 409 conflict/term_required shape).
        with RuncrateClient(api_key=server.state.api_key, api_url=server.api_url) as vclient:
            for bad_body in (
                {"name": "bad-bool", "gpu_type": "H100", "gpu_count": True},
                {"name": "bad-rate", "gpu_type": "H100", "expected_hourly_rate": -1.0},
                {"name": "bad-env", "gpu_type": "H100", "env_vars": {"FOO": 123}},
                {"name": "bad-eea", "gpu_type": "H100", "eea_only": "yes"},
                {"name": "bad-stop", "gpu_type": "H100", "auto_stop_action": "stop"},
                {"name": "bad-cmds", "gpu_type": "H100", "startup_commands": "echo hi"},
            ):
                with pytest.raises(RuncrateAPIError) as exc_bad:
                    vclient.create_instance(bad_body)
                assert exc_bad.value.status_code == 422

            ok_created = vclient.create_instance(
                {"name": "shape-check", "instance_type_id": "l40s-1x-us-east-1"}
            )
            assert "deployment_type" not in ok_created
            assert vclient.get_instance(ok_created["id"])["deployment_type"] == "vm"
            vclient.delete_instance(ok_created["id"])

            with pytest.raises(RuncrateAPIError) as exc_term:
                vclient.create_instance(
                    {"name": "term-check", "instance_type_id": "h100-1x-term-only"}
                )
            assert exc_term.value.status_code == 409
            assert exc_term.value.code == "conflict"
            assert exc_term.value.details == {"reason": "term_required"}

    # Importing runcrate_ray and RuncrateClient does not eagerly import ray!
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, runcrate_ray; assert 'ray' not in sys.modules; "
            "assert runcrate_ray.RuncrateClient is not None",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
