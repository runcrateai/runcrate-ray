"""Thread-safe REST client for the Runcrate ``/api/v1`` API.

Matches Runcrate's verified public v1 contract at ``https://www.runcrate.ai/api/v1``:
- Bearer authentication via ``RUNCRATE_API_KEY``, ``RC_RAY_API_KEY``,
  ``~/.runcrate/api_key``, or ``/etc/runcrate/secrets.env`` on head nodes
- Standard ``{"data": ...}`` and ``{"error": {"code", "message", "details"}}`` envelopes
- Safe retry semantics: retries bounded HTTP 429 using ``Retry-After`` (failing fast
  when ``Retry-After`` exceeds ``max_retry_wait`` so Ray autoscaler threads never stall),
  and retries transient network / 5xx errors strictly on idempotent methods
  (``GET``, ``DELETE``, ``PATCH``) so ``POST /instances`` never double-launches a GPU.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import shlex
import threading
import time
import weakref
from typing import Any
from urllib.parse import quote, urlparse

import requests
from requests.adapters import HTTPAdapter

from runcrate_ray._version import __version__

logger = logging.getLogger(__name__)

DEFAULT_API_URL = "https://www.runcrate.ai/api/v1"
DEFAULT_API_KEY_PATH = "~/.runcrate/api_key"
API_KEY_DASHBOARD_URL = "https://www.runcrate.ai/dashboard/api-keys"
# Non-RUNCRATE_ env key name (Runcrate reserves the RUNCRATE_ prefix in launch env_vars).
HEAD_ENV_API_KEY_NAME = "RC_RAY_API_KEY"
RUNCRATE_MACHINE_SECRETS_FILE = "/etc/runcrate/secrets.env"

# POST /api/v1/instances and DELETE /api/v1/instances/{id} both have 120s server ceilings.
DEFAULT_LAUNCH_TIMEOUT_SECONDS = 125.0
DEFAULT_READ_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0
DEFAULT_MAX_RETRY_WAIT_SECONDS = 15.0

_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class RuncrateAPIError(Exception):
    """Structured error returned by the Runcrate ``/api/v1`` API."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details or {}
        self.retry_after = retry_after


def normalize_api_url(
    api_url: str | None = None,
    *,
    allow_insecure_http: bool = False,
) -> str:
    """Resolve and strictly validate the Runcrate ``/api/v1`` base URL."""
    raw = (
        api_url
        or os.environ.get("RUNCRATE_API_URL")
        or os.environ.get("RUNCRATE_BASE_URL")
        or DEFAULT_API_URL
    ).strip()
    if not raw:
        raw = DEFAULT_API_URL
    parsed = urlparse(raw)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(f"Invalid Runcrate API URL: {raw!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Runcrate API URL must not embed credentials.")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError(
            "Runcrate API URL must not include path parameters, query parameters, or fragments."
        )
    if parsed.scheme == "http":
        host = (parsed.hostname or "").lower()
        if not allow_insecure_http and host not in _LOCALHOST_HOSTS:
            raise ValueError(
                f"Refusing insecure HTTP Runcrate API URL {raw!r}; use HTTPS "
                "(or set allow_insecure_http: true for local testing)."
            )
    normalized = raw.rstrip("/")
    if not normalized.endswith("/api/v1"):
        normalized = f"{normalized}/api/v1"
    return normalized


def _read_key_from_secrets_env(
    env_file: str = RUNCRATE_MACHINE_SECRETS_FILE,
    key_name: str = HEAD_ENV_API_KEY_NAME,
) -> str | None:
    """Read ``key_name`` from Runcrate's ``/etc/runcrate/secrets.env`` if present.

    Used as a fallback on head nodes when the autoscaler process is started under
    a non-login shell that did not source ``/etc/profile.d``.
    """
    if not os.path.isfile(env_file):
        return None
    try:
        with open(env_file, encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].lstrip()
                if not line.startswith(f"{key_name}="):
                    continue
                raw_val = line[len(key_name) + 1 :]
                try:
                    parts = shlex.split(raw_val)
                    val = parts[0] if parts else ""
                except ValueError:
                    val = raw_val.strip().strip("'\"")
                if val.strip():
                    return val.strip()
    except OSError:
        return None
    return None


def resolve_api_key(
    api_key: str | None = None,
    api_key_file: str | None = None,
    *,
    machine_secrets_file: str = RUNCRATE_MACHINE_SECRETS_FILE,
) -> str:
    """Resolve a Runcrate API key from explicit config, env vars, key file, or head env file."""
    if api_key and api_key.strip():
        return api_key.strip()
    for env_name in ("RUNCRATE_API_KEY", HEAD_ENV_API_KEY_NAME):
        env_key = os.environ.get(env_name, "").strip()
        if env_key:
            return env_key
    key_path = os.path.expanduser(api_key_file or DEFAULT_API_KEY_PATH)
    if os.path.exists(key_path):
        with open(key_path, encoding="utf-8") as fh:
            file_key = fh.read().strip()
        if file_key:
            return file_key
        raise RuncrateAPIError(
            f"Runcrate API key file {key_path} is empty. Create a key at {API_KEY_DASHBOARD_URL}."
        )
    secrets_key = _read_key_from_secrets_env(machine_secrets_file, HEAD_ENV_API_KEY_NAME)
    if secrets_key:
        return secrets_key
    raise RuncrateAPIError(
        "Runcrate API key not found. Set RUNCRATE_API_KEY or write your key to "
        f"{DEFAULT_API_KEY_PATH} (get a key at {API_KEY_DASHBOARD_URL})."
    )


def ssh_public_key_fingerprint(public_key: str) -> str:
    """Compute the OpenSSH SHA256 fingerprint matching ``ssh-keygen -l`` and Runcrate."""
    parts = public_key.strip().split()
    if len(parts) < 2:
        raise ValueError("Invalid SSH public key format; expected '<type> <base64> [comment]'.")
    blob = base64.b64decode(parts[1].encode("ascii"), validate=True)
    digest = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
    return f"SHA256:{digest}"


def _ssh_key_type(public_key: str) -> str:
    token = public_key.strip().split()[0] if public_key.strip() else ""
    if token.startswith("ssh-ed25519") or token.startswith("sk-ssh-ed25519"):
        return "ED25519"
    if token.startswith("ecdsa-sha2-") or token.startswith("sk-ecdsa-sha2-"):
        return "ECDSA"
    return "RSA"


def _parse_error_response(
    response: requests.Response,
) -> tuple[str, str | None, dict[str, Any]]:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}", None, {}
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or response.text or f"HTTP {response.status_code}")
            code = str(err["code"]) if err.get("code") is not None else None
            raw_details = err.get("details")
            details: dict[str, Any] = dict(raw_details) if isinstance(raw_details, dict) else {}
            return msg, code, details
        if isinstance(err, str):
            return err, None, {}
    return response.text.strip() or f"HTTP {response.status_code}", None, {}


def _parse_retry_after(header_value: str | None) -> int | None:
    if not header_value:
        return None
    stripped = header_value.strip()
    if stripped.isdigit():
        return int(stripped)
    return None


def _encode_path_segment(value: str, label: str) -> str:
    clean = value.strip()
    if not clean:
        raise ValueError(f"{label} must be a non-empty string")
    if (
        clean in (".", "..")
        or "/" in clean
        or "\\" in clean
        or any(ord(c) < 32 or ord(c) == 127 for c in clean)
    ):
        raise ValueError(f"Invalid {label}: {value!r}")
    return quote(clean, safe="")


class _ThreadSessionHolder:
    """Thread-local wrapper that closes its ``requests.Session`` when the thread exits."""

    def __init__(self, session: requests.Session) -> None:
        self.session = session
        self.closed = False
        self._finalizer = weakref.finalize(self, session.close)

    def close(self) -> None:
        self.closed = True
        self._finalizer()


class RuncrateClient:
    """Thread-safe HTTP client for Runcrate ``/api/v1``."""

    def __init__(
        self,
        api_key: str | None = None,
        api_key_file: str | None = None,
        api_url: str | None = None,
        *,
        timeout: float = DEFAULT_READ_TIMEOUT_SECONDS,
        launch_timeout: float = DEFAULT_LAUNCH_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        max_retry_wait: float = DEFAULT_MAX_RETRY_WAIT_SECONDS,
        allow_insecure_http: bool = False,
        machine_secrets_file: str = RUNCRATE_MACHINE_SECRETS_FILE,
    ) -> None:
        self._explicit_api_key = api_key
        self._api_key_file = api_key_file
        self._machine_secrets_file = machine_secrets_file
        self._api_url = normalize_api_url(api_url, allow_insecure_http=allow_insecure_http)
        self._timeout = float(timeout)
        self._launch_timeout = float(launch_timeout)
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff = max(0.0, float(retry_backoff))
        self._max_retry_wait = max(0.0, float(max_retry_wait))

        # Thread-local sessions keep requests.Session strictly thread-safe (no shared
        # cookie-jar mutation across threads). Weak tracking + finalizers guarantee
        # ephemeral Ray threads automatically close and release their sessions on exit.
        self._local = threading.local()
        self._sessions_lock = threading.Lock()
        self._holders: weakref.WeakSet[_ThreadSessionHolder] = weakref.WeakSet()

    def __enter__(self) -> RuncrateClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def api_url(self) -> str:
        return self._api_url

    def _get_session(self) -> requests.Session:
        holder: _ThreadSessionHolder | None = getattr(self._local, "holder", None)
        if holder is None or holder.closed:
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=8, pool_maxsize=16)
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            holder = _ThreadSessionHolder(session)
            self._local.holder = holder
            with self._sessions_lock:
                self._holders.add(holder)
        return holder.session

    def close_thread_session(self) -> None:
        """Close and release only the current thread's ``requests.Session``."""
        holder: _ThreadSessionHolder | None = getattr(self._local, "holder", None)
        if holder is None:
            return
        self._local.holder = None
        with self._sessions_lock:
            self._holders.discard(holder)
        holder.close()

    def close(self) -> None:
        """Close all live HTTP sessions created by this client."""
        with self._sessions_lock:
            holders = list(self._holders)
            self._holders.clear()
        self._local.holder = None
        for holder in holders:
            holder.close()

    def get_api_key(self) -> str:
        """Resolve the current API key."""
        return resolve_api_key(
            self._explicit_api_key,
            self._api_key_file,
            machine_secrets_file=self._machine_secrets_file,
        )

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        retry_on_5xx: bool | None = None,
    ) -> tuple[int, Any]:
        """Execute an API call and return ``(status_code, data_payload)``."""
        upper_method = method.upper()
        allow_5xx_retry = retry_on_5xx if retry_on_5xx is not None else upper_method != "POST"
        req_timeout = timeout if timeout is not None else self._timeout
        req_headers: dict[str, str] = {
            "Authorization": f"Bearer {self.get_api_key()}",
            "Accept": "application/json",
            "User-Agent": f"runcrate-ray/{__version__}",
        }
        if body is not None:
            req_headers["Content-Type"] = "application/json"
        if headers:
            req_headers.update(headers)

        url = f"{self._api_url}{path}"
        session = self._get_session()

        for attempt in range(self._max_retries + 1):
            try:
                response = session.request(
                    upper_method,
                    url,
                    headers=req_headers,
                    params=params,
                    json=body,
                    timeout=req_timeout,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                if not allow_5xx_retry or attempt == self._max_retries:
                    raise RuncrateAPIError(
                        f"Runcrate API {upper_method} {path} network error: {exc}"
                    ) from exc
                delay = min(self._retry_backoff * (attempt + 1), self._max_retry_wait)
                logger.warning(
                    "Runcrate API %s %s transient error (%s); retrying in %.1fs",
                    upper_method,
                    path,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue

            if 300 <= response.status_code < 400:
                location = response.headers.get("Location", "")
                raise RuncrateAPIError(
                    f"Runcrate API {upper_method} {path} returned unexpected redirect "
                    f"({response.status_code}) to {location!r}",
                    status_code=response.status_code,
                    code="unexpected_redirect",
                )

            if response.status_code < 400:
                if response.status_code == 204 or not response.content:
                    return response.status_code, None
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise RuncrateAPIError(
                        f"Runcrate API {upper_method} {path} returned invalid JSON",
                        status_code=response.status_code,
                    ) from exc
                data = payload.get("data") if isinstance(payload, dict) else payload
                return response.status_code, data

            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
            should_retry = response.status_code == 429 or (
                allow_5xx_retry and response.status_code >= 500
            )
            # Fail fast whenever Retry-After exceeds our retry wait ceiling (e.g., 429
            # launch backoff or 503 maintenance windows) so Ray threads never stall.
            if (
                should_retry
                and retry_after is not None
                and float(retry_after) > self._max_retry_wait
            ):
                should_retry = False

            if not should_retry or attempt == self._max_retries:
                message, code, details = _parse_error_response(response)
                raise RuncrateAPIError(
                    f"Runcrate API {upper_method} {path} failed "
                    f"({response.status_code}): {message}",
                    status_code=response.status_code,
                    code=code,
                    details=details,
                    retry_after=retry_after,
                )

            delay = (
                float(retry_after)
                if retry_after is not None
                else min(self._retry_backoff * (attempt + 1), self._max_retry_wait)
            )
            logger.debug(
                "Runcrate API %s %s returned %d; retrying in %.1fs",
                upper_method,
                path,
                response.status_code,
                delay,
            )
            time.sleep(delay)

        raise AssertionError("unreachable")  # pragma: no cover

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        retry_on_5xx: bool | None = None,
    ) -> Any:
        """Execute an API call and return the unwrapped ``data`` payload."""
        _, data = self.request_raw(
            method,
            path,
            params=params,
            body=body,
            headers=headers,
            timeout=timeout,
            retry_on_5xx=retry_on_5xx,
        )
        return data

    # ------------------------------------------------------------------ instances

    def list_instance_types(
        self,
        *,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        region: str | None = None,
        include_community: bool = False,
        include_spot: bool = False,
    ) -> list[dict[str, Any]]:
        """Call ``GET /api/v1/instances/types``."""
        params: dict[str, Any] = {}
        if gpu_type:
            params["gpu_type"] = gpu_type
        if gpu_count is not None:
            params["gpu_count"] = int(gpu_count)
        if region:
            params["region"] = region
        if include_community:
            params["include_community"] = "true"
        if include_spot:
            params["include_spot"] = "true"
        data = self.request("GET", "/instances/types", params=params or None)
        return list(data) if isinstance(data, list) else []

    def list_instances(self, search: str | None = None) -> list[dict[str, Any]]:
        """Call ``GET /api/v1/instances``."""
        params = {"search": search} if search else None
        data = self.request("GET", "/instances", params=params)
        return list(data) if isinstance(data, list) else []

    def get_instance(self, instance_id: str) -> dict[str, Any]:
        """Call ``GET /api/v1/instances/{id}``."""
        seg = _encode_path_segment(instance_id, "instance_id")
        data = self.request("GET", f"/instances/{seg}")
        if not isinstance(data, dict):
            raise RuncrateAPIError(f"Unexpected response for GET /instances/{instance_id}")
        return data

    def get_instance_status(self, instance_id: str) -> dict[str, Any]:
        """Call ``GET /api/v1/instances/{id}/status`` (actively syncs provider state)."""
        seg = _encode_path_segment(instance_id, "instance_id")
        data = self.request("GET", f"/instances/{seg}/status", timeout=max(65.0, self._timeout))
        if not isinstance(data, dict):
            raise RuncrateAPIError(f"Unexpected response for GET /instances/{instance_id}/status")
        return data

    def create_instance(self, body: dict[str, Any]) -> dict[str, Any]:
        """Call ``POST /api/v1/instances`` (never retries 5xx/timeout blindly)."""
        data = self.request(
            "POST",
            "/instances",
            body=body,
            timeout=self._launch_timeout,
            retry_on_5xx=False,
        )
        if not isinstance(data, dict):
            raise RuncrateAPIError("Unexpected response for POST /instances")
        return data

    def delete_instance(self, instance_id: str) -> tuple[int, dict[str, Any] | None]:
        """Call ``DELETE /api/v1/instances/{id}`` with full 125s volume-flush timeout.

        Returns ``(204, None)`` when terminated immediately, ``(202, metadata)``
        when held until a minimum billing window closes, or ``(404, None)`` when
        already deleted.
        """
        seg = _encode_path_segment(instance_id, "instance_id")
        try:
            status_code, data = self.request_raw(
                "DELETE",
                f"/instances/{seg}",
                timeout=self._launch_timeout,
            )
            return status_code, data if isinstance(data, dict) else None
        except RuncrateAPIError as exc:
            if exc.status_code == 404:
                return 404, None
            raise

    # ------------------------------------------------------------------ ssh keys

    def list_ssh_keys(self) -> list[dict[str, Any]]:
        """Call ``GET /api/v1/ssh-keys``."""
        data = self.request("GET", "/ssh-keys")
        return list(data) if isinstance(data, list) else []

    def ensure_ssh_key(self, name: str, public_key: str) -> str:
        """Return the Runcrate SSH key ID for ``public_key``, uploading if absent."""
        clean_key = public_key.strip()
        fingerprint = ssh_public_key_fingerprint(clean_key)
        for existing in self.list_ssh_keys():
            if existing.get("fingerprint") == fingerprint and existing.get("id"):
                return str(existing["id"])

        key_type = _ssh_key_type(clean_key)
        try:
            created = self.request(
                "POST",
                "/ssh-keys",
                body={"name": name, "public_key": clean_key, "type": key_type},
            )
        except RuncrateAPIError as exc:
            if exc.status_code != 409:
                raise
            # Re-check in case a concurrent caller registered the same key.
            for existing in self.list_ssh_keys():
                if existing.get("fingerprint") == fingerprint and existing.get("id"):
                    return str(existing["id"])
            # Name collision with a different key: disambiguate with fingerprint suffix.
            unique_name = f"{name}-{fingerprint[7:15]}"
            created = self.request(
                "POST",
                "/ssh-keys",
                body={"name": unique_name, "public_key": clean_key, "type": key_type},
            )
        if not isinstance(created, dict) or not created.get("id"):
            raise RuncrateAPIError("POST /ssh-keys did not return a key id")
        return str(created["id"])

    # ------------------------------------------------------------------ firewall

    def list_firewall_rules(self, environment_id: str = "current") -> list[dict[str, Any]]:
        """Call ``GET /api/v1/environments/{env}/firewall``."""
        env_seg = _encode_path_segment(environment_id, "environment_id")
        data = self.request("GET", f"/environments/{env_seg}/firewall")
        if isinstance(data, dict) and isinstance(data.get("rules"), list):
            return list(data["rules"])
        return []

    def create_firewall_rule(
        self,
        *,
        protocol: str,
        port_from: int,
        port_to: int,
        sources: list[str],
        description: str,
        environment_id: str = "current",
    ) -> dict[str, Any]:
        """Call ``POST /api/v1/environments/{env}/firewall``."""
        env_seg = _encode_path_segment(environment_id, "environment_id")
        body: dict[str, Any] = {
            "protocol": protocol,
            "port_from": int(port_from),
            "port_to": int(port_to),
            "sources": sources,
            "description": description[:100],
        }
        data = self.request("POST", f"/environments/{env_seg}/firewall", body=body)
        if isinstance(data, dict) and isinstance(data.get("rule"), dict):
            return dict(data["rule"])
        return dict(data) if isinstance(data, dict) else {}

    def update_firewall_rule(
        self,
        rule_id: str,
        *,
        sources: list[str],
        environment_id: str = "current",
    ) -> dict[str, Any]:
        """Call ``PATCH /api/v1/environments/{env}/firewall/{ruleId}``."""
        env_seg = _encode_path_segment(environment_id, "environment_id")
        rule_seg = _encode_path_segment(rule_id, "rule_id")
        data = self.request(
            "PATCH",
            f"/environments/{env_seg}/firewall/{rule_seg}",
            body={"sources": sources},
        )
        if isinstance(data, dict) and isinstance(data.get("rule"), dict):
            return dict(data["rule"])
        return dict(data) if isinstance(data, dict) else {}

    def delete_firewall_rule(
        self,
        rule_id: str,
        *,
        environment_id: str = "current",
    ) -> None:
        """Call ``DELETE /api/v1/environments/{env}/firewall/{ruleId}``."""
        env_seg = _encode_path_segment(environment_id, "environment_id")
        rule_seg = _encode_path_segment(rule_id, "rule_id")
        try:
            self.request("DELETE", f"/environments/{env_seg}/firewall/{rule_seg}")
        except RuncrateAPIError as exc:
            if exc.status_code != 404:
                raise
