"""In-memory HTTP fake of Runcrate's ``/api/v1`` API for unit & integration tests.

Independently implements Runcrate's public v1 API contract (no imports from
``runcrate_ray`` to avoid circular self-validation):
- Standard ``{"data": ...}`` / ``{"error": {"code", "message", "details"}}`` envelopes
- Bearer auth, OpenSSH public key validation, fingerprint deduplication, 409 conflicts
- Real region codes (``us-east-1``, ``us-east-2``, ``eu-west-1``, ``no-3``, ``de/fra/2``)
  with Runcrate ``/api/v1`` region/country filtering, display location names on instances
  (including zone-only ``Norway 3``), and ``H200``/``H200_nvl`` GPU matching
- Strict ``RUNCRATE_*`` prefix, regex, duplicate, per-value 32KB, 200-key, NUL, and 64KB
  ``env_vars`` checks (HTTP 422)
- Server-side ``eea_only``, ``gpu_count in (1, 2, 4, 8)``, runtime/idle limits,
  ``auto_stop_action="pause"`` storage requirement, stale-offer 400 errors, and
  409 sensitive-secret host conflicts
- Real 409 ``conflict`` + ``details = {"reason": "price_changed", "hourly_rate_usd", ...}``
- Instance lifecycle starting in ``deploying`` -> ``running`` via ``GET /instances/{id}/status``
- Real HTTP 202 ``PAID_WINDOW`` leaving the instance ``status: "running"``
- Strict-CIDR firewall CRUD enforcing reserved single-port rules, 50-rule limit,
  non-empty ``sources``, UUID IDs, JSON content-type, single-line <=100-char descriptions,
  ``<= 20`` expanded sources, and real v1 ``{"data": rule}``
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import math
import re
import threading
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

_VALID_GPU_COUNTS = frozenset({1, 2, 4, 8})
# Matches Runcrate's /api/v1 firewall rules: single-port rules on reserved system ports
# are rejected (port 22 is user-manageable).
_RESERVED_SINGLE_PORTS = frozenset({7681, 10010, 10011, 25443})
_FIREWALL_RULE_LIMIT = 50
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)


def _fake_ssh_fingerprint(public_key: str) -> str:
    parts = public_key.strip().split()
    if len(parts) < 2:
        raise ValueError("Invalid SSH public key")
    blob = base64.b64decode(parts[1].encode("ascii"), validate=True)
    digest = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
    return f"SHA256:{digest}"


_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_VALID_SSH_KEY_PREFIXES = (
    "ssh-ed25519 ",
    "ssh-rsa ",
    "ecdsa-sha2-nistp256 ",
    "ecdsa-sha2-nistp384 ",
    "ecdsa-sha2-nistp521 ",
    "sk-ssh-ed25519@openssh.com ",
    "sk-ecdsa-sha2-nistp256@openssh.com ",
)
_FAKE_EEA_COUNTRIES = frozenset(
    {
        "austria",
        "belgium",
        "bulgaria",
        "croatia",
        "cyprus",
        "czechia",
        "czech republic",
        "denmark",
        "estonia",
        "finland",
        "france",
        "germany",
        "greece",
        "hungary",
        "iceland",
        "ireland",
        "italy",
        "latvia",
        "liechtenstein",
        "lithuania",
        "luxembourg",
        "malta",
        "netherlands",
        "norway",
        "poland",
        "portugal",
        "romania",
        "slovakia",
        "slovenia",
        "spain",
        "sweden",
    }
)


def _fake_gpu_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", name.upper())


def _fake_gpu_answers(requested: str, offered: str) -> bool:
    req = _fake_gpu_key(requested)
    off = _fake_gpu_key(offered)
    if req == "H200":
        return off in ("H200", "H200NVL")
    if req == "H200SXM":
        return off == "H200"
    return req == off


def _fake_location_is_eea(location: str | None) -> bool:
    if not location:
        return False
    tail = location.rsplit(",", 1)[-1].strip().lower()
    tail = re.sub(r"\s*\([^)]*\)\s*$", "", tail).strip()
    tail = re.sub(r"\s+\d+$", "", tail).strip()
    return tail in _FAKE_EEA_COUNTRIES


def _fake_region_matches(requested: str, offer_region: str, offer_location: str = "") -> bool:
    req_raw = requested.strip().lower()
    if req_raw in ("", "auto", "any", "global"):
        return True
    req = req_raw.replace("/", "-")
    off = offer_region.strip().lower().replace("/", "-")
    if off == req or off.startswith(f"{req}-"):
        return True
    loc = offer_location.strip().lower()
    return bool(loc and (loc == req_raw or req_raw in loc))


def _fake_normalize_cidrs(raw_sources: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_sources:
        token = str(raw).strip()
        if not token:
            continue
        if token.lower() in ("anywhere", "*"):
            expanded: tuple[str, ...] = ("0.0.0.0/0", "::/0")
        else:
            # Matches Runcrate's strict CIDR validation: non-zero host bits are refused.
            net = ipaddress.ip_network(token, strict=True)
            expanded = (str(net),)
        for cidr in expanded:
            if cidr not in seen:
                seen.add(cidr)
                out.append(cidr)
    return out


def _round_half_up_micro(dollars: float) -> int:
    return math.floor(dollars * 1_000_000.0 + 0.5)


class FakeRuncrateState:
    """Thread-safe mutable backing state for ``FakeRuncrateServer``."""

    def __init__(self, api_key: str = "rc_live_test_key_123456") -> None:
        self.lock = threading.RLock()
        self.api_key = api_key
        self.offers: list[dict[str, Any]] = [
            {
                "id": "l40s-1x-us-east-1",
                "gpu_type": "L40S",
                "gpu_count": 1,
                "cpu_cores": 8,
                "memory_gb": 64,
                "storage_gb": 200,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 1.10,
            },
            {
                "id": "h100-1x-us-east-1",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 2.40,
            },
            {
                "id": "h100-1x-us-east-2",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 12,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-2",
                "location": "Ohio, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 2.55,
            },
            {
                "id": "h100-1x-no-3",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "no-3",
                "location": "Norway 3",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 2.75,
            },
            {
                "id": "h100-1x-no-3-portmapped",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 8,
                "memory_gb": 64,
                "storage_gb": 200,
                "region": "no-3",
                "location": "Norway 3",
                "deployment_type": "container",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": True,
                "hourly_rate": 2.10,
            },
            {
                "id": "h100-1x-no-3-minbilled",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 12,
                "memory_gb": 96,
                "storage_gb": 300,
                "region": "no-3",
                "location": "Norway 3",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "minimum_billed_minutes": 60,
                "hourly_rate": 2.30,
            },
            {
                "id": "h100-1x-tunnel-vm",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": True,
                "hourly_rate": 1.85,
            },
            {
                "id": "h100-1x-eu-west-1",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "eu-west-1",
                "location": "Dublin, Ireland",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 2.80,
            },
            {
                "id": "h200-nvl-1x-de-fra-2",
                "gpu_type": "H200_nvl",
                "gpu_count": 1,
                "cpu_cores": 24,
                "memory_gb": 192,
                "storage_gb": 800,
                "region": "de/fra/2",
                "location": "Frankfurt, Germany",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 3.20,
            },
            {
                "id": "a100-80g-1x-us-east-1",
                "gpu_type": "A100_80G",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 1.70,
            },
            {
                "id": "rtxpro6000-1x-us-east-1",
                "gpu_type": "RTXPro6000",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 1.65,
            },
            {
                "id": "mi300x-1x-us-east-1",
                "gpu_type": "MI300X",
                "gpu_count": 1,
                "cpu_cores": 20,
                "memory_gb": 256,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 2.00,
            },
            {
                "id": "gaudi3-1x-us-east-1",
                "gpu_type": "GAUDI3",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 2.20,
            },
            {
                "id": "a6000-1x-us-east-1",
                "gpu_type": "A6000",
                "gpu_count": 1,
                "cpu_cores": 8,
                "memory_gb": 64,
                "storage_gb": 200,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 1.50,
            },
            {
                "id": "h100-1x-portmapped",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "container",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": True,
                "hourly_rate": 1.80,
            },
            {
                "id": "h100-1x-minbilled",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": False,
                "port_mapped": False,
                "minimum_billed_minutes": 60,
                "hourly_rate": 1.90,
            },
            {
                "id": "h100-1x-community",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "community",
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 1.50,
            },
            {
                "id": "h100-1x-spot",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "capacity_tier": "spot",
                "reclaim_notice_minutes": 5,
                "term_only": False,
                "port_mapped": False,
                "hourly_rate": 1.60,
            },
            {
                "id": "h100-1x-term-only",
                "gpu_type": "H100",
                "gpu_count": 1,
                "cpu_cores": 16,
                "memory_gb": 128,
                "storage_gb": 500,
                "region": "us-east-1",
                "location": "Virginia, United States",
                "deployment_type": "vm",
                "host_tier": "datacenter",
                "term_only": True,
                "port_mapped": False,
                "hourly_rate": 1.20,
            },
        ]
        self.instances: dict[str, dict[str, Any]] = {}
        self.ssh_keys: list[dict[str, Any]] = []
        self.firewall_rules: dict[str, dict[str, Any]] = {}
        self.firewall_forbidden = False
        self.requests_log: list[tuple[str, str, dict[str, Any] | None]] = []
        self.next_ip_octet = 10
        # Fault tuples: (method, path_prefix, status, code, msg, headers[, details])
        self.faults: list[tuple[Any, ...]] = []
        self.status_polls_until_running = 1
        self.status_poll_counts: dict[str, int] = {}
        # Real Runcrate POST /api/v1/instances returns status "deploying".
        self.initial_instance_status = "deploying"
        self.default_ssh_port = 22
        self.tunnel_ssh_host: str | None = None
        self.tunnel_gateway_ip = "198.51.100.250"
        self.port_mapped_host_ip = "198.51.100.200"
        self.assign_ip_while_deploying = False
        self.paid_window_ids: set[str] = set()
        self.stale_offer_ids: set[str] = set()
        self.sensitive_secret_refused_offer_ids: set[str] = set()
        self.eea_volume_refused_offer_ids: set[str] = set()
        self.slow_volume_nic_offer_ids: set[str] = set()
        self.before_request_hook: Callable[[str, str], None] | None = None
        self.after_list_instances_hook: Callable[[], None] | None = None

    def pop_fault(
        self, method: str, path: str
    ) -> tuple[int, str, str, dict[str, str], dict[str, Any] | None] | None:
        with self.lock:
            for idx, entry in enumerate(self.faults):
                m, prefix = entry[0], entry[1]
                if m == method and path.startswith(prefix):
                    self.faults.pop(idx)
                    status = int(entry[2])
                    code = str(entry[3])
                    msg = str(entry[4])
                    hdrs = dict(entry[5])
                    details = dict(entry[6]) if len(entry) > 6 and entry[6] is not None else None
                    return status, code, msg, hdrs, details
        return None


def _make_handler(state: FakeRuncrateState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(
            self,
            status_code: int,
            payload: dict[str, Any] | None,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status_code)
            if headers:
                for k, v in headers.items():
                    self.send_header(k, v)
            if status_code == 204 or payload is None:
                self.end_headers()
                return
            raw = json.dumps(payload).encode("utf-8")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any] | None:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return None
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization") or ""
            if auth != f"Bearer {state.api_key}":
                self._send_json(
                    401,
                    {"error": {"code": "unauthorized", "message": "Invalid API key"}},
                )
                return False
            return True

        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            body = self._read_json() if method in ("POST", "PATCH") else None

            if not self._check_auth():
                return

            with state.lock:
                state.requests_log.append((method, path, body))
                hook = state.before_request_hook

            if hook is not None:
                hook(method, path)

            fault = state.pop_fault(method, path)
            if fault is not None:
                sc, code, msg, hdrs, details = fault
                if 300 <= sc < 400:
                    self._send_json(sc, None, hdrs)
                    return
                err_obj: dict[str, Any] = {"code": code, "message": msg}
                if details is not None:
                    err_obj["details"] = details
                self._send_json(sc, {"error": err_obj}, hdrs)
                return

            if not path.startswith("/api/v1"):
                self._send_json(404, {"error": {"code": "not_found", "message": "Not found"}})
                return

            sub = path[len("/api/v1") :]

            # GET /instances/types
            if method == "GET" and sub == "/instances/types":
                raw_gpu_types = query.get("gpu_type") or []
                raw_regions = query.get("region") or []
                if len(raw_gpu_types) > 1 or len(raw_regions) > 1:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "code": "bad_request",
                                "message": "Send gpu_type and region once each",
                            }
                        },
                    )
                    return
                gpu_type = raw_gpu_types[0] if raw_gpu_types else None
                gpu_count_s = (query.get("gpu_count") or [None])[0]
                gc: int | None = None
                if gpu_count_s is not None:
                    # Real Runcrate uses JS parseInt(raw) || undefined: non-numeric or 0 -> None.
                    m = re.match(r"^\s*([+-]?\d+)", gpu_count_s)
                    parsed_gc = int(m.group(1)) if m else 0
                    gc = parsed_gc if parsed_gc != 0 else None
                    if gc is not None and gc not in _VALID_GPU_COUNTS:
                        self._send_json(
                            400,
                            {
                                "error": {
                                    "code": "bad_request",
                                    "message": "gpu_count must be one of 1, 2, 4, 8",
                                }
                            },
                        )
                        return
                region = raw_regions[0] if raw_regions else None
                inc_comm = (query.get("include_community") or ["false"])[0] in ("true", "1")
                inc_spot = (query.get("include_spot") or ["false"])[0] in ("true", "1")
                with state.lock:
                    result = []
                    for offer in state.offers:
                        if not inc_comm and offer.get("host_tier") == "community":
                            continue
                        if not inc_spot and offer.get("capacity_tier") == "spot":
                            continue
                        if gpu_type and not _fake_gpu_answers(gpu_type, offer["gpu_type"]):
                            continue
                        if gc and int(offer["gpu_count"]) != gc:
                            continue
                        if region and not _fake_region_matches(
                            region, offer["region"], offer.get("location", "")
                        ):
                            continue
                        result.append(dict(offer))
                result.sort(key=lambda o: o["hourly_rate"])
                self._send_json(200, {"data": result, "meta": {"total": len(result)}})
                return

            # GET /instances
            if method == "GET" and sub == "/instances":
                search = (query.get("search") or [None])[0]
                with state.lock:
                    rows = []
                    for inst in state.instances.values():
                        if inst["status"] in ("terminated", "error"):
                            continue
                        if search:
                            needle = search.lower()
                            hay = " ".join(
                                str(inst.get(k) or "") for k in ("name", "gpu_type", "region")
                            ).lower()
                            if needle not in hay:
                                continue
                        row = {k: v for k, v in inst.items() if not k.startswith("_")}
                        if row.get("status") != "running":
                            row["ssh_host"] = None
                            row["ssh_port"] = None
                        rows.append(row)
                    after_hook = state.after_list_instances_hook
                if after_hook is not None:
                    after_hook()
                self._send_json(200, {"data": rows})
                return

            # POST /instances
            if method == "POST" and sub == "/instances":
                payload = body or {}
                name = payload.get("name")
                if not name:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "code": "bad_request",
                                "message": "Missing required field: name",
                            }
                        },
                    )
                    return
                if not payload.get("gpu_type") and not payload.get("instance_type_id"):
                    self._send_json(
                        400,
                        {
                            "error": {
                                "code": "bad_request",
                                "message": "Provide gpu_type or instance_type_id",
                            }
                        },
                    )
                    return
                for bool_field in ("include_community", "include_spot", "eea_only"):
                    if payload.get(bool_field) is not None and not isinstance(
                        payload[bool_field], bool
                    ):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": f"{bool_field} must be true or false",
                                }
                            },
                        )
                        return
                for int_field in ("gpu_count", "cpu_cores", "memory", "storage"):
                    if payload.get(int_field) is not None:
                        v = payload[int_field]
                        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                            self._send_json(
                                422,
                                {
                                    "error": {
                                        "code": "validation_error",
                                        "message": f"{int_field} must be a positive integer",
                                    }
                                },
                            )
                            return
                if payload.get("gpu_count") is not None:
                    if payload["gpu_count"] not in _VALID_GPU_COUNTS:
                        self._send_json(
                            400,
                            {
                                "error": {
                                    "code": "bad_request",
                                    "message": "gpu_count must be one of 1, 2, 4, 8",
                                }
                            },
                        )
                        return
                if payload.get("expected_hourly_rate") is not None:
                    raw_exp = payload["expected_hourly_rate"]
                    if (
                        isinstance(raw_exp, bool)
                        or not isinstance(raw_exp, (int, float))
                        or not math.isfinite(float(raw_exp))
                        or float(raw_exp) <= 0
                    ):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": "expected_hourly_rate must be a positive number",
                                }
                            },
                        )
                        return
                raw_auto_stop = payload.get("auto_stop_action")
                if raw_auto_stop is not None and raw_auto_stop not in ("pause", "terminate"):
                    self._send_json(
                        422,
                        {
                            "error": {
                                "code": "validation_error",
                                "message": 'auto_stop_action must be "pause" or "terminate"',
                            }
                        },
                    )
                    return
                if raw_auto_stop == "pause" and not payload.get("storage_id"):
                    self._send_json(
                        422,
                        {
                            "error": {
                                "code": "validation_error",
                                "message": "auto_stop_action=pause requires storage_id",
                            }
                        },
                    )
                    return
                raw_startup_cmds = payload.get("startup_commands")
                if raw_startup_cmds is not None and (
                    not isinstance(raw_startup_cmds, list)
                    or not all(isinstance(c, str) for c in raw_startup_cmds)
                ):
                    self._send_json(
                        422,
                        {
                            "error": {
                                "code": "validation_error",
                                "message": "startup_commands must be an array of strings",
                            }
                        },
                    )
                    return
                if payload.get("max_runtime_minutes") is not None:
                    raw_mrm = payload["max_runtime_minutes"]
                    if (
                        isinstance(raw_mrm, bool)
                        or not isinstance(raw_mrm, int)
                        or raw_mrm < 5
                        or raw_mrm > 10080
                    ):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": "max_runtime_minutes must be between 5 and 10080",
                                }
                            },
                        )
                        return
                if payload.get("idle_shutdown_minutes") is not None:
                    raw_ism = payload["idle_shutdown_minutes"]
                    if (
                        isinstance(raw_ism, bool)
                        or not isinstance(raw_ism, int)
                        or raw_ism < 5
                        or raw_ism > 1440
                    ):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": "idle_shutdown_minutes must be between 5 and 1440",
                                }
                            },
                        )
                        return

                # Real Runcrate env_vars validation (accepts both [{key, value}] and {KEY: val},
                # enforcing string key/value, prefix, regex, duplicates, 200 keys, 32KB/value,
                # NUL, and 64KB total).
                raw_env_vars = payload.get("env_vars")
                env_entries: list[dict[str, Any]] = []
                if raw_env_vars is None:
                    env_entries = []
                elif isinstance(raw_env_vars, dict):
                    for k, v in raw_env_vars.items():
                        if not isinstance(k, str) or not isinstance(v, str):
                            self._send_json(
                                422,
                                {
                                    "error": {
                                        "code": "validation_error",
                                        "message": "env_vars keys and values must be strings",
                                    }
                                },
                            )
                            return
                        env_entries.append({"key": k, "value": v})
                elif isinstance(raw_env_vars, list):
                    for item in raw_env_vars:
                        if (
                            not isinstance(item, dict)
                            or not isinstance(item.get("key"), str)
                            or not isinstance(item.get("value"), str)
                        ):
                            self._send_json(
                                422,
                                {
                                    "error": {
                                        "code": "validation_error",
                                        "message": (
                                        "env_vars entries must have string key and value"
                                    ),
                                    }
                                },
                            )
                            return
                        env_entries.append(item)
                else:
                    self._send_json(
                        422,
                        {
                            "error": {
                                "code": "validation_error",
                                "message": "env_vars must be a list or object",
                            }
                        },
                    )
                    return
                if len(env_entries) > 200:
                    self._send_json(
                        422,
                        {
                            "error": {
                                "code": "validation_error",
                                "message": "At most 200 env_vars keys allowed",
                            }
                        },
                    )
                    return
                seen_env_keys: set[str] = set()
                total_env_bytes = 0
                for entry in env_entries:
                    key_name = entry["key"]
                    val_str = entry["value"]
                    if key_name.startswith("RUNCRATE_"):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": (
                                        f"env_vars: {key_name}: names starting with "
                                        "RUNCRATE_ are set by Runcrate"
                                    ),
                                }
                            },
                        )
                        return
                    if (
                        not _ENV_KEY_RE.match(key_name)
                        or key_name in seen_env_keys
                        or "\x00" in val_str
                        or len(val_str.encode("utf-8")) > 32768
                    ):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": f"Invalid env_vars entry for key: {key_name!r}",
                                }
                            },
                        )
                        return
                    seen_env_keys.add(key_name)
                    total_env_bytes += len(key_name.encode("utf-8")) + len(val_str.encode("utf-8"))
                if total_env_bytes > 65536:
                    self._send_json(
                        422,
                        {
                            "error": {
                                "code": "validation_error",
                                "message": "env_vars exceeds 64KB limit",
                            }
                        },
                    )
                    return

                eea_only = bool(payload.get("eea_only", False))
                with state.lock:
                    offer = None
                    if payload.get("instance_type_id"):
                        req_id = str(payload["instance_type_id"])
                        inc_comm = bool(payload.get("include_community", False))
                        inc_spot = bool(payload.get("include_spot", False))
                        if req_id in state.stale_offer_ids:
                            self._send_json(
                                400,
                                {
                                    "error": {
                                        "code": "bad_request",
                                        "message": (
                                            f'Selected instance type "{req_id}" is no longer '
                                            "available"
                                        ),
                                    }
                                },
                            )
                            return
                        if req_id in state.sensitive_secret_refused_offer_ids:
                            self._send_json(
                                409,
                                {
                                    "error": {
                                        "code": "conflict",
                                        "message": "Host cannot receive sensitive secrets",
                                        "details": {
                                            "reason": "sensitive_secrets_on_community_host"
                                        },
                                    }
                                },
                            )
                            return
                        if (
                            eea_only
                            and payload.get("storage_id")
                            and req_id in state.eea_volume_refused_offer_ids
                        ):
                            self._send_json(
                                400,
                                {
                                    "error": {
                                        "code": "bad_request",
                                        "message": (
                                            "A volume cannot be attached to an eea_only launch "
                                            "on this machine type yet. Launch without the "
                                            "volume, or without eea_only."
                                        ),
                                    }
                                },
                            )
                            return
                        if (
                            payload.get("storage_id")
                            and req_id in state.slow_volume_nic_offer_ids
                        ):
                            self._send_json(
                                400,
                                {
                                    "error": {
                                        "code": "bad_request",
                                        "message": (
                                            f'Selected instance type "{req_id}" does not have '
                                            "enough network speed to sync your volume. Pick "
                                            "another machine or region."
                                        ),
                                    }
                                },
                            )
                            return
                        for o in state.offers:
                            if o["id"] == req_id:
                                if not inc_comm and o.get("host_tier") == "community":
                                    break
                                if not inc_spot and o.get("capacity_tier") == "spot":
                                    break
                                offer = o
                                break
                        if offer is None:
                            self._send_json(
                                400,
                                {
                                    "error": {
                                        "code": "bad_request",
                                        "message": (
                                            f'Selected instance type "{req_id}" is no longer '
                                            "available"
                                        ),
                                    }
                                },
                            )
                            return
                        if payload.get("gpu_count") is not None and int(
                            payload["gpu_count"]
                        ) != int(offer["gpu_count"]):
                            self._send_json(
                                400,
                                {
                                    "error": {
                                        "code": "bad_request",
                                        "message": (
                                            f'Instance type "{req_id}" has {offer["gpu_count"]} '
                                            f"GPU(s), but gpu_count is {payload['gpu_count']}"
                                        ),
                                    }
                                },
                            )
                            return
                        if offer.get("term_only") and not payload.get("term_months"):
                            self._send_json(
                                409,
                                {
                                    "error": {
                                        "code": "conflict",
                                        "message": (
                                            f'Instance type "{req_id}" is offered on prepaid '
                                            "terms only"
                                        ),
                                        "details": {"reason": "term_required"},
                                    }
                                },
                            )
                            return
                        if eea_only and not _fake_location_is_eea(offer.get("location")):
                            self._send_json(
                                400,
                                {
                                    "error": {
                                        "code": "bad_request",
                                        "message": (
                                            "Selected instance type is outside the "
                                            "European Economic Area"
                                        ),
                                    }
                                },
                            )
                            return
                    elif payload.get("gpu_type"):
                        inc_comm = bool(payload.get("include_community", False))
                        inc_spot = bool(payload.get("include_spot", False))
                        req_region = payload.get("region")
                        # Real POST /api/v1/instances defaults omitted gpu_count to 1.
                        req_count = (
                            int(payload["gpu_count"]) if payload.get("gpu_count") is not None else 1
                        )
                        matches = []
                        for o in state.offers:
                            if not inc_comm and o.get("host_tier") == "community":
                                continue
                            if not inc_spot and o.get("capacity_tier") == "spot":
                                continue
                            if o.get("term_only"):
                                continue
                            if not _fake_gpu_answers(str(payload["gpu_type"]), o["gpu_type"]):
                                continue
                            if req_count is not None and int(o["gpu_count"]) != int(req_count):
                                continue
                            if req_region and not _fake_region_matches(
                                str(req_region), o["region"], o.get("location", "")
                            ):
                                continue
                            if eea_only and not _fake_location_is_eea(o.get("location")):
                                continue
                            matches.append(o)
                        matches.sort(key=lambda o: o["hourly_rate"])
                        offer = matches[0] if matches else None

                    if offer is None:
                        self._send_json(
                            503,
                            {"error": {"code": "service_unavailable", "message": "No capacity"}},
                            {"Retry-After": "60"},
                        )
                        return

                    expected = payload.get("expected_hourly_rate")
                    # Matches Runcrate's 2% hourly price drift check (round-half-up micro-dollars).
                    if expected is not None and _round_half_up_micro(
                        offer["hourly_rate"]
                    ) > _round_half_up_micro(float(expected) * 1.02):
                        self._send_json(
                            409,
                            {
                                "error": {
                                    "code": "conflict",
                                    "message": "Price rose more than 2%",
                                    "details": {
                                        "reason": "price_changed",
                                        "expected_hourly_rate_usd": float(expected),
                                        "hourly_rate_usd": offer["hourly_rate"],
                                    },
                                }
                            },
                        )
                        return

                    inst_id = f"inst-{uuid.uuid4().hex[:12]}"
                    is_tunnel = bool(state.tunnel_ssh_host or offer["id"] == "h100-1x-tunnel-vm")
                    tunnel_host = state.tunnel_ssh_host or (
                        "gw.iad-1.runcrate.ai" if offer["id"] == "h100-1x-tunnel-vm" else None
                    )
                    is_port_mapped = bool(
                        offer.get("port_mapped")
                        or offer.get("deployment_type") == "container"
                        or is_tunnel
                        or state.default_ssh_port != 22
                    )
                    pre_ip: str | None = None
                    if state.assign_ip_while_deploying:
                        if is_tunnel:
                            pre_ip = state.tunnel_gateway_ip
                        elif is_port_mapped:
                            pre_ip = state.port_mapped_host_ip
                        else:
                            pre_ip = f"203.0.113.{state.next_ip_octet}"
                            state.next_ip_octet += 1
                    inst = {
                        "id": inst_id,
                        "name": name,
                        "status": state.initial_instance_status,
                        "gpu_type": offer["gpu_type"],
                        "gpu_count": offer["gpu_count"],
                        "cpu_cores": offer["cpu_cores"],
                        "memory": offer["memory_gb"],
                        "storage": int(payload.get("storage") or offer["storage_gb"]),
                        # Real Runcrate returns display location in region on /instances.
                        "region": offer["location"],
                        "deployment_type": offer.get("deployment_type", "vm"),
                        "ip": pre_ip,
                        "ssh_host": None,
                        "ssh_port": None,
                        "host_tier": offer.get("host_tier", "datacenter"),
                        "cost_per_hour": offer["hourly_rate"],
                        "created_at": "2026-12-25T07:00:00Z",
                        "_port_mapped": is_port_mapped,
                        "_is_tunnel": is_tunnel,
                        "_tunnel_host": tunnel_host,
                        "_launch_body": dict(payload),
                    }
                    state.instances[inst_id] = inst
                    # Real POST /api/v1/instances omits ip/ssh_host/ssh_port/deployment_type
                    # from the 201 response (returned on GET /instances and GET /instances/{id}).
                    response_row = {
                        k: v
                        for k, v in inst.items()
                        if not k.startswith("_")
                        and k not in ("ip", "ssh_host", "ssh_port", "deployment_type")
                    }
                self._send_json(201, {"data": response_row})
                return

            # GET /instances/{id}/status
            if method == "GET" and sub.startswith("/instances/") and sub.endswith("/status"):
                inst_id = unquote(sub[len("/instances/") : -len("/status")])
                with state.lock:
                    inst = state.instances.get(inst_id)
                    if inst is None:
                        self._send_json(
                            404,
                            {"error": {"code": "not_found", "message": "Instance not found"}},
                        )
                        return
                    polls = state.status_poll_counts.get(inst_id, 0) + 1
                    state.status_poll_counts[inst_id] = polls
                    if (
                        inst["status"] in ("starting", "deploying")
                        and polls >= state.status_polls_until_running
                    ):
                        inst["status"] = "running"
                        if inst.get("_is_tunnel"):
                            # Tunnel VMs share the gateway IPv4 as `ip` and expose the
                            # gateway hostname + mapped port on `ssh_host`/`ssh_port`.
                            inst["ip"] = state.tunnel_gateway_ip
                            inst["ssh_host"] = inst.get("_tunnel_host") or "gw.iad-1.runcrate.ai"
                            inst["ssh_port"] = (
                                state.default_ssh_port if state.default_ssh_port != 22 else 40022
                            )
                        elif inst.get("_port_mapped"):
                            inst["ip"] = state.port_mapped_host_ip
                            inst["ssh_host"] = inst["ip"]
                            inst["ssh_port"] = (
                                state.default_ssh_port if state.default_ssh_port != 22 else 40022
                            )
                        else:
                            if not inst.get("ip"):
                                ip = f"203.0.113.{state.next_ip_octet}"
                                state.next_ip_octet += 1
                                inst["ip"] = ip
                            inst["ssh_host"] = inst["ip"]
                            inst["ssh_port"] = 22
                    out = {
                        "id": inst_id,
                        "status": inst["status"],
                        "ip": inst["ip"],
                    }
                self._send_json(200, {"data": out})
                return

            # GET / DELETE /instances/{id}
            if sub.startswith("/instances/") and "/" not in sub[len("/instances/") :]:
                inst_id = unquote(sub[len("/instances/") :])
                with state.lock:
                    inst = state.instances.get(inst_id)
                    if inst is None:
                        self._send_json(
                            404,
                            {"error": {"code": "not_found", "message": "Instance not found"}},
                        )
                        return
                    if method == "GET":
                        out = {k: v for k, v in inst.items() if not k.startswith("_")}
                        # Real GET /api/v1/instances/{id} clears ssh_host/ssh_port unless running
                        # and sets firewall: null on port-mapped/tunnel instances.
                        if out.get("status") != "running":
                            out["ssh_host"] = None
                            out["ssh_port"] = None
                        out["firewall"] = (
                            None
                            if inst.get("_port_mapped")
                            else {"status": "enforced", "error": None, "rules": []}
                        )
                        self._send_json(200, {"data": out})
                        return
                    if method == "DELETE":
                        if inst_id in state.paid_window_ids:
                            self._send_json(
                                202,
                                {
                                    "data": {
                                        "id": inst_id,
                                        "ended": False,
                                        "code": "PAID_WINDOW",
                                        "paid_until": "2026-12-25T08:00:00Z",
                                        "ends_at": "2026-12-25T08:00:00Z",
                                        "message": "Instance will terminate when paid window ends",
                                    }
                                },
                            )
                            return
                        inst["status"] = "terminated"
                        self._send_json(204, None)
                        return

            # GET / POST /ssh-keys
            if sub == "/ssh-keys":
                if method == "GET":
                    with state.lock:
                        self._send_json(200, {"data": [dict(k) for k in state.ssh_keys]})
                    return
                if method == "POST":
                    payload = body or {}
                    name = payload.get("name")
                    pub = str(payload.get("public_key") or "").strip()
                    if not name or not pub:
                        self._send_json(
                            400,
                            {
                                "error": {
                                    "code": "bad_request",
                                    "message": "Missing required fields: name, public_key",
                                }
                            },
                        )
                        return
                    if not pub.startswith(_VALID_SSH_KEY_PREFIXES):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": "Invalid OpenSSH public_key format",
                                }
                            },
                        )
                        return
                    fp = _fake_ssh_fingerprint(pub)
                    with state.lock:
                        for existing in state.ssh_keys:
                            if existing["name"] == name or existing["fingerprint"] == fp:
                                self._send_json(
                                    409,
                                    {
                                        "error": {
                                            "code": "conflict",
                                            "message": "SSH key already exists",
                                        }
                                    },
                                )
                                return
                        row = {
                            "id": f"key-{uuid.uuid4().hex[:8]}",
                            "name": name,
                            "fingerprint": fp,
                            "type": payload.get("type") or "RSA",
                        }
                        state.ssh_keys.append(row)
                    self._send_json(201, {"data": row})
                    return

            # Firewall routes: /environments/{env}/firewall[/{ruleId}]
            if sub.startswith("/environments/") and "/firewall" in sub:
                parts = sub.strip("/").split("/")
                env_id = unquote(parts[1]) if len(parts) > 1 else ""
                if env_id != "current" and not _UUID_RE.match(env_id):
                    self._send_json(
                        404,
                        {"error": {"code": "not_found", "message": "Environment not found"}},
                    )
                    return
                if method in ("POST", "PATCH"):
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "application/json" not in ctype:
                        self._send_json(
                            400,
                            {
                                "error": {
                                    "code": "bad_request",
                                    "message": "Content-Type must be application/json",
                                }
                            },
                        )
                        return
                if method in ("POST", "PATCH", "DELETE") and state.firewall_forbidden:
                    self._send_json(
                        403,
                        {
                            "error": {
                                "code": "forbidden",
                                "message": (
                                    "Only workspace owners and admins can change the firewall"
                                ),
                            }
                        },
                    )
                    return

                if len(parts) == 3 and method == "GET":
                    with state.lock:
                        rules = [dict(r) for r in state.firewall_rules.values()]
                    self._send_json(
                        200,
                        {"data": {"rules": rules, "system": [], "version": len(rules)}},
                    )
                    return
                if len(parts) == 3 and method == "POST":
                    payload = body or {}
                    proto = payload.get("protocol")
                    if not isinstance(proto, str) or proto.strip().lower() not in ("tcp", "udp"):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": 'protocol must be "tcp" or "udp"',
                                }
                            },
                        )
                        return
                    proto_norm = proto.strip().lower()
                    raw_from = payload.get("port_from")
                    raw_to = payload.get("port_to", raw_from)
                    if (
                        isinstance(raw_from, bool)
                        or not isinstance(raw_from, int)
                        or isinstance(raw_to, bool)
                        or not isinstance(raw_to, int)
                        or raw_from < 1
                        or raw_from > 65535
                        or raw_to < 1
                        or raw_to > 65535
                        or raw_to < raw_from
                    ):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": (
                                        "port_from and port_to must be 1..65535 "
                                        "with port_to >= port_from"
                                    ),
                                }
                            },
                        )
                        return
                    p_from, p_to = raw_from, raw_to
                    if p_from == p_to and p_from in _RESERVED_SINGLE_PORTS:
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": "Port is reserved by Runcrate",
                                }
                            },
                        )
                        return
                    desc = payload.get("description")
                    if desc is not None:
                        desc_s = str(desc)
                        if len(desc_s) > 100 or any(ord(c) < 32 or ord(c) == 127 for c in desc_s):
                            self._send_json(
                                422,
                                {
                                    "error": {
                                        "code": "validation_error",
                                        "message": "Description must be single-line <= 100 chars",
                                    }
                                },
                            )
                            return
                    raw_sources = payload.get("sources")
                    if not isinstance(raw_sources, list):
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": "sources must be a list of CIDRs",
                                }
                            },
                        )
                        return
                    try:
                        normalized_sources = _fake_normalize_cidrs(raw_sources)
                    except ValueError as exc:
                        self._send_json(
                            422,
                            {"error": {"code": "validation_error", "message": str(exc)}},
                        )
                        return
                    if not normalized_sources or len(normalized_sources) > 20:
                        self._send_json(
                            422,
                            {
                                "error": {
                                    "code": "validation_error",
                                    "message": "Rule must have 1 to 20 sources",
                                }
                            },
                        )
                        return
                    with state.lock:
                        if len(state.firewall_rules) >= _FIREWALL_RULE_LIMIT:
                            self._send_json(
                                409,
                                {
                                    "error": {
                                        "code": "conflict",
                                        "message": f"At most {_FIREWALL_RULE_LIMIT} firewall rules",
                                    }
                                },
                            )
                            return
                        rule_id = str(uuid.uuid4())
                        rule = {
                            "id": rule_id,
                            "protocol": proto_norm,
                            "port_from": p_from,
                            "port_to": p_to,
                            "sources": normalized_sources,
                            "description": desc,
                        }
                        state.firewall_rules[rule_id] = rule
                    self._send_json(201, {"data": dict(rule)})
                    return
                if len(parts) == 4:
                    rule_id = unquote(parts[3])
                    if not _UUID_RE.match(rule_id):
                        self._send_json(
                            404,
                            {"error": {"code": "not_found", "message": "Rule not found"}},
                        )
                        return
                    with state.lock:
                        rule = state.firewall_rules.get(rule_id)
                        if rule is None:
                            self._send_json(
                                404,
                                {"error": {"code": "not_found", "message": "Rule not found"}},
                            )
                            return
                        if method == "PATCH":
                            payload = body or {}
                            if "sources" in payload:
                                if not isinstance(payload["sources"], list):
                                    self._send_json(
                                        422,
                                        {
                                            "error": {
                                                "code": "validation_error",
                                                "message": "sources must be a list of CIDRs",
                                            }
                                        },
                                    )
                                    return
                                try:
                                    normalized_sources = _fake_normalize_cidrs(payload["sources"])
                                except ValueError as exc:
                                    self._send_json(
                                        422,
                                        {
                                            "error": {
                                                "code": "validation_error",
                                                "message": str(exc),
                                            }
                                        },
                                    )
                                    return
                                if not normalized_sources or len(normalized_sources) > 20:
                                    self._send_json(
                                        422,
                                        {
                                            "error": {
                                                "code": "validation_error",
                                                "message": "Rule must have 1 to 20 sources",
                                            }
                                        },
                                    )
                                    return
                                rule["sources"] = normalized_sources
                            self._send_json(200, {"data": dict(rule)})
                            return
                        if method == "DELETE":
                            del state.firewall_rules[rule_id]
                            self._send_json(204, None)
                            return

            self._send_json(404, {"error": {"code": "not_found", "message": "Unknown route"}})

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_PATCH(self) -> None:
            self._dispatch("PATCH")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

    return Handler


class FakeRuncrateServer:
    """Context manager running an in-memory Runcrate ``/api/v1`` server on localhost."""

    def __init__(self, api_key: str = "rc_live_test_key_123456") -> None:
        self.state = FakeRuncrateState(api_key=api_key)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def api_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/api/v1"

    def __enter__(self) -> FakeRuncrateServer:
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
