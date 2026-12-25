"""Ray autoscaler external NodeProvider for Runcrate GPU cloud.

Configure in a Ray cluster YAML as::

    provider:
      type: external
      module: runcrate_ray.RuncrateNodeProvider
      region: us-east  # optional

Works with both Ray Autoscaler V1 (``ray up`` / ``ray down``) and Autoscaler V2
(``NodeProviderAdapter``).
"""

from __future__ import annotations

import copy
import ipaddress
import logging
import math
import os
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import ModuleType
from typing import Any

from ray.autoscaler._private.command_runner import (
    DockerCommandRunner,
    SSHCommandRunner,
    SSHOptions,
    _with_environment_variables,
    is_using_login_shells,
)
from ray.autoscaler._private.docker import with_docker_exec
from ray.autoscaler.command_runner import CommandRunnerInterface
from ray.autoscaler.node_launch_exception import NodeLaunchException
from ray.autoscaler.node_provider import NodeProvider
from ray.autoscaler.tags import (
    NODE_KIND_HEAD,
    NODE_KIND_WORKER,
    STATUS_UNINITIALIZED,
    STATUS_UP_TO_DATE,
    TAG_RAY_CLUSTER_NAME,
    TAG_RAY_LAUNCH_CONFIG,
    TAG_RAY_NODE_KIND,
    TAG_RAY_NODE_NAME,
    TAG_RAY_NODE_STATUS,
    TAG_RAY_USER_NODE_TYPE,
)

from runcrate_ray.client import (
    DEFAULT_API_KEY_PATH,
    HEAD_ENV_API_KEY_NAME,
    RUNCRATE_MACHINE_SECRETS_FILE,
    RuncrateAPIError,
    RuncrateClient,
)
from runcrate_ray.naming import (
    build_instance_name,
    cluster_hash,
    cluster_search_prefix,
    known_node_type_map,
    parse_instance_name,
)
from runcrate_ray.tag_store import TagStore

logger = logging.getLogger(__name__)

# Runcrate's /api/v1/instances status values mapped to Ray lifecycle states.
_RUNNING_STATUSES = frozenset({"running"})
_PENDING_STATUSES = frozenset({"starting", "deploying"})
_TERMINATED_STATUSES = frozenset({"terminated", "error", "paused", "pausing"})

# Default Ray ports opened strictly between member IPs of a Ray cluster on Runcrate.
# Avoids Runcrate's reserved ports (22, 7681, 10010, 10011, 25443).
DEFAULT_FIREWALL_PORT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("control", 6379, 6385),
    ("workers", 23000, 23999),
)
_MAX_FIREWALL_SOURCES_PER_RULE = 20
_RESERVED_FIREWALL_PORTS = frozenset({22, 7681, 10010, 10011, 25443})
_RESERVED_ENV_KEY_PREFIX = "RUNCRATE_"
_PRICE_DRIFT_TOLERANCE = 1.02

_DEFAULT_STATUS_POLL_MIN_INTERVAL_S = 5.0
_MAX_TERMINATE_WORKERS = 8
_MAX_LAUNCH_WORKERS = 4
_MAX_OFFER_FALLBACK_ATTEMPTS = 3
_MAX_POLICY_SKIP_ATTEMPTS = 20

# Runcrate GPU alias rules (e.g., plain H200 matches both H200 SXM and H200_nvl).
_GPU_KEY_RE = re.compile(r"[^A-Z0-9]+")
_GPU_REQUEST_ANSWERS: dict[str, frozenset[str]] = {
    "H200": frozenset({"H200", "H200NVL"}),
    "H200SXM": frozenset({"H200"}),
}

# Mapping from normalized Runcrate gpu_type keys to Ray's canonical NVML / AMD
# accelerator_type labels (matching NvidiaGPUAcceleratorManager conventions).
_RAY_ACCELERATOR_TYPE_MAP: dict[str, str] = {
    "H200": "H200",
    "H200NVL": "H200",
    "H200SXM": "H200",
    "H100": "H100",
    "H100NVL": "H100",
    "B200": "B200",
    "B300": "B300",
    "A100": "A100",
    "A10080G": "A100",
    "V100": "V100",
    "V10032G": "V100",
    "L40S": "L40S",
    "L40": "L40",
    "L4": "L4",
    "A40": "A40",
    "A10": "A10",
    "A6000": "RTX-A6000",
    "A5000": "RTX-A5000",
    "A4000": "RTX-A4000",
    "RTXPRO6000": "RTX-PRO-6000",
    "RTX6000ADA": "RTX-6000",
    "RTX4000ADA": "RTX-4000",
    "RTX6000": "RTX-6000",
    "RTX5090": "GeForce-RTX-5090",
    "RTX4090": "GeForce-RTX-4090",
    "RTX3090": "GeForce-RTX-3090",
    "MI355X": "AMD-Instinct-MI355X-OAM",
    "MI350X": "AMD-Instinct-MI350X-OAM",
    "MI325X": "AMD-Instinct-MI325X-OAM",
    "MI308X": "AMD-Instinct-MI308X-OAM",
    "MI300X": "AMD-Instinct-MI300X-OAM",
    "MI300XHF": "AMD-Instinct-MI300X-HF",
    "MI300A": "AMD-Instinct-MI300A",
    "MI250X": "AMD-Instinct-MI250X",
    "MI210": "AMD-Instinct-MI210",
    "MI100": "AMD-Instinct-MI100",
    "GAUDI3": "Intel-GAUDI3",
    "GAUDI2": "Intel-GAUDI2",
    "GAUDI": "Intel-GAUDI",
}

# EEA member state country names for client-side resource-autodetect filtering.
_EEA_COUNTRY_NAMES = frozenset(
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

_PAREN_CODE_RE = re.compile(r"\s*\([^)]*\)\s*$")
_TRAILING_ZONE_RE = re.compile(r"\s+\d+$")
_TILDE_USER_RE = re.compile(r"^~([A-Za-z0-9._-]+)(?:/(.*))?$")

# Remote readiness check appended to Ray's `wait_ready()` `uptime` probe so
# `sync_file_mounts` and `setup_commands` wait for Runcrate boot setup to complete:
# - On native/cloud-init VMs (`! -f /.dockerenv`) and container offers running
#   `runcrate-launch.service`, require `runcrate-launch.service != activating`,
#   `runcrate-nvidia.service` in terminal `active` or `failed` state (when present for
#   driver installation, never passing while queued as `inactive` or `activating`),
#   and `/var/lib/runcrate/setup-complete`.
# - Inside synchronous container runtimes (`-f /.dockerenv` without
#   `/etc/systemd/system/runcrate-launch.service`), sshd starts only after setup.
_RUNCRATE_BASE_READY_CHECK = (
    "(([ -f /.dockerenv ] && [ ! -f /etc/systemd/system/runcrate-launch.service ]) || "
    '([ "$(systemctl is-active runcrate-launch.service 2>/dev/null || true)" != "activating" ] && '
    "([ ! -f /etc/systemd/system/runcrate-nvidia.service ] || "
    'case "$(systemctl is-active runcrate-nvidia.service 2>/dev/null || true)" in '
    "active|failed) true ;; *) false ;; esac) && "
    "[ -f /var/lib/runcrate/setup-complete ]))"
)
_QUIET_LOGIN_ENV_PREFIX = (
    "{ [ -r /etc/profile ] && . /etc/profile; "
    'if [ -r "$HOME/.bash_profile" ]; then . "$HOME/.bash_profile"; '
    'elif [ -r "$HOME/.bash_login" ]; then . "$HOME/.bash_login"; '
    'elif [ -r "$HOME/.profile" ]; then . "$HOME/.profile"; fi; '
    "} >/dev/null 2>&1; "
)
# Retry `apt-get update` because DPkg::Lock::Timeout waits for the dpkg lock but not
# `/var/lib/apt/lists/lock` when background package updates are still finishing.
_ENSURE_REMOTE_RSYNC_CMD = (
    "command -v rsync >/dev/null 2>&1 || ("
    "ok=0; for _ in 1 2 3 4 5 6; do "
    "DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 update -qq "
    "&& { ok=1; break; }; sleep 5; done; "
    '[ "$ok" = 1 ] && '
    "DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y -qq rsync)"
)
_DOCKER_HEAD_ENV_SENTINEL = "RUNCRATE_HEAD_ENV_WRITTEN=1"


def _gpu_key(gpu_type: str) -> str:
    return _GPU_KEY_RE.sub("", gpu_type.upper())


def gpu_type_answers(requested: str, offered: str) -> bool:
    """Match Runcrate's GPU matching rules (e.g., ``H200`` matches ``H200`` and ``H200_nvl``)."""
    wanted = _gpu_key(requested)
    offered_key = _gpu_key(offered)
    allowed = _GPU_REQUEST_ANSWERS.get(wanted)
    if allowed is not None:
        return offered_key in allowed
    return offered_key == wanted


def runcrate_gpu_to_ray_accelerator_type(gpu_type: str) -> str:
    """Map a Runcrate ``gpu_type`` string to Ray's canonical ``accelerator_type`` label."""
    key = _gpu_key(gpu_type)
    return _RAY_ACCELERATOR_TYPE_MAP.get(key, gpu_type.replace("_", "-"))


def _ray_accelerator_resource_name(gpu_type: str | None) -> str:
    """Return Ray's canonical resource key for a Runcrate accelerator (``GPU`` or ``HPU``)."""
    if gpu_type and _gpu_key(gpu_type).startswith("GAUDI"):
        return "HPU"
    return "GPU"


def _location_looks_eea(location: str | None) -> bool:
    """Return True if a Runcrate display location refers to an EEA member state.

    Handles ``City, Country``, ``Country (code)``, and zone-only ``Norway 3`` forms.
    """
    if not location:
        return False
    tail = location.rsplit(",", 1)[-1].strip().lower()
    tail = _PAREN_CODE_RE.sub("", tail).strip()
    tail = _TRAILING_ZONE_RE.sub("", tail).strip()
    return tail in _EEA_COUNTRY_NAMES


def _canonicalize_firewall_sources(raw_sources: list[str]) -> list[str]:
    """Normalize IP/CIDR entries into Runcrate's canonical CIDR strings (``/32``, ``/128``).

    Uses ``strict=True`` so CIDRs with non-zero host bits (e.g., ``203.0.113.42/8``)
    are refused rather than silently widened to an entire network.
    """
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_sources:
        token = raw.strip()
        if not token:
            continue
        lowered = token.lower()
        expanded: tuple[str, ...]
        if lowered in ("anywhere", "*"):
            expanded = ("0.0.0.0/0", "::/0")
        else:
            try:
                net = ipaddress.ip_network(token, strict=True)
            except ValueError as exc:
                raise ValueError(f"Invalid firewall source address or CIDR: {token!r}") from exc
            expanded = (str(net),)
        for cidr in expanded:
            if cidr not in seen:
                seen.add(cidr)
                out.append(cidr)
    out.sort()
    return out


def _validate_positive_rate(value: Any, field_name: str) -> float:
    """Validate an hourly USD rate (rejecting booleans, NaN, inf, and non-positive values)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive finite number, got {value!r}.")
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{field_name} must be a positive finite number, got {value!r}.")
    return rate


def _validate_positive_int(value: Any, field_name: str) -> int:
    """Validate a strict positive integer (rejecting booleans, floats, strings, and <= 0)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}.")
    return value


def _parse_firewall_port_ranges(custom: Any) -> list[tuple[str, int, int]]:
    """Parse and validate ``provider.firewall_ports`` entries against Runcrate's limits."""
    if not custom:
        return list(DEFAULT_FIREWALL_PORT_RANGES)
    if not isinstance(custom, list):
        raise ValueError(f"firewall_ports must be a list, got {type(custom).__name__}.")
    ranges: list[tuple[str, int, int]] = []
    seen_labels: set[str] = set()
    for idx, entry in enumerate(custom):
        if isinstance(entry, int) and not isinstance(entry, bool):
            p_from = p_to = entry
            label = f"p{entry}"
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            if isinstance(entry[0], bool) or isinstance(entry[1], bool):
                raise ValueError(f"Invalid firewall_ports entry: {entry!r}")
            p_from, p_to = int(entry[0]), int(entry[1])
            label = f"r{idx}"
        elif isinstance(entry, dict):
            raw_from = entry["port_from"]
            raw_to = entry.get("port_to", raw_from)
            if (
                raw_from is None
                or raw_to is None
                or isinstance(raw_from, bool)
                or isinstance(raw_to, bool)
            ):
                raise ValueError(f"Invalid firewall_ports entry: {entry!r}")
            p_from, p_to = int(raw_from), int(raw_to)
            label = str(entry.get("label") or f"r{idx}").strip()
        else:
            raise ValueError(f"Invalid firewall_ports entry: {entry!r}")
        if not label or len(label) > 75 or any(ord(c) < 32 or ord(c) >= 127 for c in label):
            raise ValueError(
                f"Firewall port label must be <=75 single-line printable ASCII: {label!r}"
            )
        if label in seen_labels:
            raise ValueError(f"Duplicate firewall_ports label: {label!r}")
        seen_labels.add(label)
        if p_from < 1 or p_to > 65535 or p_from > p_to:
            raise ValueError(f"Invalid firewall port range: {p_from}-{p_to}")
        if any(p_from <= reserved <= p_to for reserved in _RESERVED_FIREWALL_PORTS):
            raise ValueError(
                f"Firewall port range {p_from}-{p_to} overlaps a reserved Runcrate port "
                f"({sorted(_RESERVED_FIREWALL_PORTS)})."
            )
        ranges.append((label, p_from, p_to))
    return ranges


def _cap_expected_hourly_rate(max_hourly_rate: float) -> float:
    """Return the largest 8-decimal ``expected_hourly_rate`` whose +2% ceiling stays
    at or below ``max_hourly_rate`` under round-half-up micro-dollar comparison.
    """
    max_micro = math.floor(float(max_hourly_rate) * 1_000_000.0 + 0.5)
    # Using 8-decimal precision (1e8) ensures every micro-dollar cap has an exact match:
    # round-half-up of (cap_e8 / 1e8) * 1.02 * 1e6 == (cap_e8 * 102 + 5000) // 10000.
    cap_e8 = (max_micro * 10_000 + 4_999) // 102
    while (
        cap_e8 > 0
        and math.floor((cap_e8 / 100_000_000.0) * _PRICE_DRIFT_TOLERANCE * 1_000_000.0 + 0.5)
        > max_micro
    ):
        cap_e8 -= 1
    return cap_e8 / 100_000_000.0


def _normalize_remote_or_local_path(
    path: str, *, home_dir: str = "/root", resolve_local: bool = False
) -> str:
    """Normalize a path for containment checks, resolving ``~``, ``~user``, relative paths,
    and (locally) symlinks.
    """
    stripped = path.strip()
    if stripped == "~":
        joined = home_dir
    elif stripped.startswith("~/"):
        joined = os.path.join(home_dir, stripped[2:])
    elif not resolve_local and stripped.startswith("~"):
        match = _TILDE_USER_RE.match(stripped)
        if match:
            user = match.group(1)
            rest = match.group(2) or ""
            user_home = "/root" if user == "root" else f"/home/{user}"
            joined = os.path.join(user_home, rest) if rest else user_home
        else:
            joined = os.path.join(home_dir, stripped)
    elif resolve_local:
        joined = os.path.abspath(os.path.expanduser(stripped))
    elif not os.path.isabs(stripped):
        # Relative remote paths in rsync / Ray file_mounts resolve against $HOME.
        joined = os.path.join(home_dir, stripped)
    else:
        joined = stripped
    if resolve_local:
        return os.path.realpath(os.path.abspath(joined))
    return os.path.normpath(joined)


def _paths_overlap(path_a: str, path_b: str) -> bool:
    """Return True if ``path_a`` equals, contains, or is inside ``path_b``."""
    try:
        common = os.path.commonpath([path_a, path_b])
    except ValueError:
        return False
    return common == path_a or common == path_b


def _path_exposes_secret(
    path: str,
    key_file_cfg: str | None,
    *,
    ssh_private_key: str | None = None,
    machine_secrets_file: str | None = None,
    ssh_user: str | None = None,
    extra_secret_paths: Iterable[str] = (),
) -> bool:
    """Return True if syncing ``path`` could expose Runcrate API, machine, or SSH keys."""
    if not path or not path.strip():
        return False
    local_home = os.path.realpath(os.path.abspath(os.path.expanduser("~")))
    secrets_file = machine_secrets_file or RUNCRATE_MACHINE_SECRETS_FILE
    secret_raw_paths: list[str] = [
        "~/.runcrate",
        "~/.ssh",
        "~/ray_bootstrap_key.pem",
        "/etc/runcrate",
        "/etc/runcrate-storage.env",
        "/usr/local/bin/runcrate-launch.sh",
        secrets_file,
    ]
    if key_file_cfg and key_file_cfg.strip():
        secret_raw_paths.append(key_file_cfg.strip())
    if ssh_private_key and ssh_private_key.strip():
        secret_raw_paths.append(ssh_private_key.strip())
    for extra in extra_secret_paths:
        if extra and str(extra).strip():
            secret_raw_paths.append(str(extra).strip())

    # Cover /root, /home/ray (official Ray Docker images run as UID 1000 `ray`),
    # and /home/<ssh_user> for custom non-root logins.
    remote_homes: list[str] = ["/root", "/home/ray"]
    if ssh_user and ssh_user.strip() and ssh_user.strip() not in ("root", "ray"):
        remote_homes.append(f"/home/{ssh_user.strip()}")

    remote_targets: list[str] = []
    remote_cands: list[str] = []
    for rhome in remote_homes:
        remote_cands.append(_normalize_remote_or_local_path(path, home_dir=rhome))
        for p in secret_raw_paths:
            remote_targets.append(_normalize_remote_or_local_path(p, home_dir=rhome))

    for cand in remote_cands:
        for target in remote_targets:
            if _paths_overlap(cand, target):
                return True

    local_targets = [
        _normalize_remote_or_local_path(p, home_dir=local_home, resolve_local=True)
        for p in secret_raw_paths
    ]
    local_cand = _normalize_remote_or_local_path(path, home_dir=local_home, resolve_local=True)
    for target in local_targets:
        if _paths_overlap(local_cand, target):
            return True
    return False


def _is_valid_offer_for_ray(
    offer: dict[str, Any],
    *,
    include_community: bool = False,
    include_spot: bool = False,
    allow_port_mapped: bool = False,
    allow_minimum_billed: bool = False,
    eea_only: bool = False,
    max_hourly_rate: float | None = None,
    min_cpu_cores: int | None = None,
    min_memory_gb: int | None = None,
    min_storage_gb: int | None = None,
) -> bool:
    """Filter Runcrate catalog offers suitable for Ray on-demand autoscaling."""
    if not include_community and offer.get("host_tier", "datacenter") != "datacenter":
        return False
    if not include_spot and offer.get("capacity_tier") == "spot":
        return False
    if offer.get("term_only") is True:
        return False
    if not allow_port_mapped and offer.get("port_mapped") is True:
        return False
    if not allow_minimum_billed and offer.get("minimum_billed_minutes"):
        return False
    if eea_only and not _location_looks_eea(offer.get("location")):
        return False
    if max_hourly_rate is not None:
        max_rate = _validate_positive_rate(max_hourly_rate, "max_hourly_rate")
        rate = offer.get("hourly_rate")
        if rate is None or isinstance(rate, bool):
            return False
        rate_f = float(rate)
        if not math.isfinite(rate_f) or rate_f > max_rate:
            return False
    if min_cpu_cores is not None and int(offer.get("cpu_cores") or 0) < int(min_cpu_cores):
        return False
    if min_memory_gb is not None and int(offer.get("memory_gb") or 0) < int(min_memory_gb):
        return False
    if min_storage_gb is not None and int(offer.get("storage_gb") or 0) < int(min_storage_gb):
        return False
    return True


def _map_launch_error(exc: RuncrateAPIError) -> NodeLaunchException:
    """Map a Runcrate API failure to a structured Ray ``NodeLaunchException``."""
    code = (exc.code or "").lower()
    reason = str(exc.details.get("reason") or "").lower()
    status = exc.status_code

    # Check specific error codes before generic HTTP status codes (Runcrate returns
    # HTTP 402 for INSUFFICIENT_CREDITS, BUDGET_REACHED, and PAYMENT_HOLD).
    if code == "budget_reached":
        category = "budget_reached"
    elif code == "payment_hold":
        category = "payment_hold"
    elif code == "insufficient_credits" or status == 402:
        category = "insufficient_credits"
    elif status in (401, 403):
        category = "auth_error"
    elif code == "price_changed" or reason == "price_changed":
        category = "price_changed"
    elif code == "price_cap_exceeded":
        category = "price_cap_exceeded"
    elif reason.startswith("sensitive_secrets") or code == "sensitive_secrets":
        category = "sensitive_secrets"
    elif (
        code in ("term_required", "term_not_offered")
        or reason in ("term_required", "term_not_offered")
        or status == 409
    ):
        if code in ("term_required", "term_not_offered"):
            category = code
        elif reason in ("term_required", "term_not_offered"):
            category = reason
        else:
            category = "conflict"
    elif status == 429 or code == "rate_limited":
        category = "rate_limited"
    elif status == 503 or code in ("service_unavailable", "no_capacity"):
        category = "no_capacity"
    elif status == 502 or code == "launch_refused":
        category = "launch_refused"
    elif status in (400, 422) or code in ("bad_request", "validation_error"):
        category = "invalid_config"
    else:
        category = "api_error"
    return NodeLaunchException(category, exc.message, sys.exc_info())


def _is_port_mapped_instance(node: dict[str, Any]) -> bool:
    """Return True if a Runcrate instance is port-mapped or behind a reverse tunnel.

    Port-mapped containers/VMs and tunnel-mode VMs share their reported ``ip`` with a
    multi-tenant host or gateway rather than owning that address on a local NIC:
    - ``initialization_commands`` must not alias ``RUNCRATE_NODE_IP/32`` onto ``lo``
      (on tunnel VMs that hijacks the route to the gateway and permanently breaks SSH).
    - Environment firewall rules must not open Ray ports to that shared gateway/host IP.
    """
    if str(node.get("deployment_type") or "").lower() == "container":
        return True
    if "firewall" in node and node.get("firewall") is None:
        return True
    raw_port = node.get("ssh_port")
    if raw_port is not None and not isinstance(raw_port, bool):
        try:
            if int(raw_port) != 22:
                return True
        except (TypeError, ValueError):
            pass
    ssh_host = node.get("ssh_host")
    ip = node.get("ip")
    if ssh_host and ip and str(ssh_host).strip() != str(ip).strip():
        return True
    return False


def _is_policy_ineligible_offer_error(exc: RuncrateAPIError) -> bool:
    """Return True if an offer was rejected immediately on policy/compatibility before rent."""
    status = exc.status_code
    code = (exc.code or "").lower()
    reason = str(exc.details.get("reason") or "").lower()
    msg_lower = exc.message.lower()
    if status == 409 and (code == "sensitive_secrets" or reason.startswith("sensitive_secrets")):
        return True
    if status == 400 and (
        "european economic area" in msg_lower
        or "cannot be attached to an eea_only" in msg_lower
        or "not have enough network speed to sync" in msg_lower
    ):
        return True
    return False


def _is_retryable_catalog_launch_error(exc: RuncrateAPIError) -> bool:
    """Return True if a failed slug launch should fall through to the next matching offer."""
    if _is_policy_ineligible_offer_error(exc):
        return True
    status = exc.status_code
    code = (exc.code or "").lower()
    reason = str(exc.details.get("reason") or "").lower()
    msg_lower = exc.message.lower()
    if status == 503 or code in ("service_unavailable", "no_capacity"):
        return True
    if status == 409 and (code == "price_changed" or reason == "price_changed"):
        return True
    if status == 400 and "no longer available" in msg_lower:
        return True
    return False


def _default_ssh_key_path(cluster_name: str) -> str:
    return os.path.expanduser(f"~/.runcrate/ray-{cluster_hash(cluster_name)}.pem")


def _default_tag_cache_path(cluster_name: str) -> str:
    return os.path.expanduser(f"~/.runcrate/ray-tags/{cluster_hash(cluster_name)}.json")


def _ensure_local_ssh_keypair(private_key_path: str) -> str:
    """Ensure a local SSH private/public keypair exists and return the public key text."""
    priv_path = os.path.abspath(os.path.expanduser(private_key_path))
    pub_path = f"{priv_path}.pub"

    if not os.path.exists(priv_path):
        parent = os.path.dirname(priv_path)
        if parent:
            os.makedirs(parent, mode=0o700, exist_ok=True)
        subprocess.run(
            [
                "ssh-keygen",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                "runcrate-ray",
                "-f",
                priv_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        os.chmod(priv_path, 0o600)

    if os.path.exists(pub_path):
        with open(pub_path, encoding="utf-8") as fh:
            pub_text = fh.read().strip()
        if pub_text:
            return pub_text

    # Derive public key from an existing private key if the .pub sibling is absent.
    proc = subprocess.run(
        ["ssh-keygen", "-y", "-f", priv_path],
        check=True,
        capture_output=True,
        text=True,
    )
    pub_text = proc.stdout.strip()
    if not pub_text:
        raise RuntimeError(f"Could not derive public SSH key from {priv_path}")
    return pub_text


def _client_from_provider_config(provider_config: dict[str, Any]) -> RuncrateClient:
    return RuncrateClient(
        api_key=provider_config.get("api_key"),
        api_key_file=provider_config.get("api_key_file"),
        api_url=provider_config.get("api_url"),
        timeout=float(provider_config.get("api_timeout", 30.0)),
        launch_timeout=float(provider_config.get("launch_timeout", 125.0)),
        max_retries=int(provider_config.get("max_retries", 4)),
        retry_backoff=float(provider_config.get("retry_backoff", 2.0)),
        max_retry_wait=float(provider_config.get("max_retry_wait", 15.0)),
        allow_insecure_http=bool(provider_config.get("allow_insecure_http", False)),
        machine_secrets_file=str(
            provider_config.get("machine_secrets_file") or RUNCRATE_MACHINE_SECRETS_FILE
        ),
    )


def _normalize_env_vars(raw_env: Any) -> list[dict[str, str]]:
    """Normalize ``env_vars`` from either dict or Runcrate ``[{key, value}]`` list."""
    if raw_env is None:
        return []
    entries: list[tuple[str, str]] = []
    if isinstance(raw_env, dict):
        entries = [(str(k), str(v)) for k, v in raw_env.items()]
    elif isinstance(raw_env, list):
        for item in raw_env:
            if isinstance(item, dict) and "key" in item and "value" in item:
                entries.append((str(item["key"]), str(item["value"])))
            else:
                raise ValueError("env_vars list items must be {'key': ..., 'value': ...} dicts")
    else:
        raise ValueError("env_vars must be a dict or list of {'key', 'value'} objects")

    out: list[dict[str, str]] = []
    for k, v in entries:
        if k.startswith(_RESERVED_ENV_KEY_PREFIX):
            raise ValueError(
                f"env_vars key {k!r} uses the reserved {_RESERVED_ENV_KEY_PREFIX!r} prefix."
            )
        out.append({"key": k, "value": v})
    return out


class RuncrateSSHCommandRunner(SSHCommandRunner):
    """SSHCommandRunner tuned for Runcrate VMs: custom ``ssh_port``, boot readiness,
    remote ``rsync`` bootstrap, and ``RUNCRATE_NODE_IP`` injection for multi-node Ray.
    """

    def __init__(self, **common_args: Any) -> None:
        super().__init__(**common_args)  # type: ignore[no-untyped-call]
        self._rsync_checked = False

    def _apply_node_ssh_port(self, ssh_options: SSHOptions) -> None:
        port = self.provider.ssh_port(self.node_id)
        if port is not None and port != 22:
            ssh_options.arg_dict["Port"] = str(port)
        else:
            ssh_options.arg_dict.pop("Port", None)

    def _get_node_ip(self) -> str | None:
        if self.use_internal_ip:
            ext = self.provider.external_ip(self.node_id)
            if ext is None:
                return None
            internal = self.provider.internal_ip(self.node_id)
            # On tunnel/port-mapped instances where ssh_host differs from ip, SSH must
            # connect via ssh_host even when Ray V2 RayInstaller passes use_internal_ip=True.
            if internal and ext != internal:
                return str(ext)
            return str(internal) if internal else str(ext)
        ext = self.provider.external_ip(self.node_id)
        return str(ext) if ext else None

    def _set_ssh_ip_if_required(self) -> None:
        super()._set_ssh_ip_if_required()  # type: ignore[no-untyped-call]
        self._apply_node_ssh_port(self.ssh_options)

    def _get_ssh_target(self) -> str:
        target: str = super()._get_ssh_target()  # type: ignore[no-untyped-call]
        self._apply_node_ssh_port(self.ssh_options)
        return target

    def _is_head_node(self) -> bool:
        try:
            tags = self.provider.node_tags(self.node_id)
            return bool(tags.get(TAG_RAY_NODE_KIND) == NODE_KIND_HEAD)
        except Exception:
            return False

    def _augment_wait_ready_cmd(self, cmd: str | None) -> str | None:
        if cmd != "uptime":
            return cmd
        if not bool(self.provider.provider_config.get("wait_for_runcrate_ready", True)):
            return cmd
        checks = [_RUNCRATE_BASE_READY_CHECK]
        if self._is_head_node() and bool(self.provider.provider_config.get("sync_api_key", True)):
            secrets_file = str(
                self.provider.provider_config.get("machine_secrets_file")
                or RUNCRATE_MACHINE_SECRETS_FILE
            )
            checks.append(
                f"([ -s {shlex.quote(secrets_file)} ] || "
                f'[ -n "${{{HEAD_ENV_API_KEY_NAME}:-}}" ] || '
                '[ -s "$HOME/.runcrate/api_key" ])'
            )
        checks.append("uptime")
        return " && ".join(checks)

    def _prepend_node_ip_cmd(self, cmd: str | None) -> str | None:
        if not cmd or cmd == "uptime" or cmd == _ENSURE_REMOTE_RSYNC_CMD:
            return cmd
        if "RUNCRATE_NODE_IP=" in cmd:
            return cmd
        # Never export RUNCRATE_NODE_IP on port-mapped or tunnel instances: their
        # reported `ip` belongs to a shared host or reverse-tunnel gateway, and aliasing
        # it onto `lo` would sever tunnel routing and permanently lock out SSH.
        if self.provider.is_port_mapped_node(self.node_id):
            return cmd
        node_ip = self.provider.internal_ip(self.node_id)
        if not node_ip:
            return cmd
        return f"export RUNCRATE_NODE_IP={shlex.quote(node_ip)}; {cmd}"

    def _ensure_remote_rsync(self) -> None:
        if self._rsync_checked:
            return
        if not bool(self.provider.provider_config.get("ensure_remote_rsync", True)):
            self._rsync_checked = True
            return
        self.run(_ENSURE_REMOTE_RSYNC_CMD, timeout=180, run_env="host", silent=True)
        self._rsync_checked = True

    def run_rsync_up(self, source: str, target: str, options: dict[str, Any] | None = None) -> None:
        self._apply_node_ssh_port(self.ssh_options)
        self._ensure_remote_rsync()
        super().run_rsync_up(source, target, options=options)  # type: ignore[no-untyped-call]

    def run_rsync_down(
        self, source: str, target: str, options: dict[str, Any] | None = None
    ) -> None:
        self._apply_node_ssh_port(self.ssh_options)
        self._ensure_remote_rsync()
        super().run_rsync_down(source, target, options=options)  # type: ignore[no-untyped-call]

    def remote_shell_command_str(self) -> str:
        ssh_target = self._get_ssh_target()
        port = self.provider.ssh_port(self.node_id)
        port_part = f" -p {port}" if port is not None and port != 22 else ""
        if self.ssh_private_key:
            quoted_key = shlex.quote(str(self.ssh_private_key))
            return (
                f"ssh -o IdentitiesOnly=yes{port_part} -i {quoted_key} "
                f"{self.ssh_user}@{ssh_target}\n"
            )
        return f"ssh -o IdentitiesOnly=yes{port_part} {self.ssh_user}@{ssh_target}\n"

    def _run_without_pty(
        self,
        cmd: str,
        *,
        ssh_options: SSHOptions,
        timeout: int,
        exit_on_fail: bool,
        port_forward: list[tuple[int, int]] | None,
        environment_variables: dict[str, object] | None,
        shutdown_after_run: bool,
        silent: bool,
    ) -> str:
        """Run a ``with_output=True`` command using ``ssh -T`` and non-login ``bash -c``.

        When Ray's ``use_login_shells`` is enabled, sources ``/etc/profile`` and the
        user's login profile with stdout/stderr redirected to ``/dev/null`` before
        executing ``cmd``. This preserves ``PATH`` and ``/etc/profile.d`` environment
        exports while preventing login hints or MOTD banners (including unguarded GPU
        or template profile scripts) from corrupting structured stdout such as Docker
        ``inspect`` JSON or ``printenv HOME``.
        """
        full_cmd = f"{cmd}; sudo shutdown -h now" if shutdown_after_run else cmd
        if environment_variables:
            full_cmd = _with_environment_variables(full_cmd, environment_variables)

        ssh_target = self._get_ssh_target()
        self._apply_node_ssh_port(ssh_options)
        ssh_cmd = ["ssh", "-T"]
        if port_forward:
            forwards = port_forward if isinstance(port_forward, list) else [port_forward]
            for local_port, remote_port in forwards:
                ssh_cmd += ["-L", f"{local_port}:localhost:{remote_port}"]

        final_cmd = (
            ssh_cmd
            + ssh_options.to_ssh_options_list(timeout=timeout)  # type: ignore[no-untyped-call]
            + [f"{self.ssh_user}@{ssh_target}"]
        )
        if is_using_login_shells():  # type: ignore[no-untyped-call]
            final_cmd += ["bash", "-c", shlex.quote(_QUIET_LOGIN_ENV_PREFIX + full_cmd)]
        else:
            final_cmd += [full_cmd]

        return self._run_helper(  # type: ignore[no-any-return]
            final_cmd,
            with_output=True,
            exit_on_fail=exit_on_fail,
            silent=silent,
        )

    def run(
        self,
        cmd: str | None = None,
        timeout: int = 120,
        exit_on_fail: bool = False,
        port_forward: list[tuple[int, int]] | None = None,
        with_output: bool = False,
        environment_variables: dict[str, object] | None = None,
        run_env: str = "auto",
        ssh_options_override_ssh_key: str = "",
        shutdown_after_run: bool = False,
        silent: bool = False,
    ) -> str:
        self._apply_node_ssh_port(self.ssh_options)
        if cmd == "uptime":
            effective_cmd = self._augment_wait_ready_cmd(cmd)
        elif environment_variables and "RUNCRATE_NODE_IP" in environment_variables:
            effective_cmd = cmd
        else:
            effective_cmd = self._prepend_node_ip_cmd(cmd)

        if with_output and effective_cmd:
            active_options = (
                (
                    SSHOptions(ssh_options_override_ssh_key, ProxyCommand=self.ssh_proxy_command)  # type: ignore[no-untyped-call]
                    if self.ssh_proxy_command
                    else SSHOptions(ssh_options_override_ssh_key)  # type: ignore[no-untyped-call]
                )
                if ssh_options_override_ssh_key
                else self.ssh_options
            )
            self._apply_node_ssh_port(active_options)
            try:
                return self._run_without_pty(
                    effective_cmd,
                    ssh_options=active_options,
                    timeout=timeout,
                    exit_on_fail=exit_on_fail,
                    port_forward=port_forward,
                    environment_variables=environment_variables,
                    shutdown_after_run=shutdown_after_run,
                    silent=silent,
                )
            finally:
                self._apply_node_ssh_port(self.ssh_options)

        if not ssh_options_override_ssh_key:
            return super().run(
                cmd=effective_cmd,
                timeout=timeout,
                exit_on_fail=exit_on_fail,
                port_forward=port_forward,
                with_output=with_output,
                environment_variables=environment_variables,
                run_env=run_env,
                ssh_options_override_ssh_key="",
                shutdown_after_run=shutdown_after_run,
                silent=silent,
            )
        # Preserve Port when overriding the SSH private key, and re-apply to self.ssh_options
        # afterward in case this call was the first one that resolved ssh_ip / ssh_port.
        saved_options = self.ssh_options
        override_options = (
            SSHOptions(ssh_options_override_ssh_key, ProxyCommand=self.ssh_proxy_command)  # type: ignore[no-untyped-call]
            if self.ssh_proxy_command
            else SSHOptions(ssh_options_override_ssh_key)  # type: ignore[no-untyped-call]
        )
        self._apply_node_ssh_port(override_options)
        self.ssh_options = override_options
        try:
            return super().run(
                cmd=effective_cmd,
                timeout=timeout,
                exit_on_fail=exit_on_fail,
                port_forward=port_forward,
                with_output=with_output,
                environment_variables=environment_variables,
                run_env=run_env,
                ssh_options_override_ssh_key="",
                shutdown_after_run=shutdown_after_run,
                silent=silent,
            )
        finally:
            self.ssh_options = saved_options
            self._apply_node_ssh_port(self.ssh_options)


class RuncrateDockerCommandRunner(DockerCommandRunner):
    """DockerCommandRunner wired to ``RuncrateSSHCommandRunner`` for custom ``ssh_port``,
    ``RUNCRATE_NODE_IP`` injection, and head-only ``/etc/runcrate/secrets.env`` mount.
    """

    ssh_command_runner: RuncrateSSHCommandRunner

    def __init__(self, docker_config: dict[str, Any], **common_args: Any) -> None:
        super().__init__(docker_config, **common_args)  # type: ignore[no-untyped-call]
        self.ssh_command_runner = RuncrateSSHCommandRunner(**common_args)

    def run(
        self,
        cmd: str | None = None,
        timeout: int = 120,
        exit_on_fail: bool = False,
        port_forward: list[tuple[int, int]] | None = None,
        with_output: bool = False,
        environment_variables: dict[str, object] | None = None,
        run_env: str = "auto",
        ssh_options_override_ssh_key: str = "",
        shutdown_after_run: bool = False,
    ) -> str:
        resolved_run_env = run_env
        if resolved_run_env == "auto":
            resolved_run_env = (
                "host" if (not cmd or cmd.find(self.docker_cmd) == 0) else self.docker_cmd
            )

        effective_cmd = cmd
        # Inject RUNCRATE_NODE_IP inside container commands (skipping port-mapped/tunnel
        # nodes via _prepend_node_ip_cmd) while respecting explicit run_env=="docker"
        # even when cmd begins with `docker`.
        if (
            cmd
            and cmd != "uptime"
            and resolved_run_env == self.docker_cmd
            and not (environment_variables and "RUNCRATE_NODE_IP" in environment_variables)
        ):
            effective_cmd = self.ssh_command_runner._prepend_node_ip_cmd(cmd)

        # RuncrateSSHCommandRunner executes with_output=True over `ssh -T` (no PTY) so
        # host profile scripts cannot corrupt structured stdout. Avoid `docker exec -it`
        # (which fails with "the input device is not a TTY" under `ssh -T`) by running
        # non-interactive `docker exec` with quiet profile sourcing inside the container.
        if with_output and resolved_run_env == self.docker_cmd and effective_cmd:
            container_cmd = effective_cmd
            if environment_variables:
                container_cmd = _with_environment_variables(container_cmd, environment_variables)
            container_cmd = self._docker_expand_user(container_cmd, any_char=True)  # type: ignore[no-untyped-call]
            if is_using_login_shells():  # type: ignore[no-untyped-call]
                container_cmd = _QUIET_LOGIN_ENV_PREFIX + container_cmd
            host_cmd = with_docker_exec(  # type: ignore[no-untyped-call]
                [container_cmd],
                container_name=self.container_name,
                with_interactive=False,
                docker_cmd=self.docker_cmd,
            )[0]
            if shutdown_after_run:
                host_cmd += "; sudo shutdown -h now"
            return self.ssh_command_runner.run(
                host_cmd,
                timeout=timeout,
                exit_on_fail=exit_on_fail,
                port_forward=port_forward,
                with_output=True,
                ssh_options_override_ssh_key=ssh_options_override_ssh_key,
            )

        return super().run(
            cmd=effective_cmd,
            timeout=timeout,
            exit_on_fail=exit_on_fail,
            port_forward=port_forward,
            with_output=with_output,
            environment_variables=environment_variables,
            run_env=resolved_run_env,
            ssh_options_override_ssh_key=ssh_options_override_ssh_key,
            shutdown_after_run=shutdown_after_run,
        )

    def run_rsync_up(
        self, source: str, target: str, options: dict[str, Any] | None = None
    ) -> None:
        self.ssh_command_runner._apply_node_ssh_port(self.ssh_command_runner.ssh_options)
        self.ssh_command_runner._ensure_remote_rsync()
        super().run_rsync_up(source, target, options=options)  # type: ignore[no-untyped-call]

    def run_rsync_down(
        self, source: str, target: str, options: dict[str, Any] | None = None
    ) -> None:
        # Ensure host rsync exists BEFORE DockerCommandRunner.run_rsync_down invokes
        # `rsync -e 'docker exec -i'` on the host.
        self.ssh_command_runner._apply_node_ssh_port(self.ssh_command_runner.ssh_options)
        self.ssh_command_runner._ensure_remote_rsync()
        super().run_rsync_down(source, target, options=options)  # type: ignore[no-untyped-call]

    def run_init(
        self, *, as_head: bool, file_mounts: dict[str, str], sync_run_yet: bool
    ) -> bool | None:
        """Pass only ``RC_RAY_API_KEY`` into the head container via an ephemeral ``0600``
        ``--env-file`` (works for non-root UID 1000 in ``rayproject/ray:*`` images, never
        exposes unrelated host secrets, and never runs on workers).
        """
        provider_cfg = self.ssh_command_runner.provider.provider_config
        if not as_head or not sync_run_yet or not bool(provider_cfg.get("sync_api_key", True)):
            return super().run_init(  # type: ignore[no-any-return]
                as_head=as_head, file_mounts=file_mounts, sync_run_yet=sync_run_yet
            )

        orig_docker_config = self.docker_config
        head_opts = list(orig_docker_config.get("head_run_options") or [])
        all_opts = list(orig_docker_config.get("run_options") or []) + head_opts
        already_forwarded = any(HEAD_ENV_API_KEY_NAME in str(opt) for opt in all_opts)

        cleanup_env_file: str | None = None
        if not already_forwarded:
            secrets_src = str(
                provider_cfg.get("machine_secrets_file") or RUNCRATE_MACHINE_SECRETS_FILE
            )
            candidate_path = f"/tmp/runcrate-ray-head-{secrets.token_hex(8)}.env"
            cleanup_env_file = candidate_path
            extract_script = (
                "python3 -c "
                + shlex.quote(
                    "import os,shlex,sys;"
                    "src,dst,key,sent=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4];"
                    "val=os.environ.get(key,'').strip();"
                    "\nif not val and os.path.isfile(src):\n"
                    " for ln in open(src,encoding='utf-8'):\n"
                    "  s=ln.strip()\n"
                    "  if s.startswith('export '): s=s[7:].lstrip()\n"
                    "  if s.startswith(key+'='):\n"
                    "   raw=s[len(key)+1:]\n"
                    "   try: parts=shlex.split(raw); val=parts[0] if parts else ''\n"
                    "   except ValueError: val=raw.strip().strip('\"\\'')\n"
                    "   val=val.strip()\n"
                    "   if val: break\n"
                    "if val and '\\n' not in val and '\\r' not in val:\n"
                    " flags=os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0)\n"
                    " fd=os.open(dst,flags,0o600)\n"
                    " with os.fdopen(fd,'w',encoding='utf-8') as f: f.write(f'{key}={val}\\n')\n"
                    " print(sent)\n"
                )
                + f" {shlex.quote(secrets_src)}"
                + f" {shlex.quote(candidate_path)}"
                + f" {shlex.quote(HEAD_ENV_API_KEY_NAME)}"
                + f" {shlex.quote(_DOCKER_HEAD_ENV_SENTINEL)}"
            )
            try:
                raw_check = self.ssh_command_runner.run(
                    extract_script,
                    with_output=True,
                    run_env="host",
                    silent=True,
                )
                text_check = (
                    raw_check.decode("utf-8", errors="ignore")
                    if isinstance(raw_check, bytes)
                    else str(raw_check)
                )
                if any(
                    line.strip() == _DOCKER_HEAD_ENV_SENTINEL for line in text_check.splitlines()
                ):
                    patched = copy.deepcopy(orig_docker_config)
                    patched["head_run_options"] = [
                        *head_opts,
                        f"--env-file {candidate_path}",
                    ]
                    self.docker_config = patched
                else:
                    # Extraction succeeded cleanly without writing any file.
                    cleanup_env_file = None
            except Exception as exc:
                logger.debug(
                    "Could not extract %s on host for head Docker container: %s",
                    HEAD_ENV_API_KEY_NAME,
                    exc,
                )

        try:
            return super().run_init(  # type: ignore[no-any-return]
                as_head=as_head, file_mounts=file_mounts, sync_run_yet=sync_run_yet
            )
        finally:
            self.docker_config = orig_docker_config
            if cleanup_env_file is not None:
                try:
                    self.ssh_command_runner.run(
                        f"rm -f {shlex.quote(cleanup_env_file)}",
                        run_env="host",
                        silent=True,
                    )
                except Exception:
                    pass


class RuncrateNodeProvider(NodeProvider):
    """External Ray ``NodeProvider`` backed by Runcrate's ``/api/v1`` API."""

    def __init__(
        self,
        provider_config: dict[str, Any],
        cluster_name: str,
        *,
        client: RuncrateClient | None = None,
        tag_store: TagStore | None = None,
    ) -> None:
        RuncrateNodeProvider._validate_cluster_provider_config({"provider": provider_config})
        super().__init__(provider_config, cluster_name)
        self._lock = threading.RLock()
        self._client = client or _client_from_provider_config(provider_config)
        tag_cache_path = provider_config.get("tag_cache_path") or _default_tag_cache_path(
            cluster_name
        )
        self._tag_store = tag_store or TagStore(tag_cache_path)
        self._cluster_hash = cluster_hash(cluster_name)
        self._search_prefix = cluster_search_prefix(cluster_name)
        self._known_node_types: dict[str, str] = dict(provider_config.get("_node_type_map") or {})
        self._status_poll_min_interval = float(
            provider_config.get("status_poll_interval", _DEFAULT_STATUS_POLL_MIN_INTERVAL_S)
        )

        # Thread-safe in-memory caches (never held across network I/O).
        self._nodes: dict[str, dict[str, Any]] = {}
        self._nodes_hydrated = False
        self._created_at: dict[str, float] = {}
        self._terminated_at: dict[str, float] = {}
        self._terminated_ids: set[str] = set()
        self._deferred_termination_ids: set[str] = self._tag_store.get_deferred_terminations()
        self._last_status_poll: dict[str, float] = {}

        # Firewall sync state (dirty-flag loop serialized by _firewall_sync_lock).
        self._firewall_disabled = not bool(provider_config.get("manage_firewall", True))
        self._firewall_synced_ips: tuple[str, ...] | None = None
        self._firewall_dirty = False
        self._firewall_sync_lock = threading.Lock()

    # ------------------------------------------------------------ config lifecycle

    @staticmethod
    def _ensure_external_defaults(config: dict[str, Any]) -> None:
        """Populate standard Ray cluster defaults when invoked programmatically."""
        config.setdefault("file_mounts", {})
        config.setdefault("cluster_synced_files", [])
        config.setdefault("file_mounts_sync_continuously", False)
        config.setdefault("initialization_commands", [])
        config.setdefault("setup_commands", [])
        config.setdefault("head_setup_commands", [])
        config.setdefault("worker_setup_commands", [])
        config.setdefault("rsync_exclude", [])
        config.setdefault("rsync_filter", [])

    @staticmethod
    def _validate_cluster_provider_config(config: dict[str, Any]) -> None:
        """Validate security, firewall, and pricing fields before launching GPUs."""
        provider_cfg = config.get("provider") or {}
        if provider_cfg.get("api_key"):
            raise ValueError(
                "Refusing plaintext provider.api_key in cluster YAML (Ray caches bootstrapped "
                "configs world-readable under /tmp). Set RUNCRATE_API_KEY or write your key to "
                f"{DEFAULT_API_KEY_PATH} instead."
            )

        if bool(provider_cfg.get("manage_firewall", True)):
            _parse_firewall_port_ranges(provider_cfg.get("firewall_ports"))
            raw_extra = provider_cfg.get("firewall_extra_sources")
            if raw_extra is not None:
                if not isinstance(raw_extra, list):
                    raise ValueError(
                        "firewall_extra_sources must be a list of IP addresses or CIDRs."
                    )
                extra_sources = [str(src).strip() for src in raw_extra if str(src).strip()]
                if extra_sources:
                    _canonicalize_firewall_sources(extra_sources)

        if provider_cfg.get("max_hourly_rate") is not None:
            _validate_positive_rate(provider_cfg["max_hourly_rate"], "max_hourly_rate")
        for spec in (config.get("available_node_types") or {}).values():
            if not isinstance(spec, dict):
                continue
            nc = spec.get("node_config") or {}
            if nc.get("max_hourly_rate") is not None:
                _validate_positive_rate(nc["max_hourly_rate"], "max_hourly_rate")
            if nc.get("expected_hourly_rate") is not None:
                _validate_positive_rate(nc["expected_hourly_rate"], "expected_hourly_rate")

    @staticmethod
    def bootstrap_config(cluster_config: dict[str, Any]) -> dict[str, Any]:
        """Bootstrap SSH keys, auth defaults, secret-mount tracking, and node-type hash map."""
        config = copy.deepcopy(cluster_config)
        RuncrateNodeProvider._ensure_external_defaults(config)
        provider_cfg = config.setdefault("provider", {})
        auth_cfg = config.setdefault("auth", {})
        cluster_name = str(config.get("cluster_name") or "default")

        RuncrateNodeProvider._validate_cluster_provider_config(config)

        # Track any file_mounts whose local source or remote destination exposes API,
        # machine, or SSH keys so prepare_for_head_node() strips them even after Ray
        # rewrites file_mounts into {remote_path: remote_path}.
        key_file_cfg = provider_cfg.get("api_key_file") or DEFAULT_API_KEY_PATH
        ssh_key_cfg = auth_cfg.get("ssh_private_key")
        ssh_user_cfg = auth_cfg.get("ssh_user")
        machine_secrets = provider_cfg.get("machine_secrets_file") or RUNCRATE_MACHINE_SECRETS_FILE
        stripped_remote_mounts: list[str] = list(provider_cfg.get("_stripped_head_mounts") or [])
        for remote_path, local_src in (config.get("file_mounts") or {}).items():
            if _path_exposes_secret(
                str(remote_path),
                key_file_cfg,
                ssh_private_key=ssh_key_cfg,
                machine_secrets_file=machine_secrets,
                ssh_user=ssh_user_cfg,
            ) or _path_exposes_secret(
                str(local_src or ""),
                key_file_cfg,
                ssh_private_key=ssh_key_cfg,
                machine_secrets_file=machine_secrets,
                ssh_user=ssh_user_cfg,
            ):
                if remote_path not in stripped_remote_mounts:
                    stripped_remote_mounts.append(str(remote_path))
        if stripped_remote_mounts:
            provider_cfg["_stripped_head_mounts"] = stripped_remote_mounts

        # Runcrate instances accept SSH login as root.
        auth_cfg.setdefault("ssh_user", "root")

        # Record any long node type names so hashed tokens decode losslessly.
        node_types = list((config.get("available_node_types") or {}).keys())
        node_type_map = known_node_type_map(node_types)
        if node_type_map:
            provider_cfg["_node_type_map"] = node_type_map

        # Resolve and register SSH key if not already pinned by ssh_key_id.
        ssh_private_key = auth_cfg.get("ssh_private_key")
        if provider_cfg.get("ssh_key_id") or provider_cfg.get("skip_ssh_key_upload"):
            if not ssh_private_key:
                raise ValueError(
                    "auth.ssh_private_key is required when provider.ssh_key_id or "
                    "provider.skip_ssh_key_upload is set (Ray needs the matching local "
                    "private key file to connect via SSH)."
                )
        else:
            if not ssh_private_key:
                ssh_private_key = _default_ssh_key_path(cluster_name)
                auth_cfg["ssh_private_key"] = ssh_private_key
            with _client_from_provider_config(provider_cfg) as client:
                pub_key = _ensure_local_ssh_keypair(ssh_private_key)
                key_name = f"ray-{cluster_hash(cluster_name)}"
                provider_cfg["ssh_key_id"] = client.ensure_ssh_key(key_name, pub_key)

        return config

    @staticmethod
    def fillout_available_node_types_resources(
        cluster_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Auto-populate missing CPU/GPU ``resources`` from ``GET /api/v1/instances/types``."""
        config = copy.deepcopy(cluster_config)
        RuncrateNodeProvider._ensure_external_defaults(config)
        RuncrateNodeProvider._validate_cluster_provider_config(config)
        available = config.get("available_node_types")
        if not isinstance(available, dict) or not available:
            return config

        needs_lookup = any(
            isinstance(spec, dict) and not spec.get("resources") for spec in available.values()
        )
        if not needs_lookup:
            return config

        provider_cfg = config.get("provider") or {}
        try:
            client = _client_from_provider_config(provider_cfg)
        except Exception as exc:
            logger.warning("Could not initialize Runcrate client for resource autodetect: %s", exc)
            return config

        with client:
            # Cache per unique server-side query tuple so Runcrate's own region and GPU
            # matching govern candidate selection (e.g., region: "us-east" -> "us-east-1").
            query_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

            for node_type, spec in available.items():
                if not isinstance(spec, dict) or spec.get("resources"):
                    continue
                nc = spec.get("node_config") or {}
                explicit_id = nc.get("instance_type_id")
                gpu_type = None if explicit_id else nc.get("gpu_type")
                raw_gpu_count = None if explicit_id else nc.get("gpu_count")
                gpu_count = (
                    int(raw_gpu_count) if raw_gpu_count is not None else (1 if gpu_type else None)
                )
                region = None if explicit_id else (nc.get("region") or provider_cfg.get("region"))
                include_community = bool(
                    nc.get("include_community", provider_cfg.get("include_community", False))
                )
                include_spot = bool(nc.get("include_spot", provider_cfg.get("include_spot", False)))

                qkey = (
                    str(gpu_type) if gpu_type else None,
                    int(gpu_count) if gpu_count is not None else None,
                    str(region) if region else None,
                    include_community,
                    include_spot,
                )
                if qkey not in query_cache:
                    try:
                        query_cache[qkey] = client.list_instance_types(
                            gpu_type=qkey[0],
                            gpu_count=qkey[1],
                            region=qkey[2],
                            include_community=qkey[3],
                            include_spot=qkey[4],
                        )
                    except Exception as exc:
                        logger.warning(
                            "Could not autodetect Runcrate resources for %s: %s", node_type, exc
                        )
                        continue

                select_from_catalog = bool(
                    nc.get(
                        "select_from_catalog",
                        provider_cfg.get("select_from_catalog", True),
                    )
                )
                match_nc = nc
                if not explicit_id and not select_from_catalog:
                    # Server-side auto-select does not filter on client-only catalog knobs
                    # (allow_port_mapped, allow_minimum_billed, cpu_cores, memory, storage).
                    match_nc = {
                        k: v
                        for k, v in nc.items()
                        if k not in ("cpu_cores", "memory", "storage")
                    }
                    match_nc["allow_port_mapped"] = True
                    match_nc["allow_minimum_billed"] = True

                matches = RuncrateNodeProvider._match_offers_from_catalog(
                    query_cache[qkey],
                    provider_cfg,
                    match_nc,
                    trust_server_region=region is not None,
                    trust_server_gpu=gpu_type is not None,
                )
                if not matches:
                    logger.warning(
                        "No live Runcrate offer matched node type %s for resource autodetection.",
                        node_type,
                    )
                    continue
                offer = matches[0]
                resources: dict[str, float] = {}
                # When not pinning a single slug, use conservative min CPU across eligible
                # fallback candidates so failover never oversubscribes cores via
                # RAY_OVERRIDE_RESOURCES.
                cpu_pool = [
                    int(o["cpu_cores"])
                    for o in (
                        matches[:1] if explicit_id else matches[:_MAX_OFFER_FALLBACK_ATTEMPTS]
                    )
                    if o.get("cpu_cores")
                ]
                if cpu_pool:
                    resources["CPU"] = min(cpu_pool)
                matched_gpu_count = int(offer.get("gpu_count") or 0)
                matched_gpu_type = offer.get("gpu_type")
                if matched_gpu_count > 0:
                    accel_resource = _ray_accelerator_resource_name(
                        matched_gpu_type if isinstance(matched_gpu_type, str) else None
                    )
                    resources[accel_resource] = matched_gpu_count
                    if isinstance(matched_gpu_type, str) and matched_gpu_type:
                        ray_accel = runcrate_gpu_to_ray_accelerator_type(matched_gpu_type)
                        resources[f"accelerator_type:{ray_accel}"] = 1
                if resources:
                    spec["resources"] = resources

        return config

    def prepare_for_head_node(self, cluster_config: dict[str, Any]) -> dict[str, Any]:
        """Prepare ``remote_config`` uploaded to the head node without leaking secrets.

        Ray uploads ``remote_config`` to ``~/ray_bootstrap_config.yaml`` on the head node
        and uses its ``file_mounts`` / ``cluster_synced_files`` when updating workers.
        Credentials are NEVER placed in ``remote_config``; ``create_node`` delivers
        ``RC_RAY_API_KEY`` strictly to the head node via Runcrate's encrypted launch env.
        """
        config = copy.deepcopy(cluster_config)
        provider_cfg = config.setdefault("provider", {})
        file_mounts = config.setdefault("file_mounts", {})

        provider_cfg.pop("api_key", None)
        # Drop laptop-local tag_cache_path so the head node uses its own Linux default path.
        provider_cfg.pop("tag_cache_path", None)
        tracked_strips = [
            str(p)
            for p in (provider_cfg.pop("_stripped_head_mounts", None) or [])
            if str(p).strip()
        ]

        key_file_cfg = provider_cfg.get("api_key_file") or DEFAULT_API_KEY_PATH
        auth_cfg = config.get("auth") or {}
        ssh_key_cfg = auth_cfg.get("ssh_private_key")
        ssh_user_cfg = auth_cfg.get("ssh_user")
        machine_secrets = provider_cfg.get("machine_secrets_file") or RUNCRATE_MACHINE_SECRETS_FILE
        for remote_path in list(file_mounts.keys()):
            local_src = str(file_mounts[remote_path] or "")
            if _path_exposes_secret(
                str(remote_path),
                key_file_cfg,
                ssh_private_key=ssh_key_cfg,
                machine_secrets_file=machine_secrets,
                ssh_user=ssh_user_cfg,
                extra_secret_paths=tracked_strips,
            ) or _path_exposes_secret(
                local_src,
                key_file_cfg,
                ssh_private_key=ssh_key_cfg,
                machine_secrets_file=machine_secrets,
                ssh_user=ssh_user_cfg,
                extra_secret_paths=tracked_strips,
            ):
                file_mounts.pop(remote_path, None)

        synced_files = config.get("cluster_synced_files")
        if isinstance(synced_files, list) and synced_files:
            config["cluster_synced_files"] = [
                p
                for p in synced_files
                if not _path_exposes_secret(
                    str(p),
                    key_file_cfg,
                    ssh_private_key=ssh_key_cfg,
                    machine_secrets_file=machine_secrets,
                    ssh_user=ssh_user_cfg,
                    extra_secret_paths=tracked_strips,
                )
            ]

        # Ray V2 FileConfigReader runs prepare_config() a second time on the head node,
        # which would re-prepend setup_commands onto worker_setup_commands if left non-empty.
        setup_cmds = config.get("setup_commands")
        worker_setup = config.get("worker_setup_commands")
        if (
            isinstance(setup_cmds, list)
            and setup_cmds
            and isinstance(worker_setup, list)
            and worker_setup[: len(setup_cmds)] == setup_cmds
        ):
            config["setup_commands"] = []

        return config

    # ------------------------------------------------------------ offer selection

    @staticmethod
    def _match_offers_from_catalog(
        offers: list[dict[str, Any]],
        provider_cfg: dict[str, Any],
        node_config: dict[str, Any],
        *,
        trust_server_region: bool = False,
        trust_server_gpu: bool = False,
    ) -> list[dict[str, Any]]:
        """Return matching catalog offers sorted by hourly_rate ascending."""
        explicit_id = node_config.get("instance_type_id")
        if explicit_id:
            return [o for o in offers if o.get("id") == explicit_id]

        gpu_type = node_config.get("gpu_type")
        raw_gpu_count = node_config.get("gpu_count")
        gpu_count = int(raw_gpu_count) if raw_gpu_count is not None else (1 if gpu_type else None)
        region = node_config.get("region") or provider_cfg.get("region")
        include_community = bool(
            node_config.get("include_community", provider_cfg.get("include_community", False))
        )
        include_spot = bool(
            node_config.get("include_spot", provider_cfg.get("include_spot", False))
        )
        allow_port_mapped = bool(
            node_config.get("allow_port_mapped", provider_cfg.get("allow_port_mapped", False))
        )
        allow_minimum_billed = bool(
            node_config.get("allow_minimum_billed", provider_cfg.get("allow_minimum_billed", False))
        )
        eea_only = bool(node_config.get("eea_only", provider_cfg.get("eea_only", False)))
        max_hourly_rate = node_config.get("max_hourly_rate", provider_cfg.get("max_hourly_rate"))
        min_cpu = node_config.get("cpu_cores")
        min_mem = node_config.get("memory")
        min_storage = node_config.get("storage")

        candidates: list[dict[str, Any]] = []
        for offer in offers:
            if not _is_valid_offer_for_ray(
                offer,
                include_community=include_community,
                include_spot=include_spot,
                allow_port_mapped=allow_port_mapped,
                allow_minimum_billed=allow_minimum_billed,
                eea_only=eea_only,
                max_hourly_rate=max_hourly_rate,
                min_cpu_cores=min_cpu,
                min_memory_gb=min_mem,
                min_storage_gb=min_storage,
            ):
                continue
            if (
                gpu_type
                and not trust_server_gpu
                and not gpu_type_answers(str(gpu_type), str(offer.get("gpu_type", "")))
            ):
                continue
            if gpu_count is not None and int(offer.get("gpu_count") or 0) != int(gpu_count):
                continue
            if region and not trust_server_region:
                offer_region = str(offer.get("region") or "").lower()
                wanted_region = str(region).lower()
                if not (
                    offer_region == wanted_region
                    or offer_region.startswith(f"{wanted_region}-")
                    or offer_region.startswith(f"{wanted_region}/")
                    or offer_region.replace("/", "-") == wanted_region.replace("/", "-")
                ):
                    continue
            candidates.append(offer)

        candidates.sort(key=lambda o: float(o.get("hourly_rate", float("inf"))))
        return candidates

    # ------------------------------------------------------------ internal state

    def _derive_tags_for_instance(
        self,
        instance: dict[str, Any],
        stored_tags: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Reconstruct complete Ray tags from live instance name + persistent store."""
        parsed = parse_instance_name(
            str(instance.get("name") or ""),
            expected_cluster_name=self.cluster_name,
            known_node_types=self._known_node_types,
        )
        tags: dict[str, str] = {TAG_RAY_CLUSTER_NAME: self.cluster_name}
        if parsed is not None:
            tags[TAG_RAY_NODE_KIND] = parsed.node_kind
            tags[TAG_RAY_NODE_NAME] = f"ray-{self.cluster_name}-{parsed.node_kind}"
            if parsed.user_node_type:
                tags[TAG_RAY_USER_NODE_TYPE] = parsed.user_node_type
            if parsed.launch_config_hash:
                tags[TAG_RAY_LAUNCH_CONFIG] = parsed.launch_config_hash

        if stored_tags:
            tags.update(stored_tags)

        # Always guarantee TAG_RAY_NODE_STATUS is present so Ray V1 StandardAutoscaler
        # never raises KeyError even when stored_tags has partial entries.
        if str(instance.get("status") or "") in _RUNNING_STATUSES:
            tags.setdefault(TAG_RAY_NODE_STATUS, STATUS_UP_TO_DATE)
        else:
            tags.setdefault(TAG_RAY_NODE_STATUS, STATUS_UNINITIALIZED)

        return tags

    def _evict_node_locked(self, node_id: str, *, mark_terminated: bool = True) -> None:
        """Remove ``node_id`` from in-memory caches while ``self._lock`` is held."""
        self._nodes.pop(node_id, None)
        self._last_status_poll.pop(node_id, None)
        if mark_terminated:
            self._terminated_ids.add(node_id)
            self._terminated_at[node_id] = time.monotonic()
        self._internal_ip_cache = {
            ip: nid for ip, nid in self._internal_ip_cache.items() if nid != node_id
        }
        self._external_ip_cache = {
            ip: nid for ip, nid in self._external_ip_cache.items() if nid != node_id
        }

    def _get_cached_node(self, node_id: str) -> dict[str, Any] | None:
        with self._lock:
            node = self._nodes.get(node_id)
            return dict(node) if node is not None else None

    def _refresh_single_node(
        self,
        node_id: str,
        *,
        force_status_sync: bool = False,
        poll_running: bool = False,
    ) -> dict[str, Any] | None:
        """Refresh a single node from Runcrate API without holding ``self._lock``."""
        now = time.monotonic()
        with self._lock:
            if node_id in self._terminated_ids or node_id in self._deferred_termination_ids:
                return None
            cached = self._nodes.get(node_id)
            status = str((cached or {}).get("status") or "")
            ip = (cached or {}).get("ip")
            should_sync = (
                force_status_sync or poll_running or status in _PENDING_STATUSES or not ip
            )
            last_poll = self._last_status_poll.get(node_id, 0.0)
            do_status_poll = should_sync and (
                force_status_sync or (now - last_poll) >= self._status_poll_min_interval
            )
            if do_status_poll:
                # Atomically reserve this poll slot under self._lock to prevent stampedes.
                self._last_status_poll[node_id] = now

        if do_status_poll:
            try:
                status_payload = self._client.get_instance_status(node_id)
            except RuncrateAPIError as exc:
                if exc.status_code == 404:
                    with self._lock:
                        self._evict_node_locked(node_id)
                    self._maybe_sync_firewall()
                    return None
                raise

            new_status = str(status_payload.get("status") or status)
            new_ip = status_payload.get("ip") or ip
            if new_status in _RUNNING_STATUSES and (
                cached is None or not cached.get("ssh_host") or not cached.get("ip")
            ):
                try:
                    full = self._client.get_instance(node_id)
                except RuncrateAPIError as exc:
                    if exc.status_code == 404:
                        with self._lock:
                            self._evict_node_locked(node_id)
                        self._maybe_sync_firewall()
                        return None
                    raise
                evicted_detail = False
                with self._lock:
                    if node_id in self._terminated_ids or node_id in self._deferred_termination_ids:
                        return None
                    if str(full.get("status") or "") in _TERMINATED_STATUSES:
                        self._evict_node_locked(node_id)
                        evicted_detail = True
                    else:
                        self._nodes[node_id] = full
                self._maybe_sync_firewall()
                if evicted_detail:
                    return None
                return dict(full)

            evicted = False
            ip_changed = False
            with self._lock:
                if node_id in self._terminated_ids or node_id in self._deferred_termination_ids:
                    return None
                if new_status in _TERMINATED_STATUSES:
                    self._evict_node_locked(node_id)
                    evicted = True
                else:
                    merged = dict(self._nodes.get(node_id) or {"id": node_id})
                    prev_ip = merged.get("ip")
                    merged["status"] = new_status
                    if new_ip:
                        merged["ip"] = new_ip
                        ip_changed = new_ip != prev_ip
                    self._nodes[node_id] = merged
                    result_row = dict(merged)
            if evicted:
                self._maybe_sync_firewall()
                return None
            if ip_changed:
                self._maybe_sync_firewall()
            return result_row

        if cached is not None:
            return dict(cached)

        try:
            full = self._client.get_instance(node_id)
        except RuncrateAPIError as exc:
            if exc.status_code == 404:
                with self._lock:
                    self._evict_node_locked(node_id)
                self._maybe_sync_firewall()
                return None
            raise

        evicted = False
        has_new_ip = False
        with self._lock:
            if node_id in self._terminated_ids or node_id in self._deferred_termination_ids:
                return None
            if str(full.get("status") or "") in _TERMINATED_STATUSES:
                self._evict_node_locked(node_id)
                evicted = True
            else:
                prev_ip = (self._nodes.get(node_id) or {}).get("ip")
                self._nodes[node_id] = full
                has_new_ip = bool(full.get("ip")) and full.get("ip") != prev_ip
        if evicted:
            self._maybe_sync_firewall()
            return None
        if has_new_ip:
            self._maybe_sync_firewall()
        return dict(full)

    # ------------------------------------------------------------ firewall sync

    def _firewall_port_ranges(self) -> list[tuple[str, int, int]]:
        return _parse_firewall_port_ranges(self.provider_config.get("firewall_ports"))

    def _hydrate_nodes_for_firewall(self) -> None:
        """Populate ``self._nodes`` on a cold provider before shrinking/deleting firewall rules."""
        with self._lock:
            if self._nodes_hydrated:
                return
        list_started = time.monotonic()
        instances = self._client.list_instances(search=self._search_prefix)
        with self._lock:
            stored_deferred = self._tag_store.get_deferred_terminations()
            self._deferred_termination_ids |= stored_deferred
            for inst in instances:
                nid = str(inst.get("id") or "")
                name = str(inst.get("name") or "")
                status = str(inst.get("status") or "")
                if (
                    not nid
                    or status in _TERMINATED_STATUSES
                    or nid in self._terminated_ids
                    or nid in self._deferred_termination_ids
                ):
                    continue
                if self._terminated_at.get(nid, 0.0) >= list_started:
                    continue
                parsed = parse_instance_name(
                    name,
                    expected_cluster_name=self.cluster_name,
                    known_node_types=self._known_node_types,
                )
                if parsed is None:
                    continue
                self._nodes.setdefault(nid, inst)
            self._nodes_hydrated = True

    def _compute_firewall_sources_locked(self) -> tuple[str, ...]:
        # Only include running direct-IP VMs: skip booting nodes (whose ssh_port/ssh_host
        # are not finalized yet) and skip port-mapped/tunnel instances whose reported `ip`
        # belongs to a shared multi-tenant host or reverse-tunnel gateway.
        member_ips = [
            str(node["ip"]).strip()
            for nid, node in self._nodes.items()
            if node.get("ip")
            and str(node.get("status") or "") in _RUNNING_STATUSES
            and not _is_port_mapped_instance(node)
            and nid not in self._terminated_ids
            and nid not in self._deferred_termination_ids
        ]
        # When no direct-IP cluster nodes remain alive (e.g., ray down), return empty
        # sources so managed firewall rules are deleted even if firewall_extra_sources is set.
        if not member_ips:
            return ()
        raw_extra = self.provider_config.get("firewall_extra_sources")
        if raw_extra is not None and not isinstance(raw_extra, list):
            raise ValueError("firewall_extra_sources must be a list of IP addresses or CIDRs.")
        extra_sources = [str(src).strip() for src in (raw_extra or []) if str(src).strip()]
        return tuple(_canonicalize_firewall_sources(member_ips + extra_sources))

    def _maybe_sync_firewall(self, *, force: bool = False) -> None:
        """Keep cluster-scoped firewall rules synced strictly to live member IPs.

        Uses a dirty-flag loop under ``_firewall_sync_lock`` so concurrent node
        launches or teardowns are never dropped or overwritten with stale snapshots.
        """
        with self._lock:
            if self._firewall_disabled:
                return
            self._firewall_dirty = True

        acquired = self._firewall_sync_lock.acquire(blocking=force)
        if not acquired:
            return
        try:
            while True:
                with self._lock:
                    if self._firewall_disabled:
                        self._firewall_dirty = False
                        return
                    if not force and not self._firewall_dirty:
                        return
                    needs_hydration = not self._nodes_hydrated
                if needs_hydration:
                    self._hydrate_nodes_for_firewall()

                with self._lock:
                    self._firewall_dirty = False
                    sources = self._compute_firewall_sources_locked()
                    already_synced = (not force) and (sources == self._firewall_synced_ips)
                if already_synced:
                    with self._lock:
                        if not self._firewall_dirty:
                            return
                    continue

                self._apply_firewall_rules(list(sources))
                with self._lock:
                    self._firewall_synced_ips = sources
                    force = False
                    if not self._firewall_dirty:
                        return
        except RuncrateAPIError as exc:
            if exc.status_code == 403:
                logger.warning(
                    "Runcrate API key lacks admin/owner permission to manage environment "
                    "firewall rules (%s). Disabling automatic firewall sync; ensure TCP "
                    "6379-6385 and 23000-23999 are open between cluster nodes.",
                    exc.message,
                )
                with self._lock:
                    self._firewall_disabled = True
                    self._firewall_dirty = False
            else:
                logger.warning("Failed to sync Runcrate cluster firewall rules: %s", exc)
        finally:
            self._firewall_sync_lock.release()

    def _apply_firewall_rules(self, sources: list[str]) -> None:
        canonical_sources = _canonicalize_firewall_sources(sources) if sources else []
        prefix = f"ray:{self._cluster_hash}:"
        existing_rules = self._client.list_firewall_rules()

        # Group by description into lists so cross-process duplicates are always deduplicated
        # and cleaned up on teardown instead of leaking toward Runcrate's 50-rule ceiling.
        managed_by_desc: dict[str, list[dict[str, Any]]] = {}
        for r in existing_rules:
            desc = str(r.get("description") or "")
            if desc.startswith(prefix) and r.get("id"):
                managed_by_desc.setdefault(desc, []).append(r)

        if not canonical_sources:
            for rules in managed_by_desc.values():
                for rule in rules:
                    self._client.delete_firewall_rule(str(rule["id"]))
            return

        chunks = [
            canonical_sources[i : i + _MAX_FIREWALL_SOURCES_PER_RULE]
            for i in range(0, len(canonical_sources), _MAX_FIREWALL_SOURCES_PER_RULE)
        ]
        desired_descriptions: set[str] = set()
        for label, port_from, port_to in self._firewall_port_ranges():
            for idx, chunk in enumerate(chunks):
                suffix = f"{label}" if idx == 0 else f"{label}:{idx}"
                desc = f"{prefix}{suffix}"[:100]
                desired_descriptions.add(desc)
                existing_list = managed_by_desc.get(desc) or []
                # Delete any duplicate rules created concurrently by another process.
                for dup in existing_list[1:]:
                    self._client.delete_firewall_rule(str(dup["id"]))
                existing = existing_list[0] if existing_list else None
                if existing is not None:
                    raw_existing = [str(s) for s in (existing.get("sources") or [])]
                    try:
                        existing_sources = _canonicalize_firewall_sources(raw_existing)
                    except ValueError:
                        existing_sources = sorted(raw_existing)
                    same_ports = (
                        int(existing.get("port_from", -1)) == port_from
                        and int(existing.get("port_to", -1)) == port_to
                        and str(existing.get("protocol", "")).lower() == "tcp"
                    )
                    if same_ports and existing_sources == chunk:
                        continue
                    if same_ports:
                        self._client.update_firewall_rule(str(existing["id"]), sources=chunk)
                        continue
                    self._client.delete_firewall_rule(str(existing["id"]))

                self._client.create_firewall_rule(
                    protocol="tcp",
                    port_from=port_from,
                    port_to=port_to,
                    sources=chunk,
                    description=desc,
                )

        # Clean up stale chunk rules when the cluster shrinks below a chunk boundary.
        for desc, rules in managed_by_desc.items():
            if desc not in desired_descriptions:
                for rule in rules:
                    self._client.delete_firewall_rule(str(rule["id"]))

    # ------------------------------------------------------------ NodeProvider API

    def non_terminated_nodes(self, tag_filters: dict[str, str]) -> list[str]:
        """List non-terminated Runcrate instances belonging to this Ray cluster."""
        list_started = time.monotonic()
        list_started_epoch = time.time()
        instances = self._client.list_instances(search=self._search_prefix)

        api_cluster_ids: set[str] = set()
        fresh_nodes: dict[str, dict[str, Any]] = {}
        for inst in instances:
            node_id = str(inst.get("id") or "")
            name = str(inst.get("name") or "")
            status = str(inst.get("status") or "")
            if not node_id or status in _TERMINATED_STATUSES:
                continue
            parsed = parse_instance_name(
                name,
                expected_cluster_name=self.cluster_name,
                known_node_types=self._known_node_types,
            )
            if parsed is None:
                continue
            api_cluster_ids.add(node_id)
            fresh_nodes[node_id] = inst

        with self._lock:
            stored_deferred = self._tag_store.get_deferred_terminations()
            self._deferred_termination_ids = (
                self._deferred_termination_ids | stored_deferred
            ) & api_cluster_ids

            # Exclude deferred-termination nodes and any node terminated while
            # list_instances() was in flight.
            for nid in list(fresh_nodes.keys()):
                if (
                    nid in self._deferred_termination_ids
                    or self._terminated_at.get(nid, 0.0) >= list_started
                ):
                    fresh_nodes.pop(nid, None)

            # Preserve any node created while list_instances() was in flight so its
            # cache entry and tags (e.g. V2 TAG_RAY_LAUNCH_REQUEST) are never dropped.
            for nid, created_ts in list(self._created_at.items()):
                if (
                    created_ts >= list_started
                    and nid not in fresh_nodes
                    and nid not in self._terminated_ids
                    and nid not in self._deferred_termination_ids
                    and nid in self._nodes
                ):
                    fresh_nodes[nid] = self._nodes[nid]

            active_ids = set(fresh_nodes.keys())
            self._nodes = fresh_nodes
            self._nodes_hydrated = True
            self._terminated_ids.difference_update(active_ids)

            # Prune stale tracking dicts on long-lived head nodes. Never stamp
            # _last_status_poll here: GET /api/v1/instances is read-only and only
            # GET /api/v1/instances/{id}/status syncs provider state to `running`.
            for nid in list(self._last_status_poll.keys()):
                if nid not in active_ids:
                    self._last_status_poll.pop(nid, None)
            for nid in list(self._created_at.keys()):
                if nid not in active_ids and self._created_at[nid] < list_started:
                    self._created_at.pop(nid, None)
            for nid in list(self._terminated_at.keys()):
                if nid not in api_cluster_ids and self._terminated_at[nid] < list_started:
                    self._terminated_at.pop(nid, None)
                    self._terminated_ids.discard(nid)

            self._internal_ip_cache = {
                ip: nid for ip, nid in self._internal_ip_cache.items() if nid in active_ids
            }
            self._external_ip_cache = {
                ip: nid for ip, nid in self._external_ip_cache.items() if nid in active_ids
            }

            stored_all = self._tag_store.prune_and_get_all(
                active_ids,
                live_api_ids=api_cluster_ids,
                snapshot_epoch=list_started_epoch,
            )
            snapshot_nodes = {nid: dict(inst) for nid, inst in fresh_nodes.items()}

        self._maybe_sync_firewall()

        matched: list[str] = []
        for node_id, inst in snapshot_nodes.items():
            tags = self._derive_tags_for_instance(inst, stored_all.get(node_id))
            if all(tags.get(k) == v for k, v in tag_filters.items()):
                matched.append(node_id)
        return matched

    def is_running(self, node_id: str) -> bool:
        """Return True if the Runcrate instance is ``running``."""
        node = self._refresh_single_node(node_id)
        if node is None:
            return False
        return str(node.get("status") or "") in _RUNNING_STATUSES

    def is_terminated(self, node_id: str) -> bool:
        """Return True if the Runcrate instance is terminated, errored, paused, or gone."""
        # Poll /status (rate-limited by status_poll_interval) even for cached running nodes
        # so NodeUpdater.wait_ready() promptly detects preempted or externally stopped nodes.
        node = self._refresh_single_node(node_id, poll_running=True)
        if node is None:
            return True
        return str(node.get("status") or "") in _TERMINATED_STATUSES

    def node_tags(self, node_id: str) -> dict[str, str]:
        """Return Ray tags for ``node_id``."""
        node = self._get_cached_node(node_id)
        if node is None:
            node = self._refresh_single_node(node_id)
        stored = self._tag_store.get(node_id)
        if node is None:
            return stored
        return self._derive_tags_for_instance(node, stored)

    def external_ip(self, node_id: str) -> str | None:  # type: ignore[override]
        """Return the public SSH host/IP for ``node_id``, or None while booting."""
        node = self._get_cached_node(node_id)
        if (
            node is None
            or str(node.get("status") or "") in _PENDING_STATUSES
            or not (node.get("ssh_host") or node.get("ip"))
        ):
            node = self._refresh_single_node(node_id)
        if node is None or str(node.get("status") or "") not in _RUNNING_STATUSES:
            return None
        host = node.get("ssh_host") or node.get("ip")
        return str(host) if host else None

    def internal_ip(self, node_id: str) -> str | None:  # type: ignore[override]
        """Return the instance IP used by Ray GCS/workers, or None before an IP is assigned."""
        node = self._get_cached_node(node_id)
        if node is None or not node.get("ip"):
            node = self._refresh_single_node(node_id)
        if node is None:
            return None
        ip = node.get("ip")
        return str(ip) if ip else None

    def get_node_id(self, ip_address: str, use_internal_ip: bool = False) -> str:
        """Thread-safe lookup from IP address to Ray node_id."""
        with self._lock:
            cache = self._internal_ip_cache if use_internal_ip else self._external_ip_cache
            cached_id = cache.get(ip_address)
            if cached_id is not None:
                return cached_id

        all_nodes = self.non_terminated_nodes({})
        ip_func = self.internal_ip if use_internal_ip else self.external_ip
        resolved: dict[str, str] = {}
        for nid in all_nodes:
            node_ip = ip_func(nid)
            if node_ip:
                resolved[node_ip] = nid

        with self._lock:
            cache = self._internal_ip_cache if use_internal_ip else self._external_ip_cache
            # Only cache still-active nodes so concurrent terminate_node() calls are never
            # overwritten by a stale IP resolution snapshot.
            for ip, nid in resolved.items():
                if (
                    nid in self._nodes
                    and nid not in self._terminated_ids
                    and nid not in self._deferred_termination_ids
                ):
                    cache[ip] = nid
            found = cache.get(ip_address)
            known_ips = list(cache.keys())

        if found is None:
            kind = "Worker internal IPs" if use_internal_ip else "Worker external IP"
            raise ValueError(f"ip {ip_address} not found. {kind}: {known_ips}")
        return found

    def ssh_port(self, node_id: str) -> int | None:
        """Return the public SSH port for ``node_id`` (22 on standard VMs)."""
        node = self._get_cached_node(node_id)
        if node is None or node.get("ssh_port") is None:
            node = self._refresh_single_node(node_id)
        if node is None or node.get("ssh_port") is None:
            return None
        try:
            return int(node["ssh_port"])
        except (TypeError, ValueError):
            return None

    def is_port_mapped_node(self, node_id: str) -> bool:
        """Return True if ``node_id`` is port-mapped or tunnel-mode (fail-closed while booting)."""
        node = self._get_cached_node(node_id)
        if node is None or (
            str(node.get("status") or "") in _RUNNING_STATUSES
            and node.get("ssh_port") is None
            and "firewall" not in node
        ):
            node = self._refresh_single_node(node_id)
        if node is None:
            return False
        if str(node.get("status") or "") not in _RUNNING_STATUSES:
            return True
        return _is_port_mapped_instance(node)

    def get_command_runner(
        self,
        log_prefix: str,
        node_id: str,
        auth_config: dict[str, Any],
        cluster_name: str,
        process_runner: ModuleType,
        use_internal_ip: bool,
        docker_config: dict[str, Any] | None = None,
    ) -> CommandRunnerInterface:
        """Return a port-aware, Runcrate-ready SSHCommandRunner or DockerCommandRunner."""
        common_args: dict[str, Any] = {
            "log_prefix": log_prefix,
            "node_id": node_id,
            "provider": self,
            "auth_config": auth_config,
            "cluster_name": cluster_name,
            "process_runner": process_runner,
            "use_internal_ip": use_internal_ip,
        }
        if docker_config and docker_config.get("container_name", "") != "":
            return RuncrateDockerCommandRunner(docker_config, **common_args)
        return RuncrateSSHCommandRunner(**common_args)

    def _resolve_candidate_offers(self, node_config: dict[str, Any]) -> list[dict[str, Any]] | None:
        """Fetch and rank matching catalog offers once per ``create_node`` batch.

        Returns ``None`` when the launch should bypass catalog slug pinning (explicit
        ``instance_type_id`` or ``select_from_catalog: false``). Keeps catalog filtering
        active when ``eea_only: true`` so ``allow_port_mapped``, ``allow_minimum_billed``,
        and CPU/memory/storage constraints remain enforced alongside server-side EEA checks.
        """
        if node_config.get("instance_type_id"):
            return None
        gpu_type = node_config.get("gpu_type")
        if not gpu_type:
            raise NodeLaunchException(
                "invalid_config",
                "Runcrate node_config must specify either 'gpu_type' or 'instance_type_id'.",
                None,
            )
        select_from_catalog = bool(
            node_config.get(
                "select_from_catalog",
                self.provider_config.get("select_from_catalog", True),
            )
        )
        if not select_from_catalog:
            return None

        raw_gpu_count = node_config.get("gpu_count")
        gpu_count = (
            _validate_positive_int(raw_gpu_count, "gpu_count")
            if raw_gpu_count is not None
            else 1
        )
        region = node_config.get("region") or self.provider_config.get("region")
        include_community = bool(
            node_config.get(
                "include_community",
                self.provider_config.get("include_community", False),
            )
        )
        include_spot = bool(
            node_config.get("include_spot", self.provider_config.get("include_spot", False))
        )
        max_hourly_rate = node_config.get(
            "max_hourly_rate", self.provider_config.get("max_hourly_rate")
        )

        offers = self._client.list_instance_types(
            gpu_type=str(gpu_type),
            gpu_count=int(gpu_count) if gpu_count is not None else None,
            region=str(region) if region else None,
            include_community=include_community,
            include_spot=include_spot,
        )
        matches = self._match_offers_from_catalog(
            offers,
            self.provider_config,
            node_config,
            trust_server_region=region is not None,
            trust_server_gpu=True,
        )
        if not matches:
            raise NodeLaunchException(
                "no_capacity",
                (
                    f"No matching Runcrate offer available for gpu_type={gpu_type!r}, "
                    f"gpu_count={gpu_count!r}, region={region!r}"
                    + (
                        f", max_hourly_rate={max_hourly_rate}"
                        if max_hourly_rate is not None
                        else ""
                    )
                ),
                None,
            )
        return matches

    def _build_create_payload(
        self,
        node_config: dict[str, Any],
        tags: dict[str, str],
        *,
        selected_offer: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Translate Ray ``node_config`` + ``tags`` into a ``POST /api/v1/instances`` body."""
        node_kind = tags.get(TAG_RAY_NODE_KIND, NODE_KIND_WORKER)
        user_node_type = tags.get(TAG_RAY_USER_NODE_TYPE)
        launch_hash = tags.get(TAG_RAY_LAUNCH_CONFIG)

        instance_name = build_instance_name(
            self.cluster_name,
            node_kind=node_kind,
            user_node_type=user_node_type,
            launch_config_hash=launch_hash,
        )

        body: dict[str, Any] = {"name": instance_name}

        instance_type_id = node_config.get("instance_type_id")
        gpu_type = node_config.get("gpu_type")
        gpu_count = node_config.get("gpu_count")
        region = node_config.get("region") or self.provider_config.get("region")
        include_community = bool(
            node_config.get(
                "include_community",
                self.provider_config.get("include_community", False),
            )
        )
        include_spot = bool(
            node_config.get("include_spot", self.provider_config.get("include_spot", False))
        )
        eea_only = bool(node_config.get("eea_only", self.provider_config.get("eea_only", False)))
        max_hourly_rate_raw = node_config.get(
            "max_hourly_rate", self.provider_config.get("max_hourly_rate")
        )
        expected_hourly_rate_raw = node_config.get("expected_hourly_rate")
        max_hourly_rate: float | None = None
        expected_hourly_rate: float | None = None

        if max_hourly_rate_raw is not None:
            try:
                max_hourly_rate = _validate_positive_rate(max_hourly_rate_raw, "max_hourly_rate")
            except ValueError as exc:
                raise NodeLaunchException("invalid_config", str(exc), sys.exc_info()) from exc
        if expected_hourly_rate_raw is not None:
            try:
                expected_hourly_rate = _validate_positive_rate(
                    expected_hourly_rate_raw, "expected_hourly_rate"
                )
            except ValueError as exc:
                raise NodeLaunchException("invalid_config", str(exc), sys.exc_info()) from exc
        if (
            max_hourly_rate is not None
            and expected_hourly_rate is not None
            and expected_hourly_rate > max_hourly_rate
        ):
            raise NodeLaunchException(
                "invalid_config",
                (
                    f"expected_hourly_rate ({expected_hourly_rate}) exceeds "
                    f"max_hourly_rate ({max_hourly_rate})."
                ),
                None,
            )

        if instance_type_id:
            body["instance_type_id"] = str(instance_type_id)
        elif selected_offer is not None:
            body["instance_type_id"] = str(selected_offer["id"])
            if expected_hourly_rate is None and selected_offer.get("hourly_rate") is not None:
                expected_hourly_rate = float(selected_offer["hourly_rate"])
        elif gpu_type:
            body["gpu_type"] = str(gpu_type)
            if gpu_count is not None:
                try:
                    body["gpu_count"] = _validate_positive_int(gpu_count, "gpu_count")
                except ValueError as exc:
                    raise NodeLaunchException("invalid_config", str(exc), sys.exc_info()) from exc
            if region:
                body["region"] = str(region)
        else:
            raise NodeLaunchException(
                "invalid_config",
                "Runcrate node_config must specify either 'gpu_type' or 'instance_type_id'.",
                None,
            )

        # Enforce max_hourly_rate on EVERY launch path (including eea_only,
        # select_from_catalog=False, and explicit instance_type_id) at exact micro-dollar
        # precision so offers priced at max_hourly_rate succeed while higher rates fail 409.
        if max_hourly_rate is not None:
            cap_expected = _cap_expected_hourly_rate(float(max_hourly_rate))
            if cap_expected <= 0:
                raise NodeLaunchException(
                    "invalid_config",
                    f"max_hourly_rate ({max_hourly_rate}) is too small.",
                    None,
                )
            if expected_hourly_rate is None or float(expected_hourly_rate) > cap_expected:
                expected_hourly_rate = cap_expected

        for field_name in ("cpu_cores", "memory", "storage"):
            raw_val = node_config.get(field_name)
            if raw_val is not None:
                try:
                    _validate_positive_int(raw_val, field_name)
                except ValueError as exc:
                    raise NodeLaunchException("invalid_config", str(exc), sys.exc_info()) from exc
        for field_name in ("cpu_cores", "memory"):
            if node_config.get(field_name) is not None and "instance_type_id" not in body:
                body[field_name] = int(node_config[field_name])
        # Always forward storage when specified (supports resizable VM root disks).
        if node_config.get("storage") is not None:
            body["storage"] = int(node_config["storage"])

        ssh_key_id = node_config.get("ssh_key_id") or self.provider_config.get("ssh_key_id")
        if ssh_key_id:
            body["ssh_key_id"] = str(ssh_key_id)

        if node_config.get("template"):
            body["template"] = str(node_config["template"])
        if node_config.get("storage_id"):
            body["storage_id"] = str(node_config["storage_id"])
        raw_startup = node_config.get("startup_commands")
        if raw_startup is not None:
            if not isinstance(raw_startup, list) or not all(
                isinstance(c, str) for c in raw_startup
            ):
                raise NodeLaunchException(
                    "invalid_config",
                    "startup_commands must be a list of shell command strings.",
                    None,
                )
            if raw_startup:
                body["startup_commands"] = list(raw_startup)
        if node_config.get("launch_script"):
            body["launch_script"] = str(node_config["launch_script"])
        for limit_field in ("max_runtime_minutes", "idle_shutdown_minutes"):
            raw_limit = node_config.get(limit_field)
            if raw_limit is not None:
                try:
                    body[limit_field] = _validate_positive_int(raw_limit, limit_field)
                except ValueError as exc:
                    raise NodeLaunchException("invalid_config", str(exc), sys.exc_info()) from exc
        if node_config.get("auto_stop_action"):
            body["auto_stop_action"] = str(node_config["auto_stop_action"])

        if include_community:
            body["include_community"] = True
        if include_spot:
            body["include_spot"] = True
        if eea_only:
            body["eea_only"] = True
        if expected_hourly_rate is not None:
            body["expected_hourly_rate"] = float(expected_hourly_rate)

        env_vars = _normalize_env_vars(node_config.get("env_vars"))
        # Deliver the Runcrate API key strictly to the HEAD node via Runcrate's encrypted
        # launch environment under a non-RUNCRATE_ key name (Runcrate reserves RUNCRATE_*).
        # Workers never receive this variable, and ~/ray_bootstrap_config.yaml never holds it.
        if (
            node_kind == NODE_KIND_HEAD
            and bool(self.provider_config.get("sync_api_key", True))
            and not any(item["key"] == HEAD_ENV_API_KEY_NAME for item in env_vars)
        ):
            env_vars.append({"key": HEAD_ENV_API_KEY_NAME, "value": self._client.get_api_key()})
        if env_vars:
            body["env_vars"] = env_vars

        return body

    def _launch_single_instance(
        self,
        node_config: dict[str, Any],
        full_base_tags: dict[str, str],
        candidates: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Launch one instance, falling over to subsequent catalog offers on stale/full slugs.

        Fast pre-rent policy refusals (e.g., EEA volume incompatibility or slow volume NIC)
        do not consume the capacity failover budget so compatible offers further down the
        catalog are still reached.
        """
        if candidates is None:
            payload = self._build_create_payload(node_config, full_base_tags)
            return self._client.create_instance(payload)

        last_exc: RuncrateAPIError | None = None
        capacity_attempts = 0
        for offer in candidates[:_MAX_POLICY_SKIP_ATTEMPTS]:
            payload = self._build_create_payload(node_config, full_base_tags, selected_offer=offer)
            try:
                return self._client.create_instance(payload)
            except RuncrateAPIError as exc:
                last_exc = exc
                if _is_policy_ineligible_offer_error(exc):
                    logger.warning(
                        "RuncrateNodeProvider: offer %s ineligible (%s); trying next candidate.",
                        offer.get("id"),
                        exc.message,
                    )
                    continue
                if _is_retryable_catalog_launch_error(exc):
                    capacity_attempts += 1
                    logger.warning(
                        "RuncrateNodeProvider: offer %s unavailable (%s); trying next candidate.",
                        offer.get("id"),
                        exc.message,
                    )
                    if capacity_attempts >= _MAX_OFFER_FALLBACK_ATTEMPTS:
                        break
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def create_node(
        self,
        node_config: dict[str, Any],
        tags: dict[str, str],
        count: int,
    ) -> dict[str, Any] | None:
        """Create ``count`` Runcrate instances for the Ray cluster."""
        if count <= 0:
            return {}

        full_base_tags = {TAG_RAY_CLUSTER_NAME: self.cluster_name, **tags}
        try:
            candidates = self._resolve_candidate_offers(node_config)
        except NodeLaunchException:
            raise
        except RuncrateAPIError as exc:
            raise _map_launch_error(exc) from exc
        except ValueError as exc:
            raise NodeLaunchException("invalid_config", str(exc), sys.exc_info()) from exc

        created: dict[str, dict[str, Any]] = {}
        first_error: Exception | None = None

        def _record(instance: dict[str, Any]) -> None:
            node_id = str(instance["id"])
            with self._lock:
                self._nodes[node_id] = instance
                self._created_at[node_id] = time.monotonic()
                self._terminated_ids.discard(node_id)
                self._deferred_termination_ids.discard(node_id)
                self._tag_store.update(node_id, full_base_tags)
            created[node_id] = instance
            logger.info(
                "RuncrateNodeProvider: launched instance %s (%s, %sx %s)",
                node_id,
                instance.get("name"),
                instance.get("gpu_count"),
                instance.get("gpu_type"),
            )

        try:
            if count == 1:
                try:
                    _record(self._launch_single_instance(node_config, full_base_tags, candidates))
                except NodeLaunchException as exc:
                    first_error = exc
                except RuncrateAPIError as exc:
                    first_error = _map_launch_error(exc)
                except ValueError as exc:
                    first_error = NodeLaunchException("invalid_config", str(exc), sys.exc_info())
            else:

                def _launch_worker() -> dict[str, Any]:
                    try:
                        return self._launch_single_instance(node_config, full_base_tags, candidates)
                    finally:
                        self._client.close_thread_session()

                workers = min(_MAX_LAUNCH_WORKERS, count)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_launch_worker) for _ in range(count)]
                    for fut in as_completed(futures):
                        try:
                            _record(fut.result())
                        except NodeLaunchException as exc:
                            first_error = first_error or exc
                        except RuncrateAPIError as exc:
                            first_error = first_error or _map_launch_error(exc)
                        except ValueError as exc:
                            first_error = first_error or NodeLaunchException(
                                "invalid_config", str(exc), sys.exc_info()
                            )
        finally:
            if created:
                self._maybe_sync_firewall()

        # Raise on any launch failure (after recording all created nodes and syncing
        # firewall) so Ray V2 Reconciler binds the created nodes and immediately retries
        # the exact unbound shortfall instead of waiting 10 minutes for request_status_timeout.
        if first_error is not None:
            if created:
                logger.warning(
                    "RuncrateNodeProvider: launched %d/%d requested node(s); remaining failed: %s",
                    len(created),
                    count,
                    first_error,
                )
            raise first_error
        return created

    def set_node_tags(self, node_id: str, tags: dict[str, str]) -> None:
        """Persist updated Ray tags for ``node_id``."""
        with self._lock:
            self._tag_store.update(node_id, tags)

    def terminate_node(self, node_id: str) -> dict[str, Any] | None:
        """Terminate a single Runcrate instance (handles 204, 202 PAID_WINDOW, and 404)."""
        status_code, body = self._client.delete_instance(node_id)
        if status_code == 202 and body is not None:
            logger.warning(
                "RuncrateNodeProvider: instance %s is inside its minimum paid window "
                "and will terminate automatically at %s (%s).",
                node_id,
                body.get("ends_at"),
                body.get("message") or body.get("code"),
            )
            with self._lock:
                self._deferred_termination_ids.add(node_id)
                self._evict_node_locked(node_id)
                self._tag_store.mark_deferred_termination(node_id, str(body.get("ends_at") or ""))
        else:
            with self._lock:
                self._evict_node_locked(node_id)
                self._tag_store.remove(node_id)
        self._maybe_sync_firewall(force=True)
        return {node_id: body} if body is not None else None

    def terminate_nodes(self, node_ids: list[str]) -> dict[str, Any] | None:
        """Terminate multiple Runcrate instances concurrently and sync firewall once."""
        if not node_ids:
            return {}
        if len(node_ids) == 1:
            return self.terminate_node(node_ids[0])

        results: dict[str, Any] = {}
        errors: list[tuple[str, Exception]] = []

        def _delete_one(nid: str) -> tuple[str, int, dict[str, Any] | None]:
            try:
                code, body = self._client.delete_instance(nid)
                return nid, code, body
            finally:
                self._client.close_thread_session()

        workers = min(_MAX_TERMINATE_WORKERS, len(node_ids))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_delete_one, nid): nid for nid in node_ids}
            for fut in as_completed(futures):
                nid = futures[fut]
                try:
                    _, code, body = fut.result()
                except Exception as exc:
                    errors.append((nid, exc))
                    continue
                if code == 202 and body is not None:
                    logger.warning(
                        "RuncrateNodeProvider: instance %s is inside its minimum paid window "
                        "and will terminate automatically at %s.",
                        nid,
                        body.get("ends_at"),
                    )
                    results[nid] = body
                    with self._lock:
                        self._deferred_termination_ids.add(nid)
                        self._evict_node_locked(nid)
                        self._tag_store.mark_deferred_termination(
                            nid, str(body.get("ends_at") or "")
                        )
                else:
                    with self._lock:
                        self._evict_node_locked(nid)
                        self._tag_store.remove(nid)

        self._maybe_sync_firewall(force=True)

        if errors:
            summary = ", ".join(f"{nid}: {exc}" for nid, exc in errors)
            raise RuncrateAPIError(f"Failed to terminate some Runcrate nodes: {summary}")
        return results
