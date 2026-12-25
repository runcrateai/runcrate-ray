"""Deterministic, collision-free Runcrate instance naming for Ray clusters.

Runcrate's ``/api/v1/instances`` API identifies instances by ``id`` and ``name``
without a mutable server-side tag dictionary. Encoding the cluster hash, node
kind (``head``/``worker``), exact Ray user node type, and Ray launch-config hash
into each instance's ``name`` lets any Ray process (the laptop running
``ray up``/``ray down`` or the head-node autoscaler) discover cluster membership
and immutable node metadata strictly from the live API without cross-cluster
prefix collisions.
"""

from __future__ import annotations

import base64
import hashlib
import re
import secrets
from dataclasses import dataclass

_SLUG_RE = re.compile(r"[^a-z0-9]+")
# Ray 2.x hash_launch_conf() produces a 52-char lowercase base32hex SHA-256 digest
# ([0-9a-v]{52}); older Ray versions produced a 40-char SHA-1 hex digest ([0-9a-f]{40}).
_LAUNCH_HASH_RE = re.compile(r"^(?:[0-9a-v]{52}|[0-9a-f]{40})$")
_NODE_NAME_RE = re.compile(
    r"^ray-(?P<cluster_slug>[a-z0-9-]{1,24})-(?P<cluster_hash>[0-9a-f]{8})"
    r"-(?P<kind>[hw])-(?P<type_enc>[a-z0-9]+)"
    r"-(?P<launch_hash>[0-9a-v]{52}|[0-9a-f]{40}|none)-(?P<nonce>[0-9a-f]{6})$"
)
_MAX_INLINE_NODE_TYPE_BYTES = 48


def cluster_hash(cluster_name: str) -> str:
    """Return an 8-character lowercase hex digest identifying ``cluster_name``."""
    return hashlib.sha256(cluster_name.encode("utf-8")).hexdigest()[:8]


def cluster_slug(cluster_name: str, max_len: int = 16) -> str:
    """Return a short DNS-safe lowercase slug for human readability in instance names."""
    slug = _SLUG_RE.sub("-", cluster_name.lower()).strip("-")
    if not slug:
        return "cluster"
    return slug[:max_len].rstrip("-") or "cluster"


def cluster_search_prefix(cluster_name: str) -> str:
    """Return the Runcrate ``GET /instances?search=`` prefix for a cluster."""
    return f"ray-{cluster_slug(cluster_name)}-{cluster_hash(cluster_name)}-"


def encode_node_type(node_type: str | None) -> str:
    """Encode a Ray ``ray-user-node-type`` into lowercase alphanumeric tokens.

    Names up to 48 UTF-8 bytes are encoded losslessly with RFC 4648 base32
    (lowercase, unpadded) prefixed with ``b``. Longer names fall back to a
    12-hex-character SHA-256 prefix ``h<digest>`` so instance names stay compact.
    """
    if not node_type:
        return "n"
    raw = node_type.encode("utf-8")
    if len(raw) <= _MAX_INLINE_NODE_TYPE_BYTES:
        encoded = base64.b32encode(raw).decode("ascii").rstrip("=").lower()
        return f"b{encoded}"
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"h{digest}"


def decode_node_type(
    encoded: str,
    known_node_types: dict[str, str] | None = None,
) -> str | None:
    """Decode an encoded node type token back to the original Ray node type string."""
    if not encoded or encoded == "n":
        return None
    if encoded.startswith("b"):
        payload = encoded[1:].upper()
        padding = (-len(payload)) % 8
        try:
            return base64.b32decode(payload + ("=" * padding), casefold=True).decode("utf-8")
        except Exception:
            return None
    if encoded.startswith("h") and known_node_types:
        return known_node_types.get(encoded)
    return None


@dataclass(frozen=True)
class ParsedNodeName:
    """Immutable Ray metadata decoded from a Runcrate instance name."""

    cluster_slug: str
    cluster_hash: str
    node_kind: str  # "head" or "worker"
    user_node_type: str | None
    launch_config_hash: str | None
    nonce: str


def build_instance_name(
    cluster_name: str,
    node_kind: str,
    user_node_type: str | None = None,
    launch_config_hash: str | None = None,
    nonce: str | None = None,
) -> str:
    """Build a Runcrate instance name carrying Ray cluster and launch metadata."""
    kind_code = "h" if node_kind == "head" else "w"
    type_enc = encode_node_type(user_node_type)
    lh = (launch_config_hash or "").lower()
    lh_token = lh if _LAUNCH_HASH_RE.match(lh) else "none"
    suffix = nonce if nonce and re.match(r"^[0-9a-f]{6}$", nonce) else secrets.token_hex(3)
    return (
        f"ray-{cluster_slug(cluster_name)}-{cluster_hash(cluster_name)}"
        f"-{kind_code}-{type_enc}-{lh_token}-{suffix}"
    )


def parse_instance_name(
    name: str,
    expected_cluster_name: str | None = None,
    known_node_types: dict[str, str] | None = None,
) -> ParsedNodeName | None:
    """Parse a Runcrate instance name and optionally verify it matches a cluster."""
    if not name:
        return None
    match = _NODE_NAME_RE.match(name)
    if match is None:
        return None
    ch = match.group("cluster_hash")
    if expected_cluster_name is not None and ch != cluster_hash(expected_cluster_name):
        return None
    kind = "head" if match.group("kind") == "h" else "worker"
    user_node_type = decode_node_type(match.group("type_enc"), known_node_types=known_node_types)
    lh_raw = match.group("launch_hash")
    launch_hash = None if lh_raw == "none" else lh_raw
    return ParsedNodeName(
        cluster_slug=match.group("cluster_slug"),
        cluster_hash=ch,
        node_kind=kind,
        user_node_type=user_node_type,
        launch_config_hash=launch_hash,
        nonce=match.group("nonce"),
    )


def known_node_type_map(node_types: list[str] | None) -> dict[str, str]:
    """Build a lookup table mapping hashed type tokens to full node type names."""
    mapping: dict[str, str] = {}
    for nt in node_types or []:
        token = encode_node_type(nt)
        if token.startswith("h"):
            mapping[token] = nt
    return mapping
