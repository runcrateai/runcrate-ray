"""Thread-safe and process-safe local tag store for mutable Ray node tags.

While immutable metadata (cluster membership, node kind, user node type, and
launch config hash) is encoded directly into each Runcrate instance's name,
Ray's autoscaler also updates mutable tags such as ``ray-node-status``,
``ray-runtime-config``, ``ray-file-mounts-contents``, and ``ray-launch-request``
during node setup. This store persists those tags (plus deferred paid-window
termination markers and per-node update timestamps for cross-process prune
safety) per cluster under ``~/.runcrate/ray-tags/`` using advisory file locks
and atomic replacement.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

_DEFERRED_KEY = "__deferred_terminations__"
_UPDATED_AT_KEY = "__updated_at__"
_INTERNAL_KEYS = frozenset({_DEFERRED_KEY, _UPDATED_AT_KEY})


class TagStore:
    """Persistent JSON map of ``node_id -> {tag_key: tag_value}``."""

    def __init__(self, path: str) -> None:
        self._path = os.path.abspath(os.path.expanduser(path))
        self._lock_path = f"{self._path}.lock"
        # Non-reentrant Lock matches non-reentrant per-open-fd fcntl.flock semantics.
        self._thread_lock = threading.Lock()

    @property
    def path(self) -> str:
        return self._path

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._thread_lock:
            parent = os.path.dirname(self._path)
            if parent:
                os.makedirs(parent, mode=0o700, exist_ok=True)
            if fcntl is None:
                yield
                return
            fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _read_unlocked(self) -> dict[str, dict[str, str]]:
        if not os.path.exists(self._path):
            return {}
        try:
            with open(self._path, encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError):
            return {}
        if not isinstance(raw, dict):
            return {}
        cleaned: dict[str, dict[str, str]] = {}
        for node_id, tags in raw.items():
            if isinstance(node_id, str) and isinstance(tags, dict):
                cleaned[node_id] = {str(k): str(v) for k, v in tags.items() if v is not None}
        return cleaned

    def _write_unlocked(self, data: dict[str, dict[str, str]]) -> None:
        parent = os.path.dirname(self._path)
        if parent:
            os.makedirs(parent, mode=0o700, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".ray-tags-", dir=parent or ".")
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self._path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def get(self, node_id: str) -> dict[str, str]:
        """Return a copy of stored tags for ``node_id``."""
        if node_id in _INTERNAL_KEYS:
            return {}
        with self._locked():
            return dict(self._read_unlocked().get(node_id, {}))

    def get_all(self) -> dict[str, dict[str, str]]:
        """Return a shallow copy of all stored node tag dicts."""
        with self._locked():
            return {
                nid: dict(tags)
                for nid, tags in self._read_unlocked().items()
                if nid not in _INTERNAL_KEYS
            }

    def update(self, node_id: str, tags: dict[str, str]) -> dict[str, str]:
        """Merge ``tags`` into ``node_id`` and return the updated dict."""
        if node_id in _INTERNAL_KEYS:
            return {}
        with self._locked():
            data = self._read_unlocked()
            current = data.get(node_id, {})
            for k, v in tags.items():
                if v is not None:
                    current[str(k)] = str(v)
            data[node_id] = current
            updated_at = data.setdefault(_UPDATED_AT_KEY, {})
            updated_at[node_id] = f"{time.time():.6f}"
            self._write_unlocked(data)
            return dict(current)

    def remove(self, node_id: str) -> None:
        """Delete stored tags for ``node_id`` if present."""
        if node_id in _INTERNAL_KEYS:
            return
        with self._locked():
            data = self._read_unlocked()
            changed = False
            if node_id in data:
                del data[node_id]
                changed = True
            updated_at = data.get(_UPDATED_AT_KEY)
            if isinstance(updated_at, dict) and node_id in updated_at:
                del updated_at[node_id]
                if not updated_at:
                    data.pop(_UPDATED_AT_KEY, None)
                changed = True
            if changed:
                self._write_unlocked(data)

    def mark_deferred_termination(self, node_id: str, ends_at: str = "") -> None:
        """Persist a 202 PAID_WINDOW deferred-termination marker so ``ray down`` converges."""
        with self._locked():
            data = self._read_unlocked()
            deferred = data.get(_DEFERRED_KEY, {})
            deferred[node_id] = ends_at or "1"
            data[_DEFERRED_KEY] = deferred
            data.pop(node_id, None)
            updated_at = data.get(_UPDATED_AT_KEY)
            if isinstance(updated_at, dict):
                updated_at.pop(node_id, None)
                if not updated_at:
                    data.pop(_UPDATED_AT_KEY, None)
            self._write_unlocked(data)

    def get_deferred_terminations(self) -> set[str]:
        """Return node IDs previously deferred with HTTP 202 PAID_WINDOW."""
        with self._locked():
            return set(self._read_unlocked().get(_DEFERRED_KEY, {}).keys())

    def prune(
        self,
        active_node_ids: set[str] | None,
        *,
        live_api_ids: set[str] | None = None,
        snapshot_epoch: float | None = None,
    ) -> None:
        """Drop stored tag entries whose node IDs are no longer active."""
        self.prune_and_get_all(
            active_node_ids,
            live_api_ids=live_api_ids,
            snapshot_epoch=snapshot_epoch,
        )

    def prune_and_get_all(
        self,
        active_node_ids: set[str] | None,
        *,
        live_api_ids: set[str] | None = None,
        snapshot_epoch: float | None = None,
    ) -> dict[str, dict[str, str]]:
        """Atomically prune stale entries and return all remaining node tags in one lock pass.

        When ``snapshot_epoch`` (wall-clock ``time.time()`` recorded before the API
        list began) is provided, any entry written by another local process at or
        after ``snapshot_epoch`` is preserved so cross-process creates cannot be
        clobbered by a stale snapshot.
        """
        with self._locked():
            data = self._read_unlocked()
            if active_node_ids is None:
                return {nid: dict(tags) for nid, tags in data.items() if nid not in _INTERNAL_KEYS}
            updated_at_map = data.get(_UPDATED_AT_KEY, {})
            changed = False
            pruned: dict[str, dict[str, str]] = {}
            kept_updated_at: dict[str, str] = {}

            for nid, tags in data.items():
                if nid == _UPDATED_AT_KEY:
                    continue
                if nid == _DEFERRED_KEY:
                    if live_api_ids is not None:
                        kept = {k: v for k, v in tags.items() if k in live_api_ids}
                        if kept:
                            pruned[_DEFERRED_KEY] = kept
                        if len(kept) != len(tags):
                            changed = True
                    elif tags:
                        pruned[_DEFERRED_KEY] = tags
                    continue

                keep = nid in active_node_ids
                if not keep and snapshot_epoch is not None:
                    raw_ts = updated_at_map.get(nid)
                    if raw_ts is not None:
                        try:
                            if float(raw_ts) >= snapshot_epoch:
                                keep = True
                        except ValueError:
                            pass
                if keep:
                    pruned[nid] = tags
                    if nid in updated_at_map:
                        kept_updated_at[nid] = updated_at_map[nid]
                else:
                    changed = True

            if kept_updated_at:
                pruned[_UPDATED_AT_KEY] = kept_updated_at
            if len(kept_updated_at) != len(updated_at_map):
                changed = True

            if changed:
                self._write_unlocked(pruned)

            return {nid: dict(tags) for nid, tags in pruned.items() if nid not in _INTERNAL_KEYS}
