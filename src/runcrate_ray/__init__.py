"""Ray autoscaler external NodeProvider for Runcrate GPU cloud."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from runcrate_ray._version import __version__
from runcrate_ray.client import RuncrateAPIError, RuncrateClient

if TYPE_CHECKING:
    from runcrate_ray.node_provider import RuncrateNodeProvider

__all__ = [
    "RuncrateAPIError",
    "RuncrateClient",
    "RuncrateNodeProvider",
    "__version__",
]


def __getattr__(name: str) -> Any:
    if name == "RuncrateNodeProvider":
        from runcrate_ray.node_provider import RuncrateNodeProvider

        return RuncrateNodeProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
