"""Optional Boylenet Ecosystem v1 capability manifest provider.

Pure Python standard library implementation with zero runtime dependency on
``boylenet-ecosystem`` or any sibling repository. Calling ``get_capability()``
performs zero I/O, zero subprocess execution, and zero host/network inspection.
"""

from __future__ import annotations

from typing import Any, Final

from atlas import __version__

CAPABILITY_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.capability.v1"
ENTRY_POINT_GROUP: Final[str] = "boylenet.ecosystem.v1"
PROJECT_ID: Final[str] = "boylenet-atlas"
SOURCE_SCHEMA: Final[str] = "atlas.v1"

_CAPABILITY_NOTES: Final[str] = (
    "Hardware topology and capability manifests (atlas.v1). "
    "validate, diff, export-nfd, and parsers run as offline_analysis with zero "
    "subprocesses or network egress (validate reads local hostname/user in memory "
    "only for OPSEC leak checks unless --skip-opsec). "
    "Live 'atlas probe --local' is read-only with zero hardware mutation, "
    "but runs local subprocesses (lscpu -J, rdma link show) and reads local "
    "hostname for hashed node_id and in-memory redaction."
)


def get_capability() -> dict[str, Any]:
    """Return a fresh ``boylenet.ecosystem.capability.v1`` manifest for Boylenet Atlas."""
    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "project_id": PROJECT_ID,
        "version": __version__,
        "role": "topology",
        "execution_mode": "offline_analysis",
        "side_effects": {
            "network_egress": False,
            "live_hardware_mutation": False,
            "subprocess_execution": True,
        },
        "consumes_schemas": [SOURCE_SCHEMA],
        "produces_schemas": [SOURCE_SCHEMA],
        "power_meter_sources": [],
        "legacy_adapted": False,
        "source_schema": SOURCE_SCHEMA,
        "notes": _CAPABILITY_NOTES,
    }


__all__ = [
    "CAPABILITY_SCHEMA_VERSION",
    "ENTRY_POINT_GROUP",
    "PROJECT_ID",
    "SOURCE_SCHEMA",
    "get_capability",
]
