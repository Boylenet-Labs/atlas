"""Read-only Tier 0 local host manifest collector for Boylenet Atlas."""

from __future__ import annotations

import platform
import re
import socket
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from atlas.probes.accelerators import probe_local_accelerators_passive
from atlas.probes.cpu_numa import probe_local_cpu_numa
from atlas.probes.fabric_links import probe_local_fabric_passive
from atlas.probes.sanitizer import (
    SanitizeContext,
    hash_identifier,
    sanitize_bios_version,
    sanitize_manifest,
    scan_manifest_opsec,
)
from atlas.schema import SCHEMA_VERSION, stamp_node_fingerprints, validate_manifest


def _read_os_info() -> dict[str, Any]:
    distro = "Linux"
    os_release = Path("/etc/os-release")
    if os_release.is_file():
        try:
            content = os_release.read_text(encoding="utf-8")
            match = re.search(r'^PRETTY_NAME="?([^"\n]+)"?$', content, re.MULTILINE)
            if match:
                distro = match.group(1).strip()
        except OSError:
            pass

    bios_raw = "UNKNOWN"
    bios_path = Path("/sys/class/dmi/id/bios_version")
    if bios_path.is_file():
        try:
            bios_raw = bios_path.read_text(encoding="utf-8").strip() or "UNKNOWN"
        except OSError:
            bios_raw = "UNKNOWN"

    libc_name, libc_ver = platform.libc_ver()
    glibc_version = libc_ver if libc_name.lower() == "glibc" and libc_ver else None

    return {
        "family": "LINUX",
        "distro": distro[:128],
        "kernel_version": platform.release()[:64],
        "bios_or_uefi_version": sanitize_bios_version(bios_raw),
        "glibc_version": glibc_version[:32] if glibc_version else None,
    }


def _platform_sku(cpu: dict[str, Any]) -> str:
    virt = cpu.get("virtualization") or {}
    if virt.get("hypervisor_detected"):
        hv = str(virt.get("hypervisor_vendor") or "Hypervisor")
        return (
            f"Virtualized Guest ({hv}, {cpu['sockets']}S, {cpu['total_logical_processors']} vCPU)"[
                :128
            ]
        )
    return f"Bare-Metal Host ({cpu['sockets']}S, {cpu['total_logical_processors']} LP)"[:128]


def probe_local_node(
    *,
    sanitize: bool = True,
    salt: str = "atlas-v1",
) -> dict[str, Any]:
    """Build a schema-validated Tier 0 PASSIVE_INVENTORY NodeManifest for the local host.

    Strictly read-only: zero GPU initialization, zero network traffic, zero remote SSH.
    """
    raw_host = socket.gethostname() or "local-host"
    cpu_result = probe_local_cpu_numa()
    pcie_devs, nics = probe_local_fabric_passive(salt=salt)
    accels, accel_pcie, accel_errata, accel_status = probe_local_accelerators_passive()
    pcie_devs.extend(accel_pcie)

    errata: list[dict[str, Any]] = []
    seen_errata: set[str] = set()
    for err in (*cpu_result.errata, *accel_errata):
        eid = str(err.get("erratum_id", ""))
        if eid not in seen_errata:
            seen_errata.add(eid)
            errata.append(err)

    os_info = _read_os_info()
    node_id = (
        hash_identifier(raw_host, prefix="node", salt=salt)
        if sanitize
        else re.sub(r"[^a-zA-Z0-9._-]", "-", raw_host)[:64]
    )

    accel_note = ", ".join(f"{k}={v}" for k, v in sorted(accel_status.items()))
    captured = datetime.now(UTC).isoformat().replace("+00:00", "Z")

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "manifest_type": "node",
        "opsec_profile": "PUBLIC_SANITIZED" if sanitize else "LOCAL_RAW",
        "provenance": "LIVE_PROBE",
        "probe_tier": "PASSIVE_INVENTORY",
        "captured_at_utc": captured,
        "node_id": node_id,
        "platform_sku": _platform_sku(cpu_result.cpu),
        "os": os_info,
        "cpu": cpu_result.cpu,
        "pcie_devices": pcie_devs,
        "intra_node_p2p_links": [],
        "accelerators": accels,
        "network_interfaces": nics,
        "driver_errata": errata,
        "empirical_roofline": None,
        "fingerprints": {
            "hardware_fp": "0" * 64,
            "firmware_fp": "0" * 64,
            "software_fp": "0" * 64,
            "topology_fp": "0" * 64,
            "roofline_fp": None,
        },
        "notes": f"Tier 0 passive read-only probe; accelerator checks: {accel_note}."[:1024],
    }

    if sanitize:
        ctx = SanitizeContext.from_local_host(salt=salt)
        manifest = sanitize_manifest(manifest, context=ctx, force_hash_node_ids=True)
        leaks = scan_manifest_opsec(manifest, context=ctx)
        if leaks:
            summary = "; ".join(f"{f.rule}@{f.path}" for f in leaks[:5])
            raise RuntimeError(f"OPSEC sanitizer fail-closed: residual leak(s) detected: {summary}")
    else:
        manifest = stamp_node_fingerprints(manifest)

    report = validate_manifest(manifest, semantic_checks=True)
    if not report.valid:
        joined = "; ".join(report.errors[:5])
        raise RuntimeError(f"Local probe manifest failed validation: {joined}")
    return manifest
