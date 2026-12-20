"""Optional Kubernetes NFD label and DRA ResourceSlice preview exporter."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

_LABEL_PREFIX: Final[str] = "atlas.boylenet-labs.example"
_SAFE_VAL_RE: Final[re.Pattern[str]] = re.compile(r"[^a-zA-Z0-9._-]")


def _label_val(raw: object) -> str:
    if isinstance(raw, bool):
        return "true" if raw else "false"
    cleaned = _SAFE_VAL_RE.sub("-", str(raw).strip()).strip("-._")
    cleaned = cleaned[:63].rstrip("-._")
    return cleaned if cleaned else "unknown"


def export_node_nfd(node: Mapping[str, Any]) -> dict[str, Any]:
    """Generate Kubernetes NFD labels and a DRA ResourceSlice preview for a NodeManifest."""
    cpu = node.get("cpu") or {}
    virt = cpu.get("virtualization") or {}
    recon = cpu.get("core_id_reconciliation") or {}
    fps = node.get("fingerprints") or {}

    labels: dict[str, str] = {
        f"{_LABEL_PREFIX}/schema-version": _label_val(node.get("schema_version", "atlas.v1")),
        f"{_LABEL_PREFIX}/node-id": _label_val(node.get("node_id", "unknown")),
        f"{_LABEL_PREFIX}/hardware-fp-short": _label_val(str(fps.get("hardware_fp", ""))[:12]),
        f"{_LABEL_PREFIX}/cpu.vendor": _label_val(cpu.get("vendor", "OTHER")),
        f"{_LABEL_PREFIX}/cpu.arch": _label_val(cpu.get("architecture", "x86_64")),
        f"{_LABEL_PREFIX}/cpu.hybrid": _label_val(bool(cpu.get("is_hybrid", False))),
        f"{_LABEL_PREFIX}/cpu.physical-cores": _label_val(recon.get("canonical_physical_cores", 0)),
        f"{_LABEL_PREFIX}/cpu.logical-processors": _label_val(
            cpu.get("total_logical_processors", 0)
        ),
        f"{_LABEL_PREFIX}/cpu.core-id-discrepancy": _label_val(
            recon.get("discrepancy_cause", "NONE")
        ),
        f"{_LABEL_PREFIX}/cpu.feature-mask-status": _label_val(
            virt.get("cpu_feature_mask_status", "UNKNOWN")
        ),
        f"{_LABEL_PREFIX}/cpu.vpmu-status": _label_val(
            (virt.get("vpmu_probe") or {}).get("status", "COULD_NOT_LOOK")
        ),
        f"{_LABEL_PREFIX}/numa.nodes": _label_val(len(cpu.get("numa_nodes") or [])),
    }

    for feat in virt.get("masked_features") or []:
        labels[f"{_LABEL_PREFIX}/cpu.masked.{_label_val(feat)}"] = "true"

    for grp in cpu.get("core_groups") or []:
        gid = _label_val(grp.get("group_id", "cg"))
        labels[f"{_LABEL_PREFIX}/cpu.group.{gid}.class"] = _label_val(grp.get("core_class"))
        labels[f"{_LABEL_PREFIX}/cpu.group.{gid}.phys"] = _label_val(grp.get("physical_cores"))
        if any(c.get("legacy_xbyak_bug_detected") for c in (grp.get("caches") or [])):
            labels[f"{_LABEL_PREFIX}/cpu.xbyak-cpuid4-stride-bug"] = "true"

    dra_devices: list[dict[str, Any]] = []
    for accel in node.get("accelerators") or []:
        aid = _label_val(accel.get("accel_id", "accel"))
        kind = str(accel.get("kind", "unknown"))
        attrs: dict[str, Any] = {
            "kind": {"string": kind},
            "vendor": {"string": str(accel.get("vendor", "OTHER"))},
        }
        if kind == "discrete_gpu":
            cc = accel.get("cuda_compute_capability")
            th = accel.get("nvml_thermal") or {}
            labels[f"{_LABEL_PREFIX}/gpu.{aid}.sm"] = _label_val(cc or "unknown")
            labels[f"{_LABEL_PREFIX}/gpu.{aid}.vram-mib"] = _label_val(
                accel.get("vram_total_mib", 0)
            )
            labels[f"{_LABEL_PREFIX}/gpu.{aid}.optin-smem-kib"] = _label_val(
                accel.get("shared_mem_optin_kib", 48)
            )
            labels[f"{_LABEL_PREFIX}/gpu.{aid}.thermal-gate"] = _label_val(
                th.get("throttle_gate_status", "UNKNOWN")
            )
            attrs["vramMiB"] = {"int": int(accel.get("vram_total_mib", 0))}
            attrs["thermalGate"] = {"string": str(th.get("throttle_gate_status", "UNKNOWN"))}
        elif kind == "integrated_gpu":
            vk = accel.get("vulkan") or {}
            lz = accel.get("level_zero") or {}
            labels[f"{_LABEL_PREFIX}/igpu.{aid}.wc-trap"] = _label_val(
                bool(vk.get("single_heap_wc_trap_detected", False))
            )
            labels[f"{_LABEL_PREFIX}/igpu.{aid}.l0-fp16-nan"] = _label_val(
                bool(lz.get("default_fp16_quant_nan_observed", False))
            )
            attrs["singleHeapWcTrap"] = {
                "bool": bool(vk.get("single_heap_wc_trap_detected", False))
            }
        elif kind == "npu":
            inv = accel.get("lowering_invariants") or {}
            labels[f"{_LABEL_PREFIX}/npu.{aid}.compiler"] = _label_val(
                accel.get("compiler_version", "UNKNOWN")
            )
            labels[f"{_LABEL_PREFIX}/npu.{aid}.static-batch-max"] = _label_val(
                inv.get("max_verified_static_batch", 1)
            )
            labels[f"{_LABEL_PREFIX}/npu.{aid}.fake-quantize"] = _label_val(
                bool(inv.get("supports_fake_quantize", False))
            )
            attrs["compilerVersion"] = {"string": str(accel.get("compiler_version", "UNKNOWN"))}
            attrs["supportsFakeQuantize"] = {"bool": bool(inv.get("supports_fake_quantize", False))}

        dra_devices.append({"name": aid, "basic": {"attributes": attrs}})

    rdma_usable_total = 0
    usbc_dbc_present = False
    for nic in node.get("network_interfaces") or []:
        rdma = nic.get("rdma")
        if isinstance(rdma, Mapping):
            rdma_usable_total += sum(
                1 for g in (rdma.get("gid_table") or []) if g.get("usable_for_rocev2")
            )
        if nic.get("transport_class") == "USB_C_XHCI_DBC":
            usbc_dbc_present = True
    labels[f"{_LABEL_PREFIX}/fabric.rocev2-usable-gids"] = _label_val(rdma_usable_total)
    labels[f"{_LABEL_PREFIX}/fabric.usbc-dbc"] = _label_val(usbc_dbc_present)

    for err in node.get("driver_errata") or []:
        eid = _label_val(err.get("erratum_id", "err"))
        if err.get("status") == "ACTIVE":
            labels[f"{_LABEL_PREFIX}/erratum.{eid}"] = "active"

    return {
        "apiVersion": "resource.k8s.io/v1beta1",
        "kind": "AtlasNfdDraPreview",
        "node_id": node.get("node_id"),
        "nfd_labels": dict(sorted(labels.items())),
        "dra_resource_slice_preview": {
            "spec": {
                "driver": _LABEL_PREFIX,
                "nodeName": node.get("node_id"),
                "devices": dra_devices,
            }
        },
    }


def export_nfd(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Export NFD/DRA preview for a NodeManifest or ClusterManifest."""
    if manifest.get("manifest_type") == "cluster":
        return {
            "kind": "AtlasClusterNfdDraPreview",
            "cluster_id": manifest.get("cluster_id"),
            "nodes": [export_node_nfd(n) for n in (manifest.get("nodes") or [])],
        }
    return export_node_nfd(manifest)
