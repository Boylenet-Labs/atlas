"""Deterministic diff & drift classifier for Boylenet Atlas manifests (DESIGN_SPEC §5.2)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class DriftFinding:
    """Single categorized capability/topology/errata difference between two manifests."""

    drift_class: str
    severity: str
    scope: str
    field: str
    before: Any
    after: Any
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "drift_class": self.drift_class,
            "severity": self.severity,
            "scope": self.scope,
            "field": self.field,
            "before": self.before,
            "after": self.after,
            "summary": self.summary,
        }


@dataclass(frozen=True, slots=True)
class AtlasDiffReport:
    """Structured diff output comparing baseline (A) against candidate (B)."""

    comparison_type: str
    fingerprint_changes: dict[str, dict[str, str | None]]
    drift_classes_present: tuple[str, ...]
    findings: tuple[DriftFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_type": self.comparison_type,
            "fingerprint_changes": self.fingerprint_changes,
            "drift_classes_present": list(self.drift_classes_present),
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


def _diff_nodes(
    node_a: Mapping[str, Any], node_b: Mapping[str, Any], *, scope: str
) -> tuple[dict[str, dict[str, str | None]], list[DriftFinding]]:
    findings: list[DriftFinding] = []
    fp_a = node_a.get("fingerprints") or {}
    fp_b = node_b.get("fingerprints") or {}
    fp_changes: dict[str, dict[str, str | None]] = {}
    for tier in ("hardware_fp", "firmware_fp", "software_fp", "topology_fp", "roofline_fp"):
        if fp_a.get(tier) != fp_b.get(tier):
            fp_changes[tier] = {"before": fp_a.get(tier), "after": fp_b.get(tier)}

    # CPU virtualization / ISA masking / core_id reconciliation.
    cpu_a = node_a.get("cpu") or {}
    cpu_b = node_b.get("cpu") or {}
    virt_a = cpu_a.get("virtualization") or {}
    virt_b = cpu_b.get("virtualization") or {}

    mask_a = set(virt_a.get("masked_features") or [])
    mask_b = set(virt_b.get("masked_features") or [])
    newly_masked = sorted(mask_b - mask_a)
    unmasked = sorted(mask_a - mask_b)
    if newly_masked:
        findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "HIGH",
                scope,
                "cpu.virtualization.masked_features",
                sorted(mask_a),
                sorted(mask_b),
                f"Newly masked CPU ISA feature(s): {', '.join(newly_masked)}.",
            )
        )
    if unmasked:
        findings.append(
            DriftFinding(
                "ERRATA_STATUS_CHANGE",
                "INFO",
                scope,
                "cpu.virtualization.masked_features",
                sorted(mask_a),
                sorted(mask_b),
                f"Previously masked CPU feature(s) now exposed: {', '.join(unmasked)}.",
            )
        )

    adv_a = set(virt_a.get("cpuid_advertised_features") or [])
    adv_b = set(virt_b.get("cpuid_advertised_features") or [])
    lost_isa = sorted(adv_a - adv_b)
    if lost_isa:
        findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "HIGH",
                scope,
                "cpu.virtualization.cpuid_advertised_features",
                sorted(adv_a),
                sorted(adv_b),
                f"Lost advertised CPU ISA feature(s): {', '.join(lost_isa)}.",
            )
        )

    vpmu_a = (virt_a.get("vpmu_probe") or {}).get("status")
    vpmu_b = (virt_b.get("vpmu_probe") or {}).get("status")
    if vpmu_a != vpmu_b:
        d_cls = "BREAKING_CAPABILITY_LOSS" if vpmu_a == "FOUND" else "ERRATA_STATUS_CHANGE"
        findings.append(
            DriftFinding(
                d_cls,
                "MEDIUM",
                scope,
                "cpu.virtualization.vpmu_probe.status",
                vpmu_a,
                vpmu_b,
                f"vPMU probe status changed from {vpmu_a} to {vpmu_b}.",
            )
        )

    recon_a = cpu_a.get("core_id_reconciliation") or {}
    recon_b = cpu_b.get("core_id_reconciliation") or {}
    if recon_a != recon_b:
        findings.append(
            DriftFinding(
                "TOPOLOGY_REGRESSION",
                "MEDIUM",
                scope,
                "cpu.core_id_reconciliation",
                recon_a.get("discrepancy_cause"),
                recon_b.get("discrepancy_cause"),
                "CPU core_id reconciliation state changed.",
            )
        )

    if cpu_a.get("sku_model") != cpu_b.get("sku_model"):
        findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "HIGH",
                scope,
                "cpu.sku_model",
                cpu_a.get("sku_model"),
                cpu_b.get("sku_model"),
                "CPU SKU model changed.",
            )
        )

    if cpu_a.get("total_logical_processors") != cpu_b.get("total_logical_processors"):
        findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "HIGH",
                scope,
                "cpu.total_logical_processors",
                cpu_a.get("total_logical_processors"),
                cpu_b.get("total_logical_processors"),
                "Total logical processor count changed.",
            )
        )

    cg_a = {g["group_id"]: g for g in (cpu_a.get("core_groups") or []) if "group_id" in g}
    cg_b = {g["group_id"]: g for g in (cpu_b.get("core_groups") or []) if "group_id" in g}
    if cg_a != cg_b:
        findings.append(
            DriftFinding(
                "TOPOLOGY_REGRESSION",
                "HIGH",
                scope,
                "cpu.core_groups",
                sorted(cg_a),
                sorted(cg_b),
                "CPU core group topology or cache hierarchy changed.",
            )
        )

    if cpu_a.get("numa_distance_matrix") != cpu_b.get("numa_distance_matrix"):
        findings.append(
            DriftFinding(
                "TOPOLOGY_REGRESSION",
                "MEDIUM",
                scope,
                "cpu.numa_distance_matrix",
                cpu_a.get("numa_distance_matrix"),
                cpu_b.get("numa_distance_matrix"),
                "NUMA node count or distance matrix changed.",
            )
        )

    numa_a = {
        int(n["numa_node_id"]): n for n in (cpu_a.get("numa_nodes") or []) if "numa_node_id" in n
    }
    numa_b = {
        int(n["numa_node_id"]): n for n in (cpu_b.get("numa_nodes") or []) if "numa_node_id" in n
    }
    for nid_key in sorted(set(numa_a) - set(numa_b)):
        findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "HIGH",
                scope,
                f"cpu.numa_nodes[{nid_key}]",
                numa_a[nid_key].get("memory_gib"),
                None,
                f"NUMA node {nid_key} removed.",
            )
        )
    for nid_key in sorted(set(numa_b) - set(numa_a)):
        findings.append(
            DriftFinding(
                "TOPOLOGY_REGRESSION",
                "INFO",
                scope,
                f"cpu.numa_nodes[{nid_key}]",
                None,
                numa_b[nid_key].get("memory_gib"),
                f"NUMA node {nid_key} added.",
            )
        )
    for nid_key in sorted(set(numa_a) & set(numa_b)):
        mem_a = numa_a[nid_key].get("memory_gib")
        mem_b = numa_b[nid_key].get("memory_gib")
        if mem_a != mem_b:
            dropped = (
                isinstance(mem_a, (int, float))
                and isinstance(mem_b, (int, float))
                and mem_b < mem_a
            )
            findings.append(
                DriftFinding(
                    "BREAKING_CAPABILITY_LOSS" if dropped else "TOPOLOGY_REGRESSION",
                    "HIGH" if dropped else "INFO",
                    scope,
                    f"cpu.numa_nodes[{nid_key}].memory_gib",
                    mem_a,
                    mem_b,
                    f"NUMA node {nid_key} memory changed: {mem_a} -> {mem_b} GiB.",
                )
            )

    # PCIe device additions/removals and link/IOMMU/ACS changes.
    pcie_a = {d["device_ref"]: d for d in (node_a.get("pcie_devices") or []) if "device_ref" in d}
    pcie_b = {d["device_ref"]: d for d in (node_b.get("pcie_devices") or []) if "device_ref" in d}
    for ref in sorted(set(pcie_a) - set(pcie_b)):
        findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "HIGH",
                scope,
                f"pcie_devices[{ref}]",
                pcie_a[ref].get("class_label"),
                None,
                f"PCIe device {ref} removed.",
            )
        )
    for ref in sorted(set(pcie_b) - set(pcie_a)):
        findings.append(
            DriftFinding(
                "TOPOLOGY_REGRESSION",
                "INFO",
                scope,
                f"pcie_devices[{ref}]",
                None,
                pcie_b[ref].get("class_label"),
                f"PCIe device {ref} added.",
            )
        )
    for ref in sorted(set(pcie_a) & set(pcie_b)):
        da, db = pcie_a[ref], pcie_b[ref]
        if da.get("current_link") != db.get("current_link"):
            findings.append(
                DriftFinding(
                    "TOPOLOGY_REGRESSION",
                    "HIGH" if db.get("link_downgraded") else "INFO",
                    scope,
                    f"pcie_devices[{ref}].current_link",
                    da.get("current_link"),
                    db.get("current_link"),
                    f"PCIe current link changed on {ref}.",
                )
            )
        if da.get("acs_blocks_p2p") != db.get("acs_blocks_p2p"):
            findings.append(
                DriftFinding(
                    "TOPOLOGY_REGRESSION",
                    "MEDIUM",
                    scope,
                    f"pcie_devices[{ref}].acs_blocks_p2p",
                    da.get("acs_blocks_p2p"),
                    db.get("acs_blocks_p2p"),
                    f"ACS P2P blocking changed on {ref}.",
                )
            )

    # Accelerators: presence, driver/compiler drift, thermal gate, WC trap.
    acc_a = {a["accel_id"]: a for a in (node_a.get("accelerators") or []) if "accel_id" in a}
    acc_b = {a["accel_id"]: a for a in (node_b.get("accelerators") or []) if "accel_id" in a}
    for aid in sorted(set(acc_a) - set(acc_b)):
        findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "CRITICAL",
                scope,
                f"accelerators[{aid}]",
                acc_a[aid].get("sku_model"),
                None,
                f"Accelerator {aid} missing in target manifest.",
            )
        )
    for aid in sorted(set(acc_b) - set(acc_a)):
        findings.append(
            DriftFinding(
                "BENIGN_METADATA_UPDATE",
                "INFO",
                scope,
                f"accelerators[{aid}]",
                None,
                acc_b[aid].get("sku_model"),
                f"Accelerator {aid} added in target manifest.",
            )
        )
    for aid in sorted(set(acc_a) & set(acc_b)):
        aa, ab = acc_a[aid], acc_b[aid]
        kind = aa.get("kind")
        if kind != ab.get("kind"):
            findings.append(
                DriftFinding(
                    "BREAKING_CAPABILITY_LOSS",
                    "CRITICAL",
                    scope,
                    f"accelerators[{aid}].kind",
                    kind,
                    ab.get("kind"),
                    f"Accelerator kind changed on {aid}.",
                )
            )
            continue
        if kind == "discrete_gpu":
            if aa.get("vram_total_mib") != ab.get("vram_total_mib"):
                findings.append(
                    DriftFinding(
                        "BREAKING_CAPABILITY_LOSS",
                        "HIGH",
                        scope,
                        f"accelerators[{aid}].vram_total_mib",
                        aa.get("vram_total_mib"),
                        ab.get("vram_total_mib"),
                        f"VRAM changed on {aid}: {aa.get('vram_total_mib')} -> "
                        f"{ab.get('vram_total_mib')} MiB.",
                    )
                )
            if aa.get("driver_version") != ab.get("driver_version"):
                findings.append(
                    DriftFinding(
                        "SILENT_ABI_OR_LOADER_DRIFT",
                        "MEDIUM",
                        scope,
                        f"accelerators[{aid}].driver_version",
                        aa.get("driver_version"),
                        ab.get("driver_version"),
                        f"GPU driver version changed on {aid}.",
                    )
                )
            th_a = (aa.get("nvml_thermal") or {}).get("throttle_gate_status")
            th_b = (ab.get("nvml_thermal") or {}).get("throttle_gate_status")
            if th_a != th_b:
                findings.append(
                    DriftFinding(
                        "THERMAL_OR_THROTTLE_DRIFT",
                        "HIGH" if th_b == "REJECTED_THERMAL_THROTTLE" else "INFO",
                        scope,
                        f"accelerators[{aid}].nvml_thermal.throttle_gate_status",
                        th_a,
                        th_b,
                        f"Thermal gate changed on {aid}: {th_a} -> {th_b}.",
                    )
                )
        elif kind == "integrated_gpu":
            va, vb = aa.get("vulkan") or {}, ab.get("vulkan") or {}
            if va.get("driver_version") != vb.get("driver_version"):
                findings.append(
                    DriftFinding(
                        "SILENT_ABI_OR_LOADER_DRIFT",
                        "MEDIUM",
                        scope,
                        f"accelerators[{aid}].vulkan.driver_version",
                        va.get("driver_version"),
                        vb.get("driver_version"),
                        f"Vulkan driver version changed on {aid}.",
                    )
                )
            if va.get("single_heap_wc_trap_detected") != vb.get("single_heap_wc_trap_detected"):
                reg = bool(vb.get("single_heap_wc_trap_detected"))
                findings.append(
                    DriftFinding(
                        "PERFORMANCE_REGRESSION" if reg else "ERRATA_STATUS_CHANGE",
                        "HIGH" if reg else "INFO",
                        scope,
                        f"accelerators[{aid}].vulkan.single_heap_wc_trap_detected",
                        va.get("single_heap_wc_trap_detected"),
                        vb.get("single_heap_wc_trap_detected"),
                        f"Vulkan single-heap WC trap changed on {aid}.",
                    )
                )
            lza, lzb = aa.get("level_zero") or {}, ab.get("level_zero") or {}
            if lza.get("default_fp16_quant_nan_observed") != lzb.get(
                "default_fp16_quant_nan_observed"
            ):
                findings.append(
                    DriftFinding(
                        "SILENT_ABI_OR_LOADER_DRIFT",
                        "HIGH",
                        scope,
                        f"accelerators[{aid}].level_zero.default_fp16_quant_nan_observed",
                        lza.get("default_fp16_quant_nan_observed"),
                        lzb.get("default_fp16_quant_nan_observed"),
                        f"Level Zero f16 NaN observation changed on {aid}.",
                    )
                )
        elif kind == "npu":
            for fld in ("compiler_version", "loader_path_status", "firmware_version"):
                if aa.get(fld) != ab.get(fld):
                    findings.append(
                        DriftFinding(
                            "SILENT_ABI_OR_LOADER_DRIFT",
                            "HIGH",
                            scope,
                            f"accelerators[{aid}].{fld}",
                            aa.get(fld),
                            ab.get(fld),
                            f"NPU {fld} changed on {aid}.",
                        )
                    )

    # Network interfaces: additions/removals, MTU, memlock, RoCEv2 GID changes.
    nic_a = {n["nic_id"]: n for n in (node_a.get("network_interfaces") or []) if "nic_id" in n}
    nic_b = {n["nic_id"]: n for n in (node_b.get("network_interfaces") or []) if "nic_id" in n}
    for nid in sorted(set(nic_a) - set(nic_b)):
        findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "HIGH",
                scope,
                f"network_interfaces[{nid}]",
                nic_a[nid].get("transport_class"),
                None,
                f"Network interface {nid} removed.",
            )
        )
    for nid in sorted(set(nic_b) - set(nic_a)):
        findings.append(
            DriftFinding(
                "TOPOLOGY_REGRESSION",
                "INFO",
                scope,
                f"network_interfaces[{nid}]",
                None,
                nic_b[nid].get("transport_class"),
                f"Network interface {nid} added.",
            )
        )
    for nid in sorted(set(nic_a) & set(nic_b)):
        na, nb = nic_a[nid], nic_b[nid]
        if na.get("mtu_bytes") != nb.get("mtu_bytes"):
            findings.append(
                DriftFinding(
                    "TOPOLOGY_REGRESSION",
                    "MEDIUM",
                    scope,
                    f"network_interfaces[{nid}].mtu_bytes",
                    na.get("mtu_bytes"),
                    nb.get("mtu_bytes"),
                    f"MTU changed on {nid}: {na.get('mtu_bytes')} -> {nb.get('mtu_bytes')}.",
                )
            )
        ma, mb = na.get("rlimit_memlock") or {}, nb.get("rlimit_memlock") or {}
        ready_a = bool(ma.get("unlimited") or (ma.get("soft_mib") or 0) > 64)
        ready_b = bool(mb.get("unlimited") or (mb.get("soft_mib") or 0) > 64)
        if ready_a and not ready_b:
            findings.append(
                DriftFinding(
                    "BREAKING_CAPABILITY_LOSS",
                    "HIGH",
                    scope,
                    f"network_interfaces[{nid}].rlimit_memlock",
                    ma,
                    mb,
                    f"RLIMIT_MEMLOCK regressed on {nid}, risking RDMA/io_uring pin failures.",
                )
            )
        ra, rb = na.get("rdma"), nb.get("rdma")
        if ra and rb and ra.get("selected_gid_index") != rb.get("selected_gid_index"):
            findings.append(
                DriftFinding(
                    "TOPOLOGY_REGRESSION",
                    "HIGH",
                    scope,
                    f"network_interfaces[{nid}].rdma.selected_gid_index",
                    ra.get("selected_gid_index"),
                    rb.get("selected_gid_index"),
                    f"Selected RoCEv2 GID index changed on {nid}.",
                )
            )

    # Driver errata diff.
    err_a = {e["erratum_id"]: e for e in (node_a.get("driver_errata") or []) if "erratum_id" in e}
    err_b = {e["erratum_id"]: e for e in (node_b.get("driver_errata") or []) if "erratum_id" in e}
    for eid in sorted(set(err_a) | set(err_b)):
        ea, eb = err_a.get(eid), err_b.get(eid)
        if ea is None and eb is not None:
            findings.append(
                DriftFinding(
                    "ERRATA_STATUS_CHANGE",
                    str(eb.get("severity", "MEDIUM")),
                    scope,
                    f"driver_errata[{eid}]",
                    None,
                    eb.get("status"),
                    f"New erratum {eid} ({eb.get('component')}): {eb.get('summary')}",
                )
            )
        elif eb is None and ea is not None:
            findings.append(
                DriftFinding(
                    "ERRATA_STATUS_CHANGE",
                    "INFO",
                    scope,
                    f"driver_errata[{eid}]",
                    ea.get("status"),
                    None,
                    f"Erratum {eid} removed from manifest.",
                )
            )
        elif ea is not None and eb is not None and ea.get("status") != eb.get("status"):
            findings.append(
                DriftFinding(
                    "ERRATA_STATUS_CHANGE",
                    str(eb.get("severity", "MEDIUM")),
                    scope,
                    f"driver_errata[{eid}].status",
                    ea.get("status"),
                    eb.get("status"),
                    f"Erratum {eid} status changed: {ea.get('status')} -> {eb.get('status')}.",
                )
            )

    # Empirical roofline >5% regression checks when both manifests include roofline data.
    roof_a = node_a.get("empirical_roofline")
    roof_b = node_b.get("empirical_roofline")
    if isinstance(roof_a, Mapping) and isinstance(roof_b, Mapping):
        st_a = {
            (s["scope"], s["target_numa_node"]): float(s["triad_gib_s"])
            for s in (roof_a.get("cpu_stream_triad") or [])
        }
        st_b = {
            (s["scope"], s["target_numa_node"]): float(s["triad_gib_s"])
            for s in (roof_b.get("cpu_stream_triad") or [])
        }
        for key in sorted(set(st_a) & set(st_b)):
            if st_a[key] > 0 and st_b[key] < st_a[key] * 0.95:
                findings.append(
                    DriftFinding(
                        "PERFORMANCE_REGRESSION",
                        "HIGH",
                        scope,
                        f"empirical_roofline.cpu_stream_triad[{key[0]}:numa{key[1]}]",
                        st_a[key],
                        st_b[key],
                        f"STREAM Triad dropped >5% ({st_a[key]} -> {st_b[key]} GiB/s).",
                    )
                )

    if not findings and fp_changes:
        findings.append(
            DriftFinding(
                "TOPOLOGY_REGRESSION",
                "MEDIUM",
                scope,
                "fingerprints",
                {k: v["before"] for k, v in fp_changes.items()},
                {k: v["after"] for k, v in fp_changes.items()},
                "Structural fingerprint(s) changed: " + ", ".join(sorted(fp_changes)) + ".",
            )
        )
    elif not findings and (
        node_a.get("captured_at_utc") != node_b.get("captured_at_utc")
        or node_a.get("notes") != node_b.get("notes")
        or node_a.get("os") != node_b.get("os")
    ):
        findings.append(
            DriftFinding(
                "BENIGN_METADATA_UPDATE",
                "INFO",
                scope,
                "metadata",
                node_a.get("captured_at_utc"),
                node_b.get("captured_at_utc"),
                "Only metadata/timestamps changed; capabilities and topology unchanged.",
            )
        )
    return fp_changes, findings


def diff_manifests(manifest_a: Mapping[str, Any], manifest_b: Mapping[str, Any]) -> AtlasDiffReport:
    """Compare two Atlas node manifests (or two cluster manifests)."""
    type_a = manifest_a.get("manifest_type")
    type_b = manifest_b.get("manifest_type")
    if type_a != type_b:
        finding = DriftFinding(
            "BREAKING_CAPABILITY_LOSS",
            "CRITICAL",
            "$",
            "manifest_type",
            type_a,
            type_b,
            f"Cannot diff mismatched manifest types: {type_a} vs {type_b}.",
        )
        return AtlasDiffReport(
            comparison_type="mismatch",
            fingerprint_changes={},
            drift_classes_present=(finding.drift_class,),
            findings=(finding,),
        )

    if type_a == "node":
        scope = f"{manifest_a.get('node_id')} -> {manifest_b.get('node_id')}"
        fp_changes, findings = _diff_nodes(manifest_a, manifest_b, scope=scope)
        classes = tuple(sorted({f.drift_class for f in findings}))
        return AtlasDiffReport(
            comparison_type="node",
            fingerprint_changes=fp_changes,
            drift_classes_present=classes,
            findings=tuple(findings),
        )

    nodes_a = {str(n.get("node_id")): n for n in (manifest_a.get("nodes") or [])}
    nodes_b = {str(n.get("node_id")): n for n in (manifest_b.get("nodes") or [])}
    all_findings: list[DriftFinding] = []
    fp_map: dict[str, dict[str, str | None]] = {}
    if manifest_a.get("cluster_topology_fp") != manifest_b.get("cluster_topology_fp"):
        fp_map["cluster_topology_fp"] = {
            "before": manifest_a.get("cluster_topology_fp"),
            "after": manifest_b.get("cluster_topology_fp"),
        }
    for nid in sorted(set(nodes_a) - set(nodes_b)):
        all_findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "CRITICAL",
                nid,
                "nodes",
                nid,
                None,
                f"Node {nid} removed from cluster.",
            )
        )
    for nid in sorted(set(nodes_b) - set(nodes_a)):
        all_findings.append(
            DriftFinding(
                "BENIGN_METADATA_UPDATE",
                "INFO",
                nid,
                "nodes",
                None,
                nid,
                f"Node {nid} added to cluster.",
            )
        )
    for nid in sorted(set(nodes_a) & set(nodes_b)):
        _node_fps, n_findings = _diff_nodes(nodes_a[nid], nodes_b[nid], scope=nid)
        all_findings.extend(n_findings)

    # Diff cluster inter_node_links structural & reachability properties.
    links_a = {str(lk.get("link_id")): lk for lk in (manifest_a.get("inter_node_links") or [])}
    links_b = {str(lk.get("link_id")): lk for lk in (manifest_b.get("inter_node_links") or [])}
    for lid in sorted(set(links_a) - set(links_b)):
        all_findings.append(
            DriftFinding(
                "BREAKING_CAPABILITY_LOSS",
                "HIGH",
                lid,
                "inter_node_links",
                links_a[lid].get("reachability_status"),
                None,
                f"Inter-node link {lid} removed.",
            )
        )
    for lid in sorted(set(links_b) - set(links_a)):
        all_findings.append(
            DriftFinding(
                "TOPOLOGY_REGRESSION",
                "INFO",
                lid,
                "inter_node_links",
                None,
                links_b[lid].get("reachability_status"),
                f"Inter-node link {lid} added.",
            )
        )
    for lid in sorted(set(links_a) & set(links_b)):
        la, lb = links_a[lid], links_b[lid]
        for fld in (
            "transport",
            "l2_adjacent",
            "mtu_match",
            "effective_mtu_bytes",
            "rocev2_gid_compatible",
            "memlock_ready",
            "reachability_status",
        ):
            if la.get(fld) != lb.get(fld):
                bad = fld in {"reachability_status", "memlock_ready", "rocev2_gid_compatible"}
                all_findings.append(
                    DriftFinding(
                        "BREAKING_CAPABILITY_LOSS" if bad else "TOPOLOGY_REGRESSION",
                        "HIGH" if bad else "MEDIUM",
                        lid,
                        f"inter_node_links[{lid}].{fld}",
                        la.get(fld),
                        lb.get(fld),
                        f"Inter-node link {lid} {fld} changed: {la.get(fld)} -> {lb.get(fld)}.",
                    )
                )

    classes = tuple(sorted({f.drift_class for f in all_findings}))
    return AtlasDiffReport(
        comparison_type="cluster",
        fingerprint_changes=fp_map,
        drift_classes_present=classes,
        findings=tuple(all_findings),
    )


def format_diff_text(report: AtlasDiffReport) -> str:
    """Render an AtlasDiffReport as concise plain text."""
    lines = [
        f"Atlas diff ({report.comparison_type}): {len(report.findings)} finding(s)",
    ]
    if report.drift_classes_present:
        lines.append("Drift classes: " + ", ".join(report.drift_classes_present))
    if report.fingerprint_changes:
        lines.append("Changed fingerprints: " + ", ".join(sorted(report.fingerprint_changes)))
    for finding in report.findings:
        lines.append(
            f"- [{finding.severity}] {finding.drift_class} ({finding.scope}) "
            f"{finding.field}: {finding.summary}"
        )
    return "\n".join(lines)
