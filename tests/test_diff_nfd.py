"""Tests for `atlas diff` drift taxonomy and `atlas export-nfd` label/DRA preview."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from atlas.diff import diff_manifests, format_diff_text
from atlas.nfd import export_nfd
from atlas.schema import stamp_node_fingerprints

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CLUSTER_PATH = REPO_ROOT / "examples" / "sample_heterogeneous_cluster.json"


def _cluster() -> dict[str, object]:
    loaded = json.loads(SAMPLE_CLUSTER_PATH.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_diff_detects_masking_thermal_wc_memlock_and_errata() -> None:
    nodes = _cluster()["nodes"]
    assert isinstance(nodes, list)

    edge_base = stamp_node_fingerprints(copy.deepcopy(nodes[0]))
    edge_next = copy.deepcopy(edge_base)
    edge_next["cpu"]["virtualization"]["masked_features"] = ["avx_vnni"]
    edge_next["accelerators"][0]["vulkan"]["single_heap_wc_trap_detected"] = False
    edge_next["accelerators"][1]["compiler_version"] = "524999"
    edge_next["driver_errata"][3]["status"] = "FIXED_IN_CURRENT_REV"
    edge_next["empirical_roofline"]["cpu_stream_triad"][0]["triad_gib_s"] = 48.0
    edge_next = stamp_node_fingerprints(edge_next)

    rep = diff_manifests(edge_base, edge_next)
    classes = set(rep.drift_classes_present)
    assert "BREAKING_CAPABILITY_LOSS" in classes
    assert "SILENT_ABI_OR_LOADER_DRIFT" in classes
    assert "ERRATA_STATUS_CHANGE" in classes
    assert "PERFORMANCE_REGRESSION" in classes
    assert "software_fp" in rep.fingerprint_changes
    assert "topology_fp" in rep.fingerprint_changes
    rendered = format_diff_text(rep)
    assert "BREAKING_CAPABILITY_LOSS" in rendered

    # Test thermal & memlock & PCIe link downgrade on GPU node.
    gpu_base = stamp_node_fingerprints(copy.deepcopy(nodes[1]))
    gpu_next = copy.deepcopy(gpu_base)
    gpu_next["accelerators"][0]["nvml_thermal"]["throttle_gate_status"] = (
        "REJECTED_THERMAL_THROTTLE"
    )
    gpu_next["network_interfaces"][0]["rlimit_memlock"] = {
        "soft_mib": 64,
        "hard_mib": 64,
        "unlimited": False,
        "ibv_reg_mr_probe_ok": False,
    }
    gpu_next["pcie_devices"][0]["current_link"] = {"generation": 3, "width_lanes": 8}
    gpu_next["pcie_devices"][0]["link_downgraded"] = True
    gpu_next = stamp_node_fingerprints(gpu_next)

    rep2 = diff_manifests(gpu_base, gpu_next)
    c2 = set(rep2.drift_classes_present)
    assert {"THERMAL_OR_THROTTLE_DRIFT", "BREAKING_CAPABILITY_LOSS", "TOPOLOGY_REGRESSION"} <= c2


def test_diff_benign_metadata_update() -> None:
    nodes = _cluster()["nodes"]
    assert isinstance(nodes, list)
    base = stamp_node_fingerprints(copy.deepcopy(nodes[0]))
    nxt = copy.deepcopy(base)
    nxt["captured_at_utc"] = "2026-12-21T12:00:00Z"
    rep = diff_manifests(base, nxt)
    assert rep.drift_classes_present == ("BENIGN_METADATA_UPDATE",)
    assert rep.fingerprint_changes == {}


def test_export_nfd_labels_and_dra_preview() -> None:
    cluster = _cluster()
    nodes = cluster["nodes"]
    assert isinstance(nodes, list)
    edge_nfd = export_nfd(nodes[0])
    labels = edge_nfd["nfd_labels"]
    assert labels["atlas.boylenet-labs.example/cpu.hybrid"] == "true"
    assert labels["atlas.boylenet-labs.example/cpu.xbyak-cpuid4-stride-bug"] == "true"
    assert labels["atlas.boylenet-labs.example/igpu.igpu-arl-0.wc-trap"] == "true"
    assert labels["atlas.boylenet-labs.example/npu.npu-arl-0.static-batch-max"] == "1"
    assert labels["atlas.boylenet-labs.example/npu.npu-arl-0.fake-quantize"] == "false"
    assert labels["atlas.boylenet-labs.example/fabric.usbc-dbc"] == "true"
    assert len(edge_nfd["dra_resource_slice_preview"]["spec"]["devices"]) == 2

    cluster_nfd = export_nfd(cluster)
    assert cluster_nfd["kind"] == "AtlasClusterNfdDraPreview"
    assert len(cluster_nfd["nodes"]) == 3
