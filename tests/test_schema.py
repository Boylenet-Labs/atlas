"""Tests for bundled schema integrity, RFC 8259 strictness, Draft 2020-12, and fingerprints."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from atlas.schema import (
    StrictJsonError,
    compute_cluster_topology_fp,
    compute_node_fingerprints,
    dumps_strict_json,
    load_bundled_schema,
    parse_strict_json,
    stamp_node_fingerprints,
    validate_manifest,
    validate_manifest_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CLUSTER_PATH = REPO_ROOT / "examples" / "sample_heterogeneous_cluster.json"


def _load_sample_cluster() -> dict[str, object]:
    data = parse_strict_json(SAMPLE_CLUSTER_PATH.read_bytes())
    assert isinstance(data, dict)
    return data


def test_bundled_schema_matches_root_schema() -> None:
    root_schema = REPO_ROOT / "schemas" / "atlas_node_v1.schema.json"
    bundled = REPO_ROOT / "atlas" / "data" / "atlas_node_v1.schema.json"
    assert (
        hashlib.sha256(root_schema.read_bytes()).hexdigest()
        == hashlib.sha256(bundled.read_bytes()).hexdigest()
    )
    loaded = load_bundled_schema()
    assert loaded["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_sample_heterogeneous_cluster_valid() -> None:
    raw = SAMPLE_CLUSTER_PATH.read_bytes()
    report = validate_manifest_json(raw, semantic_checks=True)
    assert report.valid, report.errors
    assert report.manifest_type == "cluster"


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
        '{"dup": 1, "dup": 2}',
        '{"nested": {"k": 1, "k": 2}}',
        "",
        "{unclosed",
    ],
)
def test_strict_rfc8259_rejects_invalid_json(bad_json: str) -> None:
    with pytest.raises(StrictJsonError):
        parse_strict_json(bad_json)
    report = validate_manifest_json(bad_json)
    assert not report.valid
    assert report.errors[0].startswith("rfc8259:")


def test_dumps_strict_json_rejects_nonfinite() -> None:
    with pytest.raises(StrictJsonError):
        dumps_strict_json({"x": float("nan")})
    with pytest.raises(StrictJsonError):
        dumps_strict_json({"x": float("inf")})


def test_schema_mutation_rejections() -> None:
    base_cluster = _load_sample_cluster()
    nodes = base_cluster["nodes"]
    assert isinstance(nodes, list)
    base_node = copy.deepcopy(nodes[0])

    # 1. Missing required field
    m1 = copy.deepcopy(base_node)
    del m1["fingerprints"]
    assert not validate_manifest(m1).valid

    # 2. Additional property rejected (strict additionalProperties: false)
    m2 = copy.deepcopy(base_node)
    m2["unexpected_field"] = 123
    assert not validate_manifest(m2).valid

    # 3. Invalid UTC calendar timestamp (tests custom FormatChecker)
    m3 = copy.deepcopy(base_node)
    m3["captured_at_utc"] = "2026-99-99T00:00:00Z"
    assert not validate_manifest(m3).valid

    # 4. ProbeEnvelope COULD_NOT_LOOK with non-null count rejected
    m4 = copy.deepcopy(base_node)
    m4["cpu"]["probe_envelope"] = {
        "status": "COULD_NOT_LOOK",
        "count": 0,
        "error_reason": "blocked",
        "poison_sentinel_checked": False,
        "positive_control": {
            "probe_name": "p",
            "control_metric": "m",
            "observed_value": True,
            "passed": True,
            "note": "ok",
        },
    }
    assert not validate_manifest(m4).valid

    # 5. Power domain truthfulness invariant (rapl_pkg cannot claim wall overhead)
    m5 = copy.deepcopy(base_node)
    m5["empirical_roofline"]["power_measurement"] = {
        "domain": "rapl_pkg",
        "includes_wall_overhead": True,
        "avg_watts": 30.0,
        "peak_watts": 50.0,
    }
    assert not validate_manifest(m5).valid

    # 6. Semantic check: dangling device_ref rejected
    m6 = copy.deepcopy(base_node)
    m6["accelerators"][0]["device_ref"] = "pci-does-not-exist"
    r6 = validate_manifest(m6, semantic_checks=True)
    assert not r6.valid
    assert any("unknown device_ref" in e for e in r6.errors)

    # 7. Semantic check: RoCEv2 selected_gid_index pointing to IB_ROCE_V1 rejected
    gpu_node = copy.deepcopy(nodes[1])
    gpu_node["network_interfaces"][0]["rdma"]["selected_gid_index"] = 0
    r7 = validate_manifest(gpu_node, semantic_checks=True)
    assert not r7.valid
    assert any("usable_for_rocev2=true" in e for e in r7.errors)

    # 8. B9: stale/mismatched stored fingerprints rejected
    m8 = copy.deepcopy(base_node)
    m8["fingerprints"]["hardware_fp"] = "0" * 64
    r8 = validate_manifest(m8, semantic_checks=True, verify_fingerprints=True)
    assert not r8.valid
    assert any("fingerprint:" in e and "hardware_fp" in e for e in r8.errors)

    # 9. LOW: 1e400 overflow and lone Unicode surrogate rejected
    with pytest.raises(StrictJsonError):
        parse_strict_json('{"big": 1e400}')
    with pytest.raises(StrictJsonError):
        parse_strict_json('{"surr": "\\ud800"}')


def test_b8_topology_fp_excludes_runtime_limits() -> None:
    cluster = _load_sample_cluster()
    nodes = cluster["nodes"]
    assert isinstance(nodes, list)
    base = stamp_node_fingerprints(copy.deepcopy(nodes[1]))
    changed = copy.deepcopy(base)
    changed["cpu"]["numa_nodes"][0]["hugepages_2mib_total"] = 9999
    changed["network_interfaces"][0]["rlimit_memlock"] = {
        "soft_mib": 64,
        "hard_mib": 64,
        "unlimited": False,
        "ibv_reg_mr_probe_ok": False,
    }
    assert compute_node_fingerprints(changed)["topology_fp"] == base["fingerprints"]["topology_fp"]


def test_five_tier_fingerprints_deterministic_and_sensitive() -> None:
    cluster = _load_sample_cluster()
    nodes = cluster["nodes"]
    assert isinstance(nodes, list)
    node_a = copy.deepcopy(nodes[0])
    stamped_a = stamp_node_fingerprints(node_a)
    fp1 = stamped_a["fingerprints"]
    assert all(
        len(str(fp1[k])) == 64
        for k in ("hardware_fp", "firmware_fp", "software_fp", "topology_fp", "roofline_fp")
    )

    # Changing captured_at_utc must not alter any structural fingerprint.
    node_b = copy.deepcopy(node_a)
    node_b["captured_at_utc"] = "2026-12-21T00:00:00Z"
    assert compute_node_fingerprints(node_b) == fp1

    # Changing OS kernel changes software_fp only.
    node_c = copy.deepcopy(node_a)
    node_c["os"]["kernel_version"] = "7.1.0-generic"
    fp_c = compute_node_fingerprints(node_c)
    assert fp_c["software_fp"] != fp1["software_fp"]
    assert fp_c["hardware_fp"] == fp1["hardware_fp"]
    assert fp_c["firmware_fp"] == fp1["firmware_fp"]
    assert fp_c["topology_fp"] == fp1["topology_fp"]

    # Cluster fingerprint is deterministic.
    cluster_json = json.loads(json.dumps(cluster))
    assert len(compute_cluster_topology_fp(cluster_json)) == 64


def _fresh_cluster() -> dict[str, Any]:
    data = parse_strict_json(SAMPLE_CLUSTER_PATH.read_bytes())
    assert isinstance(data, dict)
    return data


def _fresh_node(index: int = 0) -> dict[str, Any]:
    cluster = _fresh_cluster()
    nodes = cluster["nodes"]
    assert isinstance(nodes, list)
    node = nodes[index]
    assert isinstance(node, dict)
    return copy.deepcopy(node)


def _restamp_cluster(cluster: dict[str, Any]) -> dict[str, Any]:
    stamped = copy.deepcopy(cluster)
    stamped["nodes"] = [stamp_node_fingerprints(n) for n in stamped["nodes"]]
    stamped["cluster_topology_fp"] = compute_cluster_topology_fp(stamped)
    return stamped


def test_cluster_semantic_duplicate_node_id_rejected_and_paired_positive() -> None:
    cluster = _fresh_cluster()
    dup_node = copy.deepcopy(cluster["nodes"][2])
    cluster["nodes"].append(dup_node)

    # Schema passes when semantic/fingerprint checks are disabled.
    assert validate_manifest(cluster, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert report.manifest_type == "cluster"
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert "duplicate $.nodes 'node-virt-01' at index 3" in report.errors[0]

    # Paired positive control: unique node_id + restamped cluster_topology_fp succeeds.
    cluster["nodes"][3]["node_id"] = "node-virt-02"
    pos = validate_manifest(
        _restamp_cluster(cluster), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


def test_cluster_semantic_propagates_embedded_node_error_with_index_prefix() -> None:
    cluster = _fresh_cluster()
    cluster["nodes"][0]["cpu"]["total_logical_processors"] = 999

    assert validate_manifest(cluster, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert report.manifest_type == "cluster"
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert "$.nodes[0].cpu.core_groups logical_processors sum (14)" in report.errors[0]
    assert "total_logical_processors (999)" in report.errors[0]

    # Paired positive control: restore matching count.
    cluster["nodes"][0]["cpu"]["total_logical_processors"] = 14
    pos = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert pos.valid is True, pos.errors


def test_cluster_semantic_duplicate_link_id_rejected_and_paired_positive() -> None:
    cluster = _fresh_cluster()
    dup_link = copy.deepcopy(cluster["inter_node_links"][0])
    cluster["inter_node_links"].append(dup_link)

    assert validate_manifest(cluster, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert report.manifest_type == "cluster"
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert "duplicate $.inter_node_links 'link-edge-gpu-tcp' at index 4" in report.errors[0]

    # Paired positive control: unique link_id + restamped cluster_topology_fp succeeds.
    cluster["inter_node_links"][4]["link_id"] = "link-edge-gpu-tcp-alt"
    pos = validate_manifest(
        _restamp_cluster(cluster), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


@pytest.mark.parametrize("node_key", ["src_node_id", "dst_node_id"])
def test_cluster_semantic_unknown_link_node_id_rejected(node_key: str) -> None:
    cluster = _fresh_cluster()
    original_node_id = cluster["inter_node_links"][0][node_key]
    cluster["inter_node_links"][0][node_key] = "node-unknown-99"

    assert validate_manifest(cluster, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert report.manifest_type == "cluster"
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert (
        f"$.inter_node_links[0].{node_key} references unknown node_id 'node-unknown-99'"
        in report.errors[0]
    )

    # Paired positive control: restoring the valid node_id passes full validation.
    cluster["inter_node_links"][0][node_key] = original_node_id
    pos = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert pos.valid is True, pos.errors


@pytest.mark.parametrize(
    ("nic_key", "bad_nic_id", "expected_node_id"),
    [
        ("src_nic_id", "nic-unknown-99", "node-edge-01"),
        ("src_nic_id", "nic-roce-25g-0", "node-edge-01"),
        ("dst_nic_id", "nic-unknown-99", "node-gpu-01"),
        ("dst_nic_id", "nic-eth-0", "node-gpu-01"),
    ],
)
def test_cluster_semantic_unknown_link_nic_id_rejected(
    nic_key: str, bad_nic_id: str, expected_node_id: str
) -> None:
    cluster = _fresh_cluster()
    cluster["inter_node_links"][0][nic_key] = bad_nic_id

    assert validate_manifest(cluster, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert report.manifest_type == "cluster"
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert (
        f"$.inter_node_links[0].{nic_key} references unknown nic_id {bad_nic_id!r} "
        f"on node {expected_node_id!r}" in report.errors[0]
    )

    # Paired positive control: valid NIC on the referenced node passes when restamped.
    valid_nic = "nic-usbc-0" if nic_key == "src_nic_id" else "nic-roce-25g-0"
    cluster["inter_node_links"][0][nic_key] = valid_nic
    pos = validate_manifest(
        _restamp_cluster(cluster), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


def test_cluster_fingerprint_stale_topology_fp_rejected_and_paired_positive() -> None:
    # Case 1: directly corrupted cluster_topology_fp digest.
    cluster = _fresh_cluster()
    cluster["cluster_topology_fp"] = "0" * 64

    assert validate_manifest(cluster, semantic_checks=True, verify_fingerprints=False).valid

    report = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert report.manifest_type == "cluster"
    assert len(report.errors) == 1
    assert report.errors[0].startswith("fingerprint:")
    assert "$.cluster_topology_fp mismatch" in report.errors[0]

    # JSON entry point reports the same fingerprint mismatch.
    json_report = validate_manifest_json(
        dumps_strict_json(cluster), semantic_checks=True, verify_fingerprints=True
    )
    assert json_report.valid is False
    assert any(
        "fingerprint:" in e and "$.cluster_topology_fp mismatch" in e for e in json_report.errors
    )

    # Paired positive control: recomputing cluster_topology_fp restores validity.
    cluster["cluster_topology_fp"] = compute_cluster_topology_fp(cluster)
    pos = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert pos.valid is True, pos.errors

    # Case 2: structural inter-node link mutation without restamping cluster_topology_fp.
    drifted = _fresh_cluster()
    drifted["inter_node_links"][0]["reachability_status"] = "UNREACHABLE"
    drift_report = validate_manifest(drifted, semantic_checks=True, verify_fingerprints=True)
    assert drift_report.valid is False
    assert len(drift_report.errors) == 1
    assert drift_report.errors[0].startswith("fingerprint:")
    assert "$.cluster_topology_fp mismatch" in drift_report.errors[0]

    drifted["cluster_topology_fp"] = compute_cluster_topology_fp(drifted)
    assert validate_manifest(drifted, semantic_checks=True, verify_fingerprints=True).valid is True


def test_cluster_fingerprint_embedded_node_mismatch_and_cascade() -> None:
    # Case 1: embedded node fingerprint tampered even when outer cluster_topology_fp is restamped.
    cluster = _fresh_cluster()
    cluster["nodes"][1]["fingerprints"]["topology_fp"] = "f" * 64
    cluster["cluster_topology_fp"] = compute_cluster_topology_fp(cluster)

    assert validate_manifest(cluster, semantic_checks=True, verify_fingerprints=False).valid

    report = validate_manifest(cluster, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("fingerprint:")
    assert "$.nodes[1].fingerprints.topology_fp mismatch" in report.errors[0]

    # Paired positive control: restamping node + cluster restores validity.
    pos = validate_manifest(
        _restamp_cluster(cluster), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors

    # Case 2: unrestamped embedded node drift fails node fingerprint, then cluster_topology_fp.
    drifted = _fresh_cluster()
    drifted["nodes"][0]["os"]["kernel_version"] = "7.2.0-generic"
    step1 = validate_manifest(drifted, semantic_checks=True, verify_fingerprints=True)
    assert step1.valid is False
    assert len(step1.errors) == 1
    assert step1.errors[0].startswith("fingerprint:")
    assert "$.nodes[0].fingerprints.software_fp mismatch" in step1.errors[0]

    drifted["nodes"][0] = stamp_node_fingerprints(drifted["nodes"][0])
    step2 = validate_manifest(drifted, semantic_checks=True, verify_fingerprints=True)
    assert step2.valid is False
    assert len(step2.errors) == 1
    assert step2.errors[0].startswith("fingerprint:")
    assert "$.cluster_topology_fp mismatch" in step2.errors[0]

    drifted["cluster_topology_fp"] = compute_cluster_topology_fp(drifted)
    assert validate_manifest(drifted, semantic_checks=True, verify_fingerprints=True).valid is True


@pytest.mark.parametrize(
    "tier",
    ["hardware_fp", "firmware_fp", "software_fp", "topology_fp", "roofline_fp"],
)
def test_node_fingerprint_every_tier_mismatch_rejected_and_paired_positive(tier: str) -> None:
    node = _fresh_node(0)
    node["fingerprints"][tier] = "0" * 64

    assert validate_manifest(node, semantic_checks=True, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert report.manifest_type == "node"
    assert len(report.errors) == 1
    assert report.errors[0].startswith("fingerprint:")
    assert f"$.fingerprints.{tier} mismatch" in report.errors[0]

    pos = validate_manifest(
        stamp_node_fingerprints(node), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


def test_node_fingerprint_roofline_null_mismatch_rejected_and_paired_positive() -> None:
    # Node with empirical_roofline present cannot store null roofline_fp.
    node_with_roofline = _fresh_node(0)
    node_with_roofline["fingerprints"]["roofline_fp"] = None
    r_null = validate_manifest(node_with_roofline, semantic_checks=True, verify_fingerprints=True)
    assert r_null.valid is False
    assert len(r_null.errors) == 1
    assert r_null.errors[0].startswith("fingerprint:")
    assert "$.fingerprints.roofline_fp mismatch" in r_null.errors[0]
    assert validate_manifest(stamp_node_fingerprints(node_with_roofline)).valid is True

    # Node with empirical_roofline=None cannot store a non-null roofline_fp digest.
    node_without_roofline = _fresh_node(2)
    node_without_roofline["fingerprints"]["roofline_fp"] = "0" * 64
    r_nonnull = validate_manifest(
        node_without_roofline, semantic_checks=True, verify_fingerprints=True
    )
    assert r_nonnull.valid is False
    assert len(r_nonnull.errors) == 1
    assert r_nonnull.errors[0].startswith("fingerprint:")
    assert "$.fingerprints.roofline_fp mismatch" in r_nonnull.errors[0]
    assert validate_manifest(stamp_node_fingerprints(node_without_roofline)).valid is True


def test_node_semantic_duplicate_core_group_id_rejected_and_paired_positive() -> None:
    node = _fresh_node(0)
    node["cpu"]["core_groups"][1]["group_id"] = "cg-pcores"
    node["cpu"]["numa_nodes"][0]["attached_core_groups"] = ["cg-pcores"]

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert "duplicate $.core_groups 'cg-pcores' at index 1" in report.errors[0]

    # Paired positive control: unique group_id referenced by NUMA node.
    node["cpu"]["core_groups"][1]["group_id"] = "cg-ecores-alt"
    node["cpu"]["numa_nodes"][0]["attached_core_groups"] = ["cg-pcores", "cg-ecores-alt"]
    pos = validate_manifest(
        stamp_node_fingerprints(node), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


def test_node_semantic_core_groups_logical_and_physical_sum_mismatch() -> None:
    # 1. total_logical_processors mismatch vs core_groups logical_processors sum.
    node_lp_total = _fresh_node(0)
    node_lp_total["cpu"]["total_logical_processors"] = 16
    assert validate_manifest(node_lp_total, semantic_checks=False, verify_fingerprints=False).valid
    r_lp_total = validate_manifest(node_lp_total, semantic_checks=True, verify_fingerprints=True)
    assert r_lp_total.valid is False
    assert len(r_lp_total.errors) == 1
    assert r_lp_total.errors[0].startswith("semantic:")
    assert (
        "$.cpu.core_groups logical_processors sum (14) != total_logical_processors (16)"
        in r_lp_total.errors[0]
    )

    # 2. Mutated core_groups logical_processors sum mismatch vs total_logical_processors.
    node_lp_group = _fresh_node(0)
    node_lp_group["cpu"]["core_groups"][0]["logical_processors"] = 8
    r_lp_group = validate_manifest(node_lp_group, semantic_checks=True, verify_fingerprints=True)
    assert r_lp_group.valid is False
    assert len(r_lp_group.errors) == 1
    assert r_lp_group.errors[0].startswith("semantic:")
    assert (
        "$.cpu.core_groups logical_processors sum (16) != total_logical_processors (14)"
        in r_lp_group.errors[0]
    )

    # Paired positive control: align total_logical_processors with core_groups sum.
    node_lp_group["cpu"]["total_logical_processors"] = 16
    pos_lp = validate_manifest(
        stamp_node_fingerprints(node_lp_group), semantic_checks=True, verify_fingerprints=True
    )
    assert pos_lp.valid is True, pos_lp.errors

    # 3. physical_cores sum mismatch vs core_id_reconciliation.canonical_physical_cores.
    node_phys = _fresh_node(0)
    node_phys["cpu"]["core_id_reconciliation"]["canonical_physical_cores"] = 12
    assert validate_manifest(node_phys, semantic_checks=False, verify_fingerprints=False).valid
    r_phys = validate_manifest(node_phys, semantic_checks=True, verify_fingerprints=True)
    assert r_phys.valid is False
    assert len(r_phys.errors) == 1
    assert r_phys.errors[0].startswith("semantic:")
    assert (
        "$.cpu.core_groups physical_cores sum (14) != "
        "core_id_reconciliation.canonical_physical_cores (12)" in r_phys.errors[0]
    )

    # Paired positive control: align core_groups physical_cores sum with reconciliation count.
    node_phys["cpu"]["core_groups"][0]["physical_cores"] = 4
    pos_phys = validate_manifest(
        stamp_node_fingerprints(node_phys), semantic_checks=True, verify_fingerprints=True
    )
    assert pos_phys.valid is True, pos_phys.errors


@pytest.mark.parametrize(
    ("node_idx", "bad_matrix", "expected_substr"),
    [
        (
            1,
            [[10, 21]],
            "$.cpu.numa_distance_matrix row count (1) != numa_nodes count (2)",
        ),
        (
            1,
            [[10, 21], [21, 10], [21, 21]],
            "$.cpu.numa_distance_matrix row count (3) != numa_nodes count (2)",
        ),
        (
            1,
            [[10, 21], [21]],
            "$.cpu.numa_distance_matrix[1] length != numa_nodes count (2)",
        ),
        (
            0,
            [[10, 21]],
            "$.cpu.numa_distance_matrix[0] length != numa_nodes count (1)",
        ),
    ],
)
def test_node_semantic_numa_distance_matrix_dimension_mismatches(
    node_idx: int, bad_matrix: list[list[int]], expected_substr: str
) -> None:
    node = _fresh_node(node_idx)
    valid_matrix = copy.deepcopy(node["cpu"]["numa_distance_matrix"])
    node["cpu"]["numa_distance_matrix"] = bad_matrix

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert expected_substr in report.errors[0]

    # Paired positive control: square N x N matrix matching numa_nodes count passes.
    node["cpu"]["numa_distance_matrix"] = valid_matrix
    pos = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert pos.valid is True, pos.errors


@pytest.mark.parametrize(
    ("node_idx", "numa_idx", "bad_group_id"),
    [
        (0, 0, "cg-nonexistent"),
        (1, 1, "cg-ghost-01"),
    ],
)
def test_node_semantic_numa_attached_core_groups_unknown_group_id(
    node_idx: int, numa_idx: int, bad_group_id: str
) -> None:
    node = _fresh_node(node_idx)
    original_groups = list(node["cpu"]["numa_nodes"][numa_idx]["attached_core_groups"])
    node["cpu"]["numa_nodes"][numa_idx]["attached_core_groups"].append(bad_group_id)

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert (
        f"$.cpu.numa_nodes[{numa_idx}].attached_core_groups references unknown group_id "
        f"{bad_group_id!r}" in report.errors[0]
    )

    # Paired positive control: restoring declared core group IDs passes.
    node["cpu"]["numa_nodes"][numa_idx]["attached_core_groups"] = original_groups
    pos = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert pos.valid is True, pos.errors


def test_node_semantic_duplicate_pcie_device_ref_rejected_and_paired_positive() -> None:
    node = _fresh_node(0)
    dup_dev = copy.deepcopy(node["pcie_devices"][0])
    node["pcie_devices"].append(dup_dev)

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert "duplicate $.pcie_devices 'pci-igpu-0' at index 4" in report.errors[0]

    # Paired positive control: unique device_ref passes when restamped.
    node["pcie_devices"][4]["device_ref"] = "pci-extra-0"
    pos = validate_manifest(
        stamp_node_fingerprints(node), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


@pytest.mark.parametrize("end_key", ["src_device_ref", "dst_device_ref"])
def test_node_semantic_intra_node_p2p_unknown_device_ref_rejected(end_key: str) -> None:
    node = _fresh_node(0)
    original_ref = node["intra_node_p2p_links"][0][end_key]
    node["intra_node_p2p_links"][0][end_key] = "pci-unknown-99"

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert (
        f"$.intra_node_p2p_links[0].{end_key} references unknown device_ref 'pci-unknown-99'"
        in report.errors[0]
    )

    # Paired positive control: restoring declared PCIe device_ref passes.
    node["intra_node_p2p_links"][0][end_key] = original_ref
    pos = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert pos.valid is True, pos.errors


def test_node_semantic_duplicate_accel_id_rejected_and_paired_positive() -> None:
    node = _fresh_node(0)
    node["accelerators"][1]["accel_id"] = "igpu-arl-0"

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert "duplicate $.accelerators 'igpu-arl-0' at index 1" in report.errors[0]

    # Paired positive control: unique accel_id passes when restamped.
    node["accelerators"][1]["accel_id"] = "npu-arl-1"
    pos = validate_manifest(
        stamp_node_fingerprints(node), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


def test_node_semantic_vulkan_unknown_heap_index_rejected_and_paired_positive() -> None:
    node = _fresh_node(0)
    node["accelerators"][0]["vulkan"]["memory_types"][1]["heap_index"] = 7

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert (
        "$.accelerators[0].vulkan.memory_types[1] references unknown heap_index 7"
        in report.errors[0]
    )

    # Paired positive control: declaring matching Vulkan heap_index resolves semantic rejection.
    extra_heap = copy.deepcopy(node["accelerators"][0]["vulkan"]["heaps"][0])
    extra_heap["heap_index"] = 7
    node["accelerators"][0]["vulkan"]["heaps"].append(extra_heap)
    pos = validate_manifest(
        stamp_node_fingerprints(node), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


def test_node_semantic_duplicate_nic_id_rejected_and_paired_positive() -> None:
    node = _fresh_node(0)
    node["network_interfaces"][1]["nic_id"] = "nic-usbc-0"

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert "duplicate $.network_interfaces 'nic-usbc-0' at index 1" in report.errors[0]

    # Paired positive control: unique nic_id passes when restamped.
    node["network_interfaces"][1]["nic_id"] = "nic-eth-1"
    pos = validate_manifest(
        stamp_node_fingerprints(node), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


def test_node_semantic_nic_device_ref_and_nonpci_could_not_look_boundary() -> None:
    # 1. Unknown pci-* device_ref under FOUND rejected.
    node_unknown = _fresh_node(0)
    node_unknown["network_interfaces"][1]["device_ref"] = "pci-missing-nic"
    assert validate_manifest(node_unknown, semantic_checks=False, verify_fingerprints=False).valid
    r_unknown = validate_manifest(node_unknown, semantic_checks=True, verify_fingerprints=True)
    assert r_unknown.valid is False
    assert len(r_unknown.errors) == 1
    assert r_unknown.errors[0].startswith("semantic:")
    assert (
        "$.network_interfaces[1].device_ref references unknown device_ref 'pci-missing-nic'"
        in r_unknown.errors[0]
    )

    # 2. nonpci-* device_ref under FOUND (not COULD_NOT_LOOK) is still rejected.
    node_nonpci_found = _fresh_node(0)
    node_nonpci_found["network_interfaces"][1]["device_ref"] = "nonpci-veth-0"
    r_nonpci_found = validate_manifest(
        node_nonpci_found, semantic_checks=True, verify_fingerprints=True
    )
    assert r_nonpci_found.valid is False
    assert len(r_nonpci_found.errors) == 1
    assert r_nonpci_found.errors[0].startswith("semantic:")
    assert (
        "$.network_interfaces[1].device_ref references unknown device_ref 'nonpci-veth-0'"
        in r_nonpci_found.errors[0]
    )

    # 3. Unknown pci-* device_ref even under COULD_NOT_LOOK is still rejected.
    node_pci_cnl = _fresh_node(0)
    nic_cnl = node_pci_cnl["network_interfaces"][1]
    nic_cnl["device_ref"] = "pci-missing-nic"
    nic_cnl["probe_envelope"]["status"] = "COULD_NOT_LOOK"
    nic_cnl["probe_envelope"]["count"] = None
    nic_cnl["probe_envelope"]["error_reason"] = "sysfs device symlink absent"
    assert validate_manifest(node_pci_cnl, semantic_checks=False, verify_fingerprints=False).valid
    r_pci_cnl = validate_manifest(node_pci_cnl, semantic_checks=True, verify_fingerprints=True)
    assert r_pci_cnl.valid is False
    assert len(r_pci_cnl.errors) == 1
    assert r_pci_cnl.errors[0].startswith("semantic:")
    assert (
        "$.network_interfaces[1].device_ref references unknown device_ref 'pci-missing-nic'"
        in r_pci_cnl.errors[0]
    )

    # Paired positive control: nonpci-* device_ref WITH COULD_NOT_LOOK is explicitly permitted.
    nic_cnl["device_ref"] = "nonpci-veth-0"
    pos = validate_manifest(
        stamp_node_fingerprints(node_pci_cnl), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors


@pytest.mark.parametrize("bad_gid", [2, 99])
def test_node_semantic_rdma_selected_gid_unusable_or_absent_and_paired_positive(
    bad_gid: int,
) -> None:
    node = _fresh_node(1)
    node["network_interfaces"][0]["rdma"]["selected_gid_index"] = bad_gid

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert (
        f"$.network_interfaces[0].rdma.selected_gid_index ({bad_gid}) "
        "is not marked usable_for_rocev2=true in gid_table" in report.errors[0]
    )

    # Paired positive controls: alternate usable RoCEv2 GID (1) and null selection both pass.
    for valid_gid in (1, None):
        node["network_interfaces"][0]["rdma"]["selected_gid_index"] = valid_gid
        pos = validate_manifest(
            stamp_node_fingerprints(node), semantic_checks=True, verify_fingerprints=True
        )
        assert pos.valid is True, pos.errors


def test_node_semantic_duplicate_erratum_id_rejected_and_paired_positive() -> None:
    node = _fresh_node(0)
    first_id = node["driver_errata"][0]["erratum_id"]
    node["driver_errata"][1]["erratum_id"] = first_id

    assert validate_manifest(node, semantic_checks=False, verify_fingerprints=False).valid

    report = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert report.valid is False
    assert len(report.errors) == 1
    assert report.errors[0].startswith("semantic:")
    assert f"duplicate $.driver_errata {first_id!r} at index 1" in report.errors[0]

    # Paired positive control: distinct erratum_id passes when restamped.
    node["driver_errata"][1]["erratum_id"] = "err-vk-single-heap-wc-alt"
    pos = validate_manifest(
        stamp_node_fingerprints(node), semantic_checks=True, verify_fingerprints=True
    )
    assert pos.valid is True, pos.errors
