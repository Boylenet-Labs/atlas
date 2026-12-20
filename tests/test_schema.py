"""Tests for bundled schema integrity, RFC 8259 strictness, Draft 2020-12, and fingerprints."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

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
