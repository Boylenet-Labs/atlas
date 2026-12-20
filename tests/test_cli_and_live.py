"""End-to-end CLI tests and live read-only local Hub probe verification."""

from __future__ import annotations

import getpass
import json
import os
import platform
import socket
from pathlib import Path

from atlas.cli import main
from atlas.probes.sanitizer import SanitizeContext, scan_manifest_opsec
from atlas.schema import validate_manifest_json

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CLUSTER_PATH = REPO_ROOT / "examples" / "sample_heterogeneous_cluster.json"


def test_cli_live_local_probe_sanitized_no_leaks(tmp_path: Path) -> None:
    out_file = tmp_path / "local_node.json"
    rc = main(["probe", "--local", "--sanitize", "--out", str(out_file)])
    assert rc == 0
    raw = out_file.read_text(encoding="utf-8")

    # Strict schema + RFC 8259 + semantic validation.
    report = validate_manifest_json(raw, semantic_checks=True)
    assert report.valid, report.errors
    assert report.manifest_type == "node"

    parsed = json.loads(raw)
    assert parsed["opsec_profile"] == "PUBLIC_SANITIZED"
    assert parsed["provenance"] == "LIVE_PROBE"
    assert parsed["probe_tier"] == "PASSIVE_INVENTORY"
    assert parsed["node_id"].startswith("node-")
    assert parsed["cpu"]["total_logical_processors"] >= 1
    assert parsed["cpu"]["numa_nodes"][0]["memory_gib"] > 0

    # Ensure live host identity (hostname, username, home dir) never leaked!
    ctx = SanitizeContext.from_local_host()
    assert scan_manifest_opsec(parsed, context=ctx) == []
    lower_raw = raw.lower()
    host = socket.gethostname().strip().lower()
    if len(host) >= 3 and host not in {"localhost", "node", "host"}:
        assert host not in lower_raw
    node_name = platform.node().strip().lower()
    if len(node_name) >= 3 and node_name not in {"localhost", "node", "host"}:
        assert node_name not in lower_raw
    user = (os.environ.get("USER") or getpass.getuser()).strip().lower()
    if len(user) >= 3 and user not in {"root", "user"}:
        assert user not in lower_raw


def test_cli_validate_diff_export_nfd(tmp_path: Path, capsys: object) -> None:
    import pytest

    assert isinstance(capsys, pytest.CaptureFixture)
    # Validate reference sample cluster via CLI.
    assert main(["validate", str(SAMPLE_CLUSTER_PATH), "--json"]) == 0
    _ = capsys.readouterr()

    # Validate invalid duplicate-key JSON fails closed.
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    assert main(["validate", str(bad_file)]) == 1
    _ = capsys.readouterr()

    # Diff sample cluster against itself succeeds with 0 findings.
    from atlas.diff import diff_manifests

    sample_data = json.loads(SAMPLE_CLUSTER_PATH.read_text(encoding="utf-8"))
    assert diff_manifests(sample_data, sample_data).findings == ()
    assert main(["diff", str(SAMPLE_CLUSTER_PATH), str(SAMPLE_CLUSTER_PATH), "--json"]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["finding_count"] == 0

    # LOW: LOCAL_RAW validation must NOT report OPSEC OK.
    raw_node = json.loads(json.dumps(sample_data["nodes"][0]))
    raw_node["opsec_profile"] = "LOCAL_RAW"
    raw_path = tmp_path / "local_raw.json"
    raw_path.write_text(json.dumps(raw_node), encoding="utf-8")
    assert main(["validate", str(raw_path), "--json"]) == 0
    raw_out = json.loads(capsys.readouterr().out)
    assert raw_out["opsec_status"] == "SKIPPED (LOCAL_RAW)"

    # Export NFD/DRA preview to file.
    nfd_out = tmp_path / "nfd.json"
    assert main(["export-nfd", str(SAMPLE_CLUSTER_PATH), "--out", str(nfd_out)]) == 0
    nfd_data = json.loads(nfd_out.read_text(encoding="utf-8"))
    assert nfd_data["kind"] == "AtlasClusterNfdDraPreview"
    assert len(nfd_data["nodes"]) == 3


def test_cli_probe_requires_local_flag() -> None:
    assert main(["probe"]) == 2
