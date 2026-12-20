"""Rule 7 OPSEC leak-injection negative tests and sanitizer verification."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from atlas.probes.sanitizer import (
    SanitizeContext,
    sanitize_bios_version,
    sanitize_manifest,
    sanitize_string,
    scan_manifest_opsec,
    scan_text_opsec,
)
from atlas.schema import validate_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CLUSTER_PATH = REPO_ROOT / "examples" / "sample_heterogeneous_cluster.json"


def _dynamic_leaks() -> dict[str, str]:
    """Assemble synthetic leaks dynamically so source stays OPSEC-clean."""
    return {
        "private_ipv4": "host addr " + ".".join(("10", "20", "30", "40")),
        "ipv6_address": "gid " + "fe80" + "::0202:c9ff:fe00:0001",
        "mac_address": "mac=" + ":".join(("de", "ad", "be", "ef", "00", "11")),
        "gpu_uuid": "uuid=" + "GP" + "U-" + "abcdef01-2345-6789-abcd-ef0123456789",
        "local_abs_path": "path=" + "/" + "ho" + "me/" + "alice/proj",
        "var_tmp_path": "scratch=" + "/var/" + "tmp/atlas-run-42",
        "internal_hostname": "peer=" + "labbox." + "home.arpa",
        "serial_number": "product_serial" + "=SN987654321XYZ",
        "non_noreply_email": "owner=" + "alice" + "@" + "company.example",
        "secret_token": "tok=" + "gh" + "p_" + ("Ab12" * 6),
        "partial_lan_octet": "node " + "." + "42 online",
        "internal_username": "cmd=" + "s" + "sh " + "lab" + "user" + "@" + "srv.example",
    }


def test_sanitizer_strips_every_injected_leak_class() -> None:
    ctx = SanitizeContext(
        extra_hostnames=("myinternalhost",),
        extra_usernames=("testacct",),
        extra_serials=("ASSET-554433",),
    )
    leaks = _dynamic_leaks()
    leaks["extra_host"] = "running on myinternalhost today"
    leaks["extra_user"] = "invoked by testacct in session"
    leaks["extra_serial"] = "tag ASSET-554433 attached"

    for label, sample in leaks.items():
        # Positive control: scanner MUST catch the raw leak first!
        raw_hits = scan_text_opsec(sample, context=ctx)
        assert raw_hits, f"Scanner failed to catch injected leak {label!r}: {sample!r}"

        # Sanitized text MUST have zero OPSEC findings!
        cleaned = sanitize_string(sample, context=ctx)
        post_hits = scan_text_opsec(cleaned, context=ctx)
        assert not post_hits, (
            f"Residual leak after sanitize for {label!r}: {cleaned!r} -> {post_hits}"
        )


def test_sanitize_bios_version_strips_build_suffix() -> None:
    assert sanitize_bios_version("VMW201.00V.25674935.B64.2608112220") == "VMW201.00V"
    assert sanitize_bios_version("202612019999") == "BIOS-REDACTED"


def test_sanitize_manifest_cleans_injected_fields_and_preserves_schema() -> None:
    cluster = json.loads(SAMPLE_CLUSTER_PATH.read_text(encoding="utf-8"))
    dirty = copy.deepcopy(cluster["nodes"][0])
    dirty["node_id"] = "buildbox." + "home.arpa"
    dirty["opsec_profile"] = "LOCAL_RAW"
    dirty["notes"] = " | ".join(_dynamic_leaks().values())
    dirty["notes"] += " host=secretbox"

    ctx = SanitizeContext(extra_hostnames=("secretbox",))
    # Rule 7 positive control: dirty manifest MUST fail leak scanner!
    assert len(scan_manifest_opsec(dirty, context=ctx)) >= 10

    cleaned = sanitize_manifest(dirty, context=ctx, force_hash_node_ids=True)
    assert cleaned["opsec_profile"] == "PUBLIC_SANITIZED"
    assert cleaned["node_id"].startswith("node-")
    assert "secretbox" not in json.dumps(cleaned)
    assert scan_manifest_opsec(cleaned, context=ctx) == []
    assert validate_manifest(cleaned, semantic_checks=True).valid


def test_reference_cluster_has_zero_opsec_findings() -> None:
    cluster = json.loads(SAMPLE_CLUSTER_PATH.read_text(encoding="utf-8"))
    assert scan_manifest_opsec(cluster) == []


def test_b1_b10_and_low_sanitizer_regressions() -> None:
    # B1: trailing sentence period after private IPv4 and masked LAN (purely synthetic IPs).
    ip_sentence = "captured from " + ".".join(("10", "99", "200", "11")) + "."
    assert scan_text_opsec(ip_sentence)
    assert sanitize_string(ip_sentence) == "captured from <REDACTED_IP>."

    masked_sentence = "host " + ".".join(("10", "x", "x", "1")) + "."
    assert scan_text_opsec(masked_sentence)
    assert sanitize_string(masked_sentence) == "host <REDACTED_LAN>."

    # B10: Windows Users path.
    win_path = "C:\\" + "Us" + "ers\\alice\\file.txt"
    assert scan_text_opsec(win_path)
    assert sanitize_string(win_path) == "<REDACTED_PATH>"

    # LOW: file:// URI path, trailing backtick cue, dict keys, distro safe from username collision.
    file_uri = "file://" + "/" + "ho" + "me/alice/secret.txt"
    assert scan_text_opsec(file_uri)
    assert sanitize_string(file_uri) == "<REDACTED_PATH>"

    tick_cue = "node `." + "255" + "`"
    assert sanitize_string(tick_cue) == "<REDACTED_LAN>"

    key_ip = ".".join(("10", "99", "200", "22"))
    key_obj = {key_ip: "clean", "distro": "Ubuntu 26.04 LTS"}
    assert scan_manifest_opsec(key_obj)
    ctx_u = SanitizeContext(extra_usernames=("ubuntu",))
    sanitized_obj = sanitize_manifest(key_obj, context=ctx_u)
    assert sanitized_obj["distro"] == "Ubuntu 26.04 LTS"
    assert key_ip not in json.dumps(sanitized_obj)
