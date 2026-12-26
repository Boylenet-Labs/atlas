"""Command-line interface for Boylenet Atlas v0.1."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

from atlas.collector import probe_local_node
from atlas.diff import diff_manifests, format_diff_text
from atlas.nfd import export_nfd
from atlas.probes.sanitizer import SanitizeContext, scan_manifest_opsec
from atlas.schema import (
    StrictJsonError,
    dumps_strict_json,
    load_strict_json_file,
    validate_manifest,
)
from atlas.thermal_power_envelope import (
    EnvelopeValidationError,
    HardwareCapabilityEnvelope,
    dumps_strict_envelope_json,
    get_reference_envelope,
    parse_strict_envelope_json,
    validate_envelope_json,
)


def _cmd_probe(args: argparse.Namespace) -> int:
    if not args.local_mode:
        print("Error: only --local read-only probing is supported in v0.1.", file=sys.stderr)
        return 2

    manifest = probe_local_node(sanitize=bool(args.sanitize))
    rendered = dumps_strict_json(manifest, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(
            f"Wrote {manifest['opsec_profile']} {manifest['manifest_type']} manifest "
            f"to {out_path} (node_id={manifest['node_id']})."
        )
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    target = Path(args.file)
    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        print(f"FAIL: cannot read {target}: {exc}", file=sys.stderr)
        return 1

    try:
        parsed = load_strict_json_file(target)
    except StrictJsonError as exc:
        if args.json:
            print(dumps_strict_json({"valid": False, "errors": [f"rfc8259: {exc}"]}))
        else:
            print(f"FAIL (rfc8259): {exc}", file=sys.stderr)
        return 1

    report = validate_manifest(parsed, semantic_checks=not args.no_semantic_checks)
    opsec_findings = []
    opsec_status = "SKIPPED (LOCAL_RAW)"
    if not args.skip_opsec:
        ctx = SanitizeContext.from_local_host()
        if isinstance(parsed, dict) and parsed.get("opsec_profile") == "PUBLIC_SANITIZED":
            opsec_findings = scan_manifest_opsec(parsed, context=ctx)
            opsec_status = "OPSEC OK" if not opsec_findings else "OPSEC FAIL"
    else:
        opsec_status = "OPSEC SKIPPED (--skip-opsec)"

    ok = report.valid and len(opsec_findings) == 0
    if args.json:
        payload = report.to_dict()
        payload["opsec_status"] = opsec_status
        payload["opsec_finding_count"] = len(opsec_findings)
        payload["opsec_findings"] = [f.to_dict() for f in opsec_findings]
        payload["valid"] = ok
        print(dumps_strict_json(payload))
    elif ok:
        print(
            f"PASS: {target} ({report.manifest_type}, {len(raw_bytes)} bytes, "
            f"RFC 8259 + Draft 2020-12 + semantics + fingerprints + {opsec_status})"
        )
    else:
        for err in report.errors:
            print(f"FAIL: {err}", file=sys.stderr)
        for leak in opsec_findings:
            print(f"FAIL (opsec:{leak.rule}): {leak.path}: {leak.excerpt}", file=sys.stderr)
    return 0 if ok else 1


def _cmd_diff(args: argparse.Namespace) -> int:
    try:
        data_a = load_strict_json_file(args.manifest_a)
        data_b = load_strict_json_file(args.manifest_b)
    except (OSError, StrictJsonError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    report = diff_manifests(data_a, data_b)
    if args.json:
        print(dumps_strict_json(report.to_dict()))
    else:
        print(format_diff_text(report))
    return 0


def _cmd_export_nfd(args: argparse.Namespace) -> int:
    try:
        data = load_strict_json_file(args.file)
    except (OSError, StrictJsonError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    report = validate_manifest(data, semantic_checks=True)
    if not report.valid:
        for err in report.errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    exported = export_nfd(data)
    rendered = dumps_strict_json(exported, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote NFD/DRA preview to {out_path}.")
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_envelope_catalog(args: argparse.Namespace) -> int:
    try:
        envelope = get_reference_envelope(cooling_ceiling_w=args.cooling_ceiling_w)
    except EnvelopeValidationError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    rendered = envelope.to_json(indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        except OSError as exc:
            print(f"FAIL: cannot write {out_path}: {exc}", file=sys.stderr)
            return 1
        print(
            f"Wrote sanitized reference thermal-power envelope to {out_path} "
            f"(fingerprint={envelope.fingerprint_sha256()[:12]})."
        )
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_envelope_validate(args: argparse.Namespace) -> int:
    target = Path(args.file)
    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        if args.json:
            print(
                dumps_strict_envelope_json(
                    {
                        "valid": False,
                        "schema_version": None,
                        "fingerprint_sha256": None,
                        "error_count": 1,
                        "errors": [f"cannot read {target}: {exc}"],
                        "opsec_status": "SKIPPED (IO_ERROR)",
                        "opsec_finding_count": 0,
                        "opsec_findings": [],
                    }
                )
            )
        else:
            print(f"FAIL: cannot read {target}: {exc}", file=sys.stderr)
        return 1

    report = validate_envelope_json(raw_bytes)
    opsec_findings = []
    opsec_status = "OPSEC SKIPPED (--skip-opsec)"
    if not args.skip_opsec and report.valid:
        parsed = parse_strict_envelope_json(raw_bytes)
        ctx = SanitizeContext()
        opsec_findings = scan_manifest_opsec(parsed, context=ctx)
        opsec_status = "OPSEC OK" if not opsec_findings else "OPSEC FAIL"
    elif not args.skip_opsec:
        opsec_status = "SKIPPED (INVALID)"

    ok = report.valid and len(opsec_findings) == 0
    if args.json:
        payload = report.to_dict()
        payload["opsec_status"] = opsec_status
        payload["opsec_finding_count"] = len(opsec_findings)
        payload["opsec_findings"] = [f.to_dict() for f in opsec_findings]
        payload["valid"] = ok
        print(dumps_strict_envelope_json(payload))
    elif ok:
        fp_short = (report.fingerprint_sha256 or "")[:12]
        print(
            f"PASS: {target} ({report.schema_version}, {len(raw_bytes)} bytes, "
            f"fp={fp_short}, RFC 8259 + invariants + {opsec_status})"
        )
    else:
        for err in report.errors:
            print(f"FAIL: {err}", file=sys.stderr)
        for leak in opsec_findings:
            print(f"FAIL (opsec:{leak.rule}): {leak.path}: {leak.excerpt}", file=sys.stderr)
    return 0 if ok else 1


def _cmd_envelope_export_grid(args: argparse.Namespace) -> int:
    try:
        if args.file:
            raw_bytes = Path(args.file).read_bytes()
            envelope = HardwareCapabilityEnvelope.from_json(raw_bytes)
            if args.cooling_ceiling_w is not None:
                envelope = dataclasses.replace(envelope, cooling_ceiling_w=args.cooling_ceiling_w)
        else:
            envelope = get_reference_envelope(cooling_ceiling_w=args.cooling_ceiling_w)
    except (OSError, EnvelopeValidationError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    exported = envelope.export_for_grid_simulation()
    rendered = dumps_strict_envelope_json(exported, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered, encoding="utf-8")
        except OSError as exc:
            print(f"FAIL: cannot write {out_path}: {exc}", file=sys.stderr)
            return 1
        print(
            f"Wrote grid simulation export to {out_path} "
            f"(source_fp={envelope.fingerprint_sha256()[:12]})."
        )
    else:
        sys.stdout.write(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `atlas` CLI parser."""
    parser = argparse.ArgumentParser(
        prog="atlas",
        description="Boylenet Atlas v0.1 — hardware capability & topology manifests.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Run a read-only local Tier 0 inventory probe.")
    p_probe.add_argument(
        "--local",
        dest="local_mode",
        action="store_true",
        help="Probe the local host read-only (zero GPU touches, zero remote SSH).",
    )
    p_probe.add_argument(
        "--sanitize",
        action="store_true",
        default=True,
        help="Apply Rule 116 OPSEC sanitization (enabled by default).",
    )
    p_probe.add_argument("--out", help="Write JSON manifest to file instead of stdout.")
    p_probe.set_defaults(func=_cmd_probe)

    p_val = sub.add_parser(
        "validate",
        help="Validate strict RFC 8259 JSON, Draft 2020-12 schema, semantics, and OPSEC.",
    )
    p_val.add_argument("file", help="Path to an Atlas node or cluster JSON manifest.")
    p_val.add_argument("--no-semantic-checks", action="store_true")
    p_val.add_argument("--skip-opsec", action="store_true")
    p_val.add_argument("--json", action="store_true", help="Emit strict JSON report.")
    p_val.set_defaults(func=_cmd_validate)

    p_diff = sub.add_parser(
        "diff", help="Diff capabilities, masking, and errata between manifests."
    )
    p_diff.add_argument("manifest_a", help="Baseline manifest JSON.")
    p_diff.add_argument("manifest_b", help="Candidate manifest JSON.")
    p_diff.add_argument("--json", action="store_true", help="Emit strict JSON diff report.")
    p_diff.set_defaults(func=_cmd_diff)

    p_nfd = sub.add_parser("export-nfd", help="Export Kubernetes NFD/DRA feature label preview.")
    p_nfd.add_argument("file", help="Path to a validated Atlas manifest JSON.")
    p_nfd.add_argument("--out", help="Write preview JSON to file instead of stdout.")
    p_nfd.set_defaults(func=_cmd_export_nfd)

    p_env = sub.add_parser(
        "envelope",
        help="Advisory sanitized hardware thermal-power envelope profiles and grid export.",
    )
    env_sub = p_env.add_subparsers(dest="envelope_command", required=True)

    p_env_cat = env_sub.add_parser(
        "catalog",
        help="Emit the sanitized commercial reference thermal-power envelope JSON.",
    )
    p_env_cat.add_argument(
        "--cooling-ceiling-w",
        type=float,
        default=None,
        help="Optional positive aggregate cooling ceiling in Watts.",
    )
    p_env_cat.add_argument("--out", help="Write envelope JSON to file instead of stdout.")
    p_env_cat.set_defaults(func=_cmd_envelope_catalog)

    p_env_val = env_sub.add_parser(
        "validate",
        help="Validate a thermal-power capability envelope JSON file strictly.",
    )
    p_env_val.add_argument("file", help="Path to a thermal-power capability envelope JSON.")
    p_env_val.add_argument("--skip-opsec", action="store_true")
    p_env_val.add_argument("--json", action="store_true", help="Emit strict JSON report.")
    p_env_val.set_defaults(func=_cmd_envelope_validate)

    p_env_grid = env_sub.add_parser(
        "export-grid",
        help="Export portable grid-simulation JSON from an envelope file or reference catalog.",
    )
    p_env_grid.add_argument(
        "--file",
        default=None,
        help="Optional path to a thermal-power envelope JSON (defaults to reference catalog).",
    )
    p_env_grid.add_argument(
        "--cooling-ceiling-w",
        type=float,
        default=None,
        help="Optional positive aggregate cooling ceiling in Watts.",
    )
    p_env_grid.add_argument("--out", help="Write grid export JSON to file instead of stdout.")
    p_env_grid.set_defaults(func=_cmd_envelope_export_grid)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
