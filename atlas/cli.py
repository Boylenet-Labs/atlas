"""Command-line interface for Boylenet Atlas v0.1."""

from __future__ import annotations

import argparse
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
