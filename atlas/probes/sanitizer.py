"""Mandatory Rule 116 OPSEC sanitizer and leak scanner for Boylenet Atlas manifests."""

from __future__ import annotations

import getpass
import hashlib
import os
import platform
import re
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from atlas.schema import compute_cluster_topology_fp, compute_node_fingerprints

_ALLOWED_EMAIL_DOMAINS: Final[frozenset[str]] = frozenset(
    {"users.noreply.github.com", "users.noreply.gitlab.com"}
)
_IDENTIFIER_RE: Final[re.Pattern[str]] = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
_SKIP_TEXT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "manifest_type",
        "opsec_profile",
        "provenance",
        "probe_tier",
        "captured_at_utc",
        "calibrated_at_utc",
        "bdf",
        "vendor_device",
        "cpuid_signature",
        "cpuid_0x1a_core_type",
        "hardware_fp",
        "firmware_fp",
        "software_fp",
        "topology_fp",
        "roofline_fp",
        "cluster_topology_fp",
        "software_fp_at_calibration",
        "firmware_fp_at_calibration",
    }
)
_HASH_ID_FIELDS: Final[frozenset[str]] = frozenset(
    {"node_id", "cluster_id", "l2_segment", "nic_id"}
)


def _join_alts(parts: Sequence[tuple[str, ...]]) -> str:
    return "|".join("".join(seg) for seg in parts)


_PRIVATE_IPV4_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\d.])(?:"
    r"10\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|192\.168\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|169\.254\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|127\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r")(?!\.?\d)"
)

_IPV6_ADDR_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![0-9A-Fa-f:])(?:"
    r"(?:fe80|fc[0-9a-fA-F]{2}|fd[0-9a-fA-F]{2}):[0-9A-Fa-f:]+"
    r"|::ffff:(?:\d{1,3}\.){3}\d{1,3}"
    r"|::ffff:[0-9a-fA-F]{1,4}:[0-9a-fA-F]{1,4}"
    r"|::1"
    r"|(?:[0-9A-Fa-f]{1,4}:){4,7}[0-9A-Fa-f]{1,4}"
    r"|(?::[0-9A-Fa-f]{1,4}){2,}"
    r"|(?:[0-9A-Fa-f]{1,4}:){2,}:(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4})*)?"
    r")(?:%[A-Za-z0-9_.-]+)?(?![0-9A-Fa-f:])",
    re.IGNORECASE,
)

_PARTIAL_LAN_MASKED_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w.])(?:"
    r"(?:10|172|192)\.(?:(?:\d{1,3}|[xX*])\.){2}(?:\d{1,3}|[xX*])"
    r"|(?:[xX*]{1,3}\.){2,3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r")(?!\.?[A-Za-z0-9_])"
)
_PARTIAL_LAN_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:host|node|box|server|vm|machine|endpoint|worker|rack|cluster|lan|subnet|"
    r"gateway|router|nas|switch|on|at|to|from|via|ssh)\s+`?\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)`?(?!\.?\w)"
)
_PARTIAL_LAN_TICK_RE: Final[re.Pattern[str]] = re.compile(
    r"`\.(?:25[0-4]|2[0-4]\d|1\d\d|[1-9]\d?)`"
)

_INTERNAL_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_@/-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:lan|home\.arpa|internal|corp|localdomain|intranet|ts\.net)\b"
    r"|(?<![A-Za-z0-9_@/-])(?!(?:threading|self|cls)\.)"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+local\b(?!\s*\()",
    re.IGNORECASE,
)

_INTERNAL_USER_SSH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:ssh|scp|rsync|sftp)\s+(?:-[A-Za-z]\s+\S+\s+)*[a-z_][a-z0-9_-]*@[A-Za-z0-9._-]+"
)
_INTERNAL_USER_KNOWN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:"
    + _join_alts(
        (
            ("ro", "ot"),
            ("ubun", "tu"),
            ("ec2-", "user"),
            ("deb", "ian"),
            ("cen", "tos"),
            ("ad", "min"),
            ("vag", "rant"),
            ("lab", "user"),
        )
    )
    + r")@[A-Za-z0-9._-]+"
)
_INTERNAL_USER_SVC_RE: Final[re.Pattern[str]] = re.compile(r"\bsvc_[a-z0-9_]{2,}\b")
_INTERNAL_USER_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:username|ssh_user|host_user)\s*[:=]\s*[\"']"
    r"(?!(?:example|your_user|user|none)[\"'])"
    r"[a-z_][a-z0-9_.-]{2,}[\"']"
)

_POSIX_HOME_PREFIX: Final[str] = "/" + "(?:" + "ho" + "me|" + "Us" + "ers|" + "ro" + "ot)"
_VAR_TMP_PREFIX: Final[str] = "/var/" + "tmp"
_WIN_USERS_PREFIX: Final[str] = r"[A-Za-z]:\\" + "Us" + "ers" + r"\\"
_MNT_USERS_PREFIX: Final[str] = r"/mnt/[A-Za-z]/" + "Us" + "ers/"
_LOCAL_ABS_PATH_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:file://)?(?<![A-Za-z0-9_./]){_POSIX_HOME_PREFIX}/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._/-]*)?"
    rf"|file://{_POSIX_HOME_PREFIX}/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._/-]*)?"
    rf"|(?<![A-Za-z0-9_./]){_VAR_TMP_PREFIX}(?:/[A-Za-z0-9._/-]*)?"
    rf"|(?<![A-Za-z0-9_]){_WIN_USERS_PREFIX}[A-Za-z0-9._-]+(?:\\[A-Za-z0-9._\\-]*)?"
    rf"|(?<![A-Za-z0-9_./]){_MNT_USERS_PREFIX}[A-Za-z0-9._-]+(?:/[A-Za-z0-9._/-]*)?"
)

_MAC_ADDR_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![0-9A-Fa-f:-])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:-])"
    r"|(?<![0-9A-Fa-f:-])(?:[0-9A-Fa-f]{2}-){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:-])"
)

_GPU_UUID_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:GP" + r"U|MI" + r"G)-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

_SERIAL_KV_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b((?:product_|board_|chassis_|system_|device_|bios_)?serial(?:[\s_-]+number)?)"
    r"(\s*[:=]\s*)([\"']?)(?!<REDACTED_SERIAL>)[A-Za-z0-9._-]{4,}\3"
)

_SECRET_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    "|".join(
        (
            r"\bgh" + r"[pousr]_[A-Za-z0-9]{20,}",
            r"\bgithub_" + r"pat_[A-Za-z0-9_]{22,}",
            r"\bs" + r"k-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}",
            r"\b(?:" + r"AK" + r"IA|" + r"AS" + r"IA)[0-9A-Z]{16}\b",
            r"\bxo" + r"x[baprs]-[A-Za-z0-9-]{10,}",
            r"\bAI" + r"za[0-9A-Za-z_-]{30,}",
            r"\bh" + r"f_[A-Za-z0-9]{20,}",
            r"\bgl" + r"pat-[A-Za-z0-9_-]{20,}",
            r"-----BEG" + r"IN (?:[A-Z0-9 ]+ )?PRIV" + r"ATE KE" + r"Y-----",
        )
    )
)

_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})(?![A-Za-z0-9.-])"
)

_PENDING_TERM_PARTS: Final[tuple[tuple[str, ...], ...]] = (
    ("T", "BD"),
    ("TO", "DO"),
    ("FIX", "ME"),
    ("X", "XX"),
    ("PLACE", "HOLDER"),
    ("W", "IP"),
)
_PENDING_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_join_alts(_PENDING_TERM_PARTS)})\b"
)

_HYPE_TERM_PARTS: Final[tuple[tuple[str, ...], ...]] = (
    ("ground", "breaking"),
    ("revolu", "tionary"),
    ("game", r"[\s-]", "changing"),
    ("unpre", "cedented"),
    ("world", r"[\s-]", "class"),
    ("best", r"[\s-]", "in", r"[\s-]", "class"),
    ("silver", r"\s+", "bullet"),
    ("blazing(?:ly)?", r"\s+", "fast"),
    ("next", r"[\s-]", "gen"),
    ("paradigm", r"\s+", "shift"),
    ("syner", "gy"),
    ("disrup", "tive"),
    ("zero", r"\s+", "bugs"),
    ("10x", r"\s+", "faster"),
)
_BANNED_HYPE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?i)(?<![A-Za-z0-9_])(?:{_join_alts(_HYPE_TERM_PARTS)})(?![A-Za-z0-9_])"
)


@dataclass(frozen=True, slots=True)
class SanitizeContext:
    """Caller-supplied sensitive host/user/serial tokens to strip or hash."""

    extra_hostnames: tuple[str, ...] = ()
    extra_usernames: tuple[str, ...] = ()
    extra_serials: tuple[str, ...] = ()
    salt: str = "atlas-v1"

    @classmethod
    def from_local_host(cls, *, salt: str = "atlas-v1") -> SanitizeContext:
        """Collect current host identity strictly in memory for redaction."""
        host_candidates: set[str] = set()
        for fn in (socket.gethostname, platform.node, socket.getfqdn):
            try:
                val = fn().strip()
            except OSError:
                val = ""
            if val and val.lower() not in {"localhost", "localdomain"}:
                host_candidates.add(val)
                short = val.split(".", 1)[0].strip()
                if len(short) >= 3 and short.lower() not in {"localhost", "node", "host"}:
                    host_candidates.add(short)

        user_candidates: set[str] = set()
        for candidate in (
            os.environ.get("USER", ""),
            os.environ.get("LOGNAME", ""),
        ):
            cleaned = candidate.strip()
            if len(cleaned) >= 3 and cleaned.lower() not in {"root", "user", "none"}:
                user_candidates.add(cleaned)
        try:
            acct = getpass.getuser().strip()
            if len(acct) >= 3 and acct.lower() not in {"root", "user", "none"}:
                user_candidates.add(acct)
        except (OSError, KeyError):
            pass

        return cls(
            extra_hostnames=tuple(sorted(host_candidates)),
            extra_usernames=tuple(sorted(user_candidates)),
            extra_serials=(),
            salt=salt,
        )


@dataclass(frozen=True, slots=True)
class LeakFinding:
    """Single OPSEC finding reported by the Atlas built-in leak scanner."""

    rule: str
    path: str
    excerpt: str

    def to_dict(self) -> dict[str, str]:
        return {"rule": self.rule, "path": self.path, "excerpt": self.excerpt}


def hash_identifier(raw: str, *, prefix: str = "id", salt: str = "atlas-v1") -> str:
    """Return a deterministic schema-safe anonymous identifier."""
    digest = hashlib.sha256(f"{salt}:{prefix}:{raw}".encode()).hexdigest()[:12]
    safe_prefix = re.sub(r"[^a-zA-Z0-9_-]", "", prefix) or "id"
    return f"{safe_prefix}-{digest}"


def sanitize_bios_version(raw: str) -> str:
    """Strip build/serial/timestamp suffixes from DMI BIOS version strings."""
    cleaned = raw.strip()
    if not cleaned:
        return "UNKNOWN"
    vmware_match = re.match(r"^(VMW\d+\.\d+V)\b", cleaned)
    if vmware_match:
        return vmware_match.group(1)
    # Retain short family prefix before long numeric build/serial identifiers.
    parts = re.split(r"[.\s/_-]+", cleaned)
    if len(parts) >= 3 and any(len(p) >= 6 and p.isdigit() for p in parts[1:]):
        return f"{parts[0]}-{parts[1]}"[:64]
    if re.search(r"\d{8,}", cleaned):
        return "BIOS-REDACTED"
    return cleaned[:64]


def _word_regex(token: str, *, allow_dots: bool = False) -> re.Pattern[str]:
    if allow_dots:
        return re.compile(rf"(?i)(?<![A-Za-z0-9_.-]){re.escape(token)}(?!\.?[A-Za-z0-9_-])")
    return re.compile(rf"(?i)(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])")


def _redact_email(match: re.Match[str]) -> str:
    domain = match.group(1).lower()
    if domain in _ALLOWED_EMAIL_DOMAINS:
        return match.group(0)
    return "<REDACTED_EMAIL>"


def _redact_partial_masked(match: re.Match[str]) -> str:
    token = match.group(0)
    if any(ch in token for ch in "xX*"):
        return "<REDACTED_LAN>"
    return token


def sanitize_string(
    text: str,
    *,
    context: SanitizeContext | None = None,
    skip_extra_usernames: bool = False,
) -> str:
    """Strip private IPs, IPv6, MACs, UUIDs, secrets, paths, hostnames, emails, and serials."""
    ctx = SanitizeContext() if context is None else context
    out = text

    out = _SECRET_TOKEN_RE.sub("<REDACTED_SECRET>", out)
    out = _GPU_UUID_RE.sub("<REDACTED_UUID>", out)
    out = _MAC_ADDR_RE.sub("<REDACTED_MAC>", out)
    out = _LOCAL_ABS_PATH_RE.sub("<REDACTED_PATH>", out)
    out = _PRIVATE_IPV4_RE.sub("<REDACTED_IP>", out)
    out = _IPV6_ADDR_RE.sub("<REDACTED_IPV6>", out)
    out = _PARTIAL_LAN_MASKED_RE.sub(_redact_partial_masked, out)
    out = _PARTIAL_LAN_CUE_RE.sub("<REDACTED_LAN>", out)
    out = _PARTIAL_LAN_TICK_RE.sub("<REDACTED_LAN>", out)
    out = _INTERNAL_HOST_RE.sub("<REDACTED_HOST>", out)
    out = _INTERNAL_USER_SSH_RE.sub("<REDACTED_USER>", out)
    out = _INTERNAL_USER_KNOWN_RE.sub("<REDACTED_USER>", out)
    out = _INTERNAL_USER_SVC_RE.sub("<REDACTED_USER>", out)
    out = _INTERNAL_USER_ASSIGN_RE.sub("<REDACTED_USER>", out)
    out = _SERIAL_KV_RE.sub(r"\1\2<REDACTED_SERIAL>", out)
    out = _EMAIL_RE.sub(_redact_email, out)

    for serial in ctx.extra_serials:
        cleaned = serial.strip()
        if len(cleaned) >= 4:
            out = _word_regex(cleaned, allow_dots=True).sub("<REDACTED_SERIAL>", out)

    for host in ctx.extra_hostnames:
        cleaned = host.strip()
        if len(cleaned) >= 3:
            out = _word_regex(cleaned, allow_dots=True).sub("<REDACTED_HOST>", out)

    if not skip_extra_usernames:
        for user in ctx.extra_usernames:
            cleaned = user.strip()
            if len(cleaned) >= 3:
                out = _word_regex(cleaned, allow_dots=False).sub("<REDACTED_USER>", out)

    return out


def _sanitize_identifier_value(raw: str, *, field_name: str, context: SanitizeContext) -> str:
    prefix_map = {
        "node_id": "node",
        "cluster_id": "cluster",
        "l2_segment": "seg",
        "nic_id": "nic",
    }
    prefix = prefix_map.get(field_name, "id")
    # If already an anonymous hashed id of expected shape, keep it stable.
    if re.fullmatch(rf"{prefix}-[0-9a-f]{{12}}", raw):
        return raw
    if not _IDENTIFIER_RE.match(raw) or scan_text_opsec(raw, context=context):
        return hash_identifier(raw, prefix=prefix, salt=context.salt)
    return raw


def _sanitize_obj(obj: Any, *, context: SanitizeContext, field_name: str = "") -> Any:
    if isinstance(obj, str):
        if field_name in _SKIP_TEXT_FIELDS:
            return obj
        if field_name in _HASH_ID_FIELDS:
            return _sanitize_identifier_value(obj, field_name=field_name, context=context)
        if field_name == "bios_or_uefi_version":
            return sanitize_bios_version(sanitize_string(obj, context=context))
        if field_name == "distro":
            return sanitize_string(obj, context=context, skip_extra_usernames=True)
        return sanitize_string(obj, context=context)
    if isinstance(obj, list):
        return [_sanitize_obj(item, context=context, field_name=field_name) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_obj(item, context=context, field_name=field_name) for item in obj)
    if isinstance(obj, dict):
        result: dict[str, Any] = {}
        for key, value in obj.items():
            clean_key = sanitize_string(key, context=context) if isinstance(key, str) else key
            if clean_key == "opsec_profile":
                result[clean_key] = "PUBLIC_SANITIZED"
            else:
                result[clean_key] = _sanitize_obj(value, context=context, field_name=str(clean_key))
        return result
    return obj


def _remap_node_references(
    manifest: dict[str, Any],
    *,
    node_id_map: Mapping[str, str],
    nic_id_map: Mapping[tuple[str, str], str],
) -> None:
    for link in manifest.get("inter_node_links") or []:
        if not isinstance(link, dict):
            continue
        old_src_node = link.get("src_node_id")
        old_dst_node = link.get("dst_node_id")
        old_src_nic = link.get("src_nic_id")
        old_dst_nic = link.get("dst_nic_id")
        if isinstance(old_src_node, str) and old_src_node in node_id_map:
            link["src_node_id"] = node_id_map[old_src_node]
            if isinstance(old_src_nic, str) and (old_src_node, old_src_nic) in nic_id_map:
                link["src_nic_id"] = nic_id_map[(old_src_node, old_src_nic)]
        if isinstance(old_dst_node, str) and old_dst_node in node_id_map:
            link["dst_node_id"] = node_id_map[old_dst_node]
            if isinstance(old_dst_nic, str) and (old_dst_node, old_dst_nic) in nic_id_map:
                link["dst_nic_id"] = nic_id_map[(old_dst_node, old_dst_nic)]


def sanitize_manifest(
    manifest: Mapping[str, Any],
    *,
    context: SanitizeContext | None = None,
    force_hash_node_ids: bool = False,
) -> dict[str, Any]:
    """Sanitize a node or cluster manifest into PUBLIC_SANITIZED form and re-stamp hashes."""
    ctx = SanitizeContext() if context is None else context
    raw_copy: dict[str, Any] = _sanitize_obj(dict(manifest), context=ctx)
    raw_copy["opsec_profile"] = "PUBLIC_SANITIZED"

    if raw_copy.get("manifest_type") == "node":
        if force_hash_node_ids and isinstance(raw_copy.get("node_id"), str):
            raw_copy["node_id"] = hash_identifier(raw_copy["node_id"], prefix="node", salt=ctx.salt)
        raw_copy["fingerprints"] = compute_node_fingerprints(raw_copy)
        return raw_copy

    if raw_copy.get("manifest_type") == "cluster":
        node_id_map: dict[str, str] = {}
        nic_id_map: dict[tuple[str, str], str] = {}
        orig_nodes = manifest.get("nodes") or []
        new_nodes = raw_copy.get("nodes") or []
        for orig_n, new_n in zip(orig_nodes, new_nodes, strict=False):
            if not isinstance(orig_n, Mapping) or not isinstance(new_n, dict):
                continue
            orig_nid = orig_n.get("node_id")
            if force_hash_node_ids and isinstance(new_n.get("node_id"), str):
                new_n["node_id"] = hash_identifier(new_n["node_id"], prefix="node", salt=ctx.salt)
            if isinstance(orig_nid, str) and isinstance(new_n.get("node_id"), str):
                node_id_map[orig_nid] = new_n["node_id"]
                for orig_nic, new_nic in zip(
                    orig_n.get("network_interfaces") or [],
                    new_n.get("network_interfaces") or [],
                    strict=False,
                ):
                    if (
                        isinstance(orig_nic, Mapping)
                        and isinstance(new_nic, dict)
                        and isinstance(orig_nic.get("nic_id"), str)
                        and isinstance(new_nic.get("nic_id"), str)
                    ):
                        nic_id_map[(orig_nid, orig_nic["nic_id"])] = new_nic["nic_id"]
            new_n["fingerprints"] = compute_node_fingerprints(new_n)
        _remap_node_references(raw_copy, node_id_map=node_id_map, nic_id_map=nic_id_map)
        raw_copy["cluster_topology_fp"] = compute_cluster_topology_fp(raw_copy)

    return raw_copy


def _excerpt(text: str, limit: int = 100) -> str:
    stripped = text.strip().replace("\n", " ")
    return stripped if len(stripped) <= limit else stripped[: limit - 3] + "..."


def scan_text_opsec(
    text: str,
    *,
    path: str = "$",
    context: SanitizeContext | None = None,
    skip_extra_usernames: bool = False,
) -> list[LeakFinding]:
    """Check a text string for OPSEC leaks matching Rule 116 and boylenet-bench rules."""
    ctx = SanitizeContext() if context is None else context
    findings: list[LeakFinding] = []

    if _PRIVATE_IPV4_RE.search(text):
        findings.append(LeakFinding("private_ipv4", path, _excerpt(text)))
    if _IPV6_ADDR_RE.search(text):
        findings.append(LeakFinding("ipv6_address", path, _excerpt(text)))

    masked_hit = _PARTIAL_LAN_MASKED_RE.search(text)
    if (
        (masked_hit is not None and any(ch in masked_hit.group(0) for ch in "xX*"))
        or _PARTIAL_LAN_CUE_RE.search(text)
        or _PARTIAL_LAN_TICK_RE.search(text)
    ):
        findings.append(LeakFinding("partial_lan_octet", path, _excerpt(text)))

    if _INTERNAL_HOST_RE.search(text) or any(
        _word_regex(h, allow_dots=True).search(text)
        for h in ctx.extra_hostnames
        if len(h.strip()) >= 3
    ):
        findings.append(LeakFinding("internal_hostname", path, _excerpt(text)))

    if (
        _INTERNAL_USER_SSH_RE.search(text)
        or _INTERNAL_USER_KNOWN_RE.search(text)
        or _INTERNAL_USER_SVC_RE.search(text)
        or _INTERNAL_USER_ASSIGN_RE.search(text)
        or (
            not skip_extra_usernames
            and any(
                _word_regex(u, allow_dots=False).search(text)
                for u in ctx.extra_usernames
                if len(u.strip()) >= 3
            )
        )
    ):
        findings.append(LeakFinding("internal_username", path, _excerpt(text)))

    if _LOCAL_ABS_PATH_RE.search(text):
        findings.append(LeakFinding("local_abs_path", path, _excerpt(text)))
    if _MAC_ADDR_RE.search(text):
        findings.append(LeakFinding("mac_address", path, _excerpt(text)))
    if _GPU_UUID_RE.search(text):
        findings.append(LeakFinding("gpu_uuid", path, _excerpt(text)))
    if _SERIAL_KV_RE.search(text) or any(
        _word_regex(s, allow_dots=True).search(text)
        for s in ctx.extra_serials
        if len(s.strip()) >= 4
    ):
        findings.append(LeakFinding("serial_number", path, _excerpt(text)))
    if _SECRET_TOKEN_RE.search(text):
        findings.append(LeakFinding("secret_token", path, "<REDACTED_SECRET>"))
    if _PENDING_MARKER_RE.search(text):
        findings.append(LeakFinding("pending_marker", path, _excerpt(text)))
    if _BANNED_HYPE_RE.search(text):
        findings.append(LeakFinding("banned_hype", path, _excerpt(text)))
    for email_hit in _EMAIL_RE.finditer(text):
        if email_hit.group(1).lower() not in _ALLOWED_EMAIL_DOMAINS:
            findings.append(LeakFinding("non_noreply_email", path, _excerpt(text)))
            break

    return findings


def scan_manifest_opsec(
    obj: Any,
    *,
    path: str = "$",
    context: SanitizeContext | None = None,
    field_name: str = "",
) -> list[LeakFinding]:
    """Recursively scan all string keys and values in a parsed Atlas manifest for OPSEC leaks."""
    findings: list[LeakFinding] = []
    if isinstance(obj, str):
        findings.extend(
            scan_text_opsec(
                obj,
                path=path,
                context=context,
                skip_extra_usernames=(field_name == "distro"),
            )
        )
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            findings.extend(
                scan_text_opsec(key_str, path=f"{path}.<key:{key_str[:24]}>", context=context)
            )
            findings.extend(
                scan_manifest_opsec(
                    value, path=f"{path}.{key_str}", context=context, field_name=key_str
                )
            )
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            findings.extend(
                scan_manifest_opsec(
                    item, path=f"{path}[{idx}]", context=context, field_name=field_name
                )
            )
    return findings
