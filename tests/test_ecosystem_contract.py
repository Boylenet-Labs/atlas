"""Contract tests for optional ``boylenet.ecosystem.v1`` capability discovery."""

from __future__ import annotations

import ast
import copy
import getpass
import importlib
import os
import platform
import re
import socket
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import pytest
from atlas import __version__
from atlas.ecosystem import (
    CAPABILITY_SCHEMA_VERSION,
    ENTRY_POINT_GROUP,
    PROJECT_ID,
    SOURCE_SCHEMA,
    get_capability,
)
from atlas.probes.sanitizer import SanitizeContext, scan_manifest_opsec
from atlas.schema import dumps_strict_json, parse_strict_json
from jsonschema import Draft202012Validator

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
PYPROJECT_PATH: Final[Path] = REPO_ROOT / "pyproject.toml"
ECOSYSTEM_MODULE_PATH: Final[Path] = REPO_ROOT / "atlas" / "ecosystem.py"

# Exact mirror of boylenet.ecosystem.capability.v1 (Draft 2020-12) so Atlas tests
# verify contract conformance standalone with zero runtime dependency on siblings.
CAPABILITY_V1_SCHEMA: Final[dict[str, Any]] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://boylenet-labs.github.io/schemas/boylenet.ecosystem.capability.v1.schema.json",
    "title": "Boylenet Ecosystem Capability Manifest v1",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "project_id",
        "version",
        "role",
        "execution_mode",
        "side_effects",
        "consumes_schemas",
        "produces_schemas",
        "power_meter_sources",
        "legacy_adapted",
        "source_schema",
        "notes",
    ],
    "properties": {
        "schema_version": {"const": "boylenet.ecosystem.capability.v1"},
        "project_id": {
            "type": "string",
            "pattern": r"^[a-z0-9][a-z0-9._-]{1,63}$",
        },
        "version": {
            "type": "string",
            "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$",
        },
        "role": {
            "type": "string",
            "enum": [
                "topology",
                "power_admission",
                "workload_runtime",
                "benchmark_verifier",
                "public_observatory",
                "adapter",
            ],
        },
        "execution_mode": {
            "type": "string",
            "enum": ["simulation_only", "offline_analysis", "live_optional"],
        },
        "side_effects": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "network_egress",
                "live_hardware_mutation",
                "subprocess_execution",
            ],
            "properties": {
                "network_egress": {"type": "boolean"},
                "live_hardware_mutation": {"type": "boolean"},
                "subprocess_execution": {"type": "boolean"},
            },
        },
        "consumes_schemas": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 128},
            "uniqueItems": True,
        },
        "produces_schemas": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 128},
            "uniqueItems": True,
        },
        "power_meter_sources": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "rapl_pkg",
                    "rapl_psys",
                    "nvml_board",
                    "wall_ups",
                    "pdu_outlet",
                    "redfish_psu",
                    "external_wall_meter",
                ],
            },
            "uniqueItems": True,
        },
        "legacy_adapted": {"type": "boolean"},
        "source_schema": {"type": ["string", "null"], "maxLength": 128},
        "notes": {"type": "string", "maxLength": 512},
    },
    "allOf": [
        {
            "if": {"properties": {"execution_mode": {"const": "simulation_only"}}},
            "then": {
                "properties": {
                    "side_effects": {
                        "properties": {
                            "network_egress": {"const": False},
                            "live_hardware_mutation": {"const": False},
                            "subprocess_execution": {"const": False},
                        }
                    }
                }
            },
        },
        {
            "if": {"properties": {"project_id": {"const": "boylenet-grid"}}},
            "then": {"properties": {"execution_mode": {"const": "simulation_only"}}},
        },
    ],
}

_FORBIDDEN_SIBLING_AND_THIRD_PARTY_ROOTS: Final[frozenset[str]] = frozenset(
    {
        "boylenet_ecosystem",
        "boylenet_grid",
        "grid",
        "boylenet_bench",
        "boylenet_observatory_pub",
        "fabric",
        "triad",
        "multipath",
        "boylenet_multipath",
        "turing",
        "boylenet_turing",
        "bulk_downloader",
        "jsonschema",
    }
)

_FORBIDDEN_SECRET_KEY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "api_key",
        "access_token",
        "private_key",
        "password",
        "secret",
        "ssh_key",
        "mac_address",
        "bmc_ip",
        "mgmt_ip",
        "host_ip",
        "internal_ip",
    }
)


class _ImportBlocker:
    """``sys.meta_path`` hook blocking sibling and non-stdlib imports."""

    def __init__(self, blocked_roots: frozenset[str]) -> None:
        self._blocked_roots = blocked_roots
        self.blocked_attempts: list[str] = []

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        root = fullname.split(".", 1)[0]
        if root in self._blocked_roots:
            self.blocked_attempts.append(fullname)
            raise ModuleNotFoundError(
                f"blocked forbidden import in standalone test: {fullname}",
                name=fullname,
            )
        return None


def _load_pyproject() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def test_ecosystem_module_is_pure_stdlib_and_zero_sibling_runtime_deps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``atlas.ecosystem`` uses pure stdlib, zero sibling imports, and zero I/O or subprocesses."""
    source = ECOSYSTEM_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ECOSYSTEM_MODULE_PATH))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    allowed_roots = set(sys.stdlib_module_names) | {"atlas"}
    unexpected = imported_roots - allowed_roots
    assert not unexpected, f"non-stdlib imports in atlas/ecosystem.py: {sorted(unexpected)}"
    assert "boylenet_ecosystem" not in imported_roots

    pyproject = _load_pyproject()
    deps = list(pyproject["project"].get("dependencies", []))
    for group_deps in (pyproject["project"].get("optional-dependencies") or {}).values():
        deps.extend(group_deps)
    assert all("boylenet-ecosystem" not in dep.lower() for dep in deps)

    # Prove isolated runtime import & execution with all sibling packages & jsonschema blocked.
    blocker = _ImportBlocker(_FORBIDDEN_SIBLING_AND_THIRD_PARTY_ROOTS)
    saved_module = sys.modules.pop("atlas.ecosystem", None)
    sys.meta_path.insert(0, blocker)
    try:
        fresh_mod = importlib.import_module("atlas.ecosystem")
        assert blocker.blocked_attempts == []

        def _forbid(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("get_capability() must not invoke subprocesses or host lookups")

        monkeypatch.setattr(subprocess, "run", _forbid)
        monkeypatch.setattr(subprocess, "Popen", _forbid)
        monkeypatch.setattr(socket, "gethostname", _forbid)
        monkeypatch.setattr(socket, "getfqdn", _forbid)
        monkeypatch.setattr(platform, "node", _forbid)

        cap_a = fresh_mod.get_capability()
        cap_b = fresh_mod.get_capability()
        assert cap_a == cap_b
        assert cap_a is not cap_b
        assert cap_a["side_effects"] is not cap_b["side_effects"]
        assert cap_a["consumes_schemas"] is not cap_b["consumes_schemas"]
        assert cap_a["produces_schemas"] is not cap_b["produces_schemas"]
        assert cap_a["power_meter_sources"] is not cap_b["power_meter_sources"]

        # Mutating caller copy must not affect subsequent calls.
        cap_a["side_effects"]["network_egress"] = True
        cap_a["consumes_schemas"].append("mutated.v1")
        cap_a["notes"] = "mutated"
        assert fresh_mod.get_capability() == cap_b
        assert blocker.blocked_attempts == []
    finally:
        sys.meta_path.remove(blocker)
        if saved_module is not None:
            sys.modules["atlas.ecosystem"] = saved_module


def test_capability_conforms_strictly_to_v1_schema_and_honest_semantics() -> None:
    """``get_capability()`` matches ``boylenet.ecosystem.capability.v1`` exactly."""
    Draft202012Validator.check_schema(CAPABILITY_V1_SCHEMA)
    validator = Draft202012Validator(CAPABILITY_V1_SCHEMA)

    cap = get_capability()
    errors = list(validator.iter_errors(cap))
    assert errors == [], [e.message for e in errors]

    expected_keys = set(CAPABILITY_V1_SCHEMA["required"])
    assert set(cap.keys()) == expected_keys
    assert set(cap["side_effects"].keys()) == {
        "network_egress",
        "live_hardware_mutation",
        "subprocess_execution",
    }

    # Strict types (booleans must not be plain ints).
    assert type(cap["legacy_adapted"]) is bool
    for flag_val in cap["side_effects"].values():
        assert type(flag_val) is bool

    pyproject = _load_pyproject()
    assert cap["schema_version"] == CAPABILITY_SCHEMA_VERSION == "boylenet.ecosystem.capability.v1"
    assert cap["project_id"] == PROJECT_ID == pyproject["project"]["name"] == "boylenet-atlas"
    assert cap["version"] == __version__ == pyproject["project"]["version"]
    assert cap["role"] == "topology"
    assert cap["execution_mode"] == "offline_analysis"
    assert cap["side_effects"] == {
        "network_egress": False,
        "live_hardware_mutation": False,
        "subprocess_execution": True,
    }
    assert cap["consumes_schemas"] == [SOURCE_SCHEMA] == ["atlas.v1"]
    assert cap["produces_schemas"] == [SOURCE_SCHEMA] == ["atlas.v1"]
    assert cap["power_meter_sources"] == []
    assert cap["legacy_adapted"] is False
    assert cap["source_schema"] == SOURCE_SCHEMA == "atlas.v1"

    notes = cap["notes"]
    assert isinstance(notes, str) and 0 < len(notes) <= 512
    lower_notes = notes.lower()
    assert "offline_analysis" in lower_notes
    assert "validate" in lower_notes
    assert "diff" in lower_notes
    assert "export-nfd" in lower_notes
    assert "probe" in lower_notes
    assert "lscpu" in lower_notes
    assert "rdma" in lower_notes
    assert "hostname" in lower_notes
    assert "read-only" in lower_notes

    # Strict RFC 8259 JSON round-trip.
    encoded = dumps_strict_json(cap)
    assert parse_strict_json(encoded) == cap

    # Rule 7 negative controls: schema MUST reject violations.
    extra_key = copy.deepcopy(cap)
    extra_key["unexpected_field"] = True
    assert list(validator.iter_errors(extra_key))

    bad_role = copy.deepcopy(cap)
    bad_role["role"] = "unknown_role"
    assert list(validator.iter_errors(bad_role))

    sim_with_subproc = copy.deepcopy(cap)
    sim_with_subproc["execution_mode"] = "simulation_only"
    assert list(validator.iter_errors(sim_with_subproc))

    grid_non_sim = copy.deepcopy(cap)
    grid_non_sim["project_id"] = "boylenet-grid"
    grid_non_sim["execution_mode"] = "offline_analysis"
    assert list(validator.iter_errors(grid_non_sim))


def test_capability_and_source_are_opsec_clean() -> None:
    """Capability payload and module source contain no home paths, RFC1918 IPs, or secrets."""
    cap = get_capability()
    ctx = SanitizeContext.from_local_host()
    assert scan_manifest_opsec(cap, context=ctx) == []

    serialized = dumps_strict_json(cap)
    module_source = ECOSYSTEM_MODULE_PATH.read_text(encoding="utf-8")

    # Verify no forbidden secret key names appear in the capability payload.
    def _collect_keys(obj: Any) -> set[str]:
        keys: set[str] = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                keys.add(str(k).lower())
                keys.update(_collect_keys(v))
        elif isinstance(obj, list):
            for item in obj:
                keys.update(_collect_keys(item))
        return keys

    assert not (_collect_keys(cap) & _FORBIDDEN_SECRET_KEY_NAMES)

    home_re = re.compile(
        r"(?i)(?<![A-Za-z0-9_])/(?:" + "ho" + "me|" + "Us" + "ers)/[A-Za-z0-9._-]+"
    )
    rfc1918_re = re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?!\d)"
    )
    secret_re = re.compile(
        "|".join(
            (
                r"\bgh" + r"[pousr]_[A-Za-z0-9]{20,}\b",
                r"\bs" + r"k-[A-Za-z0-9_-]{20,}\b",
                r"\bAK" + r"IA[0-9A-Z]{16}\b",
                r"-----BEG"
                + r"IN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIV"
                + r"ATE KE"
                + r"Y-----",
            )
        )
    )
    internal_dns_re = re.compile(r"(?i)\b[a-z0-9-]+\.(?:local|lan|home\.arpa|internal|corp)\b")

    local_home = str(Path.home())
    local_user = (os.environ.get("USER") or getpass.getuser()).strip().lower()
    local_host = socket.gethostname().strip().lower()

    for label, text in (("capability_json", serialized), ("ecosystem_source", module_source)):
        assert not home_re.search(text), f"home path leak in {label}"
        assert not rfc1918_re.search(text), f"RFC1918 IP leak in {label}"
        assert not secret_re.search(text), f"secret token leak in {label}"
        assert not internal_dns_re.search(text), f"internal DNS suffix leak in {label}"
        assert local_home not in text, f"active HOME leaked in {label}"
        if len(local_user) >= 3 and local_user not in {"root", "user"}:
            assert local_user not in text.lower(), f"active USER leaked in {label}"
        if len(local_host) >= 3 and local_host not in {"localhost", "node", "host"}:
            assert local_host not in text.lower(), f"active hostname leaked in {label}"

    # Rule 7 positive control: dynamically assembled leaks MUST be caught by OPSEC scanner.
    synthetic_leaks = {
        "home_path": "/" + "ho" + "me/testuser/repo",
        "rfc1918_ip": ".".join(("10", "20", "30", "40")),
        "secret_token": "gh" + "p_" + ("Ab12" * 6),
    }
    for leak_name, leak_val in synthetic_leaks.items():
        dirty = copy.deepcopy(cap)
        dirty["notes"] = f"synthetic {leak_val}"
        assert scan_manifest_opsec(dirty, context=ctx), f"OPSEC scanner missed {leak_name}"


def test_entry_point_registration_and_metadata_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``pyproject.toml`` registers ``boylenet.ecosystem.v1`` and resolves cleanly."""
    pyproject = _load_pyproject()
    entry_points_cfg = pyproject["project"]["entry-points"]
    assert ENTRY_POINT_GROUP in entry_points_cfg
    group_map = entry_points_cfg[ENTRY_POINT_GROUP]
    assert group_map[PROJECT_ID] == "atlas.ecosystem:get_capability"

    # Direct importlib.metadata.EntryPoint resolution.
    direct_ep = metadata.EntryPoint(
        name=PROJECT_ID,
        value=group_map[PROJECT_ID],
        group=ENTRY_POINT_GROUP,
    )
    direct_fn = direct_ep.load()
    assert direct_fn is get_capability
    assert direct_fn() == get_capability()

    # Full importlib.metadata.entry_points(group=...) discovery via PEP 376 dist-info.
    dist_info = tmp_path / f"boylenet_atlas-{pyproject['project']['version']}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {PROJECT_ID}\nVersion: {pyproject['project']['version']}\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        f"[{ENTRY_POINT_GROUP}]\n{PROJECT_ID} = {group_map[PROJECT_ID]}\n",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    discovered = metadata.entry_points(group=ENTRY_POINT_GROUP)
    matched = [ep for ep in discovered if ep.name == PROJECT_ID]
    assert len(matched) >= 1
    loaded_callable = matched[0].load()
    assert loaded_callable is get_capability
    manifest = loaded_callable()
    Draft202012Validator(CAPABILITY_V1_SCHEMA).validate(manifest)
