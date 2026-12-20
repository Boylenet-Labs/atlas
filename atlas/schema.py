"""Strict RFC 8259 parsing, Draft 2020-12 schema validation, and 5-tier SHA-256 stamping."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any, Final

from jsonschema import Draft202012Validator, FormatChecker

SCHEMA_VERSION: Final[str] = "atlas.v1"
_UTC_RFC3339_RE: Final[re.Pattern[str]] = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?Z$"
)
_ROOT_SCHEMA_PATH: Final[Path] = (
    Path(__file__).resolve().parent.parent / "schemas" / "atlas_node_v1.schema.json"
)


class StrictJsonError(ValueError):
    """Raised when JSON violates strict RFC 8259 constraints."""


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Result of validating an Atlas manifest against schema and semantic rules."""

    valid: bool
    manifest_type: str | None
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "manifest_type": self.manifest_type,
            "error_count": len(self.errors),
            "errors": list(self.errors),
        }


def _reject_nonfinite(token: str) -> Any:
    raise StrictJsonError(f"Non-RFC-8259 numeric constant forbidden: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJsonError(f"Duplicate JSON object key forbidden: {key!r}")
        result[key] = value
    return result


def parse_strict_json(raw: str | bytes) -> Any:
    """Parse UTF-8 JSON rejecting NaN/Infinity constants and duplicate object keys."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise StrictJsonError(f"Invalid UTF-8 encoding: {exc}") from exc
    else:
        text = raw

    if not text.strip():
        raise StrictJsonError("Empty JSON input")

    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except StrictJsonError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise StrictJsonError(f"Malformed JSON: {exc}") from exc
    _assert_finite(parsed)
    return parsed


def load_strict_json_file(path: Path | str) -> Any:
    """Load a JSON file with strict RFC 8259 validation."""
    target = Path(path)
    return parse_strict_json(target.read_bytes())


def _assert_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise StrictJsonError(f"Non-finite float at {path}: {obj!r}")
    if isinstance(obj, str):
        try:
            obj.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise StrictJsonError(f"Invalid Unicode surrogate at {path}: {exc}") from exc
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise StrictJsonError(f"Non-string key at {path}: {key!r}")
            try:
                key.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise StrictJsonError(f"Invalid Unicode surrogate in key at {path}: {exc}") from exc
            _assert_finite(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_finite(item, f"{path}[{idx}]")


def dumps_strict_json(obj: Any, *, indent: int | None = 2) -> str:
    """Serialize JSON strictly complying with RFC 8259 (allow_nan=False)."""
    _assert_finite(obj)
    return json.dumps(obj, indent=indent, allow_nan=False, ensure_ascii=False)


def canonical_json_bytes(obj: Any) -> bytes:
    """Return canonical UTF-8 JSON bytes (sorted keys, compact separators, finite numbers)."""
    _assert_finite(obj)
    rendered = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    )
    return rendered.encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """Compute lowercase 64-hex SHA-256 over canonical RFC 8259 JSON."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _build_format_checker() -> FormatChecker:
    checker = FormatChecker()

    @checker.checks("date-time", ValueError)
    def _check_utc_datetime(value: object) -> bool:
        if not isinstance(value, str):
            return True
        if not _UTC_RFC3339_RE.match(value):
            return False
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
        return parsed.tzinfo is not None

    return checker


_FORMAT_CHECKER: Final[FormatChecker] = _build_format_checker()
_CACHED_SCHEMA: dict[str, Any] | None = None
_CACHED_VALIDATOR: Draft202012Validator | None = None


def load_bundled_schema() -> dict[str, Any]:
    """Load the bundled Draft 2020-12 atlas_node_v1 JSON Schema."""
    global _CACHED_SCHEMA
    if _CACHED_SCHEMA is not None:
        return _CACHED_SCHEMA

    raw_bytes: bytes | None = None
    try:
        schema_ref = resources.files("atlas.data").joinpath("atlas_node_v1.schema.json")
        if schema_ref.is_file():
            raw_bytes = schema_ref.read_bytes()
    except (ModuleNotFoundError, FileNotFoundError, OSError):
        raw_bytes = None

    if raw_bytes is None:
        raw_bytes = _ROOT_SCHEMA_PATH.read_bytes()

    parsed = parse_strict_json(raw_bytes)
    if not isinstance(parsed, dict):
        raise StrictJsonError("Bundled schema root must be a JSON object")
    Draft202012Validator.check_schema(parsed)
    _CACHED_SCHEMA = parsed
    return parsed


def _get_validator() -> Draft202012Validator:
    global _CACHED_VALIDATOR
    if _CACHED_VALIDATOR is None:
        schema = load_bundled_schema()
        _CACHED_VALIDATOR = Draft202012Validator(schema, format_checker=_FORMAT_CHECKER)
    return _CACHED_VALIDATOR


def _format_json_path(path_parts: Sequence[Any]) -> str:
    if not path_parts:
        return "$"
    out = "$"
    for part in path_parts:
        out += f"[{part}]" if isinstance(part, int) else f".{part}"
    return out


def _check_unique_ids(
    items: Sequence[Mapping[str, Any]], key: str, label: str, errors: list[str]
) -> set[str]:
    seen: set[str] = set()
    for idx, item in enumerate(items):
        val = item.get(key)
        if not isinstance(val, str):
            continue
        if val in seen:
            errors.append(f"semantic: duplicate {label} {val!r} at index {idx}")
        seen.add(val)
    return seen


def _validate_node_semantics(node: Mapping[str, Any], prefix: str = "$") -> list[str]:
    errors: list[str] = []
    cpu = node.get("cpu")
    if isinstance(cpu, Mapping):
        core_groups = cpu.get("core_groups") or []
        group_ids = _check_unique_ids(core_groups, "group_id", f"{prefix}.core_groups", errors)
        sum_lp = sum(
            int(g["logical_processors"])
            for g in core_groups
            if isinstance(g, Mapping) and isinstance(g.get("logical_processors"), int)
        )
        total_lp = cpu.get("total_logical_processors")
        if isinstance(total_lp, int) and sum_lp != total_lp:
            errors.append(
                f"semantic: {prefix}.cpu.core_groups logical_processors sum ({sum_lp}) "
                f"!= total_logical_processors ({total_lp})"
            )

        recon = cpu.get("core_id_reconciliation")
        sum_phys = sum(
            int(g["physical_cores"])
            for g in core_groups
            if isinstance(g, Mapping) and isinstance(g.get("physical_cores"), int)
        )
        if isinstance(recon, Mapping):
            canon = recon.get("canonical_physical_cores")
            if isinstance(canon, int) and sum_phys != canon:
                errors.append(
                    f"semantic: {prefix}.cpu.core_groups physical_cores sum ({sum_phys}) "
                    f"!= core_id_reconciliation.canonical_physical_cores ({canon})"
                )

        numa_nodes = cpu.get("numa_nodes") or []
        dist_matrix = cpu.get("numa_distance_matrix") or []
        n_numa = len(numa_nodes)
        if len(dist_matrix) != n_numa:
            errors.append(
                f"semantic: {prefix}.cpu.numa_distance_matrix row count ({len(dist_matrix)}) "
                f"!= numa_nodes count ({n_numa})"
            )
        else:
            for r_idx, row in enumerate(dist_matrix):
                if not isinstance(row, list) or len(row) != n_numa:
                    errors.append(
                        f"semantic: {prefix}.cpu.numa_distance_matrix[{r_idx}] length "
                        f"!= numa_nodes count ({n_numa})"
                    )
        for n_idx, n_node in enumerate(numa_nodes):
            if not isinstance(n_node, Mapping):
                continue
            for grp_ref in n_node.get("attached_core_groups") or []:
                if grp_ref not in group_ids:
                    errors.append(
                        f"semantic: {prefix}.cpu.numa_nodes[{n_idx}].attached_core_groups "
                        f"references unknown group_id {grp_ref!r}"
                    )

    pcie_devices = node.get("pcie_devices") or []
    device_refs = _check_unique_ids(pcie_devices, "device_ref", f"{prefix}.pcie_devices", errors)

    for p_idx, p2p in enumerate(node.get("intra_node_p2p_links") or []):
        if not isinstance(p2p, Mapping):
            continue
        for end_key in ("src_device_ref", "dst_device_ref"):
            ref = p2p.get(end_key)
            if isinstance(ref, str) and ref not in device_refs:
                errors.append(
                    f"semantic: {prefix}.intra_node_p2p_links[{p_idx}].{end_key} "
                    f"references unknown device_ref {ref!r}"
                )

    accelerators = node.get("accelerators") or []
    _check_unique_ids(accelerators, "accel_id", f"{prefix}.accelerators", errors)
    for a_idx, accel in enumerate(accelerators):
        if not isinstance(accel, Mapping):
            continue
        dev_ref = accel.get("device_ref")
        if isinstance(dev_ref, str) and dev_ref not in device_refs:
            errors.append(
                f"semantic: {prefix}.accelerators[{a_idx}].device_ref "
                f"references unknown device_ref {dev_ref!r}"
            )
        if accel.get("kind") == "integrated_gpu":
            vk = accel.get("vulkan")
            if isinstance(vk, Mapping):
                heap_indices = {
                    h.get("heap_index") for h in (vk.get("heaps") or []) if isinstance(h, Mapping)
                }
                for m_idx, mtype in enumerate(vk.get("memory_types") or []):
                    if isinstance(mtype, Mapping) and mtype.get("heap_index") not in heap_indices:
                        errors.append(
                            f"semantic: {prefix}.accelerators[{a_idx}].vulkan.memory_types[{m_idx}]"
                            f" references unknown heap_index {mtype.get('heap_index')!r}"
                        )

    nics = node.get("network_interfaces") or []
    _check_unique_ids(nics, "nic_id", f"{prefix}.network_interfaces", errors)
    for i_idx, nic in enumerate(nics):
        if not isinstance(nic, Mapping):
            continue
        dev_ref = nic.get("device_ref")
        probe_env = nic.get("probe_envelope")
        is_nonpci_unknown = (
            isinstance(dev_ref, str)
            and dev_ref.startswith("nonpci-")
            and isinstance(probe_env, Mapping)
            and probe_env.get("status") == "COULD_NOT_LOOK"
        )
        if isinstance(dev_ref, str) and dev_ref not in device_refs and not is_nonpci_unknown:
            errors.append(
                f"semantic: {prefix}.network_interfaces[{i_idx}].device_ref "
                f"references unknown device_ref {dev_ref!r}"
            )
        rdma = nic.get("rdma")
        if isinstance(rdma, Mapping):
            sel_gid = rdma.get("selected_gid_index")
            if sel_gid is not None:
                usable_gids = {
                    g.get("gid_index")
                    for g in (rdma.get("gid_table") or [])
                    if isinstance(g, Mapping) and g.get("usable_for_rocev2") is True
                }
                if sel_gid not in usable_gids:
                    errors.append(
                        f"semantic: {prefix}.network_interfaces[{i_idx}].rdma.selected_gid_index "
                        f"({sel_gid}) is not marked usable_for_rocev2=true in gid_table"
                    )

    errata = node.get("driver_errata") or []
    _check_unique_ids(errata, "erratum_id", f"{prefix}.driver_errata", errors)
    return errors


def _validate_cluster_semantics(cluster: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    nodes = cluster.get("nodes") or []
    node_ids = _check_unique_ids(nodes, "node_id", "$.nodes", errors)
    node_nics: dict[str, set[str]] = {}
    for idx, node in enumerate(nodes):
        if not isinstance(node, Mapping):
            continue
        nid = node.get("node_id")
        errors.extend(_validate_node_semantics(node, prefix=f"$.nodes[{idx}]"))
        if isinstance(nid, str):
            node_nics[nid] = {
                nic["nic_id"]
                for nic in (node.get("network_interfaces") or [])
                if isinstance(nic, Mapping) and isinstance(nic.get("nic_id"), str)
            }

    links = cluster.get("inter_node_links") or []
    _check_unique_ids(links, "link_id", "$.inter_node_links", errors)
    for l_idx, link in enumerate(links):
        if not isinstance(link, Mapping):
            continue
        for node_key, nic_key in (("src_node_id", "src_nic_id"), ("dst_node_id", "dst_nic_id")):
            nid = link.get(node_key)
            nic_id = link.get(nic_key)
            if isinstance(nid, str) and nid not in node_ids:
                errors.append(
                    f"semantic: $.inter_node_links[{l_idx}].{node_key} "
                    f"references unknown node_id {nid!r}"
                )
            elif (
                isinstance(nid, str)
                and isinstance(nic_id, str)
                and nic_id not in node_nics.get(nid, set())
            ):
                errors.append(
                    f"semantic: $.inter_node_links[{l_idx}].{nic_key} "
                    f"references unknown nic_id {nic_id!r} on node {nid!r}"
                )
    return errors


def _pick_branch_errors(data: Any, validator: Draft202012Validator) -> list[str]:
    """Return focused schema errors for the matching NodeManifest/ClusterManifest branch."""
    if isinstance(data, Mapping):
        manifest_type = data.get("manifest_type")
        schema = load_bundled_schema()
        defs = schema.get("$defs", {})
        branch_name = (
            "NodeManifest"
            if manifest_type == "node"
            else "ClusterManifest"
            if manifest_type == "cluster"
            else None
        )
        if branch_name is not None and branch_name in defs:
            branch_schema = {"$ref": f"#/$defs/{branch_name}", "$defs": defs}
            branch_validator = Draft202012Validator(branch_schema, format_checker=_FORMAT_CHECKER)
            errs = sorted(branch_validator.iter_errors(data), key=lambda e: list(e.absolute_path))
            return [f"schema: {_format_json_path(e.absolute_path)}: {e.message}" for e in errs]

    errs = sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    return [f"schema: {_format_json_path(e.absolute_path)}: {e.message}" for e in errs]


def _verify_node_fingerprints(node: Mapping[str, Any], prefix: str = "$") -> list[str]:
    errors: list[str] = []
    stored = node.get("fingerprints")
    if not isinstance(stored, Mapping):
        return [f"fingerprint: {prefix}.fingerprints missing or not an object"]
    expected = compute_node_fingerprints(node)
    for tier, exp_val in expected.items():
        got_val = stored.get(tier)
        if got_val != exp_val:
            errors.append(
                f"fingerprint: {prefix}.fingerprints.{tier} mismatch "
                f"(stored={got_val!r}, computed={exp_val!r})"
            )
    return errors


def _verify_cluster_fingerprints(cluster: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for idx, node in enumerate(cluster.get("nodes") or []):
        if isinstance(node, Mapping):
            errors.extend(_verify_node_fingerprints(node, prefix=f"$.nodes[{idx}]"))
    expected_cluster_fp = compute_cluster_topology_fp(cluster)
    got_cluster_fp = cluster.get("cluster_topology_fp")
    if got_cluster_fp != expected_cluster_fp:
        errors.append(
            f"fingerprint: $.cluster_topology_fp mismatch "
            f"(stored={got_cluster_fp!r}, computed={expected_cluster_fp!r})"
        )
    return errors


def validate_manifest(
    data: Any,
    *,
    semantic_checks: bool = True,
    verify_fingerprints: bool = True,
) -> ValidationReport:
    """Validate an already-parsed Atlas node or cluster manifest."""
    try:
        _assert_finite(data)
    except StrictJsonError as exc:
        return ValidationReport(valid=False, manifest_type=None, errors=(str(exc),))

    validator = _get_validator()
    manifest_type = (
        data.get("manifest_type")
        if isinstance(data, Mapping) and isinstance(data.get("manifest_type"), str)
        else None
    )
    errors = _pick_branch_errors(data, validator)
    if not errors and semantic_checks and isinstance(data, Mapping):
        if manifest_type == "node":
            errors.extend(_validate_node_semantics(data))
        elif manifest_type == "cluster":
            errors.extend(_validate_cluster_semantics(data))
    if not errors and verify_fingerprints and isinstance(data, Mapping):
        if manifest_type == "node":
            errors.extend(_verify_node_fingerprints(data))
        elif manifest_type == "cluster":
            errors.extend(_verify_cluster_fingerprints(data))

    return ValidationReport(
        valid=len(errors) == 0,
        manifest_type=manifest_type,
        errors=tuple(errors),
    )


def validate_manifest_json(
    raw: str | bytes,
    *,
    semantic_checks: bool = True,
    verify_fingerprints: bool = True,
) -> ValidationReport:
    """Strictly parse RFC 8259 JSON and validate against schema + semantic rules."""
    try:
        parsed = parse_strict_json(raw)
    except StrictJsonError as exc:
        return ValidationReport(valid=False, manifest_type=None, errors=(f"rfc8259: {exc}",))
    return validate_manifest(
        parsed,
        semantic_checks=semantic_checks,
        verify_fingerprints=verify_fingerprints,
    )


def _accel_hardware_projection(accel: Mapping[str, Any]) -> dict[str, Any]:
    kind = accel.get("kind")
    base: dict[str, Any] = {
        "accel_id": accel.get("accel_id"),
        "kind": kind,
        "sku_model": accel.get("sku_model"),
        "vendor": accel.get("vendor"),
        "device_ref": accel.get("device_ref"),
    }
    if kind == "discrete_gpu":
        base.update(
            {
                "vram_total_mib": accel.get("vram_total_mib"),
                "cuda_compute_capability": accel.get("cuda_compute_capability"),
                "sm_count": accel.get("sm_count"),
                "shared_mem_default_kib": accel.get("shared_mem_default_kib"),
                "shared_mem_optin_kib": accel.get("shared_mem_optin_kib"),
                "tensor_core_precision": accel.get("tensor_core_precision"),
            }
        )
    elif kind == "integrated_gpu":
        vk = accel.get("vulkan") or {}
        base.update(
            {
                "subgroup_size": vk.get("subgroup_size"),
                "heaps": vk.get("heaps"),
            }
        )
    return base


def _accel_firmware_projection(accel: Mapping[str, Any]) -> dict[str, Any] | None:
    if accel.get("kind") == "npu":
        return {
            "accel_id": accel.get("accel_id"),
            "firmware_version": accel.get("firmware_version"),
        }
    return None


def _accel_software_projection(accel: Mapping[str, Any]) -> dict[str, Any]:
    kind = accel.get("kind")
    if kind == "discrete_gpu":
        return {
            "accel_id": accel.get("accel_id"),
            "driver_version": accel.get("driver_version"),
        }
    if kind == "integrated_gpu":
        vk = accel.get("vulkan") or {}
        lz = accel.get("level_zero") or {}
        return {
            "accel_id": accel.get("accel_id"),
            "vulkan_loader": vk.get("loader_version"),
            "vulkan_driver": vk.get("driver_name"),
            "vulkan_driver_version": vk.get("driver_version"),
            "single_heap_wc_trap_detected": vk.get("single_heap_wc_trap_detected"),
            "level_zero_loader": lz.get("loader_version"),
            "level_zero_backend": lz.get("backend_driver_version"),
            "default_fp16_quant_nan_observed": lz.get("default_fp16_quant_nan_observed"),
        }
    return {
        "accel_id": accel.get("accel_id"),
        "kernel_driver": accel.get("kernel_driver"),
        "kernel_driver_version": accel.get("kernel_driver_version"),
        "compiler_version": accel.get("compiler_version"),
        "compiler_type": accel.get("compiler_type"),
        "loader_path_status": accel.get("loader_path_status"),
    }


def compute_node_fingerprints(node: Mapping[str, Any]) -> dict[str, str | None]:
    """Compute canonical 5-tier SHA-256 fingerprints per DESIGN_SPEC §5.1."""
    cpu = node.get("cpu") or {}
    os_info = node.get("os") or {}
    pcie = node.get("pcie_devices") or []
    accels = node.get("accelerators") or []
    nics = node.get("network_interfaces") or []
    errata = node.get("driver_errata") or []
    virt = cpu.get("virtualization") or {}

    hardware_proj = {
        "platform_sku": node.get("platform_sku"),
        "cpu": {
            "sku_model": cpu.get("sku_model"),
            "vendor": cpu.get("vendor"),
            "architecture": cpu.get("architecture"),
            "cpuid_signature": cpu.get("cpuid_signature"),
            "sockets": cpu.get("sockets"),
            "is_hybrid": cpu.get("is_hybrid"),
            "total_logical_processors": cpu.get("total_logical_processors"),
            "core_id_reconciliation": cpu.get("core_id_reconciliation"),
            "core_groups": sorted(
                cpu.get("core_groups") or [], key=lambda g: str(g.get("group_id", ""))
            ),
        },
        "pcie_devices": sorted(
            (
                {
                    "device_ref": d.get("device_ref"),
                    "bdf": d.get("bdf"),
                    "vendor_device": d.get("vendor_device"),
                    "class_label": d.get("class_label"),
                    "max_link": d.get("max_link"),
                }
                for d in pcie
            ),
            key=lambda d: str(d.get("device_ref", "")),
        ),
        "accelerators": sorted(
            (_accel_hardware_projection(a) for a in accels),
            key=lambda a: str(a.get("accel_id", "")),
        ),
    }

    firmware_proj = {
        "bios_or_uefi_version": os_info.get("bios_or_uefi_version"),
        "accelerators": sorted(
            (p for a in accels if (p := _accel_firmware_projection(a)) is not None),
            key=lambda a: str(a.get("accel_id", "")),
        ),
    }

    software_proj = {
        "os": {
            "family": os_info.get("family"),
            "distro": os_info.get("distro"),
            "kernel_version": os_info.get("kernel_version"),
            "glibc_version": os_info.get("glibc_version"),
        },
        "accelerators": sorted(
            (_accel_software_projection(a) for a in accels),
            key=lambda a: str(a.get("accel_id", "")),
        ),
        "driver_errata": sorted(
            (
                {
                    "erratum_id": e.get("erratum_id"),
                    "component": e.get("component"),
                    "status": e.get("status"),
                    "severity": e.get("severity"),
                }
                for e in errata
            ),
            key=lambda e: str(e.get("erratum_id", "")),
        ),
    }

    # Exclude runtime OS limits (hugepages_2mib_total, rlimit_memlock) from topology_fp.
    topology_proj = {
        "numa_nodes": sorted(
            (
                {
                    "numa_node_id": n.get("numa_node_id"),
                    "is_virtual": n.get("is_virtual"),
                    "memory_gib": n.get("memory_gib"),
                    "logical_processor_count": n.get("logical_processor_count"),
                    "attached_core_groups": n.get("attached_core_groups"),
                }
                for n in (cpu.get("numa_nodes") or [])
            ),
            key=lambda n: int(n.get("numa_node_id") or 0),
        ),
        "numa_distance_matrix": cpu.get("numa_distance_matrix"),
        "virtualization": {
            "hypervisor_detected": virt.get("hypervisor_detected"),
            "hypervisor_vendor": virt.get("hypervisor_vendor"),
            "vnuma_alignment": virt.get("vnuma_alignment"),
            "cpu_feature_mask_status": virt.get("cpu_feature_mask_status"),
            "evc_baseline": virt.get("evc_baseline"),
            "cpuid_advertised_features": sorted(virt.get("cpuid_advertised_features") or []),
            "os_enabled_features": sorted(virt.get("os_enabled_features") or []),
            "masked_features": sorted(virt.get("masked_features") or []),
            "vpmu_status": (virt.get("vpmu_probe") or {}).get("status"),
        },
        "pcie_topology": sorted(
            (
                {
                    "device_ref": d.get("device_ref"),
                    "current_link": d.get("current_link"),
                    "link_downgraded": d.get("link_downgraded"),
                    "numa_node_id": d.get("numa_node_id"),
                    "numa_node_sysfs_unknown": d.get("numa_node_sysfs_unknown"),
                    "iommu_group": d.get("iommu_group"),
                    "iommu_mode": d.get("iommu_mode"),
                    "acs_blocks_p2p": d.get("acs_blocks_p2p"),
                    "sriov_capable": d.get("sriov_capable"),
                    "sriov_num_vfs": d.get("sriov_num_vfs"),
                    "sriov_max_vfs": d.get("sriov_max_vfs"),
                }
                for d in pcie
            ),
            key=lambda d: str(d.get("device_ref", "")),
        ),
        "intra_node_p2p_links": sorted(
            node.get("intra_node_p2p_links") or [],
            key=lambda p: (str(p.get("src_device_ref", "")), str(p.get("dst_device_ref", ""))),
        ),
        "network_interfaces": sorted(
            (
                {
                    "nic_id": n.get("nic_id"),
                    "device_ref": n.get("device_ref"),
                    "transport_class": n.get("transport_class"),
                    "l2_segment": n.get("l2_segment"),
                    "link_speed_gbps": n.get("link_speed_gbps"),
                    "mtu_bytes": n.get("mtu_bytes"),
                    "xdp_native_supported": n.get("xdp_native_supported"),
                    "mptcp_eligible": n.get("mptcp_eligible"),
                    "rdma": n.get("rdma"),
                    "usbc_dbc": n.get("usbc_dbc"),
                }
                for n in nics
            ),
            key=lambda n: str(n.get("nic_id", "")),
        ),
    }

    roofline = node.get("empirical_roofline")
    roofline_fp = None if roofline is None else sha256_canonical(roofline)

    return {
        "hardware_fp": sha256_canonical(hardware_proj),
        "firmware_fp": sha256_canonical(firmware_proj),
        "software_fp": sha256_canonical(software_proj),
        "topology_fp": sha256_canonical(topology_proj),
        "roofline_fp": roofline_fp,
    }


def stamp_node_fingerprints(node: dict[str, Any]) -> dict[str, Any]:
    """Compute and write 5-tier fingerprints onto a copy of a node manifest."""
    stamped = dict(node)
    stamped["fingerprints"] = compute_node_fingerprints(stamped)
    return stamped


def compute_cluster_topology_fp(cluster: Mapping[str, Any]) -> str:
    """Compute canonical cluster topology SHA-256 over nodes and structural links."""
    node_entries = sorted(
        (
            {
                "node_id": n.get("node_id"),
                "hardware_fp": (n.get("fingerprints") or {}).get("hardware_fp"),
                "topology_fp": (n.get("fingerprints") or {}).get("topology_fp"),
                "software_fp": (n.get("fingerprints") or {}).get("software_fp"),
            }
            for n in (cluster.get("nodes") or [])
        ),
        key=lambda item: str(item.get("node_id", "")),
    )
    link_entries = sorted(
        (
            {
                "link_id": lnk.get("link_id"),
                "src_node_id": lnk.get("src_node_id"),
                "src_nic_id": lnk.get("src_nic_id"),
                "dst_node_id": lnk.get("dst_node_id"),
                "dst_nic_id": lnk.get("dst_nic_id"),
                "transport": lnk.get("transport"),
                "l2_adjacent": lnk.get("l2_adjacent"),
                "mtu_match": lnk.get("mtu_match"),
                "effective_mtu_bytes": lnk.get("effective_mtu_bytes"),
                "rocev2_gid_compatible": lnk.get("rocev2_gid_compatible"),
                "memlock_ready": lnk.get("memlock_ready"),
                "reachability_status": lnk.get("reachability_status"),
            }
            for lnk in (cluster.get("inter_node_links") or [])
        ),
        key=lambda item: str(item.get("link_id", "")),
    )
    return sha256_canonical({"nodes": node_entries, "inter_node_links": link_entries})
