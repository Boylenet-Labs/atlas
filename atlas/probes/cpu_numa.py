"""CPU, cache hierarchy, hybrid P+E topology, NUMA, and EVC/virtualization masking probes."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from atlas.schema import parse_strict_json

_KEY_ISA_FEATURES: Final[tuple[str, ...]] = (
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "f16c",
    "avx_vnni",
    "avx512f",
    "avx512dq",
    "avx512cd",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_bf16",
    "amx_tile",
    "sha_ni",
    "vaes",
)

# Expected ISA subsets for well-known Intel server/client families when silicon stepping is known.
_SILICON_EXPECTED_ISA: Final[dict[tuple[int, int], tuple[str, ...]]] = {
    # Skylake-SP (family 6, model 85)
    (6, 85): (
        "sse4_2",
        "avx2",
        "fma",
        "f16c",
        "avx512f",
        "avx512dq",
        "avx512cd",
        "avx512bw",
        "avx512vl",
    ),
    # Ice Lake-SP (family 6, model 106)
    (6, 106): (
        "sse4_2",
        "avx2",
        "fma",
        "f16c",
        "avx512f",
        "avx512dq",
        "avx512cd",
        "avx512bw",
        "avx512vl",
        "avx512_vnni",
        "sha_ni",
        "vaes",
    ),
    # Sapphire Rapids (family 6, model 143)
    (6, 143): (
        "sse4_2",
        "avx2",
        "fma",
        "f16c",
        "avx512f",
        "avx512dq",
        "avx512cd",
        "avx512bw",
        "avx512vl",
        "avx512_vnni",
        "avx512_bf16",
        "amx_tile",
        "sha_ni",
        "vaes",
    ),
}

_SIZE_UNIT_KIB: Final[dict[str, float]] = {
    "B": 1.0 / 1024.0,
    "K": 1.0,
    "KB": 1.0,
    "KIB": 1.0,
    "M": 1024.0,
    "MB": 1024.0,
    "MIB": 1024.0,
    "G": 1024.0 * 1024.0,
    "GB": 1024.0 * 1024.0,
    "GIB": 1024.0 * 1024.0,
}

_CPUID_0X1A_CLASS: Final[dict[int, str]] = {
    0x40000003: "P_CORE",
    0x20000003: "E_CORE",
}


@dataclass(frozen=True, slots=True)
class CpuSysfsCache:
    """Single sysfs cache index descriptor for a logical CPU."""

    level: int
    cache_type: str
    size_kib: int
    shared_cpus: tuple[int, ...]
    line_size_bytes: int


@dataclass(frozen=True, slots=True)
class CpuSysfsEntry:
    """Parsed sysfs topology and cache record for one logical CPU."""

    cpu_id: int
    package_id: int
    core_id: int
    thread_siblings: tuple[int, ...]
    core_type: str | None
    caches: tuple[CpuSysfsCache, ...]


@dataclass(frozen=True, slots=True)
class NumaSysfsEntry:
    """Parsed sysfs NUMA node record."""

    numa_node_id: int
    cpus: tuple[int, ...]
    memory_kib: int
    hugepages_2mib_total: int
    distances: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CpuidHints:
    """Optional CPUID/OS hints supplied by a helper binary or deterministic CI fixture."""

    cpuid_signature: str | None = None
    core_type_by_cpu: Mapping[int, str] | None = None
    microarch_by_class: Mapping[str, str] | None = None
    cpuid_0x4_max_ids_sharing: Mapping[tuple[str, int, str], int] | None = None
    cpuid_0x1f_domain_lp: Mapping[tuple[str, int, str], int] | None = None
    os_enabled_features: tuple[str, ...] | None = None
    expected_silicon_features: tuple[str, ...] | None = None
    evc_baseline: str | None = None
    vnuma_alignment: str | None = None
    cpuid_0xa_version: int | None = None
    general_counters: int | None = None
    poison_sentinel_checked: bool = False


@dataclass(frozen=True, slots=True)
class CpuProbeResult:
    """Output bundle from CPU/NUMA parsing and reconciliation."""

    cpu: dict[str, Any]
    errata: tuple[dict[str, Any], ...]


def expand_cpu_list(spec: str) -> tuple[int, ...]:
    """Expand Linux cpulist syntax like '0-3,8,16-17' into sorted integer IDs."""
    text = spec.strip()
    if not text:
        return ()
    cpus: set[int] = set()
    for token in text.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if end < start:
                raise ValueError(f"Invalid CPU range: {part!r}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(part))
    return tuple(sorted(cpus))


def parse_cache_size_kib(raw: str) -> int:
    """Parse sysfs cache size strings like '48K', '3072K', or '24M' into integer KiB."""
    match = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)\s*", raw)
    if not match:
        raise ValueError(f"Unrecognized cache size string: {raw!r}")
    value = float(match.group(1))
    unit = match.group(2).upper()
    factor = _SIZE_UNIT_KIB.get(unit)
    if factor is None:
        raise ValueError(f"Unrecognized cache size unit: {unit!r}")
    return max(1, round(value * factor))


def _normalize_cache_type(raw: str) -> str:
    lowered = raw.strip().lower()
    if lowered == "data":
        return "DATA"
    if lowered == "instruction":
        return "INSTRUCTION"
    return "UNIFIED"


def _normalize_vendor(raw: str) -> str:
    lowered = raw.strip().lower()
    if "intel" in lowered:
        return "INTEL"
    if "amd" in lowered or "authenticamd" in lowered:
        return "AMD"
    if "arm" in lowered:
        return "ARM"
    if "riscv" in lowered:
        return "RISCV"
    return "OTHER"


def _normalize_arch(raw: str) -> str:
    lowered = raw.strip().lower()
    if lowered in {"x86_64", "amd64"}:
        return "x86_64"
    if lowered in {"aarch64", "arm64"}:
        return "aarch64"
    if lowered == "riscv64":
        return "riscv64"
    raise ValueError(f"Unsupported architecture for atlas.v1: {raw!r}")


def parse_proc_cpuinfo(text: str) -> dict[str, Any]:
    """Parse Linux /proc/cpuinfo text into processor entries and summary metadata."""
    processors: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            if current:
                processors.append(current)
                current = {}
            continue
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        current[key.strip().lower()] = val.strip()
    if current:
        processors.append(current)

    if not processors:
        return {
            "processor_count": 0,
            "vendor_id": "",
            "model_name": "",
            "cpu_family": None,
            "model": None,
            "stepping": None,
            "flags": (),
            "sockets": 0,
            "package_core_pairs": (),
            "raw_core_ids": (),
        }

    first = processors[0]
    flags_raw = first.get("flags", "")
    flags = tuple(sorted({tok for tok in flags_raw.split() if tok}))
    pairs: set[tuple[int, int]] = set()
    raw_core_ids: list[int] = []
    sockets: set[int] = set()
    for proc in processors:
        pkg = int(proc["physical id"]) if proc.get("physical id", "").isdigit() else 0
        sockets.add(pkg)
        if proc.get("core id", "").isdigit():
            cid = int(proc["core id"])
            pairs.add((pkg, cid))
            raw_core_ids.append(cid)

    family = int(first["cpu family"]) if first.get("cpu family", "").isdigit() else None
    model = int(first["model"]) if first.get("model", "").isdigit() else None
    stepping = int(first["stepping"]) if first.get("stepping", "").isdigit() else None

    return {
        "processor_count": len(processors),
        "vendor_id": first.get("vendor_id", ""),
        "model_name": first.get("model name", ""),
        "cpu_family": family,
        "model": model,
        "stepping": stepping,
        "flags": flags,
        "sockets": len(sockets) if sockets else 1,
        "package_core_pairs": tuple(sorted(pairs)),
        "raw_core_ids": tuple(raw_core_ids),
    }


def _flatten_lscpu_items(items: Sequence[Any], out: dict[str, str]) -> None:
    for item in items:
        if not isinstance(item, Mapping):
            continue
        field = item.get("field")
        data = item.get("data")
        if isinstance(field, str) and isinstance(data, str):
            out[field.strip().rstrip(":").lower()] = data.strip()
        children = item.get("children")
        if isinstance(children, list):
            _flatten_lscpu_items(children, out)


def parse_lscpu_json(raw_json: str | bytes) -> dict[str, str]:
    """Parse `lscpu -J` output into lowercase field->data dictionary."""
    parsed = parse_strict_json(raw_json)
    out: dict[str, str] = {}
    if isinstance(parsed, Mapping):
        lscpu_items = parsed.get("lscpu")
        if isinstance(lscpu_items, list):
            _flatten_lscpu_items(lscpu_items, out)
    return out


def _read_text_opt(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def read_local_cpu_sysfs(
    sys_cpu_root: Path = Path("/sys/devices/system/cpu"),
) -> list[CpuSysfsEntry]:
    """Read online CPU topology and cache descriptors from Linux sysfs (read-only)."""
    online_raw = _read_text_opt(sys_cpu_root / "online")
    online_ids = expand_cpu_list(online_raw) if online_raw else ()
    if not online_ids:
        online_ids = tuple(
            sorted(
                int(p.name[3:])
                for p in sys_cpu_root.iterdir()
                if p.is_dir() and p.name.startswith("cpu") and p.name[3:].isdigit()
            )
        )

    entries: list[CpuSysfsEntry] = []
    for cpu_id in online_ids:
        cpu_dir = sys_cpu_root / f"cpu{cpu_id}"
        topo_dir = cpu_dir / "topology"
        pkg_raw = _read_text_opt(topo_dir / "physical_package_id")
        core_raw = _read_text_opt(topo_dir / "core_id")
        sib_raw = _read_text_opt(topo_dir / "thread_siblings_list")
        core_type_raw = _read_text_opt(topo_dir / "core_type")

        pkg_id = int(pkg_raw) if pkg_raw and pkg_raw.isdigit() else 0
        core_id = int(core_raw) if core_raw and core_raw.isdigit() else cpu_id
        siblings = expand_cpu_list(sib_raw) if sib_raw else (cpu_id,)

        caches: list[CpuSysfsCache] = []
        cache_dir = cpu_dir / "cache"
        if cache_dir.is_dir():
            for idx_dir in sorted(cache_dir.glob("index*")):
                lvl_raw = _read_text_opt(idx_dir / "level")
                typ_raw = _read_text_opt(idx_dir / "type")
                sz_raw = _read_text_opt(idx_dir / "size")
                sh_raw = _read_text_opt(idx_dir / "shared_cpu_list")
                line_raw = _read_text_opt(idx_dir / "coherency_line_size")
                if not (lvl_raw and typ_raw and sz_raw):
                    continue
                caches.append(
                    CpuSysfsCache(
                        level=int(lvl_raw),
                        cache_type=_normalize_cache_type(typ_raw),
                        size_kib=parse_cache_size_kib(sz_raw),
                        shared_cpus=expand_cpu_list(sh_raw) if sh_raw else (cpu_id,),
                        line_size_bytes=int(line_raw) if line_raw and line_raw.isdigit() else 64,
                    )
                )

        entries.append(
            CpuSysfsEntry(
                cpu_id=cpu_id,
                package_id=pkg_id,
                core_id=core_id,
                thread_siblings=siblings,
                core_type=core_type_raw,
                caches=tuple(sorted(caches, key=lambda c: (c.level, c.cache_type))),
            )
        )
    return entries


def _parse_meminfo_total_kib(meminfo_text: str) -> int:
    for line in meminfo_text.splitlines():
        if "MemTotal:" in line:
            match = re.search(r"([0-9]+)\s*kB", line, re.IGNORECASE)
            if match:
                return int(match.group(1))
    return 0


def read_local_numa_sysfs(
    sys_node_root: Path = Path("/sys/devices/system/node"),
) -> list[NumaSysfsEntry]:
    """Read Linux sysfs NUMA node descriptors, capacities, hugepages, and distances."""
    if not sys_node_root.is_dir():
        return []
    entries: list[NumaSysfsEntry] = []
    node_dirs = sorted(
        (p for p in sys_node_root.iterdir() if p.is_dir() and re.fullmatch(r"node[0-9]+", p.name)),
        key=lambda p: int(p.name[4:]),
    )
    for node_dir in node_dirs:
        nid = int(node_dir.name[4:])
        cpulist_raw = _read_text_opt(node_dir / "cpulist") or ""
        meminfo_raw = _read_text_opt(node_dir / "meminfo") or ""
        dist_raw = _read_text_opt(node_dir / "distance") or ""
        hp_raw = _read_text_opt(node_dir / "hugepages" / "hugepages-2048kB" / "nr_hugepages")
        distances = tuple(int(tok) for tok in dist_raw.split() if tok.isdigit())
        entries.append(
            NumaSysfsEntry(
                numa_node_id=nid,
                cpus=expand_cpu_list(cpulist_raw),
                memory_kib=_parse_meminfo_total_kib(meminfo_raw),
                hugepages_2mib_total=int(hp_raw) if hp_raw and hp_raw.isdigit() else 0,
                distances=distances,
            )
        )
    return entries


def _reconcile_core_ids(
    pairs: Sequence[tuple[int, int]], raw_core_ids: Sequence[int]
) -> dict[str, Any]:
    unique_pairs = set(pairs)
    canonical = max(1, len(unique_pairs))
    legacy_max_plus_one = max(raw_core_ids) + 1 if raw_core_ids else canonical

    by_socket: dict[int, set[int]] = defaultdict(set)
    for pkg, cid in unique_pairs:
        by_socket[pkg].add(cid)

    seen_cids: set[int] = set()
    cross_socket_reuse = False
    for cids in by_socket.values():
        if seen_cids & cids:
            cross_socket_reuse = True
            break
        seen_cids.update(cids)

    sparse = False
    for cids in by_socket.values():
        if cids and sorted(cids) != list(range(len(cids))):
            sparse = True
            break

    discrepancy = legacy_max_plus_one != canonical
    if sparse and cross_socket_reuse:
        cause = "BOTH_SPARSE_AND_CROSS_SOCKET"
    elif sparse:
        cause = "SPARSE_CORE_IDS"
    elif cross_socket_reuse:
        cause = "CROSS_SOCKET_CORE_ID_REUSE"
    else:
        cause = "NONE"
    return {
        "canonical_physical_cores": canonical,
        "unique_package_core_pairs": canonical,
        "legacy_max_core_id_plus_one": legacy_max_plus_one,
        "discrepancy_detected": discrepancy,
        "discrepancy_cause": cause,
    }


def _classify_core(
    entry: CpuSysfsEntry, hints: CpuidHints, hypervisor_detected: bool
) -> tuple[str, str | None]:
    if hints.core_type_by_cpu and entry.cpu_id in hints.core_type_by_cpu:
        hex_ct = hints.core_type_by_cpu[entry.cpu_id]
        ct_int = int(hex_ct, 16)
        core_cls = _CPUID_0X1A_CLASS.get(ct_int, "HOMOGENEOUS")
        return core_cls, hex_ct
    if entry.core_type:
        lower = entry.core_type.lower()
        if "core" in lower and "atom" not in lower:
            return "P_CORE", "0x40000003"
        if "atom" in lower:
            return "E_CORE", "0x20000003"
    if hypervisor_detected:
        return "VCPU", None
    return "HOMOGENEOUS", None


def _cache_signature(caches: Sequence[CpuSysfsCache]) -> tuple[tuple[int, str, int, int], ...]:
    # Signature captures private L1/L2 shape so P-cores and E-cores split even without core_type.
    return tuple(
        (c.level, c.cache_type, c.size_kib, len(c.shared_cpus))
        for c in sorted(caches, key=lambda x: (x.level, x.cache_type))
        if c.level <= 2
    )


def _derive_cpuid_signature(
    family: int | None, model: int | None, stepping: int | None
) -> str | None:
    if family is None or model is None or stepping is None:
        return None
    ext_model = (model >> 4) & 0xF
    base_model = model & 0xF
    ext_family = max(0, (family - 0x0F)) if family > 0x0F else 0
    base_family = 0x0F if family > 0x0F else family & 0xF
    sig = (
        (ext_family << 20)
        | (ext_model << 16)
        | (base_family << 8)
        | (base_model << 4)
        | (stepping & 0xF)
    )
    return f"0x{sig:08x}"


def _build_cache_levels(
    representative: CpuSysfsEntry,
    *,
    core_class: str,
    smt_width: int,
    pair_by_cpu: Mapping[int, tuple[int, int]],
    hints: CpuidHints,
    errata_out: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    levels: list[dict[str, Any]] = []
    any_xbyak_bug = False
    for cache in sorted(representative.caches, key=lambda c: (c.level, c.cache_type)):
        shared_lp = max(1, len(cache.shared_cpus))
        shared_phys_pairs = {pair_by_cpu[cid] for cid in cache.shared_cpus if cid in pair_by_cpu}
        shared_phys = max(
            1, len(shared_phys_pairs) if shared_phys_pairs else shared_lp // max(1, smt_width)
        )
        key = (core_class, cache.level, cache.cache_type)
        cpuid_0x4 = (
            hints.cpuid_0x4_max_ids_sharing.get(key) if hints.cpuid_0x4_max_ids_sharing else None
        )
        cpuid_0x1f = hints.cpuid_0x1f_domain_lp.get(key) if hints.cpuid_0x1f_domain_lp else None

        legacy_per_core: float | None = None
        legacy_bug = False
        if cpuid_0x4 is not None:
            naive_divisor = max(1, cpuid_0x4 // max(1, smt_width))
            legacy_per_core = round(cache.size_kib / naive_divisor, 2)
            true_per_core = cache.size_kib / shared_phys
            # Flag Xbyak CPUID 0x4 stride bug on L1/L2 when naive stride under-reports per-core.
            if cache.level <= 2 and legacy_per_core < true_per_core * 0.99:
                legacy_bug = True
                any_xbyak_bug = True

        levels.append(
            {
                "level": cache.level,
                "cache_type": cache.cache_type,
                "size_kib": cache.size_kib,
                "shared_by_physical_cores": shared_phys,
                "shared_by_logical_processors": shared_lp,
                "line_size_bytes": cache.line_size_bytes,
                "cpuid_0x4_max_ids_sharing": cpuid_0x4,
                "cpuid_0x1f_domain_lp": cpuid_0x1f,
                "sysfs_shared_cpu_count": shared_lp,
                "reconciliation_source": "SYSFS_GROUND_TRUTH",
                "legacy_xbyak_bug_detected": legacy_bug,
                "legacy_xbyak_per_core_kib": legacy_per_core,
            }
        )
    if any_xbyak_bug and not any(e["erratum_id"] == "err-xbyak-cpuid4-stride" for e in errata_out):
        errata_out.append(
            {
                "erratum_id": "err-xbyak-cpuid4-stride",
                "component": "CPU_CPUID",
                "status": "ACTIVE",
                "severity": "HIGH",
                "upstream_ref": "herumi/xbyak Cpu::setCacheHierarchy",
                "summary": (
                    "CPUID 0x4 EAX[25:14]+1 APIC-ID stride divided by SMT width under-reports "
                    "per-core L1/L2 cache size compared to Linux sysfs shared_cpu_list."
                ),
                "trigger_condition": (
                    "Unpatched Xbyak::util::Cpu on hybrid or sparse-APIC-ID topology."
                ),
                "mitigation": (
                    "Reconcile cache sharing against sysfs shared_cpu_list and CPUID 0x1F."
                ),
            }
        )
    return levels


def build_cpu_topology(
    *,
    proc_cpuinfo_text: str,
    lscpu_json_raw: str | bytes | None = None,
    sysfs_cpus: Sequence[CpuSysfsEntry] | None = None,
    sysfs_numa: Sequence[NumaSysfsEntry] | None = None,
    perf_event_paranoid: int | None = None,
    memtotal_kib: int | None = None,
    cpuid_hints: CpuidHints | None = None,
) -> CpuProbeResult:
    """Reconcile /proc/cpuinfo, lscpu -J, sysfs cache/NUMA, and CPUID/EVC hints."""
    hints = CpuidHints() if cpuid_hints is None else cpuid_hints
    cpuinfo = parse_proc_cpuinfo(proc_cpuinfo_text)
    lscpu = parse_lscpu_json(lscpu_json_raw) if lscpu_json_raw is not None else {}
    errata: list[dict[str, Any]] = []

    raw_flags = set(cpuinfo["flags"])
    if "flags" in lscpu:
        raw_flags.update(tok for tok in lscpu["flags"].split() if tok)

    vendor_raw = lscpu.get("vendor id") or cpuinfo["vendor_id"] or "OTHER"
    vendor = _normalize_vendor(vendor_raw)
    arch = _normalize_arch(lscpu.get("architecture") or platform.machine())
    sku_model = (lscpu.get("model name") or cpuinfo["model_name"] or "Unknown CPU")[:128]

    family = cpuinfo["cpu_family"]
    if family is None and lscpu.get("cpu family", "").isdigit():
        family = int(lscpu["cpu family"])
    model = cpuinfo["model"]
    if model is None and lscpu.get("model", "").isdigit():
        model = int(lscpu["model"])
    stepping = cpuinfo["stepping"]
    if stepping is None and lscpu.get("stepping", "").isdigit():
        stepping = int(lscpu["stepping"])

    cpuid_sig = hints.cpuid_signature or _derive_cpuid_signature(family, model, stepping)
    hv_vendor = lscpu.get("hypervisor vendor") or None
    hypervisor_detected = bool(hv_vendor) or ("hypervisor" in raw_flags)

    cpus = list(sysfs_cpus) if sysfs_cpus is not None else []
    if cpus:
        pairs = [(c.package_id, c.core_id) for c in cpus]
        raw_core_ids = [c.core_id for c in cpus]
        sockets = len({c.package_id for c in cpus})
        total_lp = len(cpus)
    else:
        pairs = list(cpuinfo["package_core_pairs"])
        raw_core_ids = list(cpuinfo["raw_core_ids"])
        sockets = (
            int(lscpu["socket(s)"])
            if lscpu.get("socket(s)", "").isdigit()
            else int(cpuinfo["sockets"])
        )
        total_lp = max(1, int(cpuinfo["processor_count"]))
        # Build minimal fallback synthetic entries when sysfs is omitted.
        fallback_caches = (
            CpuSysfsCache(
                level=1, cache_type="DATA", size_kib=32, shared_cpus=(0,), line_size_bytes=64
            ),
        )
        cpus = [
            CpuSysfsEntry(
                cpu_id=idx,
                package_id=pairs[idx][0] if idx < len(pairs) else 0,
                core_id=pairs[idx][1] if idx < len(pairs) else idx,
                thread_siblings=(idx,),
                core_type=None,
                caches=fallback_caches,
            )
            for idx in range(total_lp)
        ]

    recon = _reconcile_core_ids(pairs, raw_core_ids)
    if recon["discrepancy_detected"]:
        errata.append(
            {
                "erratum_id": "err-cpu-core-id-reconcile",
                "component": "CPU_CPUID",
                "status": "MITIGATED",
                "severity": "MEDIUM",
                "upstream_ref": None,
                "summary": (
                    f"Legacy max(core_id)+1={recon['legacy_max_core_id_plus_one']} diverges from "
                    f"canonical unique (package_id, core_id) count="
                    f"{recon['canonical_physical_cores']} ({recon['discrepancy_cause']})."
                ),
                "trigger_condition": "Tooling computes physical core count as max(core_id)+1.",
                "mitigation": (
                    "Atlas counts unique (physical_package_id, core_id) pairs from sysfs."
                ),
            }
        )

    pair_by_cpu = {c.cpu_id: (c.package_id, c.core_id) for c in cpus}
    buckets: dict[
        tuple[str, str | None, int, tuple[tuple[int, str, int, int], ...]], list[CpuSysfsEntry]
    ] = defaultdict(list)
    for entry in cpus:
        core_cls, ct_hex = _classify_core(entry, hints, hypervisor_detected)
        smt_w = max(1, len(entry.thread_siblings))
        sig = _cache_signature(entry.caches)
        buckets[(core_cls, ct_hex, smt_w, sig)].append(entry)

    # Check cache-signature asymmetry when core_type wasn't set (hybrid silicon fallback).
    if len(buckets) > 1 and all(k[0] in {"HOMOGENEOUS", "VCPU"} for k in buckets):
        ordered_keys = sorted(
            buckets.keys(),
            key=lambda k: (
                next((sz for lvl, typ, sz, _ in k[3] if lvl == 1 and typ == "DATA"), 0),
                next((sz for lvl, typ, sz, _ in k[3] if lvl == 2), 0),
                next((sh for lvl, typ, _, sh in k[3] if lvl == 2), 0),
            ),
            reverse=True,
        )
        remapped: dict[
            tuple[str, str | None, int, tuple[tuple[int, str, int, int], ...]], list[CpuSysfsEntry]
        ] = {}
        for idx, bkey in enumerate(ordered_keys):
            new_cls = "P_CORE" if idx == 0 else ("E_CORE" if idx == 1 else "LP_E_CORE")
            remapped[(new_cls, bkey[1], bkey[2], bkey[3])] = buckets[bkey]
        buckets = remapped

    # If multiple distinct E_CORE cache signatures exist (E + LP-E), promote smaller to LP_E_CORE.
    e_keys = [k for k in buckets if k[0] == "E_CORE"]
    if len(e_keys) > 1:
        ordered_e = sorted(
            e_keys,
            key=lambda k: (
                next((sz for lvl, typ, sz, _ in k[3] if lvl == 2), 0),
                next((sh for lvl, typ, _, sh in k[3] if lvl == 2), 0),
            ),
            reverse=True,
        )
        updated: dict[
            tuple[str, str | None, int, tuple[tuple[int, str, int, int], ...]], list[CpuSysfsEntry]
        ] = {k: v for k, v in buckets.items() if k[0] != "E_CORE"}
        for e_idx, ekey in enumerate(ordered_e):
            new_cls = "E_CORE" if e_idx == 0 else "LP_E_CORE"
            updated[(new_cls, ekey[1], ekey[2], ekey[3])] = buckets[ekey]
        buckets = updated

    advertised = sorted(feat for feat in _KEY_ISA_FEATURES if feat in raw_flags)
    os_enabled = (
        sorted(set(hints.os_enabled_features))
        if hints.os_enabled_features is not None
        else list(advertised)
    )

    core_groups: list[dict[str, Any]] = []
    used_group_ids: set[str] = set()
    cpu_to_group: dict[int, str] = {}
    class_order = {"P_CORE": 0, "E_CORE": 1, "LP_E_CORE": 2, "HOMOGENEOUS": 3, "VCPU": 4}
    for idx, (bkey, members) in enumerate(
        sorted(buckets.items(), key=lambda kv: (class_order.get(kv[0][0], 9), kv[0][2]))
    ):
        core_cls, ct_hex, smt_w, _sig = bkey
        if core_cls == "P_CORE":
            base_gid = "cg-pcores"
        elif core_cls == "E_CORE":
            base_gid = "cg-ecores"
        elif core_cls == "LP_E_CORE":
            base_gid = "cg-lp-ecores"
        elif core_cls == "VCPU":
            base_gid = "cg-vcpu" if len(buckets) == 1 else f"cg-vcpu-{idx}"
        else:
            base_gid = "cg-homogeneous" if len(buckets) == 1 else f"cg-group-{idx}"

        group_id = base_gid
        suffix = 1
        while group_id in used_group_ids:
            suffix += 1
            group_id = f"{base_gid}-{suffix}"
        used_group_ids.add(group_id)

        phys_cores = max(1, len({(m.package_id, m.core_id) for m in members}))
        lp_count = len(members)
        microarch = (
            hints.microarch_by_class.get(core_cls)
            if hints.microarch_by_class and core_cls in hints.microarch_by_class
            else (
                "Generic x86_64 (hypervisor-presented)" if hypervisor_detected else sku_model[:64]
            )
        )
        caches = _build_cache_levels(
            members[0],
            core_class=core_cls,
            smt_width=smt_w,
            pair_by_cpu=pair_by_cpu,
            hints=hints,
            errata_out=errata,
        )
        for m in members:
            cpu_to_group[m.cpu_id] = group_id
        core_groups.append(
            {
                "group_id": group_id,
                "core_class": core_cls,
                "microarchitecture": microarch,
                "physical_cores": phys_cores,
                "logical_processors": lp_count,
                "smt_width": smt_w,
                "cpuid_0x1a_core_type": ct_hex,
                "caches": caches,
                "isa_extensions": list(advertised),
            }
        )

    is_hybrid = len({g["core_class"] for g in core_groups}) > 1

    numa_entries = list(sysfs_numa) if sysfs_numa is not None else []
    numa_nodes: list[dict[str, Any]] = []
    distance_matrix: list[list[int]] = []
    if numa_entries:
        n_count = len(numa_entries)
        for n_ent in numa_entries:
            mem_gib = (
                round(n_ent.memory_kib / (1024.0 * 1024.0), 2) if n_ent.memory_kib > 0 else 1.0
            )
            attached = sorted({cpu_to_group[cid] for cid in n_ent.cpus if cid in cpu_to_group})
            if not attached:
                attached = [core_groups[0]["group_id"]]
            numa_nodes.append(
                {
                    "numa_node_id": n_ent.numa_node_id,
                    "is_virtual": hypervisor_detected,
                    "memory_gib": mem_gib,
                    "hugepages_2mib_total": n_ent.hugepages_2mib_total,
                    "logical_processor_count": max(1, len(n_ent.cpus)),
                    "attached_core_groups": attached,
                }
            )
            if len(n_ent.distances) == n_count:
                distance_matrix.append([max(10, min(255, d)) for d in n_ent.distances])
            else:
                distance_matrix.append(
                    [10 if i == n_ent.numa_node_id else 21 for i in range(n_count)]
                )
    else:
        fallback_gib = (
            round(memtotal_kib / (1024.0 * 1024.0), 2) if memtotal_kib and memtotal_kib > 0 else 1.0
        )
        numa_nodes.append(
            {
                "numa_node_id": 0,
                "is_virtual": hypervisor_detected,
                "memory_gib": fallback_gib,
                "hugepages_2mib_total": 0,
                "logical_processor_count": total_lp,
                "attached_core_groups": [g["group_id"] for g in core_groups],
            }
        )
        distance_matrix = [[10]]

    # Virtualization / EVC masking detection.
    expected_features: tuple[str, ...]
    if hints.expected_silicon_features is not None:
        expected_features = hints.expected_silicon_features
    elif family is not None and model is not None and (family, model) in _SILICON_EXPECTED_ISA:
        expected_features = _SILICON_EXPECTED_ISA[(family, model)]
    else:
        expected_features = ()

    masked_set = (set(expected_features) - set(advertised)) | (set(advertised) - set(os_enabled))
    masked_features = sorted(masked_set)
    if masked_features and hypervisor_detected:
        mask_status = "EVC_MASKED"
        errata.append(
            {
                "erratum_id": "err-evc-masked-features",
                "component": "HYPERVISOR",
                "status": "ACTIVE",
                "severity": "MEDIUM",
                "upstream_ref": None,
                "summary": (
                    "Hypervisor or OS policy hides expected silicon ISA features: "
                    + ", ".join(masked_features)
                    + "."
                ),
                "trigger_condition": (
                    "Scheduler infers ISA from CPUID signature instead of guest flags/XCR0."
                ),
                "mitigation": (
                    "Dispatch only kernels matching os_enabled_features; exclude masked features."
                ),
            }
        )
    elif masked_features:
        mask_status = "PV_HIDDEN"
    else:
        mask_status = "NATIVE"

    vnuma_alignment = (
        hints.vnuma_alignment
        if hints.vnuma_alignment is not None
        else ("UNKNOWN" if hypervisor_detected else "BARE_METAL")
    )

    if perf_event_paranoid is not None and perf_event_paranoid >= 4:
        vpmu_status = "COULD_NOT_LOOK"
        vpmu_note = f"perf_event_paranoid={perf_event_paranoid} blocks hardware PMU counters."
    elif hints.cpuid_0xa_version == 0:
        vpmu_status = "COULD_NOT_LOOK"
        vpmu_note = "CPUID 0xA version 0 indicates vPMU withheld by hypervisor policy."
    elif hints.cpuid_0xa_version is not None and hints.cpuid_0xa_version > 0:
        vpmu_status = "FOUND"
        vpmu_note = (
            f"CPUID 0xA v{hints.cpuid_0xa_version} reported {hints.general_counters or 0} counters."
        )
    else:
        vpmu_status = "COULD_NOT_LOOK"
        vpmu_note = "CPUID 0xA probe helper unavailable in passive Python Tier 0 probe."

    vpmu_probe: dict[str, Any] = {
        "status": vpmu_status,
        "cpuid_0xa_version": hints.cpuid_0xa_version,
        "general_counters": hints.general_counters,
        "perf_event_paranoid": (
            max(-1, min(4, perf_event_paranoid)) if perf_event_paranoid is not None else None
        ),
        "positive_control": {
            "probe_name": "proc_perf_paranoid_and_cpu_flags",
            "control_metric": "cpu_flags_enumerated",
            "observed_value": len(raw_flags),
            "passed": len(raw_flags) > 0,
            "note": vpmu_note,
        },
    }

    cpu_manifest: dict[str, Any] = {
        "sku_model": sku_model,
        "vendor": vendor,
        "architecture": arch,
        "cpuid_signature": cpuid_sig,
        "sockets": max(1, sockets),
        "is_hybrid": is_hybrid,
        "total_logical_processors": total_lp,
        "core_id_reconciliation": recon,
        "core_groups": core_groups,
        "numa_nodes": numa_nodes,
        "numa_distance_matrix": distance_matrix,
        "virtualization": {
            "hypervisor_detected": hypervisor_detected,
            "hypervisor_vendor": hv_vendor,
            "vnuma_alignment": vnuma_alignment,
            "cpu_feature_mask_status": mask_status,
            "evc_baseline": hints.evc_baseline,
            "cpuid_advertised_features": advertised,
            "os_enabled_features": os_enabled,
            "masked_features": masked_features,
            "vpmu_probe": vpmu_probe,
        },
        "probe_envelope": {
            "status": "FOUND",
            "count": total_lp,
            "error_reason": None,
            "poison_sentinel_checked": hints.poison_sentinel_checked,
            "positive_control": {
                "probe_name": "sysfs_cpu_and_proc_cpuinfo",
                "control_metric": "online_logical_processors_seen",
                "observed_value": total_lp,
                "passed": total_lp >= 1,
                "note": (
                    f"Enumerated {total_lp} logical processors; canonical physical cores="
                    f"{recon['canonical_physical_cores']} vs legacy max(core_id)+1="
                    f"{recon['legacy_max_core_id_plus_one']}."
                ),
            },
        },
    }
    return CpuProbeResult(cpu=cpu_manifest, errata=tuple(errata))


def probe_local_cpu_numa() -> CpuProbeResult:
    """Execute a read-only Tier 0 CPU/cache/NUMA probe on the local Linux host."""
    cpuinfo_text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    lscpu_raw: str | None = None
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    try:
        proc = subprocess.run(
            ["lscpu", "-J"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lscpu_raw = proc.stdout
    except (OSError, subprocess.SubprocessError):
        lscpu_raw = None

    sysfs_cpus = read_local_cpu_sysfs()
    sysfs_numa = read_local_numa_sysfs()
    paranoid_raw = _read_text_opt(Path("/proc/sys/kernel/perf_event_paranoid"))
    paranoid = (
        int(paranoid_raw) if paranoid_raw and re.fullmatch(r"-?[0-9]+", paranoid_raw) else None
    )
    meminfo_raw = _read_text_opt(Path("/proc/meminfo")) or ""
    memtotal_kib = _parse_meminfo_total_kib(meminfo_raw)

    return build_cpu_topology(
        proc_cpuinfo_text=cpuinfo_text,
        lscpu_json_raw=lscpu_raw,
        sysfs_cpus=sysfs_cpus,
        sysfs_numa=sysfs_numa,
        perf_event_paranoid=paranoid,
        memtotal_kib=memtotal_kib,
    )
