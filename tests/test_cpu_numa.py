"""Tests for hybrid P+E CPU topology, Xbyak stride bug, core_id reuse, and EVC masking."""

from __future__ import annotations

from atlas.probes.cpu_numa import (
    build_cpu_topology,
    expand_cpu_list,
    parse_cache_size_kib,
    parse_lscpu_json,
    parse_proc_cpuinfo,
)

from tests.fixtures.arrow_lake_hybrid import (
    arrow_lake_cpuid_hints,
    arrow_lake_cpuinfo,
    arrow_lake_lscpu_json,
    arrow_lake_sysfs_cpus,
    arrow_lake_sysfs_numa,
)
from tests.fixtures.dual_socket_server import (
    broadwell_dual_socket_cpuinfo,
    broadwell_dual_socket_sysfs,
    skylake_evc_hints,
    skylake_evc_lscpu_json,
    skylake_evc_masked_cpuinfo,
)


def test_helpers_expand_cpulist_and_cache_size() -> None:
    assert expand_cpu_list("0-3,8,16-17") == (0, 1, 2, 3, 8, 16, 17)
    assert expand_cpu_list("") == ()
    assert parse_cache_size_kib("48K") == 48
    assert parse_cache_size_kib("3072K") == 3072
    assert parse_cache_size_kib("24M") == 24576


def test_arrow_lake_hybrid_sparse_core_id_and_xbyak_bug() -> None:
    res = build_cpu_topology(
        proc_cpuinfo_text=arrow_lake_cpuinfo(),
        lscpu_json_raw=arrow_lake_lscpu_json(),
        sysfs_cpus=arrow_lake_sysfs_cpus(),
        sysfs_numa=arrow_lake_sysfs_numa(),
        perf_event_paranoid=2,
        cpuid_hints=arrow_lake_cpuid_hints(),
    )
    cpu = res.cpu
    assert cpu["is_hybrid"] is True
    assert cpu["total_logical_processors"] == 14
    recon = cpu["core_id_reconciliation"]
    assert recon["canonical_physical_cores"] == 14
    assert recon["legacy_max_core_id_plus_one"] == 29
    assert recon["discrepancy_detected"] is True
    assert recon["discrepancy_cause"] == "SPARSE_CORE_IDS"

    groups = {g["group_id"]: g for g in cpu["core_groups"]}
    assert set(groups.keys()) == {"cg-pcores", "cg-ecores"}
    assert groups["cg-pcores"]["physical_cores"] == 6
    assert groups["cg-ecores"]["physical_cores"] == 8

    p_l1d = next(
        c for c in groups["cg-pcores"]["caches"] if c["level"] == 1 and c["cache_type"] == "DATA"
    )
    p_l2 = next(c for c in groups["cg-pcores"]["caches"] if c["level"] == 2)
    e_l2 = next(c for c in groups["cg-ecores"]["caches"] if c["level"] == 2)
    assert p_l1d["legacy_xbyak_bug_detected"] is True
    assert p_l1d["legacy_xbyak_per_core_kib"] == 24.0
    assert p_l2["legacy_xbyak_bug_detected"] is True
    assert p_l2["legacy_xbyak_per_core_kib"] == 384.0
    assert e_l2["legacy_xbyak_bug_detected"] is True
    assert e_l2["legacy_xbyak_per_core_kib"] == 512.0

    err_ids = {e["erratum_id"] for e in res.errata}
    assert "err-xbyak-cpuid4-stride" in err_ids
    assert "err-cpu-core-id-reconcile" in err_ids


def test_broadwell_dual_socket_cross_socket_core_id_reuse() -> None:
    cpus, numa = broadwell_dual_socket_sysfs()
    res = build_cpu_topology(
        proc_cpuinfo_text=broadwell_dual_socket_cpuinfo(),
        sysfs_cpus=cpus,
        sysfs_numa=numa,
    )
    cpu = res.cpu
    assert cpu["is_hybrid"] is False
    assert cpu["sockets"] == 2
    assert cpu["total_logical_processors"] == 24
    recon = cpu["core_id_reconciliation"]
    assert recon["canonical_physical_cores"] == 24
    assert recon["legacy_max_core_id_plus_one"] == 12
    assert recon["discrepancy_detected"] is True
    assert recon["discrepancy_cause"] == "CROSS_SOCKET_CORE_ID_REUSE"
    assert cpu["numa_distance_matrix"] == [[10, 21], [21, 10]]


def test_skylake_sp_evc_masked_features_and_vpmu_could_not_look() -> None:
    info = parse_proc_cpuinfo(skylake_evc_masked_cpuinfo())
    assert info["cpu_family"] == 6
    assert info["model"] == 85
    lscpu = parse_lscpu_json(skylake_evc_lscpu_json())
    assert lscpu["hypervisor vendor"] == "VMware"

    res = build_cpu_topology(
        proc_cpuinfo_text=skylake_evc_masked_cpuinfo(),
        lscpu_json_raw=skylake_evc_lscpu_json(),
        perf_event_paranoid=4,
        memtotal_kib=64 * 1024 * 1024,
        cpuid_hints=skylake_evc_hints(),
    )
    virt = res.cpu["virtualization"]
    assert virt["hypervisor_detected"] is True
    assert virt["cpu_feature_mask_status"] == "EVC_MASKED"
    assert "avx512f" in virt["masked_features"]
    assert "avx512bw" in virt["masked_features"]
    assert virt["vnuma_alignment"] == "MISALIGNED_WARNING"
    assert virt["vpmu_probe"]["status"] == "COULD_NOT_LOOK"
    assert virt["vpmu_probe"]["positive_control"]["passed"] is True
    assert any(e["erratum_id"] == "err-evc-masked-features" for e in res.errata)


def test_b4_three_tier_hybrid_unique_group_ids() -> None:
    from atlas.probes.cpu_numa import CpuSysfsCache, CpuSysfsEntry

    cpus = [
        CpuSysfsEntry(
            0,
            0,
            0,
            (0,),
            "core",
            (CpuSysfsCache(1, "DATA", 48, (0,), 64), CpuSysfsCache(2, "UNIFIED", 2048, (0,), 64)),
        ),
        CpuSysfsEntry(
            1,
            0,
            4,
            (1,),
            "atom",
            (CpuSysfsCache(1, "DATA", 32, (1,), 64), CpuSysfsCache(2, "UNIFIED", 4096, (1, 2), 64)),
        ),
        CpuSysfsEntry(
            2,
            0,
            5,
            (2,),
            "atom",
            (CpuSysfsCache(1, "DATA", 32, (2,), 64), CpuSysfsCache(2, "UNIFIED", 4096, (1, 2), 64)),
        ),
        CpuSysfsEntry(
            3,
            0,
            8,
            (3,),
            "atom",
            (CpuSysfsCache(1, "DATA", 32, (3,), 64), CpuSysfsCache(2, "UNIFIED", 2048, (3,), 64)),
        ),
    ]
    proc = "\n\n".join(
        f"processor\t: {c.cpu_id}\nvendor_id\t: GenuineIntel\nphysical id\t: 0\n"
        f"core id\t\t: {c.core_id}\nflags\t\t: sse4_2 avx2"
        for c in cpus
    )
    res = build_cpu_topology(proc_cpuinfo_text=proc, sysfs_cpus=cpus)
    gids = [g["group_id"] for g in res.cpu["core_groups"]]
    assert len(gids) == len(set(gids)) == 3
    classes = {g["core_class"] for g in res.cpu["core_groups"]}
    assert classes == {"P_CORE", "E_CORE", "LP_E_CORE"}


def test_b7_aarch64_no_fabricated_sse42_and_reject_unsupported_arch() -> None:
    import json

    import pytest

    arm_lscpu = json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "aarch64"},
                {"field": "Vendor ID:", "data": "ARM"},
                {"field": "Model name:", "data": "Neoverse-V2"},
                {"field": "Flags:", "data": "fp asimd aes pmull"},
            ]
        }
    )
    arm_proc = "processor\t: 0\nflags\t\t: fp asimd aes pmull\n"
    res = build_cpu_topology(proc_cpuinfo_text=arm_proc, lscpu_json_raw=arm_lscpu)
    assert res.cpu["architecture"] == "aarch64"
    assert res.cpu["core_groups"][0]["isa_extensions"] == []

    ppc_lscpu = json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "ppc64le"},
                {"field": "Model name:", "data": "POWER10"},
            ]
        }
    )
    with pytest.raises(ValueError, match="Unsupported architecture"):
        build_cpu_topology(proc_cpuinfo_text=arm_proc, lscpu_json_raw=ppc_lscpu)
