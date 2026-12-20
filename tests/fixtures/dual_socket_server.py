"""Dual-socket Broadwell-EP, EVC-masked Skylake-SP guest, and Turing T4/2080 Ti fixtures."""

from __future__ import annotations

import json

from atlas.probes.cpu_numa import CpuidHints, CpuSysfsCache, CpuSysfsEntry, NumaSysfsEntry


def broadwell_dual_socket_cpuinfo() -> str:
    stanzas: list[str] = []
    flags = "fpu vme sse4_2 avx avx2 fma f16c"
    for sock in (0, 1):
        for cid in range(12):
            lp = sock * 12 + cid
            stanzas.append(
                "\n".join(
                    (
                        f"processor\t: {lp}",
                        "vendor_id\t: GenuineIntel",
                        "cpu family\t: 6",
                        "model\t\t: 79",
                        "model name\t: Intel(R) Xeon(R) CPU E5-2680 v4 class",
                        "stepping\t: 1",
                        f"physical id\t: {sock}",
                        f"core id\t\t: {cid}",
                        f"flags\t\t: {flags}",
                    )
                )
            )
    return "\n\n".join(stanzas) + "\n"


def broadwell_dual_socket_sysfs() -> tuple[list[CpuSysfsEntry], list[NumaSysfsEntry]]:
    entries: list[CpuSysfsEntry] = []
    for sock in (0, 1):
        sock_lps = tuple(range(sock * 12, (sock + 1) * 12))
        l3 = CpuSysfsCache(3, "UNIFIED", 30720, sock_lps, 64)
        for cid in range(12):
            lp = sock * 12 + cid
            entries.append(
                CpuSysfsEntry(
                    cpu_id=lp,
                    package_id=sock,
                    core_id=cid,
                    thread_siblings=(lp,),
                    core_type=None,
                    caches=(
                        CpuSysfsCache(1, "DATA", 32, (lp,), 64),
                        CpuSysfsCache(2, "UNIFIED", 256, (lp,), 64),
                        l3,
                    ),
                )
            )
    numa = [
        NumaSysfsEntry(0, tuple(range(12)), 128 * 1024 * 1024, 1024, (10, 21)),
        NumaSysfsEntry(1, tuple(range(12, 24)), 128 * 1024 * 1024, 1024, (21, 10)),
    ]
    return entries, numa


def skylake_evc_masked_cpuinfo() -> str:
    stanzas: list[str] = []
    # Skylake-SP (family 6 model 85) with AVX-512 & sha_ni masked by hypervisor EVC.
    flags = "fpu vme sse4_2 avx avx2 fma f16c hypervisor"
    for sock in (0, 1):
        for cid in range(4):
            lp = sock * 4 + cid
            stanzas.append(
                "\n".join(
                    (
                        f"processor\t: {lp}",
                        "vendor_id\t: GenuineIntel",
                        "cpu family\t: 6",
                        "model\t\t: 85",
                        "model name\t: Intel(R) Xeon(R) Platinum 8164 CPU @ 2.00GHz",
                        "stepping\t: 4",
                        f"physical id\t: {sock}",
                        f"core id\t\t: {cid}",
                        f"flags\t\t: {flags}",
                    )
                )
            )
    return "\n\n".join(stanzas) + "\n"


def skylake_evc_lscpu_json() -> str:
    return json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "x86_64"},
                {"field": "Vendor ID:", "data": "GenuineIntel"},
                {"field": "Model name:", "data": "Intel(R) Xeon(R) Platinum 8164 CPU @ 2.00GHz"},
                {"field": "CPU(s):", "data": "8"},
                {"field": "Socket(s):", "data": "2"},
                {"field": "Hypervisor vendor:", "data": "VMware"},
            ]
        }
    )


def skylake_evc_hints() -> CpuidHints:
    return CpuidHints(
        cpuid_signature="0x00050654",
        evc_baseline="Broadwell compatibility mask",
        vnuma_alignment="MISALIGNED_WARNING",
        cpuid_0xa_version=0,
        general_counters=0,
        poison_sentinel_checked=True,
    )


TURING_NVIDIA_SMI_CSV = "\n".join(
    (
        (
            "Tesla T4, 00000000:18:00.0, 15360, 14848, 7.5, 18.2, 70.0, 70.0, "
            "P8, 52, 0x0000000000000001, 570.124, Enabled"
        ),
        (
            "Tesla T4, 00000000:3b:00.0, 15360, 14848, 7.5, 69.5, 70.0, 70.0, "
            "P0, 83, 0x0000000000000040, 570.124, Enabled"
        ),
        (
            "NVIDIA GeForce RTX 2080 Ti, 00000000:af:00.0, 11264, 10854, 7.5, 240.0, "
            "260.0, 250.0, P0, 61, 0x0000000000000000, 570.124, Disabled"
        ),
    )
)
