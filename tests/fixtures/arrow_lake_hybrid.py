"""Arrow Lake-S hybrid 6P+8E, sparse core_id, Intel Arc Vulkan, and NPU fixtures."""

from __future__ import annotations

import json

from atlas.probes.cpu_numa import CpuidHints, CpuSysfsCache, CpuSysfsEntry, NumaSysfsEntry

# Sparse P-core IDs (0, 4, 16, 20, 24, 28) + E-core IDs (8..15) => legacy max+1=29 vs true 14.
_P_CORE_IDS = (0, 4, 16, 20, 24, 28)
_E_CORE_IDS = tuple(range(8, 16))


def arrow_lake_cpuinfo() -> str:
    stanzas: list[str] = []
    all_ids = _P_CORE_IDS + _E_CORE_IDS
    flags = "fpu vme sse4_2 avx avx2 fma f16c avx_vnni sha_ni vaes"
    for lp, cid in enumerate(all_ids):
        stanzas.append(
            "\n".join(
                (
                    f"processor\t: {lp}",
                    "vendor_id\t: GenuineIntel",
                    "cpu family\t: 6",
                    "model\t\t: 198",
                    "model name\t: Intel(R) Core(TM) Ultra 5 235T",
                    "stepping\t: 2",
                    "physical id\t: 0",
                    f"core id\t\t: {cid}",
                    f"flags\t\t: {flags}",
                )
            )
        )
    return "\n\n".join(stanzas) + "\n"


def arrow_lake_lscpu_json() -> str:
    return json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "x86_64"},
                {"field": "Vendor ID:", "data": "GenuineIntel"},
                {"field": "Model name:", "data": "Intel(R) Core(TM) Ultra 5 235T"},
                {"field": "CPU(s):", "data": "14"},
                {"field": "Socket(s):", "data": "1"},
                {"field": "CPU family:", "data": "6"},
                {"field": "Model:", "data": "198"},
                {"field": "Stepping:", "data": "2"},
            ]
        }
    )


def arrow_lake_sysfs_cpus() -> list[CpuSysfsEntry]:
    all_lps = tuple(range(14))
    l3 = CpuSysfsCache(
        level=3, cache_type="UNIFIED", size_kib=24576, shared_cpus=all_lps, line_size_bytes=64
    )
    entries: list[CpuSysfsEntry] = []
    for lp, cid in enumerate(_P_CORE_IDS):
        entries.append(
            CpuSysfsEntry(
                cpu_id=lp,
                package_id=0,
                core_id=cid,
                thread_siblings=(lp,),
                core_type="core",
                caches=(
                    CpuSysfsCache(1, "DATA", 48, (lp,), 64),
                    CpuSysfsCache(1, "INSTRUCTION", 64, (lp,), 64),
                    CpuSysfsCache(2, "UNIFIED", 3072, (lp,), 64),
                    l3,
                ),
            )
        )
    for offset, cid in enumerate(_E_CORE_IDS):
        lp = 6 + offset
        cluster = tuple(range(6, 10)) if offset < 4 else tuple(range(10, 14))
        entries.append(
            CpuSysfsEntry(
                cpu_id=lp,
                package_id=0,
                core_id=cid,
                thread_siblings=(lp,),
                core_type="atom",
                caches=(
                    CpuSysfsCache(1, "DATA", 32, (lp,), 64),
                    CpuSysfsCache(2, "UNIFIED", 4096, cluster, 64),
                    l3,
                ),
            )
        )
    return entries


def arrow_lake_sysfs_numa() -> list[NumaSysfsEntry]:
    return [
        NumaSysfsEntry(
            numa_node_id=0,
            cpus=tuple(range(14)),
            memory_kib=64 * 1024 * 1024,
            hugepages_2mib_total=0,
            distances=(10,),
        )
    ]


def arrow_lake_cpuid_hints() -> CpuidHints:
    ct_map = dict.fromkeys(range(6), "0x40000003") | dict.fromkeys(range(6, 14), "0x20000003")
    return CpuidHints(
        cpuid_signature="0x000c0662",
        core_type_by_cpu=ct_map,
        microarch_by_class={"P_CORE": "Lion Cove", "E_CORE": "Skymont"},
        cpuid_0x4_max_ids_sharing={
            ("P_CORE", 1, "DATA"): 2,
            ("P_CORE", 1, "INSTRUCTION"): 2,
            ("P_CORE", 2, "UNIFIED"): 8,
            ("E_CORE", 1, "DATA"): 1,
            ("E_CORE", 2, "UNIFIED"): 8,
        },
        cpuid_0x1f_domain_lp={
            ("P_CORE", 1, "DATA"): 1,
            ("P_CORE", 1, "INSTRUCTION"): 1,
            ("P_CORE", 2, "UNIFIED"): 1,
            ("E_CORE", 1, "DATA"): 1,
            ("E_CORE", 2, "UNIFIED"): 4,
        },
        cpuid_0xa_version=5,
        general_counters=8,
        poison_sentinel_checked=True,
    )


ARC_VULKANINFO_SUMMARY = """
Vulkan Instance Version: 1.4.341

Devices:
========
GPU0:
\tapiVersion         = 1.4.354 (4211042)
\tdriverVersion      = 26.2.4
\tvendorID           = 0x8086
\tdeviceID           = 0x7d67
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Intel(R) Graphics (ARL)
\tdriverID           = DRIVER_ID_INTEL_OPEN_SOURCE_MESA
\tdriverName         = Intel open-source Mesa driver (ANV)
\tdriverInfo         = Mesa 26.2.4
GPU1:
\tapiVersion         = 1.4.305 (4210993)
\tdriverVersion      = 25.0.0
\tvendorID           = 0x10005
\tdeviceID           = 0x0000
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 19.1.0, 256 bits)
\tdriverName         = llvmpipe
\tdriverInfo         = Mesa 25.0.0 (LLVM 19.1.0)
""".strip()

ARC_VULKANINFO_MEMORY = """
VkPhysicalDeviceLimits:
\tmaxMemoryAllocationSize = 4294967296 (4.00 GiB)

VkPhysicalDeviceMemoryProperties:
memoryHeaps: count = 1
\tmemoryHeaps[0]:
\t\tsize   = 51539607552 (48.00 GiB)
\t\tflags:
\t\t\tMEMORY_HEAP_DEVICE_LOCAL_BIT
memoryTypes: count = 2
\tmemoryTypes[0]:
\t\theapIndex     = 0
\t\tpropertyFlags = MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
\t\t\tMEMORY_PROPERTY_HOST_VISIBLE_BIT |
\t\t\tMEMORY_PROPERTY_HOST_COHERENT_BIT
\tmemoryTypes[1]:
\t\theapIndex     = 0
\t\tpropertyFlags = MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
\t\t\tMEMORY_PROPERTY_HOST_VISIBLE_BIT |
\t\t\tMEMORY_PROPERTY_HOST_COHERENT_BIT |
\t\t\tMEMORY_PROPERTY_HOST_CACHED_BIT
""".strip()

INTEL_NPU_OPENVINO_FIXTURE = """
device_name: Intel AI Boost NPU 3720
kernel_driver: intel_vpu
kernel_driver_version: 1.0.0
firmware_version: 1.39.1
compiler version: 524293
compiler_type: DRIVER
loader_path_status: WHEEL_VS_SYSTEM_PATH_MISMATCH
accel_node_present: true
busy_time_delta_us: 148200
reference_cosine_min_verified: 0.999996
notes: openvino#40411 odd_batch corruption and MatMulInteger int32->f16 instability observed
""".strip()
