"""Tests for NVIDIA, Vulkan/Level Zero, Intel NPU/OpenVINO, and absent-hardware probes."""

from __future__ import annotations

from atlas.probes.accelerators import (
    parse_intel_npu_openvino,
    parse_nvidia_smi,
    parse_vulkaninfo,
)

from tests.fixtures.arrow_lake_hybrid import (
    ARC_VULKANINFO_MEMORY,
    ARC_VULKANINFO_SUMMARY,
    INTEL_NPU_OPENVINO_FIXTURE,
)
from tests.fixtures.dual_socket_server import TURING_NVIDIA_SMI_CSV


def test_turing_t4_and_2080ti_nvidia_smi_parsing() -> None:
    res = parse_nvidia_smi(
        TURING_NVIDIA_SMI_CSV,
        pcie_link_overrides={"0000:3b:00.0": ((3, 16), (3, 8))},
    )
    assert res.availability == "AVAILABLE"
    assert res.probe_status == "FOUND"
    assert len(res.accelerators) == 3

    t4_idle, t4_hot, rtx = res.accelerators
    assert t4_idle["vram_total_mib"] == 15360
    assert t4_idle["vram_usable_gib"] == 14.5
    assert t4_idle["cuda_compute_capability"] == "7.5"
    assert t4_idle["sm_count"] == 40
    assert t4_idle["shared_mem_default_kib"] == 48
    assert t4_idle["shared_mem_optin_kib"] == 64
    assert t4_idle["tensor_core_precision"]["bf16_tc"] is False
    assert t4_idle["tensor_core_precision"]["fp16_tc"] is True
    assert t4_idle["nvml_thermal"]["cooling_class"] == "PASSIVE_SERVER"
    assert t4_idle["nvml_thermal"]["throttle_gate_status"] == "IDLE_P8_UNWARMED"

    assert t4_hot["nvml_thermal"]["throttle_gate_status"] == "REJECTED_THERMAL_THROTTLE"
    assert "HW_THERMAL_SLOWDOWN" in t4_hot["nvml_thermal"]["throttle_reasons"]
    assert res.pcie_devices[1]["link_downgraded"] is True

    assert rtx["sm_count"] == 68
    assert rtx["vram_total_mib"] == 11264
    assert rtx["nvml_thermal"]["cooling_class"] == "ACTIVE_OPEN_AIR"
    assert rtx["nvml_thermal"]["throttle_gate_status"] == "CLEAN_STEADY_STATE"

    err_ids = {e["erratum_id"] for e in res.errata}
    assert {"err-sm75-optin-smem-64kib", "err-gpu-thermal-throttle"} <= err_ids


def test_vulkaninfo_single_alloc_limit_vs_uma_and_llvmpipe_exclusion() -> None:
    vk_res = parse_vulkaninfo(
        ARC_VULKANINFO_SUMMARY,
        detailed_text=ARC_VULKANINFO_MEMORY,
        total_system_ram_gib=64.0,
        host_readback_map={0: 0.42, 1: 31.5},
        level_zero_info={
            "probe_status": "FOUND",
            "loader_version": "1.28.2",
            "backend_driver_version": "26.05.37020",
            "device_arch": "v12.70.4",
            "subgroup_sizes": [8, 16, 32],
            "eu_or_xe_core_count": 4,
            "default_fp16_quant_nan_observed": True,
        },
    )
    assert vk_res.base.availability == "AVAILABLE"
    assert vk_res.software_devices_excluded == ("llvmpipe (LLVM 19.1.0, 256 bits)",)
    assert vk_res.single_allocation_limit_gib == 4.0
    assert vk_res.total_uma_gib == 64.0
    assert vk_res.allocation_limit_gap_detected is True

    igpu = vk_res.base.accelerators[0]
    assert igpu["vulkan"]["single_heap_wc_trap_detected"] is True
    assert igpu["vulkan"]["memory_types"][0]["wc_readback_trap"] is True
    assert igpu["vulkan"]["memory_types"][1]["caching_mode"] == "HOST_CACHED_WB"
    assert igpu["uma_budget"]["total_system_ram_gib"] == 64.0
    assert igpu["uma_budget"]["vulkan_reported_budget_gib"] == 48.0

    err_ids = {e["erratum_id"] for e in vk_res.base.errata}
    assert {
        "err-vk-single-heap-wc",
        "err-vk-single-alloc-limit",
        "err-ze-fp16-quant-nan",
    } <= err_ids


def test_intel_npu_openvino_flags_40411_and_matmul_integer() -> None:
    npu_res = parse_intel_npu_openvino(INTEL_NPU_OPENVINO_FIXTURE)
    assert npu_res.base.availability == "AVAILABLE"
    assert npu_res.compiler_version == "524293"
    assert npu_res.openvino_40411_affected is True
    assert npu_res.matmul_integer_int32_to_f16_affected is True

    npu = npu_res.base.accelerators[0]
    assert npu["loader_path_status"] == "WHEEL_VS_SYSTEM_PATH_MISMATCH"
    assert npu["lowering_invariants"]["max_verified_static_batch"] == 1
    assert npu["lowering_invariants"]["supports_fake_quantize"] is False
    assert npu["lowering_invariants"]["odd_batch_corruption_observed"] is True
    assert npu["busy_time_delta_us"] == 148200

    err_ids = {e["erratum_id"] for e in npu_res.base.errata}
    assert {"err-npu-odd-batch-and-fq", "err-npu-matmul-integer-i32-f16"} <= err_ids


def test_graceful_unavailable_when_hardware_absent() -> None:
    nv = parse_nvidia_smi(None)
    assert nv.availability == "UNAVAILABLE"
    assert nv.probe_status == "COULD_NOT_LOOK"
    assert nv.positive_control["passed"] is True
    assert nv.accelerators == ()

    vk = parse_vulkaninfo(None)
    assert vk.base.availability == "UNAVAILABLE"
    assert vk.base.probe_status == "COULD_NOT_LOOK"

    npu = parse_intel_npu_openvino(None)
    assert npu.base.availability == "UNAVAILABLE"
    assert npu.base.probe_status == "COULD_NOT_LOOK"

    nv_empty = parse_nvidia_smi("")
    assert nv_empty.availability == "UNAVAILABLE"
    assert nv_empty.probe_status == "FOUND_NONE"

    nv_err = parse_nvidia_smi("NVIDIA-SMI has failed because it couldn't communicate")
    assert nv_err.availability == "UNAVAILABLE"
    assert nv_err.probe_status == "COULD_NOT_LOOK"


def test_b5_npu_fail_closed_hex_and_negation() -> None:
    # Missing compiler version fails closed.
    r_missing = parse_intel_npu_openvino("device_name: Intel AI Boost")
    assert r_missing.openvino_40411_affected is True
    assert r_missing.base.accelerators[0]["lowering_invariants"]["supports_fake_quantize"] is False
    assert r_missing.base.accelerators[0]["lowering_invariants"]["verified_quant_modes"] == []

    # Semver unparseable fails closed.
    r_semver = parse_intel_npu_openvino("device_name: Intel AI Boost\ncompiler_version: 8.5.0")
    assert r_semver.openvino_40411_affected is True
    assert r_semver.base.accelerators[0]["lowering_invariants"]["supports_fake_quantize"] is False

    # Hex for 524293 triggers openvino#40411.
    r_hex = parse_intel_npu_openvino("device_name: Intel AI Boost\ncompiler_version: 0x00080005")
    assert r_hex.openvino_40411_affected is True
    assert r_hex.matmul_integer_int32_to_f16_affected is True

    # Newer compiler with negated text / explicit false does NOT false-positive.
    r_fixed = parse_intel_npu_openvino(
        "device_name: Intel AI Boost\n"
        "compiler_version: 524294\n"
        "odd_batch_corruption_observed: false\n"
        "notes: Fixed openvino#40411; No matmulinteger bug observed"
    )
    assert r_fixed.openvino_40411_affected is False
    assert r_fixed.matmul_integer_int32_to_f16_affected is False
    assert r_fixed.base.accelerators[0]["lowering_invariants"]["supports_fake_quantize"] is True


def test_b6_vulkan_per_gpu_block_scoping_no_llvmpipe_bleed() -> None:
    detailed = (
        "GPU0:\n"
        "VkPhysicalDeviceLimits:\n"
        "\tmaxMemoryAllocationSize = 4294967296 (4.00 GiB)\n"
        "memoryHeaps[0]:\n"
        "\tsize = 51539607552 (48.00 GiB)\n"
        "\tMEMORY_HEAP_DEVICE_LOCAL_BIT\n"
        "memoryTypes[0]:\n"
        "\theapIndex = 0\n"
        "\tpropertyFlags = MEMORY_PROPERTY_DEVICE_LOCAL_BIT | "
        "MEMORY_PROPERTY_HOST_VISIBLE_BIT | MEMORY_PROPERTY_HOST_COHERENT_BIT\n"
        "GPU1:\n"
        "VkPhysicalDeviceLimits:\n"
        "\tmaxMemoryAllocationSize = 2147483648 (2.00 GiB)\n"
        "memoryHeaps[0]:\n"
        "\tsize = 68719476736 (64.00 GiB)\n"
        "\tMEMORY_HEAP_DEVICE_LOCAL_BIT\n"
    )
    res = parse_vulkaninfo(
        ARC_VULKANINFO_SUMMARY, detailed_text=detailed, total_system_ram_gib=64.0
    )
    igpu = res.base.accelerators[0]
    assert len(igpu["vulkan"]["heaps"]) == 1
    assert igpu["vulkan"]["heaps"][0]["classification"] == "UMA_SINGLE_HEAP"
    assert igpu["vulkan"]["single_heap_wc_trap_detected"] is True
    assert res.single_allocation_limit_gib == 4.0

    # Reversed GPU order: llvmpipe is GPU0, Intel iGPU is GPU1.
    rev_summary = (
        "Vulkan Instance Version: 1.4.341\n"
        "GPU0:\n\tdeviceType = PHYSICAL_DEVICE_TYPE_CPU\n\tdeviceName = llvmpipe\n"
        "GPU1:\n\tvendorID = 0x8086\n\tdeviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU\n"
        "\tdeviceName = Intel(R) Graphics (ARL)\n"
    )
    rev_detail = (
        "GPU0:\n\tmaxMemoryAllocationSize = 2147483648 (2.00 GiB)\n"
        "memoryHeaps[0]:\n\tsize = 68719476736 (64.00 GiB)\n\tMEMORY_HEAP_DEVICE_LOCAL_BIT\n"
        "GPU1:\n\tmaxMemoryAllocationSize = 8589934592 (8.00 GiB)\n"
        "memoryHeaps[0]:\n\tsize = 51539607552 (48.00 GiB)\n\tMEMORY_HEAP_DEVICE_LOCAL_BIT\n"
    )
    res_rev = parse_vulkaninfo(rev_summary, detailed_text=rev_detail, total_system_ram_gib=64.0)
    assert res_rev.single_allocation_limit_gib == 8.0
    assert res_rev.base.accelerators[0]["vulkan"]["heaps"][0]["size_gib"] == 48.0


def test_nvidia_low_fixes_l40s_0x8_and_na_temp() -> None:
    csv_lines = "\n".join(
        (
            (
                "NVIDIA L40S, 00000000:18:00.0, 46068, 45000, 8.9, 100.0, 350.0, "
                "350.0, P0, 60, 0x8, 570.124, Enabled"
            ),
            (
                "Tesla T4, 00000000:3b:00.0, 15360, 14848, 7.5, [N/A], 70.0, "
                "70.0, P0, [N/A], 0x0, 570.124, Enabled"
            ),
        )
    )
    res = parse_nvidia_smi(csv_lines)
    l40s, t4_na = res.accelerators
    assert l40s["sm_count"] == 142
    assert "HW_THERMAL_SLOWDOWN" in l40s["nvml_thermal"]["throttle_reasons"]
    assert l40s["nvml_thermal"]["throttle_gate_status"] == "REJECTED_THERMAL_THROTTLE"
    assert t4_na["nvml_thermal"]["throttle_gate_status"] != "CLEAN_STEADY_STATE"


def test_n2_nvidia_0x48_throttle_deduplicates_and_validates() -> None:
    import copy
    import json
    from pathlib import Path

    from atlas.schema import stamp_node_fingerprints, validate_manifest

    csv_0x48 = (
        "Tesla T4, 00000000:18:00.0, 15360, 14848, 7.5, 68.0, 70.0, "
        "70.0, P0, 84, 0x48, 570.124, Enabled"
    )
    res = parse_nvidia_smi(csv_0x48)
    gpu = res.accelerators[0]
    assert gpu["nvml_thermal"]["throttle_reasons"] == ["HW_THERMAL_SLOWDOWN"]

    sample_path = (
        Path(__file__).resolve().parent.parent / "examples" / "sample_heterogeneous_cluster.json"
    )
    cluster = json.loads(sample_path.read_text(encoding="utf-8"))
    node = copy.deepcopy(cluster["nodes"][1])
    node["pcie_devices"] = list(res.pcie_devices)
    node["accelerators"] = list(res.accelerators)
    node["intra_node_p2p_links"] = []
    node["network_interfaces"] = []
    node = stamp_node_fingerprints(node)
    rep = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert rep.valid, rep.errors
