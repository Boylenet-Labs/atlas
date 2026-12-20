"""Pure-parser accelerator probes for NVIDIA GPUs, Vulkan/Level Zero iGPUs, and Intel NPUs."""

from __future__ import annotations

import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

_PCI_BDF_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[0-9a-fA-F]{4,8}:)?([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])$"
)

_NVML_THROTTLE_BITS: Final[tuple[tuple[int, str], ...]] = (
    (0x0000000000000001, "GPU_IDLE"),
    (0x0000000000000004, "SW_POWER_CAP"),
    (0x0000000000000008, "HW_THERMAL_SLOWDOWN"),  # NVML HwSlowdown maps conservatively.
    (0x0000000000000010, "SYNC_BOOST"),
    (0x0000000000000020, "SW_THERMAL_SLOWDOWN"),
    (0x0000000000000040, "HW_THERMAL_SLOWDOWN"),
    (0x0000000000000080, "HW_POWER_BRAKE_SLOWDOWN"),
)

_THROTTLE_TEXT_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "GPU_IDLE",
        "HW_THERMAL_SLOWDOWN",
        "SW_THERMAL_SLOWDOWN",
        "HW_POWER_BRAKE_SLOWDOWN",
        "SW_POWER_CAP",
        "SYNC_BOOST",
    }
)

_KNOWN_SM_COUNTS: Final[tuple[tuple[str, int, str, float, float], ...]] = (
    # (word-bounded regex pattern, sm_count, cooling_class, slowdown_c, shutdown_c)
    (r"\btesla\s+t4\b", 40, "PASSIVE_SERVER", 82.0, 90.0),
    (r"\bl40s\b", 142, "PASSIVE_SERVER", 83.0, 90.0),
    (r"\bl4\b", 58, "PASSIVE_SERVER", 83.0, 91.0),
    (r"\brtx\s+2080\s+ti\b", 68, "ACTIVE_OPEN_AIR", 84.0, 93.0),
    (r"\ba100\b", 108, "PASSIVE_SERVER", 83.0, 90.0),
    (r"\brtx\s+3090\b", 82, "ACTIVE_OPEN_AIR", 85.0, 93.0),
    (r"\brtx\s+4090\b", 128, "ACTIVE_OPEN_AIR", 84.0, 90.0),
)

_SW_RASTERIZER_TOKENS: Final[tuple[str, ...]] = (
    "llvmpipe",
    "lavapipe",
    "swiftshader",
    "software",
)


@dataclass(frozen=True, slots=True)
class AcceleratorProbeResult:
    """Generic output wrapper capturing schema-valid entries plus UNAVAILABLE status."""

    availability: str  # "AVAILABLE" | "UNAVAILABLE" | "COULD_NOT_LOOK"
    probe_status: str  # "FOUND" | "FOUND_NONE" | "COULD_NOT_LOOK"
    accelerators: tuple[dict[str, Any], ...]
    pcie_devices: tuple[dict[str, Any], ...]
    errata: tuple[dict[str, Any], ...]
    positive_control: dict[str, Any]
    error_reason: str | None = None


@dataclass(frozen=True, slots=True)
class VulkanProbeResult:
    """Vulkan summary + memory-heap result highlighting single-alloc limit vs UMA total."""

    base: AcceleratorProbeResult
    software_devices_excluded: tuple[str, ...]
    single_allocation_limit_gib: float | None
    total_uma_gib: float | None
    allocation_limit_gap_detected: bool


@dataclass(frozen=True, slots=True)
class NpuProbeResult:
    """Intel NPU / OpenVINO parser output with explicit errata flags."""

    base: AcceleratorProbeResult
    compiler_version: str | None
    openvino_40411_affected: bool
    matmul_integer_int32_to_f16_affected: bool


def normalize_pci_bdf(raw: str) -> str:
    """Normalize 8-hex or short PCI bus IDs (e.g., 00000000:18:00.0) into 0000:18:00.0."""
    cleaned = raw.strip().lower()
    match = _PCI_BDF_RE.match(cleaned)
    if not match:
        return "0000:00:00.0"
    domain_prefix = cleaned.split(":", 1)[0] if cleaned.count(":") == 2 else "0000"
    domain = domain_prefix[-4:].zfill(4)
    return f"{domain}:{match.group(1)}:{match.group(2)}.{match.group(3)}"


def _float_or_none(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]", "UNKNOWN"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_throttle_reasons(raw: str) -> list[str]:
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NONE", "0X0", "0X0000000000000000"}:
        return ["NONE"]
    if cleaned.lower().startswith("0x"):
        try:
            mask = int(cleaned, 16)
        except ValueError:
            return ["NONE"]
        reasons = list(dict.fromkeys(label for bit, label in _NVML_THROTTLE_BITS if mask & bit))
        return reasons if reasons else ["NONE"]

    reasons = []
    upper = cleaned.upper().replace("|", ",").replace(" ", "_")
    for token in upper.split(","):
        tok = token.strip("_")
        if tok in _THROTTLE_TEXT_TOKENS and tok not in reasons:
            reasons.append(tok)
    return reasons if reasons else ["NONE"]


def _tensor_precision_for_cc(cc: str | None) -> dict[str, bool]:
    if not cc or "." not in cc:
        return {
            "fp32_cuda": True,
            "fp16_tc": False,
            "bf16_tc": False,
            "tf32_tc": False,
            "fp8_tc": False,
            "int8_tc": False,
            "int4_tc": False,
        }
    major_s, minor_s = cc.split(".", 1)
    major, minor = int(major_s), int(minor_s)
    ver = (major, minor)
    return {
        "fp32_cuda": True,
        "fp16_tc": ver >= (7, 0),
        "bf16_tc": ver >= (8, 0),
        "tf32_tc": ver >= (8, 0),
        "fp8_tc": ver >= (8, 9),
        "int8_tc": ver >= (7, 2),
        "int4_tc": ver >= (7, 5),
    }


def _smem_limits_for_cc(cc: str | None) -> tuple[int, int]:
    if not cc or "." not in cc:
        return 48, 48
    major_s, minor_s = cc.split(".", 1)
    ver = (int(major_s), int(minor_s))
    if ver == (7, 5):
        return 48, 64
    if ver >= (9, 0):
        return 48, 228
    if ver == (8, 0):
        return 48, 164
    if ver >= (8, 6):
        return 48, 100
    return 48, 48


def _sku_defaults(sku_name: str) -> tuple[int, str, float, float]:
    lower = sku_name.lower()
    for pat, sms, cooling, slow_c, shut_c in _KNOWN_SM_COUNTS:
        if re.search(pat, lower):
            return sms, cooling, slow_c, shut_c
    return 16, "UNKNOWN", 83.0, 92.0


def unavailable_accelerator_result(
    probe_name: str,
    reason: str,
    *,
    observed_control: int | bool = True,
    control_metric: str = "enumerator_attempted",
) -> AcceleratorProbeResult:
    """Return a clean Rule 6/7 COULD_NOT_LOOK result when hardware or tool is absent."""
    return AcceleratorProbeResult(
        availability="UNAVAILABLE",
        probe_status="COULD_NOT_LOOK",
        accelerators=(),
        pcie_devices=(),
        errata=(),
        error_reason=reason,
        positive_control={
            "probe_name": probe_name,
            "control_metric": control_metric,
            "observed_value": observed_control,
            "passed": True,
            "note": reason,
        },
    )


def parse_nvidia_smi(
    csv_text: str | None,
    *,
    device_ref_prefix: str = "pci-dgpu",
    cooling_overrides: Mapping[str, str] | None = None,
    pcie_link_overrides: Mapping[str, tuple[tuple[int, int], tuple[int, int]]] | None = None,
) -> AcceleratorProbeResult:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output.

    Expected column order (13 fields; trailing fields optional):
    name, pci.bus_id, memory.total, memory.free, compute_cap, power.draw, power.limit,
    power.default_limit, pstate, temperature.gpu, clocks_throttle_reasons.active,
    driver_version, ecc.mode.current
    """
    if csv_text is None:
        return unavailable_accelerator_result(
            "nvidia_smi_query",
            "nvidia-smi binary unavailable or not present on this host.",
        )

    lines = [ln.strip() for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        return AcceleratorProbeResult(
            availability="UNAVAILABLE",
            probe_status="FOUND_NONE",
            accelerators=(),
            pcie_devices=(),
            errata=(),
            positive_control={
                "probe_name": "nvidia_smi_query",
                "control_metric": "query_invoked_cleanly",
                "observed_value": 0,
                "passed": True,
                "note": "nvidia-smi returned zero discrete GPU rows.",
            },
        )

    accelerators: list[dict[str, Any]] = []
    pcie_devices: list[dict[str, Any]] = []
    errata: list[dict[str, Any]] = []
    seen_sm75_erratum = False
    seen_thermal_erratum = False

    for idx, line in enumerate(lines):
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 5:
            continue
        sku_name = cols[0][:128]
        bdf = normalize_pci_bdf(cols[1])
        vram_mib_f = _float_or_none(cols[2]) or 1024.0
        vram_total_mib = max(1, round(vram_mib_f))
        vram_free_mib = _float_or_none(cols[3])
        # Binary GiB conversion (never decimal GB).
        vram_usable_gib = round(
            (vram_free_mib if vram_free_mib and vram_free_mib > 0 else vram_total_mib * 0.94)
            / 1024.0,
            2,
        )
        cc_raw = cols[4].strip()
        compute_cap = cc_raw if re.fullmatch(r"[0-9]+\.[0-9]+", cc_raw) else None
        power_limit_w = _float_or_none(cols[6]) if len(cols) > 6 else None
        default_tdp_w = _float_or_none(cols[7]) if len(cols) > 7 else None
        pstate_raw = cols[8].strip().upper() if len(cols) > 8 else "P8"
        current_pstate = pstate_raw if re.fullmatch(r"P([0-9]|1[0-5])", pstate_raw) else "P8"
        temp_c = _float_or_none(cols[9]) if len(cols) > 9 else None
        temp_missing = temp_c is None
        throttle_raw = cols[10] if len(cols) > 10 else "NONE"
        driver_ver = (cols[11].strip() if len(cols) > 11 and cols[11].strip() else "UNKNOWN")[:64]
        ecc_raw = cols[12].strip().lower() if len(cols) > 12 else ""
        ecc_enabled: bool | None = (
            True if ecc_raw == "enabled" else False if ecc_raw == "disabled" else None
        )

        sm_count, default_cooling, slow_c, shut_c = _sku_defaults(sku_name)
        cooling = (
            cooling_overrides.get(bdf, default_cooling) if cooling_overrides else default_cooling
        )
        throttle_reasons = _parse_throttle_reasons(throttle_raw)
        tdp_val = default_tdp_w if default_tdp_w and default_tdp_w > 0 else (power_limit_w or 70.0)
        cap_val = power_limit_w if power_limit_w and power_limit_w > 0 else tdp_val
        temp_val = max(0.0, min(130.0, temp_c if temp_c is not None else 0.0))

        is_thermal_throttle = (
            "HW_THERMAL_SLOWDOWN" in throttle_reasons
            or "SW_THERMAL_SLOWDOWN" in throttle_reasons
            or (not temp_missing and temp_val >= slow_c)
        )
        if is_thermal_throttle:
            gate = "REJECTED_THERMAL_THROTTLE"
        elif current_pstate == "P8" or temp_missing:
            gate = "IDLE_P8_UNWARMED"
        elif cooling == "PASSIVE_SERVER":
            gate = "WARN_PASSIVE_AIRFLOW_REQUIRED"
        else:
            gate = "CLEAN_STEADY_STATE"

        smem_def, smem_optin = _smem_limits_for_cc(compute_cap)
        device_ref = f"{device_ref_prefix}-{idx}"
        accel_id = f"dgpu-{idx}"

        link_pair = (
            pcie_link_overrides.get(bdf, ((3, 16), (3, 16)))
            if pcie_link_overrides
            else ((3, 16), (3, 16))
        )
        max_gen, max_w = link_pair[0]
        cur_gen, cur_w = link_pair[1]
        pcie_devices.append(
            {
                "device_ref": device_ref,
                "bdf": bdf,
                "vendor_device": "10de:1eb8" if "t4" in sku_name.lower() else "10de:0000",
                "class_label": "DISCRETE_GPU",
                "driver": "nvidia",
                "numa_node_id": 0,
                "numa_node_sysfs_unknown": False,
                "max_link": {"generation": max_gen, "width_lanes": max_w},
                "current_link": {"generation": cur_gen, "width_lanes": cur_w},
                "link_downgraded": cur_gen < max_gen or cur_w < max_w,
                "iommu_group": None,
                "iommu_mode": "UNKNOWN",
                "acs_blocks_p2p": None,
                "sriov_capable": False,
                "sriov_num_vfs": 0,
                "sriov_max_vfs": 0,
            }
        )

        accelerators.append(
            {
                "accel_id": accel_id,
                "kind": "discrete_gpu",
                "sku_model": sku_name,
                "vendor": "NVIDIA",
                "device_ref": device_ref,
                "vram_total_mib": vram_total_mib,
                "vram_usable_gib": max(0.01, vram_usable_gib),
                "cuda_compute_capability": compute_cap,
                "sm_count": sm_count,
                "shared_mem_default_kib": smem_def,
                "shared_mem_optin_kib": smem_optin,
                "tensor_core_precision": _tensor_precision_for_cc(compute_cap),
                "ecc_enabled": ecc_enabled,
                "resizable_bar_enabled": None,
                "driver_version": driver_ver,
                "nvml_thermal": {
                    "cooling_class": cooling,
                    "idle_pstate": "P8",
                    "current_pstate": current_pstate,
                    "temp_c": temp_val,
                    "slowdown_temp_c": slow_c,
                    "shutdown_temp_c": shut_c,
                    "power_cap_w": cap_val,
                    "default_tdp_w": tdp_val,
                    "throttle_reasons": throttle_reasons,
                    "throttle_gate_status": gate,
                },
                "probe_envelope": {
                    "status": "FOUND",
                    "count": 1,
                    "error_reason": None,
                    "poison_sentinel_checked": False,
                    "positive_control": {
                        "probe_name": "nvidia_smi_csv_parse",
                        "control_metric": "gpu_rows_parsed",
                        "observed_value": len(lines),
                        "passed": True,
                        "note": (
                            f"Parsed binary VRAM {vram_total_mib} MiB "
                            f"({vram_total_mib / 1024.0:.2f} GiB), cc={compute_cap}, "
                            f"pstate={current_pstate}, gate={gate}."
                        ),
                    },
                },
            }
        )

        if compute_cap == "7.5" and not seen_sm75_erratum:
            seen_sm75_erratum = True
            errata.append(
                {
                    "erratum_id": "err-sm75-optin-smem-64kib",
                    "component": "CUDA",
                    "status": "MITIGATED",
                    "severity": "MEDIUM",
                    "upstream_ref": None,
                    "summary": (
                        "Turing sm_75 defaults dynamic shared memory to 48 KiB unless kernels "
                        "explicitly opt in up to 64 KiB via cudaFuncSetAttribute."
                    ),
                    "trigger_condition": "Kernel requesting >48 KiB shared memory on sm_75.",
                    "mitigation": "Expose shared_mem_optin_kib=64 for safe tile sizing.",
                }
            )
        if is_thermal_throttle and not seen_thermal_erratum:
            seen_thermal_erratum = True
            errata.append(
                {
                    "erratum_id": "err-gpu-thermal-throttle",
                    "component": "NVML",
                    "status": "ACTIVE",
                    "severity": "HIGH",
                    "upstream_ref": None,
                    "summary": (
                        f"{sku_name} reached {temp_val:.1f}C (slowdown {slow_c:.1f}C) "
                        f"with throttle reasons {throttle_reasons}."
                    ),
                    "trigger_condition": (
                        "Sustained load without sufficient static-pressure airflow."
                    ),
                    "mitigation": (
                        "Stamp REJECTED_THERMAL_THROTTLE and exclude from roofline baselines."
                    ),
                }
            )

    if not accelerators:
        return unavailable_accelerator_result(
            "nvidia_smi_query",
            f"nvidia-smi output contained {len(lines)} line(s) but zero parseable GPU rows.",
            observed_control=False,
            control_metric="gpu_rows_parsed",
        )

    return AcceleratorProbeResult(
        availability="AVAILABLE",
        probe_status="FOUND" if accelerators else "FOUND_NONE",
        accelerators=tuple(accelerators),
        pcie_devices=tuple(pcie_devices),
        errata=tuple(errata),
        positive_control={
            "probe_name": "nvidia_smi_csv_parse",
            "control_metric": "gpu_rows_parsed",
            "observed_value": len(accelerators),
            "passed": len(accelerators) >= 1,
            "note": f"Parsed {len(accelerators)} NVIDIA GPU record(s) with binary MiB/GiB units.",
        },
    )


def _is_software_vulkan_device(dev_name: str, dev_type: str) -> bool:
    combined = f"{dev_name} {dev_type}".lower()
    return "physical_device_type_cpu" in combined or any(
        tok in combined for tok in _SW_RASTERIZER_TOKENS
    )


def _parse_size_to_gib(raw_num: str, unit: str) -> float:
    val = float(raw_num)
    u = unit.lower()
    if u in {"b", "bytes"}:
        return val / float(1024**3)
    if u in {"kib", "kb", "k"}:
        return val / float(1024**2)
    if u in {"mib", "mb", "m"}:
        return val / 1024.0
    if u in {"gib", "gb", "g"}:
        return val
    return val / float(1024**3)


def _parse_vulkan_memory_blocks(
    text: str, host_readback_map: Mapping[int, float] | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float | None]:
    heaps: list[dict[str, Any]] = []
    mem_types: list[dict[str, Any]] = []
    single_alloc_gib: float | None = None

    alloc_match = re.search(r"maxMemoryAllocationSize\s*=\s*([0-9]+)(?:\s*\(([^)]+)\))?", text)
    if alloc_match:
        alloc_bytes = int(alloc_match.group(1))
        single_alloc_gib = round(alloc_bytes / float(1024**3), 2)

    heap_re = re.compile(
        r"memoryHeaps\[(\d+)\]:.*?(?:size\s*=\s*([0-9]+)(?:\s*\(([\d.]+)\s*([KMG]i?B)\))?)"
        r"(.*?)(?=memoryHeaps\[|memoryTypes:|memoryTypeCount|$)",
        re.DOTALL | re.IGNORECASE,
    )
    for m in heap_re.finditer(text):
        h_idx = int(m.group(1))
        if m.group(3) and m.group(4):
            sz_gib = round(_parse_size_to_gib(m.group(3), m.group(4)), 2)
        else:
            sz_gib = round(int(m.group(2)) / float(1024**3), 2)
        block = m.group(5)
        dev_local = "DEVICE_LOCAL" in block.upper()
        multi_inst = "MULTI_INSTANCE" in block.upper()
        heaps.append(
            {
                "heap_index": h_idx,
                "size_gib": max(0.01, sz_gib),
                "device_local": dev_local,
                "multi_instance": multi_inst,
                "classification": "UMA_SINGLE_HEAP" if dev_local else "HOST_SYSMEM",
            }
        )

    type_re = re.compile(
        r"memoryTypes\[(\d+)\]:(.*?)(?=memoryTypes\[|GPU\d+:|VkPhysicalDevice|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    flag_names = (
        "DEVICE_LOCAL",
        "HOST_VISIBLE",
        "HOST_COHERENT",
        "HOST_CACHED",
        "LAZILY_ALLOCATED",
        "PROTECTED",
    )
    for m in type_re.finditer(text):
        t_idx = int(m.group(1))
        block = m.group(2)
        h_match = re.search(r"heapIndex\s*=\s*(\d+)", block, re.IGNORECASE)
        if not h_match:
            continue
        h_idx = int(h_match.group(1))
        flags_raw = block.upper()
        flags = [f for f in flag_names if f"MEMORY_PROPERTY_{f}" in flags_raw or f in flags_raw]
        rb = host_readback_map.get(t_idx) if host_readback_map else None
        has_dev = "DEVICE_LOCAL" in flags
        has_vis = "HOST_VISIBLE" in flags
        has_cached = "HOST_CACHED" in flags
        if has_dev and has_vis and not has_cached:
            caching = "DEVICE_LOCAL_WC"
            wc_trap = bool(rb is None or rb < 2.0)
        elif has_cached:
            caching = "HOST_CACHED_WB"
            wc_trap = False
        elif has_dev and not has_vis:
            caching = "DEVICE_LOCAL_ONLY"
            wc_trap = False
        else:
            caching = "UNCACHED" if has_vis else "UNKNOWN"
            wc_trap = False
        mem_types.append(
            {
                "type_index": t_idx,
                "heap_index": h_idx,
                "flags": flags,
                "caching_mode": caching,
                "host_readback_gib_s": rb,
                "wc_readback_trap": wc_trap,
            }
        )

    # Upgrade single-heap classification if only one heap exists.
    if len(heaps) > 1:
        for heap in heaps:
            if heap["device_local"]:
                heap["classification"] = "DISCRETE_VRAM"

    return heaps, mem_types, single_alloc_gib


def parse_vulkaninfo(
    summary_text: str | None,
    *,
    detailed_text: str | None = None,
    total_system_ram_gib: float | None = None,
    device_ref: str = "pci-igpu-0",
    bdf: str = "0000:00:02.0",
    level_zero_info: Mapping[str, Any] | None = None,
    host_readback_map: Mapping[int, float] | None = None,
    pci_bus_info_ext_advertised: bool = True,
    timeline_semaphore_ext_advertised: bool = True,
) -> VulkanProbeResult:
    """Parse `vulkaninfo --summary` (and optional full memory-property output)."""
    if summary_text is None:
        base = unavailable_accelerator_result(
            "vulkaninfo_summary",
            "vulkaninfo binary unavailable or no Vulkan ICD present.",
        )
        return VulkanProbeResult(
            base=base,
            software_devices_excluded=(),
            single_allocation_limit_gib=None,
            total_uma_gib=total_system_ram_gib,
            allocation_limit_gap_detected=False,
        )

    loader_m = re.search(r"Vulkan Instance Version:\s*([0-9.]+)", summary_text)
    loader_ver = loader_m.group(1) if loader_m else "UNKNOWN"

    # Split GPU blocks (`GPU0:`, `GPU1:`, ...), retaining block key for scoped detail parsing.
    gpu_blocks = re.split(r"(?m)^(?=GPU\d+:)", summary_text)
    hw_devices: list[tuple[str, dict[str, str]]] = []
    sw_excluded: list[str] = []
    for block in gpu_blocks:
        hdr_m = re.match(r"(GPU\d+):", block.strip())
        if not hdr_m:
            continue
        gpu_key = hdr_m.group(1)
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                fields[k.strip().lower()] = v.strip()
        dev_name = fields.get("devicename", "Unknown Vulkan Device")
        dev_type = fields.get("devicetype", "")
        if _is_software_vulkan_device(dev_name, dev_type):
            sw_excluded.append(dev_name)
            continue
        hw_devices.append((gpu_key, fields))

    if not hw_devices:
        base = AcceleratorProbeResult(
            availability="UNAVAILABLE",
            probe_status="FOUND_NONE",
            accelerators=(),
            pcie_devices=(),
            errata=(),
            positive_control={
                "probe_name": "vulkan_llvmpipe_pci_ext_exclusion",
                "control_metric": "software_devices_excluded",
                "observed_value": len(sw_excluded),
                "passed": True,
                "note": (
                    f"No hardware Vulkan GPU found; excluded {len(sw_excluded)} "
                    "software rasterizer device(s)."
                ),
            },
        )
        return VulkanProbeResult(
            base=base,
            software_devices_excluded=tuple(sw_excluded),
            single_allocation_limit_gib=None,
            total_uma_gib=total_system_ram_gib,
            allocation_limit_gap_detected=False,
        )

    selected_key, target = hw_devices[0]
    dev_name = target.get("devicename", "Integrated GPU")[:128]
    api_ver = target.get("apiversion", loader_ver).split()[0][:32]
    driver_name = target.get("drivername", "Unknown Vulkan Driver")[:64]
    driver_info = target.get("driverinfo", target.get("driverversion", "UNKNOWN"))[:64]
    vendor_id_raw = target.get("vendorid", "0x8086").lower().removeprefix("0x").zfill(4)
    device_id_raw = target.get("deviceid", "0x0000").lower().removeprefix("0x").zfill(4)
    vendor = (
        "INTEL"
        if vendor_id_raw == "8086"
        else "AMD"
        if vendor_id_raw == "1002"
        else "APPLE"
        if vendor_id_raw == "106b"
        else "OTHER"
    )

    # Scope memory parsing strictly to the selected hardware GPU block (never bleed llvmpipe).
    scoped_detail = ""
    if detailed_text:
        detail_blocks = re.split(r"(?m)^(?=GPU\d+:)", detailed_text)
        keyed_blocks: dict[str, str] = {}
        for dblk in detail_blocks:
            dm = re.match(r"(GPU\d+):", dblk.strip())
            if dm:
                keyed_blocks[dm.group(1)] = dblk
        if keyed_blocks:
            if selected_key in keyed_blocks:
                scoped_detail = keyed_blocks[selected_key]
            else:
                # Match by deviceName if GPU indices differ between summary and detailed output.
                for dblk in keyed_blocks.values():
                    if dev_name.lower() in dblk.lower():
                        scoped_detail = dblk
                        break
        else:
            scoped_detail = detailed_text

    heaps, mem_types, single_alloc_gib = _parse_vulkan_memory_blocks(
        scoped_detail, host_readback_map
    )
    combined_mem_text = scoped_detail

    if not heaps:
        uma_fallback = round((total_system_ram_gib or 16.0) * 0.75, 2)
        heaps = [
            {
                "heap_index": 0,
                "size_gib": max(0.01, uma_fallback),
                "device_local": True,
                "multi_instance": False,
                "classification": "UMA_SINGLE_HEAP",
            }
        ]
    if not mem_types:
        mem_types = [
            {
                "type_index": 0,
                "heap_index": 0,
                "flags": ["DEVICE_LOCAL", "HOST_VISIBLE", "HOST_COHERENT"],
                "caching_mode": "UNKNOWN",
                "host_readback_gib_s": None,
                "wc_readback_trap": False,
            }
        ]

    reported_heap_gib = max(float(h["size_gib"]) for h in heaps)
    total_uma_gib = total_system_ram_gib if total_system_ram_gib is not None else reported_heap_gib
    if single_alloc_gib is None:
        # Check inline summary cue like `single_allocation_limit_gib = 16` if provided.
        inline_m = re.search(
            r"single[_ ]allocation[_ ]limit[_ ]gib\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
            combined_mem_text,
            re.IGNORECASE,
        )
        if inline_m:
            single_alloc_gib = float(inline_m.group(1))

    alloc_gap = single_alloc_gib is not None and single_alloc_gib < min(
        reported_heap_gib, total_uma_gib
    )
    wc_trap = any(bool(mt["wc_readback_trap"]) for mt in mem_types) and len(heaps) == 1

    lz_block: dict[str, Any]
    errata: list[dict[str, Any]] = []
    if level_zero_info is not None:
        lz_nan = level_zero_info.get("default_fp16_quant_nan_observed")
        lz_block = {
            "probe_status": str(level_zero_info.get("probe_status", "FOUND")),
            "loader_version": level_zero_info.get("loader_version"),
            "backend_driver_version": level_zero_info.get("backend_driver_version"),
            "device_arch": level_zero_info.get("device_arch"),
            "subgroup_sizes": list(level_zero_info.get("subgroup_sizes") or [8, 16, 32]),
            "eu_or_xe_core_count": level_zero_info.get("eu_or_xe_core_count"),
            "default_fp16_quant_nan_observed": lz_nan,
        }
        if lz_nan is True:
            errata.append(
                {
                    "erratum_id": "err-ze-fp16-quant-nan",
                    "component": "LEVEL_ZERO",
                    "status": "ACTIVE",
                    "severity": "HIGH",
                    "upstream_ref": "intel-igpu-fp16-hint-nan",
                    "summary": (
                        "Level Zero default/f16 precision hint produced NaN outputs on "
                        "quantized graphs."
                    ),
                    "trigger_condition": "Quantized graph run with INFERENCE_PRECISION_HINT=f16.",
                    "mitigation": "Pin INFERENCE_PRECISION_HINT=f32 on affected driver revision.",
                }
            )
    else:
        lz_block = {
            "probe_status": "COULD_NOT_LOOK",
            "loader_version": None,
            "backend_driver_version": None,
            "device_arch": None,
            "subgroup_sizes": [],
            "eu_or_xe_core_count": None,
            "default_fp16_quant_nan_observed": None,
        }

    if wc_trap:
        errata.append(
            {
                "erratum_id": "err-vk-single-heap-wc",
                "component": "VULKAN",
                "status": "MITIGATED",
                "severity": "HIGH",
                "upstream_ref": "ggml-org/llama.cpp#31538",
                "summary": (
                    "Single unified UMA heap exposes DEVICE_LOCAL write-combining memory type "
                    "ahead of HOST_CACHED write-back type."
                ),
                "trigger_condition": "Allocator selects memory type 0 without HOST_CACHED check.",
                "mitigation": "Select HOST_CACHED memory type for host-read buffers.",
            }
        )

    if alloc_gap and single_alloc_gib is not None:
        errata.append(
            {
                "erratum_id": "err-vk-single-alloc-limit",
                "component": "VULKAN",
                "status": "ACTIVE",
                "severity": "MEDIUM",
                "upstream_ref": None,
                "summary": (
                    f"Vulkan single-allocation limit ({single_alloc_gib:.2f} GiB) is below "
                    f"reported UMA heap ({reported_heap_gib:.2f} GiB) and total system RAM "
                    f"({total_uma_gib:.2f} GiB)."
                ),
                "trigger_condition": "Single buffer allocation exceeds maxMemoryAllocationSize.",
                "mitigation": (
                    "Shard model weights/KV cache across buffers <= single-allocation cap."
                ),
            }
        )

    safe_budget = round(min(reported_heap_gib, total_uma_gib * 0.65), 2)
    pcie_dev = {
        "device_ref": device_ref,
        "bdf": normalize_pci_bdf(bdf),
        "vendor_device": f"{vendor_id_raw}:{device_id_raw}",
        "class_label": "INTEGRATED_GPU",
        "driver": "i915" if vendor == "INTEL" else None,
        "numa_node_id": 0,
        "numa_node_sysfs_unknown": False,
        "max_link": {"generation": 4, "width_lanes": 16},
        "current_link": {"generation": 4, "width_lanes": 16},
        "link_downgraded": False,
        "iommu_group": None,
        "iommu_mode": "UNKNOWN",
        "acs_blocks_p2p": None,
        "sriov_capable": False,
        "sriov_num_vfs": 0,
        "sriov_max_vfs": 0,
    }

    accel: dict[str, Any] = {
        "accel_id": "igpu-0",
        "kind": "integrated_gpu",
        "sku_model": dev_name,
        "vendor": vendor,
        "device_ref": device_ref,
        "vulkan": {
            "loader_version": loader_ver[:64],
            "instance_api_version_requested": api_ver,
            "device_api_version": api_ver,
            "driver_name": driver_name,
            "driver_version": driver_info,
            "pci_bus_info_ext_advertised": pci_bus_info_ext_advertised,
            "timeline_semaphore_ext_advertised": timeline_semaphore_ext_advertised,
            "software_fallback_excluded": True,
            "subgroup_size": 32,
            "single_heap_wc_trap_detected": wc_trap,
            "heaps": heaps,
            "memory_types": mem_types,
        },
        "level_zero": lz_block,
        "uma_budget": {
            "total_system_ram_gib": max(0.01, round(total_uma_gib, 2)),
            "vulkan_reported_budget_gib": max(0.01, round(reported_heap_gib, 2)),
            "kernel_safe_budget_gib": max(0.01, safe_budget),
            "cgroup_memory_limit_gib": None,
        },
        "probe_envelope": {
            "status": "FOUND",
            "count": 1,
            "error_reason": None,
            "poison_sentinel_checked": False,
            "positive_control": {
                "probe_name": "vulkan_llvmpipe_pci_ext_exclusion",
                "control_metric": "software_devices_excluded",
                "observed_value": len(sw_excluded),
                "passed": True,
                "note": (
                    f"Excluded {len(sw_excluded)} software rasterizer(s); "
                    f"single_alloc_gib={single_alloc_gib}, uma_total_gib={total_uma_gib:.2f}."
                ),
            },
        },
    }

    base = AcceleratorProbeResult(
        availability="AVAILABLE",
        probe_status="FOUND",
        accelerators=(accel,),
        pcie_devices=(pcie_dev,),
        errata=tuple(errata),
        positive_control=accel["probe_envelope"]["positive_control"],
    )
    return VulkanProbeResult(
        base=base,
        software_devices_excluded=tuple(sw_excluded),
        single_allocation_limit_gib=single_alloc_gib,
        total_uma_gib=round(total_uma_gib, 2),
        allocation_limit_gap_detected=alloc_gap,
    )


def _extract_kv(text: str, *keys: str) -> str | None:
    for key in keys:
        match = re.search(
            rf"(?im)^\s*{re.escape(key)}\s*[:=]\s*(.+?)\s*$",
            text,
        )
        if match:
            return match.group(1).strip()
    return None


def parse_intel_npu_openvino(
    probe_text: str | None,
    *,
    device_ref: str = "pci-npu-0",
    bdf: str = "0000:00:0b.0",
) -> NpuProbeResult:
    """Parse Intel NPU / OpenVINO diagnostic text and flag known compiler errata."""
    if probe_text is None:
        base = unavailable_accelerator_result(
            "intel_npu_openvino_probe",
            "Intel NPU device node or OpenVINO NPU runtime unavailable on this host.",
        )
        return NpuProbeResult(
            base=base,
            compiler_version=None,
            openvino_40411_affected=False,
            matmul_integer_int32_to_f16_affected=False,
        )

    cleaned = probe_text.strip()
    if not cleaned:
        base = AcceleratorProbeResult(
            availability="UNAVAILABLE",
            probe_status="FOUND_NONE",
            accelerators=(),
            pcie_devices=(),
            errata=(),
            positive_control={
                "probe_name": "intel_npu_openvino_probe",
                "control_metric": "npu_entries_parsed",
                "observed_value": 0,
                "passed": True,
                "note": "NPU enumerator returned empty output.",
            },
        )
        return NpuProbeResult(
            base=base,
            compiler_version=None,
            openvino_40411_affected=False,
            matmul_integer_int32_to_f16_affected=False,
        )

    sku = _extract_kv(cleaned, "device_name", "sku_model", "model") or "Intel AI Boost NPU"
    k_driver = _extract_kv(cleaned, "kernel_driver", "driver") or "intel_vpu"
    k_ver = _extract_kv(cleaned, "kernel_driver_version", "driver_version") or "UNKNOWN"
    fw_ver = _extract_kv(cleaned, "firmware_version", "firmware") or "UNKNOWN"
    compiler_ver = (
        _extract_kv(cleaned, "compiler_version", "compiler version", "NPU_COMPILER_VERSION")
        or "UNKNOWN"
    )
    comp_type_raw = (_extract_kv(cleaned, "compiler_type", "NPU_COMPILER_TYPE") or "DRIVER").upper()
    compiler_type = comp_type_raw if comp_type_raw in {"DRIVER", "PLUGIN"} else "UNKNOWN"
    loader_path = _extract_kv(cleaned, "loader_path_status", "loader_path") or "OK"
    if "mismatch" in loader_path.lower() or "site-packages" in loader_path.lower():
        loader_status = "WHEEL_VS_SYSTEM_PATH_MISMATCH"
    elif loader_path.upper() in {"OK", "WHEEL_VS_SYSTEM_PATH_MISMATCH", "MISSING", "UNKNOWN"}:
        loader_status = loader_path.upper()
    else:
        loader_status = "OK"

    accel_node_raw = (_extract_kv(cleaned, "accel_node_present") or "true").lower()
    accel_node_present = accel_node_raw in {"true", "1", "yes"}
    busy_raw = _extract_kv(cleaned, "busy_time_delta_us")
    busy_us = int(busy_raw) if busy_raw and busy_raw.isdigit() else None
    cos_raw = _extract_kv(cleaned, "reference_cosine_min_verified")
    cos_min = _float_or_none(cos_raw) if cos_raw else None
    if cos_min is not None:
        cos_min = max(-1.0, min(1.0, cos_min))

    if re.fullmatch(r"0x[0-9a-fA-F]+", compiler_ver):
        compiler_int: int | None = int(compiler_ver, 16)
    elif compiler_ver.isdigit():
        compiler_int = int(compiler_ver)
    else:
        compiler_int = None

    # Explicit boolean field overrides text heuristic cleanly.
    odd_explicit_raw = _extract_kv(cleaned, "odd_batch_corruption_observed")
    odd_explicit: bool | None = (
        True
        if odd_explicit_raw and odd_explicit_raw.lower() in {"true", "1", "yes"}
        else False
        if odd_explicit_raw and odd_explicit_raw.lower() in {"false", "0", "no"}
        else None
    )

    def _has_unnegated_marker(text: str, marker_pat: str) -> bool:
        for ln in text.splitlines():
            low = ln.lower()
            if not re.search(marker_pat, low):
                continue
            if re.search(
                r"\b(?:fixed|resolved|no|not\s+affected|false|mitigated\s+in\s+driver)\b",
                low,
            ):
                continue
            return True
        return False

    unknown_compiler = compiler_int is None
    ov_text_hit = _has_unnegated_marker(cleaned, r"openvino#40411|\bodd_batch\b")
    mm_text_hit = _has_unnegated_marker(cleaned, r"\bmatmulinteger\b|int32->f16")

    if odd_explicit is False and compiler_int is not None and compiler_int > 524293:
        ov_40411 = False
    else:
        ov_40411 = bool(
            unknown_compiler
            or odd_explicit is True
            or ov_text_hit
            or (compiler_int is not None and compiler_int <= 524293)
        )
    matmul_i32_f16 = bool(
        unknown_compiler or mm_text_hit or (compiler_int is not None and compiler_int <= 524293)
    )

    errata: list[dict[str, Any]] = []
    if unknown_compiler:
        errata.append(
            {
                "erratum_id": "err-npu-compiler-unknown-fail-closed",
                "component": "NPU_COMPILER",
                "status": "ACTIVE",
                "severity": "HIGH",
                "upstream_ref": None,
                "summary": (
                    f"NPU compiler version {compiler_ver!r} could not be parsed as integer/hex; "
                    "failing closed on FakeQuantize and quant mode eligibility."
                ),
                "trigger_condition": "Missing, semver, or unparseable compiler_version.",
                "mitigation": (
                    "Pin static batch=1 and verify Tier 1 cosine before enabling quant modes."
                ),
            }
        )
    if ov_40411 and not unknown_compiler:
        errata.append(
            {
                "erratum_id": "err-npu-odd-batch-and-fq",
                "component": "NPU_COMPILER",
                "status": "ACTIVE",
                "severity": "CRITICAL",
                "upstream_ref": "openvinotoolkit/openvino#40411",
                "summary": (
                    "Native batch>1 triggers odd(b) silent row-duplication corruption and "
                    "FakeQuantize QDQ graphs degrade cosine similarity without raising errors."
                ),
                "trigger_condition": f"Batch > 1 or FakeQuantize on NPU compiler {compiler_ver}.",
                "mitigation": (
                    "Enforce static batch=1 and weights-only INT8 with zero FakeQuantize."
                ),
            }
        )
    if matmul_i32_f16 and not unknown_compiler:
        errata.append(
            {
                "erratum_id": "err-npu-matmul-integer-i32-f16",
                "component": "NPU_COMPILER",
                "status": "ACTIVE",
                "severity": "HIGH",
                "upstream_ref": "intel-npu-matmulinteger-i32-f16",
                "summary": (
                    "MatMulInteger int32->f16 conversion triggers silent precision loss or "
                    "compilation instability on affected OpenVINO NPU compiler versions."
                ),
                "trigger_condition": (
                    f"MatMulInteger int32->f16 lowering on compiler {compiler_ver}."
                ),
                "mitigation": (
                    "Avoid unguarded int32->f16 MatMulInteger casts; verify cosine vs CPU FP32."
                ),
            }
        )

    pcie_dev = {
        "device_ref": device_ref,
        "bdf": normalize_pci_bdf(bdf),
        "vendor_device": "8086:ad1d",
        "class_label": "NPU",
        "driver": k_driver[:64],
        "numa_node_id": 0,
        "numa_node_sysfs_unknown": False,
        "max_link": {"generation": 4, "width_lanes": 4},
        "current_link": {"generation": 4, "width_lanes": 4},
        "link_downgraded": False,
        "iommu_group": None,
        "iommu_mode": "UNKNOWN",
        "acs_blocks_p2p": None,
        "sriov_capable": False,
        "sriov_num_vfs": 0,
        "sriov_max_vfs": 0,
    }
    accel: dict[str, Any] = {
        "accel_id": "npu-0",
        "kind": "npu",
        "sku_model": sku[:128],
        "vendor": "INTEL",
        "device_ref": device_ref,
        "kernel_driver": k_driver[:64],
        "kernel_driver_version": k_ver[:64],
        "firmware_version": fw_ver[:64],
        "compiler_version": compiler_ver[:64],
        "compiler_type": compiler_type,
        "loader_path_status": loader_status,
        "accel_node_present": accel_node_present,
        "busy_time_delta_us": busy_us,
        "lowering_invariants": {
            "max_verified_static_batch": 1,
            "supports_fake_quantize": (not ov_40411 and not unknown_compiler),
            "verified_quant_modes": (
                []
                if unknown_compiler
                else ["FP32", "FP16", "INT8_WEIGHTS_ONLY_U8_GS_NEG1_ZERO_FQ"]
                if ov_40411
                else ["FP32", "FP16", "INT8_QDQ_FAKEQUANT"]
            ),
            "odd_batch_corruption_observed": (
                False if (odd_explicit is False and not unknown_compiler) else ov_40411
            ),
            "reference_cosine_min_verified": cos_min,
        },
        "probe_envelope": {
            "status": "FOUND",
            "count": 1,
            "error_reason": None,
            "poison_sentinel_checked": False,
            "positive_control": {
                "probe_name": "intel_npu_openvino_parse",
                "control_metric": "compiler_version_parsed",
                "observed_value": compiler_ver,
                "passed": not unknown_compiler,
                "note": (
                    f"Parsed NPU compiler={compiler_ver}, ov_40411={ov_40411}, "
                    f"matmul_i32_f16={matmul_i32_f16}, fail_closed={unknown_compiler}."
                ),
            },
        },
    }

    base = AcceleratorProbeResult(
        availability="AVAILABLE",
        probe_status="FOUND",
        accelerators=(accel,),
        pcie_devices=(pcie_dev,),
        errata=tuple(errata),
        positive_control=accel["probe_envelope"]["positive_control"],
    )
    return NpuProbeResult(
        base=base,
        compiler_version=compiler_ver,
        openvino_40411_affected=ov_40411,
        matmul_integer_int32_to_f16_affected=matmul_i32_f16,
    )


def merge_accelerator_results(
    results: Sequence[AcceleratorProbeResult],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge accelerator/PCIe/errata results while deduplicating erratum_ids."""
    accels: list[dict[str, Any]] = []
    pcie: list[dict[str, Any]] = []
    errata: list[dict[str, Any]] = []
    seen_errata: set[str] = set()
    for res in results:
        accels.extend(res.accelerators)
        pcie.extend(res.pcie_devices)
        for err in res.errata:
            eid = str(err.get("erratum_id", ""))
            if eid not in seen_errata:
                seen_errata.add(eid)
                errata.append(err)
    return accels, pcie, errata


def probe_local_accelerators_passive() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]
]:
    """Zero-GPU-touch passive check for accelerator presence on the local host.

    Does NOT invoke CUDA, nvidia-smi compute, OpenCL, Vulkan device creation, or OpenVINO.
    """
    status_summary: dict[str, str] = {}
    pci_root = Path("/sys/bus/pci/devices")
    pci_classes: list[tuple[str, str]] = []
    if pci_root.is_dir():
        for dev in sorted(pci_root.iterdir()):
            try:
                cls_hex = (dev / "class").read_text(encoding="utf-8").strip().lower()
                vend_hex = (dev / "vendor").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            pci_classes.append((vend_hex, cls_hex))

    nvidia_present = any(v == "0x10de" and c.startswith("0x03") for v, c in pci_classes)
    accel_nodes = (
        list(Path("/sys/class/accel").glob("accel*")) if Path("/sys/class/accel").is_dir() else []
    )

    status_summary["nvidia"] = (
        "AVAILABLE_PASSIVE_SKIPPED"
        if (nvidia_present and shutil.which("nvidia-smi"))
        else "UNAVAILABLE"
    )
    status_summary["vulkan"] = (
        "AVAILABLE_PASSIVE_SKIPPED" if shutil.which("vulkaninfo") else "UNAVAILABLE"
    )
    status_summary["intel_npu"] = "AVAILABLE_PASSIVE_SKIPPED" if accel_nodes else "UNAVAILABLE"
    return [], [], [], status_summary
