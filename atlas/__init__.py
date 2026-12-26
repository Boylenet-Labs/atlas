"""Boylenet Atlas v0.1 — hardware capability, topology, and OPSEC-sanitized manifests."""

from __future__ import annotations

from atlas.thermal_power_envelope import (
    ENVELOPE_SCHEMA_VERSION,
    GRID_EXPORT_SCHEMA_VERSION,
    REFERENCE_CPU_PROFILES,
    REFERENCE_GPU_PROFILES,
    CpuRaplProfile,
    EnvelopeJsonError,
    EnvelopeValidationError,
    EnvelopeValidationReport,
    GpuThermalPowerProfile,
    HardwareCapabilityEnvelope,
    get_reference_cpu_profile,
    get_reference_envelope,
    get_reference_gpu_profile,
    list_reference_sku_ids,
    validate_envelope_dict,
    validate_envelope_json,
)

__version__ = "0.1.0"

__all__ = [
    "ENVELOPE_SCHEMA_VERSION",
    "GRID_EXPORT_SCHEMA_VERSION",
    "REFERENCE_CPU_PROFILES",
    "REFERENCE_GPU_PROFILES",
    "CpuRaplProfile",
    "EnvelopeJsonError",
    "EnvelopeValidationError",
    "EnvelopeValidationReport",
    "GpuThermalPowerProfile",
    "HardwareCapabilityEnvelope",
    "__version__",
    "get_reference_cpu_profile",
    "get_reference_envelope",
    "get_reference_gpu_profile",
    "list_reference_sku_ids",
    "validate_envelope_dict",
    "validate_envelope_json",
]
