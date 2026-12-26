"""Unit, adversarial, anti-forgery, strict-JSON, and CLI tests for thermal-power envelopes."""

from __future__ import annotations

import ast
import copy
import dataclasses
import importlib
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import atlas
import pytest
from atlas.cli import main as cli_main
from atlas.probes.sanitizer import SanitizeContext, scan_manifest_opsec
from atlas.thermal_power_envelope import (
    ENVELOPE_SCHEMA_VERSION,
    GRID_EXPORT_SCHEMA_VERSION,
    REFERENCE_CPU_PROFILES,
    REFERENCE_GPU_PROFILES,
    CpuRaplProfile,
    EnvelopeJsonError,
    EnvelopeValidationError,
    GpuThermalPowerProfile,
    HardwareCapabilityEnvelope,
    dumps_strict_envelope_json,
    get_reference_cpu_profile,
    get_reference_envelope,
    get_reference_gpu_profile,
    list_reference_sku_ids,
    parse_strict_envelope_json,
    validate_envelope_dict,
    validate_envelope_json,
)

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
MODULE_PATH: Final[Path] = REPO_ROOT / "atlas" / "thermal_power_envelope.py"
ATLAS_PACKAGE_DIR: Final[Path] = REPO_ROOT / "atlas"

_FORBIDDEN_IMPORTS: Final[frozenset[str]] = frozenset(
    {
        "grid",
        "boylenet_grid",
        "thermal_digital_twin",
        "boylenet_thermal",
        "boylenet_ecosystem",
        "boylenet_bench",
        "jsonschema",
        "subprocess",
        "socket",
        "ctypes",
        "os",
        "pathlib",
    }
)


class _ImportBlocker:
    """``sys.meta_path`` hook proving pure-stdlib and zero-sibling runtime isolation."""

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


def _sample_cpu(**overrides: Any) -> CpuRaplProfile:
    base: dict[str, Any] = {
        "sku_id": "test-cpu-sff-35w",
        "rated_tdp_w": 35.0,
        "firmware_default_pl1_w": 35.0,
        "firmware_default_pl2_w": 114.0,
        "recommended_safe_pl1_w": 35.0,
        "recommended_safe_pl2_w": 55.0,
        "cooler_dissipation_w": 55.0,
        "idle_wall_w": 18.0,
        "psu_efficiency": 0.88,
        "tj_max_c": 105.0,
        "safe_steady_temp_c": 80.0,
    }
    base.update(overrides)
    return CpuRaplProfile(**base)


def _sample_gpu(**overrides: Any) -> GpuThermalPowerProfile:
    base: dict[str, Any] = {
        "sku_id": "test-gpu-turing-16g",
        "architecture": "Turing sm_75",
        "tdp_w": 70.0,
        "idle_pstate": "P8",
        "idle_power_w": 10.0,
        "vram_total_mib": 16384,
        "vram_usable_mib": 15109,
        "unmanaged_vbios_thermal_hazard": True,
        "requires_persistence_daemon": True,
        "max_safe_temp_c": 82.0,
    }
    base.update(overrides)
    return GpuThermalPowerProfile(**base)


def _assert_pure_json_primitives(obj: Any) -> None:
    if obj is None or type(obj) in (bool, int, float, str):
        return
    if type(obj) is list:
        for item in obj:
            _assert_pure_json_primitives(item)
        return
    if type(obj) is dict:
        for key, value in obj.items():
            assert type(key) is str
            _assert_pure_json_primitives(value)
        return
    raise AssertionError(f"Non-JSON primitive encountered: {type(obj).__name__}")


def test_pure_stdlib_zero_bare_asserts_and_zero_hardware_probing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Module uses pure stdlib, zero bare asserts in atlas/, and zero hardware probing."""
    source = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(MODULE_PATH))

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    assert imported_roots <= set(sys.stdlib_module_names)
    assert not (imported_roots & _FORBIDDEN_IMPORTS)

    # Zero bare asserts anywhere in production atlas/ package (safe under python -O).
    for py_file in sorted(ATLAS_PACKAGE_DIR.rglob("*.py")):
        py_tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        asserts = [n.lineno for n in ast.walk(py_tree) if isinstance(n, ast.Assert)]
        assert asserts == [], f"Bare assert found in {py_file}: lines {asserts}"

    # Isolated reload with sibling packages, jsonschema, and probing modules blocked.
    blocker = _ImportBlocker(_FORBIDDEN_IMPORTS)
    saved_mod = sys.modules.pop("atlas.thermal_power_envelope", None)
    sys.meta_path.insert(0, blocker)
    try:
        fresh_mod = importlib.import_module("atlas.thermal_power_envelope")
        assert blocker.blocked_attempts == []

        def _forbid(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("thermal_power_envelope must never probe host/hardware")

        monkeypatch.setattr(subprocess, "run", _forbid)
        monkeypatch.setattr(subprocess, "Popen", _forbid)
        monkeypatch.setattr(socket, "gethostname", _forbid)
        monkeypatch.setattr(os, "open", _forbid)

        env = fresh_mod.get_reference_envelope(cooling_ceiling_w=300.0)
        fp = env.fingerprint_sha256()
        assert re.fullmatch(r"[0-9a-f]{64}", fp)
        exported = env.export_for_grid_simulation()
        assert exported["source_fingerprint_sha256"] == fp
        assert fresh_mod.HardwareCapabilityEnvelope.from_json(env.to_json()) == env
        assert blocker.blocked_attempts == []
    finally:
        sys.meta_path.remove(blocker)
        if saved_mod is not None:
            sys.modules["atlas.thermal_power_envelope"] = saved_mod


def test_package_top_level_exports() -> None:
    """Top-level ``atlas`` package exposes thermal-power envelope symbols cleanly."""
    assert atlas.ENVELOPE_SCHEMA_VERSION == ENVELOPE_SCHEMA_VERSION
    assert atlas.GRID_EXPORT_SCHEMA_VERSION == GRID_EXPORT_SCHEMA_VERSION
    assert atlas.CpuRaplProfile is CpuRaplProfile
    assert atlas.GpuThermalPowerProfile is GpuThermalPowerProfile
    assert atlas.HardwareCapabilityEnvelope is HardwareCapabilityEnvelope
    assert atlas.get_reference_envelope is get_reference_envelope


def test_sanitized_reference_catalog_specs_and_opsec() -> None:
    """Reference catalog contains all 4 commercial SKUs and passes OPSEC with zero leaks."""
    ids = list_reference_sku_ids()
    assert ids["cpu"] == (
        "intel-core-ultra-5-235t-sff-35w",
        "intel-core-i7-13700-micro-65w",
        "intel-core-i7-12700-micro-65w",
    )
    assert ids["gpu"] == ("nvidia-tesla-t4-16g-sm75",)
    assert len(REFERENCE_CPU_PROFILES) == 3
    assert len(REFERENCE_GPU_PROFILES) == 1

    c235t = get_reference_cpu_profile("intel-core-ultra-5-235t-sff-35w")
    assert c235t.rated_tdp_w == 35.0
    assert c235t.firmware_default_pl1_w == 35.0
    assert c235t.firmware_default_pl2_w == 114.0
    assert c235t.recommended_safe_pl1_w <= c235t.recommended_safe_pl2_w
    assert c235t.recommended_safe_pl2_w <= c235t.cooler_dissipation_w
    assert c235t.firmware_pl2_exceeds_cooler is True
    assert c235t.firmware_pl1_exceeds_tdp is False
    assert c235t.burst_overshoot_ratio == pytest.approx(114.0 / 35.0)
    assert c235t.recommended_cap_reduction_w == pytest.approx(59.0)

    c13700 = get_reference_cpu_profile("intel-core-i7-13700-micro-65w")
    assert c13700.rated_tdp_w == 65.0
    assert c13700.firmware_pl1_exceeds_tdp is True
    assert c13700.firmware_pl2_exceeds_cooler is True
    assert c13700.burst_overshoot_ratio == pytest.approx(219.0 / 65.0)
    assert c13700.recommended_cap_reduction_w == pytest.approx(144.0)

    c12700 = get_reference_cpu_profile("intel-core-i7-12700-micro-65w")
    assert c12700.rated_tdp_w == 65.0
    assert c12700.firmware_pl1_exceeds_tdp is False
    assert c12700.firmware_pl2_exceeds_cooler is True
    assert c12700.burst_overshoot_ratio == pytest.approx(180.0 / 65.0)
    assert c12700.recommended_cap_reduction_w == pytest.approx(105.0)

    t4 = get_reference_gpu_profile("nvidia-tesla-t4-16g-sm75")
    assert t4.architecture == "Turing sm_75"
    assert t4.tdp_w == 70.0
    assert t4.idle_pstate == "P8"
    assert t4.vram_total_mib == 16384
    assert t4.vram_usable_mib == 15109
    assert t4.vram_usable_mib <= t4.vram_total_mib
    assert t4.reserved_vram_mib == 1275
    assert t4.unmanaged_vbios_thermal_hazard is True
    assert t4.requires_persistence_daemon is True

    with pytest.raises(KeyError):
        get_reference_cpu_profile("nonexistent-sku")
    with pytest.raises(KeyError):
        get_reference_gpu_profile("nonexistent-gpu")

    env = get_reference_envelope()
    assert env.schema_version == ENVELOPE_SCHEMA_VERSION
    assert env.advisory_only is True
    assert env.live_hardware_writes == 0

    ctx = SanitizeContext.from_local_host()
    assert scan_manifest_opsec(env.to_dict(), context=ctx) == []
    assert scan_manifest_opsec(env.export_for_grid_simulation(), context=ctx) == []
    assert (
        scan_manifest_opsec({"source": MODULE_PATH.read_text(encoding="utf-8")}, context=ctx) == []
    )


def test_cpu_profile_derived_fields_and_valid_boundaries() -> None:
    """CPU profile computes derived metrics accurately and accepts valid inclusive bounds."""
    # Exact boundaries: efficiency=1.0, pl1==pl2==cooler, firmware_pl2 <= cooler.
    cool = _sample_cpu(
        rated_tdp_w=65,
        firmware_default_pl1_w=65,
        firmware_default_pl2_w=65,
        recommended_safe_pl1_w=65,
        recommended_safe_pl2_w=65,
        cooler_dissipation_w=95,
        idle_wall_w=20,
        psu_efficiency=1.0,
        tj_max_c=100,
        safe_steady_temp_c=85,
    )
    assert type(cool.rated_tdp_w) is float
    assert cool.firmware_pl2_exceeds_cooler is False
    assert cool.firmware_pl1_exceeds_tdp is False
    assert cool.burst_overshoot_ratio == 1.0
    assert cool.recommended_cap_reduction_w == 0.0
    assert cool.thermal_headroom_c == 15.0
    assert cool.estimated_safe_pl1_wall_w == 85.0
    assert cool.estimated_safe_pl2_wall_w == 85.0
    assert cool.estimated_firmware_pl2_wall_w == 85.0


@pytest.mark.parametrize(
    "field_name",
    [
        "rated_tdp_w",
        "firmware_default_pl1_w",
        "firmware_default_pl2_w",
        "recommended_safe_pl1_w",
        "recommended_safe_pl2_w",
        "cooler_dissipation_w",
        "idle_wall_w",
        "psu_efficiency",
        "tj_max_c",
        "safe_steady_temp_c",
    ],
)
@pytest.mark.parametrize(
    "bad_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        0,
        0.0,
        -0.0,
        -1.0,
        "35.0",
        None,
    ],
)
def test_cpu_profile_rejects_nonfinite_bool_zero_negative_and_wrong_types(
    field_name: str, bad_value: Any
) -> None:
    """Every numeric CPU field rejects NaN, Inf, bool-as-int, <=0, and wrong types."""
    with pytest.raises(EnvelopeValidationError):
        _sample_cpu(**{field_name: bad_value})


@pytest.mark.parametrize(
    "overrides",
    [
        {"firmware_default_pl1_w": 80.0, "firmware_default_pl2_w": 65.0},
        {"recommended_safe_pl1_w": 50.0, "recommended_safe_pl2_w": 40.0},
        {"recommended_safe_pl2_w": 60.0, "cooler_dissipation_w": 55.0},
        {
            "recommended_safe_pl1_w": 60.0,
            "recommended_safe_pl2_w": 60.0,
            "cooler_dissipation_w": 55.0,
        },
        {"psu_efficiency": 1.0001},
        {"psu_efficiency": 2.0},
        {"tj_max_c": 80.0, "safe_steady_temp_c": 80.0},
        {"tj_max_c": 80.0, "safe_steady_temp_c": 85.0},
        {"sku_id": ""},
        {"sku_id": " bad-leading-space"},
        {"sku_id": "bad/path/id"},
        {"sku_id": "bad@host"},
        {"sku_id": 123},
        {"sku_id": "a" * 129},
        # Derived float overflow to Inf must fail closed.
        {"rated_tdp_w": 1e-308, "firmware_default_pl1_w": 1.0, "firmware_default_pl2_w": 1e308},
        {
            "rated_tdp_w": 1e308,
            "firmware_default_pl1_w": 1e308,
            "firmware_default_pl2_w": 1e308,
            "recommended_safe_pl1_w": 1e308,
            "recommended_safe_pl2_w": 1e308,
            "cooler_dissipation_w": 1e308,
            "psu_efficiency": 0.5,
        },
    ],
)
def test_cpu_profile_rejects_invariant_violations(overrides: dict[str, Any]) -> None:
    """CPU profile rejects pl2<pl1, safe>cooler, efficiency>1, temp inversion, bad IDs, overflow."""
    with pytest.raises(EnvelopeValidationError):
        _sample_cpu(**overrides)


def test_gpu_profile_valid_boundaries_and_rejections() -> None:
    """GPU profile enforces VRAM bounds, power bounds, strict bool/int types, and tokens."""
    exact = _sample_gpu(
        tdp_w=70.0,
        idle_power_w=70.0,
        vram_total_mib=8192,
        vram_usable_mib=8192,
        unmanaged_vbios_thermal_hazard=False,
        requires_persistence_daemon=False,
    )
    assert exact.reserved_vram_mib == 0
    assert exact.active_power_delta_w == 0.0

    bad_cases: list[dict[str, Any]] = [
        {"vram_total_mib": 16384, "vram_usable_mib": 16385},
        {"vram_total_mib": 0},
        {"vram_usable_mib": 0},
        {"vram_total_mib": -16384},
        {"vram_usable_mib": -100},
        {"vram_total_mib": True},
        {"vram_usable_mib": True},
        {"vram_total_mib": 16384.0},
        {"vram_usable_mib": 15109.0},
        {"unmanaged_vbios_thermal_hazard": 1},
        {"unmanaged_vbios_thermal_hazard": 0},
        {"requires_persistence_daemon": 1},
        {"requires_persistence_daemon": "true"},
        {"tdp_w": 70.0, "idle_power_w": 71.0},
        {"tdp_w": 0.0},
        {"tdp_w": -70.0},
        {"tdp_w": float("nan")},
        {"tdp_w": float("inf")},
        {"tdp_w": True},
        {"idle_power_w": 0.0},
        {"idle_power_w": float("nan")},
        {"idle_power_w": False},
        {"max_safe_temp_c": 0.0},
        {"max_safe_temp_c": -10.0},
        {"max_safe_temp_c": float("inf")},
        {"max_safe_temp_c": True},
        {"sku_id": ""},
        {"sku_id": "bad sku"},
        {"architecture": ""},
        {"architecture": " Turing sm_75"},
        {"architecture": "Turing\nsm_75"},
        {"idle_pstate": ""},
        {"idle_pstate": "P8 "},
        {"idle_pstate": "P 8"},
    ]
    for overrides in bad_cases:
        with pytest.raises(EnvelopeValidationError):
            _sample_gpu(**overrides)


def test_envelope_invariants_duplicates_and_deterministic_fingerprint() -> None:
    """Envelope enforces unique IDs, immutable tuples, cooling ceiling, and order-invariant hash."""
    cpu_a = _sample_cpu(sku_id="cpu-alpha")
    cpu_b = _sample_cpu(sku_id="cpu-beta", rated_tdp_w=65.0, firmware_default_pl1_w=65.0)
    gpu_a = _sample_gpu(sku_id="gpu-gamma")

    # CPU-only and GPU-only envelopes are valid.
    cpu_only = HardwareCapabilityEnvelope(cpu_profiles=(cpu_a,))
    gpu_only = HardwareCapabilityEnvelope(gpu_profiles=(gpu_a,))
    assert len(cpu_only.fingerprint_sha256()) == 64
    assert len(gpu_only.fingerprint_sha256()) == 64

    # Deterministic and permutation-invariant SHA-256 fingerprint.
    env1 = HardwareCapabilityEnvelope(
        cpu_profiles=(cpu_a, cpu_b),
        gpu_profiles=(gpu_a,),
        cooling_ceiling_w=250.0,
    )
    env2 = HardwareCapabilityEnvelope(
        cpu_profiles=(cpu_b, cpu_a),
        gpu_profiles=(gpu_a,),
        cooling_ceiling_w=250,
    )
    assert env1.fingerprint_sha256() == env2.fingerprint_sha256()
    assert re.fullmatch(r"[0-9a-f]{64}", env1.fingerprint_sha256())

    # Sensitive to any field change.
    env_diff_ceiling = dataclasses.replace(env1, cooling_ceiling_w=251.0)
    assert env_diff_ceiling.fingerprint_sha256() != env1.fingerprint_sha256()
    env_diff_id = dataclasses.replace(env1, envelope_id="other-envelope")
    assert env_diff_id.fingerprint_sha256() != env1.fingerprint_sha256()

    # Reject empty envelope.
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(cpu_profiles=(), gpu_profiles=())

    # Reject duplicate IDs within CPUs, within GPUs, and across CPU+GPU.
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(cpu_profiles=(cpu_a, cpu_a))
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(gpu_profiles=(gpu_a, gpu_a))
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(
            cpu_profiles=(_sample_cpu(sku_id="shared-id"),),
            gpu_profiles=(_sample_gpu(sku_id="shared-id"),),
        )

    # Reject non-tuple containers and wrong element types.
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(cpu_profiles=[cpu_a])  # type: ignore[arg-type]
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(gpu_profiles=[gpu_a])  # type: ignore[arg-type]
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(cpu_profiles=(gpu_a,))  # type: ignore[arg-type]
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(gpu_profiles=(cpu_a,))  # type: ignore[arg-type]

    # Reject invalid cooling_ceiling_w.
    for bad_ceiling in (0, 0.0, -0.0, -50.0, float("nan"), float("inf"), True, False, "250"):
        with pytest.raises(EnvelopeValidationError):
            HardwareCapabilityEnvelope(cpu_profiles=(cpu_a,), cooling_ceiling_w=bad_ceiling)  # type: ignore[arg-type]

    # Reject aggregate power overflow across profiles.
    huge_cpu_1 = _sample_cpu(
        sku_id="huge-1",
        rated_tdp_w=1e307,
        firmware_default_pl1_w=1e307,
        firmware_default_pl2_w=1e308,
        recommended_safe_pl1_w=1e307,
        recommended_safe_pl2_w=1e307,
        cooler_dissipation_w=1e307,
        psu_efficiency=1.0,
    )
    huge_cpu_2 = dataclasses.replace(huge_cpu_1, sku_id="huge-2")
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(cpu_profiles=(huge_cpu_1, huge_cpu_2))


def test_dataclasses_replace_and_frozen_anti_forgery() -> None:
    """Frozen dataclasses and ``dataclasses.replace()`` block all forgery attempts."""
    cpu = _sample_cpu()
    gpu = _sample_gpu()
    env = get_reference_envelope(cooling_ceiling_w=300.0)

    # Direct mutation blocked by frozen=True.
    with pytest.raises(dataclasses.FrozenInstanceError):
        cpu.rated_tdp_w = 10.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        gpu.vram_usable_mib = 99999  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        env.advisory_only = False  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        env.live_hardware_writes = 1  # type: ignore[misc]

    # Attempting to forge init=False derived fields via dataclasses.replace() raises
    # ValueError on Python 3.12 and TypeError on Python 3.13+.
    for derived_name, forged_val in (
        ("firmware_pl2_exceeds_cooler", False),
        ("firmware_pl1_exceeds_tdp", True),
        ("burst_overshoot_ratio", 1.0),
        ("recommended_cap_reduction_w", 0.0),
    ):
        with pytest.raises((TypeError, ValueError)):
            dataclasses.replace(cpu, **{derived_name: forged_val})

    # Legitimate replace() recomputes derived fields automatically.
    capped = dataclasses.replace(
        cpu,
        firmware_default_pl1_w=45.0,
        firmware_default_pl2_w=50.0,
        recommended_safe_pl2_w=50.0,
    )
    assert capped.firmware_pl2_exceeds_cooler is False
    assert capped.firmware_pl1_exceeds_tdp is True
    assert capped.burst_overshoot_ratio == pytest.approx(50.0 / 35.0)
    assert capped.recommended_cap_reduction_w == 0.0

    # Adversarial replace() on CpuRaplProfile rejected by __post_init__.
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(cpu, firmware_default_pl2_w=20.0)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(cpu, recommended_safe_pl2_w=90.0)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(cpu, cooler_dissipation_w=0.0)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(cpu, psu_efficiency=1.2)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(cpu, rated_tdp_w=float("nan"))

    # Adversarial replace() on GpuThermalPowerProfile rejected by __post_init__.
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(gpu, vram_usable_mib=20000)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(gpu, vram_total_mib=True)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(gpu, requires_persistence_daemon=1)  # type: ignore[arg-type]

    # Adversarial replace() on HardwareCapabilityEnvelope rejected by __post_init__.
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, advisory_only=False)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, advisory_only=1)  # type: ignore[arg-type]
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, live_hardware_writes=1)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, live_hardware_writes=-1)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, live_hardware_writes=False)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, schema_version="boylenet.atlas.forged.v99")
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, cooling_ceiling_w=0.0)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, cooling_ceiling_w=-25.0)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, cpu_profiles=(cpu, cpu))


def test_strict_rfc8259_json_and_from_dict_forgery_rejections() -> None:
    """Strict RFC 8259 JSON round-trips cleanly and rejects tampering and malformed inputs."""
    env = get_reference_envelope(cooling_ceiling_w=320.0)
    as_dict = env.to_dict()
    as_json = env.to_json()

    assert HardwareCapabilityEnvelope.from_dict(as_dict) == env
    assert HardwareCapabilityEnvelope.from_json(as_json) == env
    assert HardwareCapabilityEnvelope.from_json(as_json.encode("utf-8")) == env

    ok_report = validate_envelope_json(as_json)
    assert ok_report.valid is True
    assert ok_report.schema_version == ENVELOPE_SCHEMA_VERSION
    assert ok_report.fingerprint_sha256 == env.fingerprint_sha256()
    assert ok_report.errors == ()
    assert ok_report.to_dict()["error_count"] == 0

    # Hand-authored dict omitting optional fingerprint and optional CPU derived keys succeeds.
    minimal = copy.deepcopy(as_dict)
    minimal.pop("fingerprint_sha256")
    for cpu_entry in minimal["cpu_profiles"]:
        for key in (
            "firmware_pl2_exceeds_cooler",
            "firmware_pl1_exceeds_tdp",
            "burst_overshoot_ratio",
            "recommended_cap_reduction_w",
        ):
            cpu_entry.pop(key)
    assert HardwareCapabilityEnvelope.from_dict(minimal) == env

    # Strict RFC 8259 JSON syntax/constant/duplicate-key rejections.
    for bad_raw in (
        "",
        "   ",
        "{unclosed",
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
        '{"dup": 1, "dup": 2}',
        '{"nested": {"k": 1, "k": 2}}',
        b"\xff\xfe",
    ):
        with pytest.raises(EnvelopeJsonError):
            parse_strict_envelope_json(bad_raw)
        rep = validate_envelope_json(bad_raw)
        assert rep.valid is False
        assert rep.errors[0].startswith("rfc8259:")

    # Non-object roots rejected.
    for bad_root in ("[]", "123", '"hello"', "null", "true"):
        rep = validate_envelope_json(bad_root)
        assert rep.valid is False

    # dumps_strict_envelope_json rejects non-finite floats and surrogates.
    with pytest.raises(EnvelopeJsonError):
        dumps_strict_envelope_json({"x": float("nan")})
    with pytest.raises(EnvelopeJsonError):
        dumps_strict_envelope_json({"x": float("inf")})
    with pytest.raises(EnvelopeJsonError):
        dumps_strict_envelope_json({"x": "\ud800"})

    # Tampered envelope / profile dicts must fail closed.
    tampered_fp = copy.deepcopy(as_dict)
    tampered_fp["fingerprint_sha256"] = "0" * 64
    assert not validate_envelope_dict(tampered_fp).valid

    bad_fp_format = copy.deepcopy(as_dict)
    bad_fp_format["fingerprint_sha256"] = "not-a-sha256"
    assert not validate_envelope_dict(bad_fp_format).valid

    tampered_advisory = copy.deepcopy(as_dict)
    tampered_advisory["advisory_only"] = False
    tampered_advisory.pop("fingerprint_sha256")
    assert not validate_envelope_dict(tampered_advisory).valid

    tampered_writes = copy.deepcopy(as_dict)
    tampered_writes["live_hardware_writes"] = 1
    tampered_writes.pop("fingerprint_sha256")
    assert not validate_envelope_dict(tampered_writes).valid

    extra_env_key = copy.deepcopy(as_dict)
    extra_env_key["unexpected"] = 1
    assert not validate_envelope_dict(extra_env_key).valid

    extra_cpu_key = copy.deepcopy(as_dict)
    extra_cpu_key["cpu_profiles"][0]["extra_key"] = 1
    assert not validate_envelope_dict(extra_cpu_key).valid

    extra_gpu_key = copy.deepcopy(as_dict)
    extra_gpu_key["gpu_profiles"][0]["extra_key"] = 1
    assert not validate_envelope_dict(extra_gpu_key).valid

    # Non-string mapping keys mixed with extra string keys fail cleanly.
    non_str_key_dict: dict[Any, Any] = copy.deepcopy(as_dict)
    non_str_key_dict[123] = "bad"
    non_str_key_dict["extra"] = "also-bad"
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope.from_dict(non_str_key_dict)
    assert not validate_envelope_dict(non_str_key_dict).valid

    # Int subclass forgery rejected for exact int and bool fields.
    class _SneakyInt(int):
        pass

    with pytest.raises(EnvelopeValidationError):
        _sample_gpu(vram_total_mib=_SneakyInt(16384))
    with pytest.raises(EnvelopeValidationError):
        HardwareCapabilityEnvelope(
            cpu_profiles=(_sample_cpu(),),
            live_hardware_writes=_SneakyInt(0),
        )

    # Forged CPU derived fields in JSON must be rejected!
    for derived_key, forged_value in (
        ("firmware_pl2_exceeds_cooler", False),
        ("firmware_pl1_exceeds_tdp", True),
        ("burst_overshoot_ratio", 1.0),
        ("recommended_cap_reduction_w", 0.0),
    ):
        forged = copy.deepcopy(as_dict)
        forged.pop("fingerprint_sha256")
        forged["cpu_profiles"][0][derived_key] = forged_value
        with pytest.raises(EnvelopeValidationError):
            HardwareCapabilityEnvelope.from_dict(forged)


def test_export_for_grid_simulation_portable_contract() -> None:
    """``export_for_grid_simulation()`` emits portable, fresh plain-JSON dicts with hazards."""
    env_no_ceiling = get_reference_envelope()
    exp_a = env_no_ceiling.export_for_grid_simulation()
    exp_b = env_no_ceiling.export_for_grid_simulation()

    assert exp_a == exp_b
    assert exp_a is not exp_b
    _assert_pure_json_primitives(exp_a)
    assert parse_strict_envelope_json(dumps_strict_envelope_json(exp_a)) == exp_a

    # Mutating caller copy does not leak into future exports.
    exp_a["hazards"].append({"code": "MUTATED"})
    assert env_no_ceiling.export_for_grid_simulation() == exp_b

    assert exp_b["schema_version"] == GRID_EXPORT_SCHEMA_VERSION
    assert exp_b["source_schema_version"] == ENVELOPE_SCHEMA_VERSION
    assert exp_b["source_fingerprint_sha256"] == env_no_ceiling.fingerprint_sha256()
    assert exp_b["advisory_only"] is True
    assert exp_b["live_hardware_writes"] == 0
    assert exp_b["cooling_ceiling_w"] is None

    agg = exp_b["aggregate_limits"]
    assert agg["cpu_profile_count"] == 3
    assert agg["gpu_profile_count"] == 1
    assert agg["total_rated_cpu_tdp_w"] == pytest.approx(35.0 + 65.0 + 65.0)
    assert agg["total_firmware_pl2_w"] == pytest.approx(114.0 + 219.0 + 180.0)
    assert agg["total_recommended_safe_pl1_w"] == pytest.approx(35.0 + 55.0 + 55.0)
    assert agg["total_recommended_safe_pl2_w"] == pytest.approx(55.0 + 75.0 + 75.0)
    assert agg["total_cpu_cooler_dissipation_w"] == pytest.approx(55.0 + 75.0 + 75.0)
    assert agg["total_gpu_tdp_w"] == pytest.approx(70.0)
    assert agg["total_gpu_idle_w"] == pytest.approx(10.0)
    assert agg["total_gpu_vram_usable_mib"] == 15109
    assert agg["total_recommended_thermal_envelope_w"] == pytest.approx(275.0)
    assert agg["cooling_ceiling_exceeded_by_recommended"] is None

    hazard_codes = {h["code"] for h in exp_b["hazards"]}
    assert hazard_codes == {
        "CPU_FIRMWARE_PL2_EXCEEDS_COOLER",
        "CPU_FIRMWARE_PL1_EXCEEDS_TDP",
        "GPU_UNMANAGED_VBIOS_THERMAL_HAZARD",
        "GPU_REQUIRES_PERSISTENCE_DAEMON",
    }

    # With sufficient cooling ceiling (300W >= 275W), no overload hazard.
    exp_ok = get_reference_envelope(cooling_ceiling_w=300.0).export_for_grid_simulation()
    assert exp_ok["aggregate_limits"]["cooling_ceiling_exceeded_by_recommended"] is False
    assert "AGGREGATE_RECOMMENDED_LOAD_EXCEEDS_COOLING_CEILING" not in {
        h["code"] for h in exp_ok["hazards"]
    }

    # With tight cooling ceiling (200W < 275W), overload hazard is raised.
    exp_over = get_reference_envelope(cooling_ceiling_w=200.0).export_for_grid_simulation()
    assert exp_over["aggregate_limits"]["cooling_ceiling_exceeded_by_recommended"] is True
    assert "AGGREGATE_RECOMMENDED_LOAD_EXCEEDS_COOLING_CEILING" in {
        h["code"] for h in exp_over["hazards"]
    }


def test_cli_envelope_catalog_validate_and_export_grid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI ``atlas envelope`` subcommands emit, validate, and export grid payloads."""
    env_file = tmp_path / "reference_envelope.json"
    assert cli_main(["envelope", "catalog", "--out", str(env_file)]) == 0
    _ = capsys.readouterr()

    assert cli_main(["envelope", "validate", str(env_file), "--json"]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True
    assert val_out["schema_version"] == ENVELOPE_SCHEMA_VERSION
    assert val_out["opsec_status"] == "OPSEC OK"
    assert val_out["opsec_finding_count"] == 0

    # Human-readable validation output also succeeds.
    assert cli_main(["envelope", "validate", str(env_file)]) == 0
    assert "PASS:" in capsys.readouterr().out

    # Invalid cooling ceiling rejected fail-closed.
    assert cli_main(["envelope", "catalog", "--cooling-ceiling-w", "-10"]) == 1
    assert "FAIL:" in capsys.readouterr().err

    # Duplicate-key JSON fails closed via CLI.
    bad_file = tmp_path / "bad_envelope.json"
    bad_file.write_text('{"schema_version": "a", "schema_version": "b"}', encoding="utf-8")
    assert cli_main(["envelope", "validate", str(bad_file), "--json"]) == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["valid"] is False
    assert bad_out["errors"][0].startswith("rfc8259:")

    # Nonexistent file fails closed.
    assert cli_main(["envelope", "validate", str(tmp_path / "missing.json")]) == 1
    _ = capsys.readouterr()

    # Export for grid simulation from file with cooling ceiling override.
    grid_file = tmp_path / "grid_export.json"
    assert (
        cli_main(
            [
                "envelope",
                "export-grid",
                "--file",
                str(env_file),
                "--cooling-ceiling-w",
                "250",
                "--out",
                str(grid_file),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()
    grid_data = json.loads(grid_file.read_text(encoding="utf-8"))
    assert grid_data["schema_version"] == GRID_EXPORT_SCHEMA_VERSION
    assert grid_data["cooling_ceiling_w"] == 250.0
    assert grid_data["aggregate_limits"]["cooling_ceiling_exceeded_by_recommended"] is True

    # Default reference catalog grid export to stdout works with zero arguments.
    assert cli_main(["envelope", "export-grid"]) == 0
    stdout_grid = json.loads(capsys.readouterr().out)
    assert stdout_grid["schema_version"] == GRID_EXPORT_SCHEMA_VERSION
    assert stdout_grid["aggregate_limits"]["cpu_profile_count"] == 3
    assert stdout_grid["aggregate_limits"]["gpu_profile_count"] == 1


def test_huge_integer_overflow_and_vram_bounds_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Huge ints (10**309, 10**400, 5000-digit) fail closed without OverflowError/ValueError."""
    huge_int = 10**400
    huge_int_309 = 10**309
    giant_5000 = 10**4999  # 5000 decimal digits (> CPython 4300-digit int->str limit)

    # Direct construction on float fields raises EnvelopeValidationError (never OverflowError).
    for huge_val in (huge_int_309, huge_int, -huge_int, giant_5000):
        with pytest.raises(EnvelopeValidationError):
            _sample_cpu(rated_tdp_w=huge_val)
        with pytest.raises(EnvelopeValidationError):
            _sample_gpu(tdp_w=huge_val)
        with pytest.raises(EnvelopeValidationError):
            HardwareCapabilityEnvelope(cpu_profiles=(_sample_cpu(),), cooling_ceiling_w=huge_val)

    # dataclasses.replace() with huge ints raises EnvelopeValidationError.
    cpu = _sample_cpu()
    gpu = _sample_gpu()
    env = get_reference_envelope()
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(cpu, rated_tdp_w=huge_int)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(gpu, tdp_w=huge_int)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, cooling_ceiling_w=huge_int)
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(env, live_hardware_writes=giant_5000)

    # VRAM bounds reject 5000-digit ints and >10**12 MiB without triggering 4300-digit crash.
    valid_max_vram = _sample_gpu(vram_total_mib=10**12, vram_usable_mib=10**12)
    max_vram_fp = HardwareCapabilityEnvelope(gpu_profiles=(valid_max_vram,)).fingerprint_sha256()
    assert len(max_vram_fp) == 64

    for bad_vram in (10**12 + 1, huge_int, giant_5000, -giant_5000):
        with pytest.raises(EnvelopeValidationError):
            _sample_gpu(vram_total_mib=bad_vram)
        with pytest.raises(EnvelopeValidationError):
            _sample_gpu(vram_usable_mib=bad_vram)
        with pytest.raises(EnvelopeValidationError):
            dataclasses.replace(gpu, vram_total_mib=bad_vram)

    # Derived float fields with 10**400 in dict/JSON fail closed.
    for derived_key in ("burst_overshoot_ratio", "recommended_cap_reduction_w"):
        bad_dict = env.to_dict()
        bad_dict.pop("fingerprint_sha256")
        bad_dict["cpu_profiles"][0][derived_key] = huge_int
        with pytest.raises(EnvelopeValidationError):
            HardwareCapabilityEnvelope.from_dict(bad_dict)

    # 10**400 in validate_envelope_json() and CLI fails closed with exit 1 (no traceback).
    payload_huge = env.to_dict()
    payload_huge.pop("fingerprint_sha256")
    payload_huge["cpu_profiles"][0]["rated_tdp_w"] = huge_int
    raw_huge = json.dumps(payload_huge)

    rep = validate_envelope_json(raw_huge)
    assert rep.valid is False
    assert "overflows" in rep.errors[0].lower()

    huge_file = tmp_path / "huge_int_envelope.json"
    huge_file.write_text(raw_huge, encoding="utf-8")
    assert cli_main(["envelope", "validate", str(huge_file), "--json"]) == 1
    cli_rep = json.loads(capsys.readouterr().out)
    assert cli_rep["valid"] is False

    assert cli_main(["envelope", "export-grid", "--file", str(huge_file)]) == 1
    assert "FAIL:" in capsys.readouterr().err

    # dumps_strict_envelope_json rejects 5000-digit ints cleanly as EnvelopeJsonError.
    with pytest.raises(EnvelopeJsonError):
        dumps_strict_envelope_json({"giant": giant_5000})


def test_deeply_nested_json_fails_closed_without_recursion_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Deeply nested JSON payloads cleanly raise EnvelopeJsonError (CLI exit 1, no traceback)."""
    deep_payloads = (
        "[" * 300 + "]" * 300,
        "[" * 2000 + "]" * 2000,
        '{"a":' * 1500 + "1" + "}" * 1500,
    )
    for idx, payload in enumerate(deep_payloads):
        with pytest.raises(EnvelopeJsonError):
            parse_strict_envelope_json(payload)

        rep = validate_envelope_json(payload)
        assert rep.valid is False
        assert rep.errors[0].startswith("rfc8259:")

        nested_file = tmp_path / f"deep_{idx}.json"
        nested_file.write_text(payload, encoding="utf-8")
        assert cli_main(["envelope", "validate", str(nested_file), "--json"]) == 1
        out_json = json.loads(capsys.readouterr().out)
        assert out_json["valid"] is False
        assert out_json["errors"][0].startswith("rfc8259:")

        assert cli_main(["envelope", "export-grid", "--file", str(nested_file)]) == 1
        assert "FAIL:" in capsys.readouterr().err

    # Cyclic Python structures fail closed via depth cap without RecursionError.
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    with pytest.raises(EnvelopeJsonError):
        dumps_strict_envelope_json(cyclic)


def test_burst_overshoot_underflow_and_tight_derived_tamper_rejected() -> None:
    """Underflowed burst_overshoot_ratio and +5e-10 derived tampering both fail closed."""
    # Extreme ratio underflow (1e-323 / 1e308 == 0.0) fails closed at construction.
    with pytest.raises(EnvelopeValidationError):
        _sample_cpu(
            rated_tdp_w=1e308,
            firmware_default_pl1_w=1e-323,
            firmware_default_pl2_w=1e-323,
            recommended_safe_pl1_w=1e-323,
            recommended_safe_pl2_w=1e-323,
            cooler_dissipation_w=1.0,
        )

    cpu = _sample_cpu(
        rated_tdp_w=1.0,
        firmware_default_pl1_w=1e-323,
        firmware_default_pl2_w=1e-323,
        recommended_safe_pl1_w=1e-323,
        recommended_safe_pl2_w=1e-323,
        cooler_dissipation_w=1.0,
    )
    with pytest.raises(EnvelopeValidationError):
        dataclasses.replace(cpu, rated_tdp_w=1e308)

    # Tightened 1e-12 tolerance rejects +5e-10 tampering on derived fields.
    env = get_reference_envelope()
    base_dict = env.to_dict()
    base_dict.pop("fingerprint_sha256")

    for derived_key in ("burst_overshoot_ratio", "recommended_cap_reduction_w"):
        tampered = copy.deepcopy(base_dict)
        tampered["cpu_profiles"][0][derived_key] = (
            float(tampered["cpu_profiles"][0][derived_key]) + 5e-10
        )
        with pytest.raises(EnvelopeValidationError):
            CpuRaplProfile.from_dict(tampered["cpu_profiles"][0])
        with pytest.raises(EnvelopeValidationError):
            HardwareCapabilityEnvelope.from_dict(tampered)
        assert not validate_envelope_dict(tampered).valid


def test_cli_envelope_io_errors_fail_closed_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI ``--out`` write errors and missing-file ``--json`` validate fail closed with exit 1."""
    existing_dir = tmp_path / "already_a_dir"
    existing_dir.mkdir()
    blocking_file = tmp_path / "blocking_file"
    blocking_file.write_text("occupied", encoding="utf-8")
    nested_under_file = blocking_file / "out.json"

    for bad_out in (existing_dir, nested_under_file):
        assert cli_main(["envelope", "catalog", "--out", str(bad_out)]) == 1
        assert "FAIL: cannot write" in capsys.readouterr().err

        assert cli_main(["envelope", "export-grid", "--out", str(bad_out)]) == 1
        assert "FAIL: cannot write" in capsys.readouterr().err

    assert cli_main(["envelope", "validate", str(tmp_path / "does_not_exist.json"), "--json"]) == 1
    err_json = json.loads(capsys.readouterr().out)
    assert err_json["valid"] is False
    assert err_json["error_count"] == 1
    assert "cannot read" in err_json["errors"][0]


def test_cli_envelope_validate_zero_network_calls_and_enforces_opsec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default ``atlas envelope validate`` makes zero socket/resolver calls and enforces OPSEC."""

    def _forbid_socket(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("atlas envelope validate must not invoke socket/resolver APIs")

    for fn_name in (
        "getfqdn",
        "gethostbyaddr",
        "getaddrinfo",
        "gethostbyname",
        "gethostname",
    ):
        monkeypatch.setattr(socket, fn_name, _forbid_socket)

    # Clean reference envelope passes default validation (WITHOUT --skip-opsec) with 0 socket calls.
    clean_file = tmp_path / "clean_envelope.json"
    clean_file.write_text(get_reference_envelope().to_json(), encoding="utf-8")

    assert cli_main(["envelope", "validate", str(clean_file), "--json"]) == 0
    clean_report = json.loads(capsys.readouterr().out)
    assert clean_report["valid"] is True
    assert clean_report["opsec_status"] == "OPSEC OK"
    assert clean_report["opsec_finding_count"] == 0

    assert cli_main(["envelope", "validate", str(clean_file)]) == 0
    assert "OPSEC OK" in capsys.readouterr().out

    # Synthetic private IPv4 (assembled dynamically so test source stays OPSEC-clean) is caught.
    leaky_ip_id = "node-" + ".".join(("10", "20", "30", "40"))
    leaky_env = HardwareCapabilityEnvelope(
        envelope_id=leaky_ip_id,
        cpu_profiles=(_sample_cpu(),),
    )
    leaky_file = tmp_path / "leaky_envelope.json"
    leaky_file.write_text(leaky_env.to_json(), encoding="utf-8")

    assert cli_main(["envelope", "validate", str(leaky_file), "--json"]) == 1
    leaky_report = json.loads(capsys.readouterr().out)
    assert leaky_report["valid"] is False
    assert leaky_report["error_count"] == 0
    assert leaky_report["opsec_status"] == "OPSEC FAIL"
    assert leaky_report["opsec_finding_count"] >= 1
    assert any(f["rule"] == "private_ipv4" for f in leaky_report["opsec_findings"])

    assert cli_main(["envelope", "validate", str(leaky_file)]) == 1
    assert "opsec:private_ipv4" in capsys.readouterr().err

    # Synthetic internal hostname is also caught with zero socket/resolver calls.
    internal_host_env = HardwareCapabilityEnvelope(
        envelope_id="rack01." + "home.arpa",
        cpu_profiles=(_sample_cpu(),),
    )
    internal_host_file = tmp_path / "internal_host_envelope.json"
    internal_host_file.write_text(internal_host_env.to_json(), encoding="utf-8")

    assert cli_main(["envelope", "validate", str(internal_host_file), "--json"]) == 1
    host_report = json.loads(capsys.readouterr().out)
    assert host_report["valid"] is False
    assert host_report["opsec_status"] == "OPSEC FAIL"
    assert any(f["rule"] == "internal_hostname" for f in host_report["opsec_findings"])
