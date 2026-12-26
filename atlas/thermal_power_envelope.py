"""Sanitized hardware thermal-power envelope profiles and RAPL/GPU capability validator.

Pure Python standard library implementation with zero hardware probing, zero
subprocess execution, zero filesystem/network I/O, and zero runtime coupling to
sibling repositories. All models are advisory-only (``advisory_only=True``,
``live_hardware_writes=0``) and enforce strict fail-closed invariants on both
construction and ``dataclasses.replace()`` calls.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

ENVELOPE_SCHEMA_VERSION: Final[str] = "boylenet.atlas.thermal_power_envelope.v1"
GRID_EXPORT_SCHEMA_VERSION: Final[str] = "boylenet.atlas.grid_simulation_export.v1"

_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PSTATE_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_ARCH_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+/()-]{0,127}$")
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")

_MAX_JSON_DEPTH: Final[int] = 256
_MAX_VRAM_MIB: Final[int] = 10**12
_SAFE_REPR_INT_MAX_BITS: Final[int] = 1024

_CPU_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "sku_id",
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
    }
)
_CPU_DERIVED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "firmware_pl2_exceeds_cooler",
        "firmware_pl1_exceeds_tdp",
        "burst_overshoot_ratio",
        "recommended_cap_reduction_w",
    }
)
_CPU_ALLOWED_KEYS: Final[frozenset[str]] = _CPU_REQUIRED_KEYS | _CPU_DERIVED_KEYS

_GPU_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "sku_id",
        "architecture",
        "tdp_w",
        "idle_pstate",
        "idle_power_w",
        "vram_total_mib",
        "vram_usable_mib",
        "unmanaged_vbios_thermal_hazard",
        "requires_persistence_daemon",
        "max_safe_temp_c",
    }
)

_ENVELOPE_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "advisory_only",
        "live_hardware_writes",
        "cpu_profiles",
        "gpu_profiles",
    }
)
_ENVELOPE_OPTIONAL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "envelope_id",
        "cooling_ceiling_w",
        "fingerprint_sha256",
    }
)
_ENVELOPE_ALLOWED_KEYS: Final[frozenset[str]] = _ENVELOPE_REQUIRED_KEYS | _ENVELOPE_OPTIONAL_KEYS


class EnvelopeValidationError(ValueError):
    """Raised when a thermal-power envelope or profile violates fail-closed invariants."""


class EnvelopeJsonError(EnvelopeValidationError):
    """Raised when JSON input or output violates strict RFC 8259 constraints."""


@dataclass(frozen=True, slots=True)
class EnvelopeValidationReport:
    """Structured result of validating a thermal-power capability envelope."""

    valid: bool
    schema_version: str | None
    fingerprint_sha256: str | None
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh plain-JSON dictionary representation."""
        return {
            "valid": self.valid,
            "schema_version": self.schema_version,
            "fingerprint_sha256": self.fingerprint_sha256,
            "error_count": len(self.errors),
            "errors": list(self.errors),
        }


def _reject_nonfinite_constant(token: str) -> Any:
    raise EnvelopeJsonError(f"Non-RFC-8259 numeric constant forbidden: {token}")


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EnvelopeJsonError(f"Duplicate JSON object key forbidden: {key!r}")
        result[key] = value
    return result


def _safe_repr(value: Any) -> str:
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value.bit_length() > _SAFE_REPR_INT_MAX_BITS
    ):
        sign = "-" if value < 0 else ""
        return f"<{sign}int bit_length={value.bit_length()}>"
    return repr(value)


def _ensure_strict_json_tree(
    obj: Any,
    path: str = "$",
    *,
    max_depth: int = _MAX_JSON_DEPTH,
) -> None:
    stack: list[tuple[Any, str, int]] = [(obj, path, 0)]
    while stack:
        current, current_path, depth = stack.pop()
        if depth > max_depth:
            raise EnvelopeJsonError(
                f"JSON nesting depth exceeds maximum ({max_depth}) at {current_path}"
            )
        current_type = type(current)
        if current_type is bool or current is None or current_type is int:
            continue
        if current_type is float:
            if not math.isfinite(current):
                raise EnvelopeJsonError(f"Non-finite float at {current_path}: {current!r}")
            continue
        if current_type is str:
            try:
                current.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise EnvelopeJsonError(
                    f"Invalid Unicode surrogate at {current_path}: {exc}"
                ) from exc
            continue
        if current_type is dict:
            next_depth = depth + 1
            if next_depth > max_depth and current:
                raise EnvelopeJsonError(
                    f"JSON nesting depth exceeds maximum ({max_depth}) at {current_path}"
                )
            for key, value in current.items():
                if type(key) is not str:
                    raise EnvelopeJsonError(
                        f"Non-string JSON object key at {current_path}: {_safe_repr(key)}"
                    )
                try:
                    key.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise EnvelopeJsonError(
                        f"Invalid Unicode surrogate in key at {current_path}: {exc}"
                    ) from exc
                stack.append((value, f"{current_path}.{key}", next_depth))
            continue
        if current_type is list:
            next_depth = depth + 1
            if next_depth > max_depth and current:
                raise EnvelopeJsonError(
                    f"JSON nesting depth exceeds maximum ({max_depth}) at {current_path}"
                )
            for idx, item in enumerate(current):
                stack.append((item, f"{current_path}[{idx}]", next_depth))
            continue
        raise EnvelopeJsonError(
            f"Unsupported non-JSON value type at {current_path}: {current_type.__name__}"
        )


def parse_strict_envelope_json(raw: str | bytes) -> Any:
    """Parse UTF-8 JSON strictly per RFC 8259 (no NaN/Infinity, no duplicate keys)."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise EnvelopeJsonError(f"Invalid UTF-8 encoding: {exc}") from exc
    elif type(raw) is str:
        text = raw
    else:
        raise EnvelopeJsonError(f"Expected str or bytes JSON input, got {type(raw).__name__}")

    if not text.strip():
        raise EnvelopeJsonError("Empty JSON input")

    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_nonfinite_constant,
            object_pairs_hook=_reject_duplicate_object_keys,
        )
        _ensure_strict_json_tree(parsed)
    except EnvelopeJsonError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise EnvelopeJsonError(f"Malformed JSON: {exc}") from exc

    return parsed


def dumps_strict_envelope_json(obj: Any, *, indent: int | None = 2) -> str:
    """Serialize a plain JSON structure strictly per RFC 8259 (``allow_nan=False``)."""
    _ensure_strict_json_tree(obj)
    try:
        return json.dumps(obj, indent=indent, allow_nan=False, ensure_ascii=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise EnvelopeJsonError(f"Cannot serialize strict JSON: {exc}") from exc


def canonical_envelope_json_bytes(obj: Any) -> bytes:
    """Return canonical UTF-8 JSON bytes (sorted keys, compact separators, finite numbers)."""
    _ensure_strict_json_tree(obj)
    try:
        rendered = json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            ensure_ascii=False,
        )
    except (ValueError, TypeError, RecursionError) as exc:
        raise EnvelopeJsonError(f"Cannot serialize canonical JSON: {exc}") from exc
    return rendered.encode("utf-8")


def _validate_mapping_keys(
    data: Any,
    *,
    label: str,
    required_keys: frozenset[str],
    allowed_keys: frozenset[str],
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise EnvelopeValidationError(
            f"{label} payload must be an object, got {type(data).__name__}"
        )
    for raw_key in data:
        if type(raw_key) is not str:
            raise EnvelopeValidationError(
                f"{label} keys must be exact strings, got {type(raw_key).__name__}: "
                f"{_safe_repr(raw_key)}"
            )
    keys = set(data.keys())
    missing = sorted(required_keys - keys)
    if missing:
        raise EnvelopeValidationError(f"{label} missing required keys: {missing}")
    extra = sorted(keys - allowed_keys)
    if extra:
        raise EnvelopeValidationError(f"{label} contains unknown keys: {extra}")
    return data


def _validate_identifier(value: Any, field_name: str) -> str:
    if type(value) is not str:
        raise EnvelopeValidationError(f"{field_name} must be a string, got {type(value).__name__}")
    if not value or value != value.strip() or not _ID_RE.fullmatch(value):
        raise EnvelopeValidationError(
            f"{field_name} must match {_ID_RE.pattern!r} without leading/trailing whitespace, "
            f"got {value!r}"
        )
    return value


def _validate_text_token(value: Any, field_name: str, pattern: re.Pattern[str]) -> str:
    if type(value) is not str:
        raise EnvelopeValidationError(f"{field_name} must be a string, got {type(value).__name__}")
    if not value or value != value.strip() or not pattern.fullmatch(value):
        raise EnvelopeValidationError(
            f"{field_name} must match {pattern.pattern!r} without leading/trailing whitespace, "
            f"got {value!r}"
        )
    return value


def _validate_strict_bool(value: Any, field_name: str) -> bool:
    if type(value) is not bool:
        raise EnvelopeValidationError(
            f"{field_name} must be an exact bool (not int), got {type(value).__name__}"
        )
    return value


def _validate_positive_strict_int(
    value: Any,
    field_name: str,
    *,
    max_value: int | None = None,
) -> int:
    if type(value) is not int:
        raise EnvelopeValidationError(
            f"{field_name} must be an exact int (not bool or float), got {type(value).__name__}"
        )
    if value <= 0:
        raise EnvelopeValidationError(f"{field_name} must be > 0, got {_safe_repr(value)}")
    if max_value is not None and value > max_value:
        raise EnvelopeValidationError(
            f"{field_name} must be <= {max_value}, got {_safe_repr(value)}"
        )
    return value


def _validate_positive_finite_float(value: Any, field_name: str) -> float:
    if type(value) not in (int, float):
        raise EnvelopeValidationError(
            f"{field_name} must be a finite real number (not bool), got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise EnvelopeValidationError(
            f"{field_name} overflows IEEE-754 float64: {_safe_repr(value)}"
        ) from exc
    if not math.isfinite(num):
        raise EnvelopeValidationError(f"{field_name} must be finite (no NaN/Inf), got {num!r}")
    if num <= 0.0:
        raise EnvelopeValidationError(f"{field_name} must be > 0, got {num}")
    return num


def _validate_nonnegative_finite_float(value: Any, field_name: str) -> float:
    if type(value) not in (int, float):
        raise EnvelopeValidationError(
            f"{field_name} must be a finite real number (not bool), got {type(value).__name__}"
        )
    try:
        num = float(value)
    except OverflowError as exc:
        raise EnvelopeValidationError(
            f"{field_name} overflows IEEE-754 float64: {_safe_repr(value)}"
        ) from exc
    if not math.isfinite(num):
        raise EnvelopeValidationError(f"{field_name} must be finite (no NaN/Inf), got {num!r}")
    if num < 0.0:
        raise EnvelopeValidationError(f"{field_name} must be >= 0, got {num}")
    return 0.0 if num == 0.0 else num


def _validate_efficiency(value: Any, field_name: str) -> float:
    num = _validate_positive_finite_float(value, field_name)
    if num > 1.0:
        raise EnvelopeValidationError(f"{field_name} must be in (0, 1], got {num}")
    return num


def _ensure_finite_derived(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise EnvelopeValidationError(
            f"Derived quantity {label} overflowed to non-finite value: {value!r}"
        )
    return 0.0 if value == 0.0 else value


@dataclass(frozen=True, slots=True)
class CpuRaplProfile:
    """Advisory CPU RAPL thermal-power envelope profile with fail-closed validation."""

    sku_id: str
    rated_tdp_w: float
    firmware_default_pl1_w: float
    firmware_default_pl2_w: float
    recommended_safe_pl1_w: float
    recommended_safe_pl2_w: float
    cooler_dissipation_w: float
    idle_wall_w: float
    psu_efficiency: float
    tj_max_c: float
    safe_steady_temp_c: float

    firmware_pl2_exceeds_cooler: bool = field(init=False)
    firmware_pl1_exceeds_tdp: bool = field(init=False)
    burst_overshoot_ratio: float = field(init=False)
    recommended_cap_reduction_w: float = field(init=False)

    def __post_init__(self) -> None:
        sku_id = _validate_identifier(self.sku_id, "sku_id")
        rated_tdp_w = _validate_positive_finite_float(self.rated_tdp_w, "rated_tdp_w")
        firmware_pl1 = _validate_positive_finite_float(
            self.firmware_default_pl1_w, "firmware_default_pl1_w"
        )
        firmware_pl2 = _validate_positive_finite_float(
            self.firmware_default_pl2_w, "firmware_default_pl2_w"
        )
        safe_pl1 = _validate_positive_finite_float(
            self.recommended_safe_pl1_w, "recommended_safe_pl1_w"
        )
        safe_pl2 = _validate_positive_finite_float(
            self.recommended_safe_pl2_w, "recommended_safe_pl2_w"
        )
        cooler_w = _validate_positive_finite_float(
            self.cooler_dissipation_w, "cooler_dissipation_w"
        )
        idle_wall_w = _validate_positive_finite_float(self.idle_wall_w, "idle_wall_w")
        psu_eff = _validate_efficiency(self.psu_efficiency, "psu_efficiency")
        tj_max_c = _validate_positive_finite_float(self.tj_max_c, "tj_max_c")
        safe_temp_c = _validate_positive_finite_float(self.safe_steady_temp_c, "safe_steady_temp_c")

        if firmware_pl2 < firmware_pl1:
            raise EnvelopeValidationError(
                f"firmware_default_pl2_w ({firmware_pl2}) must be >= "
                f"firmware_default_pl1_w ({firmware_pl1})"
            )
        if safe_pl2 < safe_pl1:
            raise EnvelopeValidationError(
                f"recommended_safe_pl2_w ({safe_pl2}) must be >= "
                f"recommended_safe_pl1_w ({safe_pl1})"
            )
        if safe_pl2 > cooler_w:
            raise EnvelopeValidationError(
                f"recommended_safe_pl2_w ({safe_pl2}) must be <= cooler_dissipation_w ({cooler_w})"
            )
        if safe_temp_c >= tj_max_c:
            raise EnvelopeValidationError(
                f"safe_steady_temp_c ({safe_temp_c}) must be < tj_max_c ({tj_max_c})"
            )

        burst_ratio = firmware_pl2 / rated_tdp_w
        if not math.isfinite(burst_ratio) or burst_ratio <= 0.0:
            raise EnvelopeValidationError(
                "Derived quantity burst_overshoot_ratio must be positive and finite, "
                f"got {burst_ratio!r}"
            )
        cap_reduction = _ensure_finite_derived(
            max(0.0, firmware_pl2 - safe_pl2), "recommended_cap_reduction_w"
        )

        # Verify wall-power derived projections never overflow to Inf.
        _ensure_finite_derived(idle_wall_w + (safe_pl1 / psu_eff), "estimated_safe_pl1_wall_w")
        _ensure_finite_derived(idle_wall_w + (safe_pl2 / psu_eff), "estimated_safe_pl2_wall_w")
        _ensure_finite_derived(
            idle_wall_w + (firmware_pl2 / psu_eff), "estimated_firmware_pl2_wall_w"
        )

        object.__setattr__(self, "sku_id", sku_id)
        object.__setattr__(self, "rated_tdp_w", rated_tdp_w)
        object.__setattr__(self, "firmware_default_pl1_w", firmware_pl1)
        object.__setattr__(self, "firmware_default_pl2_w", firmware_pl2)
        object.__setattr__(self, "recommended_safe_pl1_w", safe_pl1)
        object.__setattr__(self, "recommended_safe_pl2_w", safe_pl2)
        object.__setattr__(self, "cooler_dissipation_w", cooler_w)
        object.__setattr__(self, "idle_wall_w", idle_wall_w)
        object.__setattr__(self, "psu_efficiency", psu_eff)
        object.__setattr__(self, "tj_max_c", tj_max_c)
        object.__setattr__(self, "safe_steady_temp_c", safe_temp_c)

        object.__setattr__(self, "firmware_pl2_exceeds_cooler", firmware_pl2 > cooler_w)
        object.__setattr__(self, "firmware_pl1_exceeds_tdp", firmware_pl1 > rated_tdp_w)
        object.__setattr__(self, "burst_overshoot_ratio", burst_ratio)
        object.__setattr__(self, "recommended_cap_reduction_w", cap_reduction)

    @property
    def thermal_headroom_c(self) -> float:
        """Margin in Celsius between ``tj_max_c`` and ``safe_steady_temp_c``."""
        return self.tj_max_c - self.safe_steady_temp_c

    @property
    def estimated_safe_pl1_wall_w(self) -> float:
        """Conservative upper-bound AC wall power at ``recommended_safe_pl1_w``."""
        return self.idle_wall_w + (self.recommended_safe_pl1_w / self.psu_efficiency)

    @property
    def estimated_safe_pl2_wall_w(self) -> float:
        """Conservative upper-bound AC wall power at ``recommended_safe_pl2_w``."""
        return self.idle_wall_w + (self.recommended_safe_pl2_w / self.psu_efficiency)

    @property
    def estimated_firmware_pl2_wall_w(self) -> float:
        """Conservative upper-bound AC wall power at uncapped ``firmware_default_pl2_w``."""
        return self.idle_wall_w + (self.firmware_default_pl2_w / self.psu_efficiency)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this CPU RAPL profile to a fresh plain-JSON dictionary."""
        return {
            "sku_id": self.sku_id,
            "rated_tdp_w": self.rated_tdp_w,
            "firmware_default_pl1_w": self.firmware_default_pl1_w,
            "firmware_default_pl2_w": self.firmware_default_pl2_w,
            "recommended_safe_pl1_w": self.recommended_safe_pl1_w,
            "recommended_safe_pl2_w": self.recommended_safe_pl2_w,
            "cooler_dissipation_w": self.cooler_dissipation_w,
            "idle_wall_w": self.idle_wall_w,
            "psu_efficiency": self.psu_efficiency,
            "tj_max_c": self.tj_max_c,
            "safe_steady_temp_c": self.safe_steady_temp_c,
            "firmware_pl2_exceeds_cooler": self.firmware_pl2_exceeds_cooler,
            "firmware_pl1_exceeds_tdp": self.firmware_pl1_exceeds_tdp,
            "burst_overshoot_ratio": self.burst_overshoot_ratio,
            "recommended_cap_reduction_w": self.recommended_cap_reduction_w,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CpuRaplProfile:
        """Construct and strictly validate a ``CpuRaplProfile`` from a mapping."""
        validated = _validate_mapping_keys(
            data,
            label="CpuRaplProfile",
            required_keys=_CPU_REQUIRED_KEYS,
            allowed_keys=_CPU_ALLOWED_KEYS,
        )

        profile = cls(
            sku_id=validated["sku_id"],
            rated_tdp_w=validated["rated_tdp_w"],
            firmware_default_pl1_w=validated["firmware_default_pl1_w"],
            firmware_default_pl2_w=validated["firmware_default_pl2_w"],
            recommended_safe_pl1_w=validated["recommended_safe_pl1_w"],
            recommended_safe_pl2_w=validated["recommended_safe_pl2_w"],
            cooler_dissipation_w=validated["cooler_dissipation_w"],
            idle_wall_w=validated["idle_wall_w"],
            psu_efficiency=validated["psu_efficiency"],
            tj_max_c=validated["tj_max_c"],
            safe_steady_temp_c=validated["safe_steady_temp_c"],
        )

        # Reject tampered derived fields when supplied in serialized inputs.
        if "firmware_pl2_exceeds_cooler" in validated:
            supplied_pl2_flag = _validate_strict_bool(
                validated["firmware_pl2_exceeds_cooler"], "firmware_pl2_exceeds_cooler"
            )
            if supplied_pl2_flag is not profile.firmware_pl2_exceeds_cooler:
                raise EnvelopeValidationError(
                    "Tampered derived field firmware_pl2_exceeds_cooler does not match "
                    f"computed value ({profile.firmware_pl2_exceeds_cooler})"
                )
        if "firmware_pl1_exceeds_tdp" in validated:
            supplied_pl1_flag = _validate_strict_bool(
                validated["firmware_pl1_exceeds_tdp"], "firmware_pl1_exceeds_tdp"
            )
            if supplied_pl1_flag is not profile.firmware_pl1_exceeds_tdp:
                raise EnvelopeValidationError(
                    "Tampered derived field firmware_pl1_exceeds_tdp does not match "
                    f"computed value ({profile.firmware_pl1_exceeds_tdp})"
                )
        if "burst_overshoot_ratio" in validated:
            supplied_ratio = _validate_positive_finite_float(
                validated["burst_overshoot_ratio"], "burst_overshoot_ratio"
            )
            if not math.isclose(
                supplied_ratio, profile.burst_overshoot_ratio, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise EnvelopeValidationError(
                    f"Tampered derived field burst_overshoot_ratio ({supplied_ratio}) "
                    f"does not match computed value ({profile.burst_overshoot_ratio})"
                )
        if "recommended_cap_reduction_w" in validated:
            supplied_reduction = _validate_nonnegative_finite_float(
                validated["recommended_cap_reduction_w"], "recommended_cap_reduction_w"
            )
            if not math.isclose(
                supplied_reduction,
                profile.recommended_cap_reduction_w,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise EnvelopeValidationError(
                    f"Tampered derived field recommended_cap_reduction_w ({supplied_reduction}) "
                    f"does not match computed value ({profile.recommended_cap_reduction_w})"
                )

        return profile


@dataclass(frozen=True, slots=True)
class GpuThermalPowerProfile:
    """Advisory GPU thermal-power capability profile with fail-closed validation."""

    sku_id: str
    architecture: str
    tdp_w: float
    idle_pstate: str
    idle_power_w: float
    vram_total_mib: int
    vram_usable_mib: int
    unmanaged_vbios_thermal_hazard: bool
    requires_persistence_daemon: bool
    max_safe_temp_c: float

    def __post_init__(self) -> None:
        sku_id = _validate_identifier(self.sku_id, "sku_id")
        architecture = _validate_text_token(self.architecture, "architecture", _ARCH_RE)
        tdp_w = _validate_positive_finite_float(self.tdp_w, "tdp_w")
        idle_pstate = _validate_text_token(self.idle_pstate, "idle_pstate", _PSTATE_RE)
        idle_power_w = _validate_positive_finite_float(self.idle_power_w, "idle_power_w")
        vram_total_mib = _validate_positive_strict_int(
            self.vram_total_mib, "vram_total_mib", max_value=_MAX_VRAM_MIB
        )
        vram_usable_mib = _validate_positive_strict_int(
            self.vram_usable_mib, "vram_usable_mib", max_value=_MAX_VRAM_MIB
        )
        vbios_hazard = _validate_strict_bool(
            self.unmanaged_vbios_thermal_hazard, "unmanaged_vbios_thermal_hazard"
        )
        req_persist = _validate_strict_bool(
            self.requires_persistence_daemon, "requires_persistence_daemon"
        )
        max_safe_temp_c = _validate_positive_finite_float(self.max_safe_temp_c, "max_safe_temp_c")

        if idle_power_w > tdp_w:
            raise EnvelopeValidationError(
                f"idle_power_w ({idle_power_w}) must be <= tdp_w ({tdp_w})"
            )
        if vram_usable_mib > vram_total_mib:
            raise EnvelopeValidationError(
                f"vram_usable_mib ({vram_usable_mib}) must be <= vram_total_mib ({vram_total_mib})"
            )

        object.__setattr__(self, "sku_id", sku_id)
        object.__setattr__(self, "architecture", architecture)
        object.__setattr__(self, "tdp_w", tdp_w)
        object.__setattr__(self, "idle_pstate", idle_pstate)
        object.__setattr__(self, "idle_power_w", idle_power_w)
        object.__setattr__(self, "vram_total_mib", vram_total_mib)
        object.__setattr__(self, "vram_usable_mib", vram_usable_mib)
        object.__setattr__(self, "unmanaged_vbios_thermal_hazard", vbios_hazard)
        object.__setattr__(self, "requires_persistence_daemon", req_persist)
        object.__setattr__(self, "max_safe_temp_c", max_safe_temp_c)

    @property
    def reserved_vram_mib(self) -> int:
        """VRAM reserved by ECC or firmware metadata (``vram_total_mib - vram_usable_mib``)."""
        return self.vram_total_mib - self.vram_usable_mib

    @property
    def active_power_delta_w(self) -> float:
        """Dynamic power swing between idle and TDP (``tdp_w - idle_power_w``)."""
        delta = self.tdp_w - self.idle_power_w
        return 0.0 if delta == 0.0 else delta

    def to_dict(self) -> dict[str, Any]:
        """Serialize this GPU thermal-power profile to a fresh plain-JSON dictionary."""
        return {
            "sku_id": self.sku_id,
            "architecture": self.architecture,
            "tdp_w": self.tdp_w,
            "idle_pstate": self.idle_pstate,
            "idle_power_w": self.idle_power_w,
            "vram_total_mib": self.vram_total_mib,
            "vram_usable_mib": self.vram_usable_mib,
            "unmanaged_vbios_thermal_hazard": self.unmanaged_vbios_thermal_hazard,
            "requires_persistence_daemon": self.requires_persistence_daemon,
            "max_safe_temp_c": self.max_safe_temp_c,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GpuThermalPowerProfile:
        """Construct and strictly validate a ``GpuThermalPowerProfile`` from a mapping."""
        validated = _validate_mapping_keys(
            data,
            label="GpuThermalPowerProfile",
            required_keys=_GPU_REQUIRED_KEYS,
            allowed_keys=_GPU_REQUIRED_KEYS,
        )

        return cls(
            sku_id=validated["sku_id"],
            architecture=validated["architecture"],
            tdp_w=validated["tdp_w"],
            idle_pstate=validated["idle_pstate"],
            idle_power_w=validated["idle_power_w"],
            vram_total_mib=validated["vram_total_mib"],
            vram_usable_mib=validated["vram_usable_mib"],
            unmanaged_vbios_thermal_hazard=validated["unmanaged_vbios_thermal_hazard"],
            requires_persistence_daemon=validated["requires_persistence_daemon"],
            max_safe_temp_c=validated["max_safe_temp_c"],
        )


@dataclass(frozen=True, slots=True)
class HardwareCapabilityEnvelope:
    """Immutable, versioned, advisory-only hardware thermal-power capability envelope."""

    cpu_profiles: tuple[CpuRaplProfile, ...] = ()
    gpu_profiles: tuple[GpuThermalPowerProfile, ...] = ()
    cooling_ceiling_w: float | None = None
    envelope_id: str = "boylenet-atlas-reference-envelope"
    schema_version: str = ENVELOPE_SCHEMA_VERSION
    advisory_only: bool = True
    live_hardware_writes: int = 0

    def __post_init__(self) -> None:
        if type(self.schema_version) is not str or self.schema_version != ENVELOPE_SCHEMA_VERSION:
            raise EnvelopeValidationError(
                f"schema_version must be {ENVELOPE_SCHEMA_VERSION!r}, "
                f"got {_safe_repr(self.schema_version)}"
            )
        if type(self.advisory_only) is not bool or self.advisory_only is not True:
            raise EnvelopeValidationError(
                f"advisory_only must be exact bool True, got {_safe_repr(self.advisory_only)}"
            )
        if type(self.live_hardware_writes) is not int or self.live_hardware_writes != 0:
            raise EnvelopeValidationError(
                f"live_hardware_writes must be exact int 0, "
                f"got {_safe_repr(self.live_hardware_writes)}"
            )

        envelope_id = _validate_identifier(self.envelope_id, "envelope_id")

        cooling_ceiling_w: float | None = None
        if self.cooling_ceiling_w is not None:
            cooling_ceiling_w = _validate_positive_finite_float(
                self.cooling_ceiling_w, "cooling_ceiling_w"
            )

        if type(self.cpu_profiles) is not tuple:
            raise EnvelopeValidationError(
                f"cpu_profiles must be an immutable tuple, got {type(self.cpu_profiles).__name__}"
            )
        if type(self.gpu_profiles) is not tuple:
            raise EnvelopeValidationError(
                f"gpu_profiles must be an immutable tuple, got {type(self.gpu_profiles).__name__}"
            )

        if not self.cpu_profiles and not self.gpu_profiles:
            raise EnvelopeValidationError(
                "HardwareCapabilityEnvelope must contain at least one CPU or GPU profile"
            )

        seen_ids: set[str] = set()
        for idx, cpu in enumerate(self.cpu_profiles):
            if type(cpu) is not CpuRaplProfile:
                raise EnvelopeValidationError(
                    f"cpu_profiles[{idx}] must be CpuRaplProfile, got {type(cpu).__name__}"
                )
            if cpu.sku_id in seen_ids:
                raise EnvelopeValidationError(f"Duplicate profile/device sku_id: {cpu.sku_id!r}")
            seen_ids.add(cpu.sku_id)

        for idx, gpu in enumerate(self.gpu_profiles):
            if type(gpu) is not GpuThermalPowerProfile:
                raise EnvelopeValidationError(
                    f"gpu_profiles[{idx}] must be GpuThermalPowerProfile, got {type(gpu).__name__}"
                )
            if gpu.sku_id in seen_ids:
                raise EnvelopeValidationError(f"Duplicate profile/device sku_id: {gpu.sku_id!r}")
            seen_ids.add(gpu.sku_id)

        # Ensure aggregate power totals remain finite for deterministic grid export.
        for label, total in (
            ("total_rated_cpu_tdp_w", sum(p.rated_tdp_w for p in self.cpu_profiles)),
            ("total_firmware_pl2_w", sum(p.firmware_default_pl2_w for p in self.cpu_profiles)),
            (
                "total_recommended_safe_pl1_w",
                sum(p.recommended_safe_pl1_w for p in self.cpu_profiles),
            ),
            (
                "total_recommended_safe_pl2_w",
                sum(p.recommended_safe_pl2_w for p in self.cpu_profiles),
            ),
            (
                "total_cpu_cooler_dissipation_w",
                sum(p.cooler_dissipation_w for p in self.cpu_profiles),
            ),
            ("total_gpu_tdp_w", sum(p.tdp_w for p in self.gpu_profiles)),
            ("total_gpu_idle_w", sum(p.idle_power_w for p in self.gpu_profiles)),
        ):
            _ensure_finite_derived(float(total), label)
        _ensure_finite_derived(
            float(
                sum(p.recommended_safe_pl2_w for p in self.cpu_profiles)
                + sum(p.tdp_w for p in self.gpu_profiles)
            ),
            "total_recommended_thermal_envelope_w",
        )

        object.__setattr__(self, "envelope_id", envelope_id)
        object.__setattr__(self, "cooling_ceiling_w", cooling_ceiling_w)

    def _canonical_fingerprint_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "envelope_id": self.envelope_id,
            "advisory_only": self.advisory_only,
            "live_hardware_writes": self.live_hardware_writes,
            "cooling_ceiling_w": self.cooling_ceiling_w,
            "cpu_profiles": [
                p.to_dict() for p in sorted(self.cpu_profiles, key=lambda item: item.sku_id)
            ],
            "gpu_profiles": [
                p.to_dict() for p in sorted(self.gpu_profiles, key=lambda item: item.sku_id)
            ],
        }

    def fingerprint_sha256(self) -> str:
        """Compute deterministic lowercase 64-hex SHA-256 over canonical envelope JSON."""
        return hashlib.sha256(
            canonical_envelope_json_bytes(self._canonical_fingerprint_payload())
        ).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this envelope to a fresh plain-JSON dictionary."""
        return {
            "schema_version": self.schema_version,
            "envelope_id": self.envelope_id,
            "advisory_only": self.advisory_only,
            "live_hardware_writes": self.live_hardware_writes,
            "cooling_ceiling_w": self.cooling_ceiling_w,
            "cpu_profiles": [p.to_dict() for p in self.cpu_profiles],
            "gpu_profiles": [p.to_dict() for p in self.gpu_profiles],
            "fingerprint_sha256": self.fingerprint_sha256(),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize this envelope to strict RFC 8259 JSON."""
        return dumps_strict_envelope_json(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HardwareCapabilityEnvelope:
        """Strictly validate and reconstruct an envelope from a plain mapping."""
        validated = _validate_mapping_keys(
            data,
            label="HardwareCapabilityEnvelope",
            required_keys=_ENVELOPE_REQUIRED_KEYS,
            allowed_keys=_ENVELOPE_ALLOWED_KEYS,
        )

        raw_cpus = validated["cpu_profiles"]
        if type(raw_cpus) is not list:
            raise EnvelopeValidationError(
                f"cpu_profiles must be a JSON array, got {type(raw_cpus).__name__}"
            )
        raw_gpus = validated["gpu_profiles"]
        if type(raw_gpus) is not list:
            raise EnvelopeValidationError(
                f"gpu_profiles must be a JSON array, got {type(raw_gpus).__name__}"
            )

        cpu_profiles = tuple(CpuRaplProfile.from_dict(item) for item in raw_cpus)
        gpu_profiles = tuple(GpuThermalPowerProfile.from_dict(item) for item in raw_gpus)

        envelope = cls(
            cpu_profiles=cpu_profiles,
            gpu_profiles=gpu_profiles,
            cooling_ceiling_w=validated.get("cooling_ceiling_w"),
            envelope_id=validated.get("envelope_id", "boylenet-atlas-reference-envelope"),
            schema_version=validated["schema_version"],
            advisory_only=validated["advisory_only"],
            live_hardware_writes=validated["live_hardware_writes"],
        )

        if "fingerprint_sha256" in validated:
            supplied_fp = validated["fingerprint_sha256"]
            if type(supplied_fp) is not str or not _SHA256_HEX_RE.fullmatch(supplied_fp):
                raise EnvelopeValidationError(
                    f"fingerprint_sha256 must be a 64-char lowercase hex SHA-256, "
                    f"got {_safe_repr(supplied_fp)}"
                )
            computed_fp = envelope.fingerprint_sha256()
            if supplied_fp != computed_fp:
                raise EnvelopeValidationError(
                    f"fingerprint_sha256 mismatch (stored={supplied_fp!r}, "
                    f"computed={computed_fp!r})"
                )

        return envelope

    @classmethod
    def from_json(cls, raw: str | bytes) -> HardwareCapabilityEnvelope:
        """Parse strict RFC 8259 JSON and reconstruct a validated envelope."""
        parsed = parse_strict_envelope_json(raw)
        return cls.from_dict(parsed)

    def export_for_grid_simulation(self) -> dict[str, Any]:
        """Emit a portable plain-JSON dict consumable by ``grid`` without importing ``grid``."""
        total_rated_cpu_tdp_w = float(sum(p.rated_tdp_w for p in self.cpu_profiles))
        total_firmware_pl2_w = float(sum(p.firmware_default_pl2_w for p in self.cpu_profiles))
        total_safe_pl1_w = float(sum(p.recommended_safe_pl1_w for p in self.cpu_profiles))
        total_safe_pl2_w = float(sum(p.recommended_safe_pl2_w for p in self.cpu_profiles))
        total_cpu_cooler_w = float(sum(p.cooler_dissipation_w for p in self.cpu_profiles))
        total_gpu_tdp_w = float(sum(p.tdp_w for p in self.gpu_profiles))
        total_gpu_idle_w = float(sum(p.idle_power_w for p in self.gpu_profiles))
        total_gpu_vram_usable_mib = int(sum(p.vram_usable_mib for p in self.gpu_profiles))
        total_recommended_thermal_w = total_safe_pl2_w + total_gpu_tdp_w

        ceiling_exceeded: bool | None = (
            None
            if self.cooling_ceiling_w is None
            else (total_recommended_thermal_w > self.cooling_ceiling_w)
        )

        hazards: list[dict[str, Any]] = []
        for cpu in self.cpu_profiles:
            if cpu.firmware_pl2_exceeds_cooler:
                hazards.append(
                    {
                        "code": "CPU_FIRMWARE_PL2_EXCEEDS_COOLER",
                        "device_kind": "cpu",
                        "sku_id": cpu.sku_id,
                        "firmware_default_pl2_w": cpu.firmware_default_pl2_w,
                        "cooler_dissipation_w": cpu.cooler_dissipation_w,
                        "recommended_safe_pl2_w": cpu.recommended_safe_pl2_w,
                        "recommended_cap_reduction_w": cpu.recommended_cap_reduction_w,
                    }
                )
            if cpu.firmware_pl1_exceeds_tdp:
                hazards.append(
                    {
                        "code": "CPU_FIRMWARE_PL1_EXCEEDS_TDP",
                        "device_kind": "cpu",
                        "sku_id": cpu.sku_id,
                        "firmware_default_pl1_w": cpu.firmware_default_pl1_w,
                        "rated_tdp_w": cpu.rated_tdp_w,
                    }
                )
        for gpu in self.gpu_profiles:
            if gpu.unmanaged_vbios_thermal_hazard:
                hazards.append(
                    {
                        "code": "GPU_UNMANAGED_VBIOS_THERMAL_HAZARD",
                        "device_kind": "gpu",
                        "sku_id": gpu.sku_id,
                        "max_safe_temp_c": gpu.max_safe_temp_c,
                        "requires_persistence_daemon": gpu.requires_persistence_daemon,
                    }
                )
            if gpu.requires_persistence_daemon:
                hazards.append(
                    {
                        "code": "GPU_REQUIRES_PERSISTENCE_DAEMON",
                        "device_kind": "gpu",
                        "sku_id": gpu.sku_id,
                        "idle_pstate": gpu.idle_pstate,
                        "idle_power_w": gpu.idle_power_w,
                    }
                )
        if ceiling_exceeded is True and self.cooling_ceiling_w is not None:
            hazards.append(
                {
                    "code": "AGGREGATE_RECOMMENDED_LOAD_EXCEEDS_COOLING_CEILING",
                    "device_kind": "envelope",
                    "sku_id": self.envelope_id,
                    "total_recommended_thermal_envelope_w": total_recommended_thermal_w,
                    "cooling_ceiling_w": self.cooling_ceiling_w,
                }
            )

        return {
            "schema_version": GRID_EXPORT_SCHEMA_VERSION,
            "source_schema_version": self.schema_version,
            "source_envelope_id": self.envelope_id,
            "source_fingerprint_sha256": self.fingerprint_sha256(),
            "advisory_only": True,
            "live_hardware_writes": 0,
            "cooling_ceiling_w": self.cooling_ceiling_w,
            "aggregate_limits": {
                "cpu_profile_count": len(self.cpu_profiles),
                "gpu_profile_count": len(self.gpu_profiles),
                "total_rated_cpu_tdp_w": total_rated_cpu_tdp_w,
                "total_firmware_pl2_w": total_firmware_pl2_w,
                "total_recommended_safe_pl1_w": total_safe_pl1_w,
                "total_recommended_safe_pl2_w": total_safe_pl2_w,
                "total_cpu_cooler_dissipation_w": total_cpu_cooler_w,
                "total_gpu_tdp_w": total_gpu_tdp_w,
                "total_gpu_idle_w": total_gpu_idle_w,
                "total_gpu_vram_usable_mib": total_gpu_vram_usable_mib,
                "total_recommended_thermal_envelope_w": total_recommended_thermal_w,
                "cooling_ceiling_exceeded_by_recommended": ceiling_exceeded,
            },
            "cpu_nodes": [
                {
                    "sku_id": cpu.sku_id,
                    "rated_tdp_w": cpu.rated_tdp_w,
                    "firmware_default_pl1_w": cpu.firmware_default_pl1_w,
                    "firmware_default_pl2_w": cpu.firmware_default_pl2_w,
                    "recommended_safe_pl1_w": cpu.recommended_safe_pl1_w,
                    "recommended_safe_pl2_w": cpu.recommended_safe_pl2_w,
                    "cooler_dissipation_w": cpu.cooler_dissipation_w,
                    "idle_wall_w": cpu.idle_wall_w,
                    "psu_efficiency": cpu.psu_efficiency,
                    "tj_max_c": cpu.tj_max_c,
                    "safe_steady_temp_c": cpu.safe_steady_temp_c,
                    "thermal_headroom_c": cpu.thermal_headroom_c,
                    "firmware_pl2_exceeds_cooler": cpu.firmware_pl2_exceeds_cooler,
                    "firmware_pl1_exceeds_tdp": cpu.firmware_pl1_exceeds_tdp,
                    "burst_overshoot_ratio": cpu.burst_overshoot_ratio,
                    "recommended_cap_reduction_w": cpu.recommended_cap_reduction_w,
                    "estimated_safe_pl1_wall_w": cpu.estimated_safe_pl1_wall_w,
                    "estimated_safe_pl2_wall_w": cpu.estimated_safe_pl2_wall_w,
                    "estimated_firmware_pl2_wall_w": cpu.estimated_firmware_pl2_wall_w,
                }
                for cpu in self.cpu_profiles
            ],
            "gpu_devices": [
                {
                    "sku_id": gpu.sku_id,
                    "architecture": gpu.architecture,
                    "tdp_w": gpu.tdp_w,
                    "idle_pstate": gpu.idle_pstate,
                    "idle_power_w": gpu.idle_power_w,
                    "active_power_delta_w": gpu.active_power_delta_w,
                    "vram_total_mib": gpu.vram_total_mib,
                    "vram_usable_mib": gpu.vram_usable_mib,
                    "reserved_vram_mib": gpu.reserved_vram_mib,
                    "unmanaged_vbios_thermal_hazard": gpu.unmanaged_vbios_thermal_hazard,
                    "requires_persistence_daemon": gpu.requires_persistence_daemon,
                    "max_safe_temp_c": gpu.max_safe_temp_c,
                }
                for gpu in self.gpu_profiles
            ],
            "hazards": hazards,
        }


def validate_envelope_dict(data: Any) -> EnvelopeValidationReport:
    """Validate an already-parsed thermal-power capability envelope object."""
    try:
        envelope = HardwareCapabilityEnvelope.from_dict(data)
    except EnvelopeValidationError as exc:
        schema_ver = (
            data.get("schema_version")
            if isinstance(data, Mapping) and type(data.get("schema_version")) is str
            else None
        )
        return EnvelopeValidationReport(
            valid=False,
            schema_version=schema_ver,
            fingerprint_sha256=None,
            errors=(str(exc),),
        )
    return EnvelopeValidationReport(
        valid=True,
        schema_version=envelope.schema_version,
        fingerprint_sha256=envelope.fingerprint_sha256(),
        errors=(),
    )


def validate_envelope_json(raw: str | bytes) -> EnvelopeValidationReport:
    """Parse strict RFC 8259 JSON and validate a thermal-power capability envelope."""
    try:
        parsed = parse_strict_envelope_json(raw)
    except EnvelopeJsonError as exc:
        return EnvelopeValidationReport(
            valid=False,
            schema_version=None,
            fingerprint_sha256=None,
            errors=(f"rfc8259: {exc}",),
        )
    return validate_envelope_dict(parsed)


# ---------------------------------------------------------------------------
# Sanitized Reference Catalog (100% public commercial SKU datasheets)
# ---------------------------------------------------------------------------

REFERENCE_CPU_PROFILES: Final[tuple[CpuRaplProfile, ...]] = (
    CpuRaplProfile(
        sku_id="intel-core-ultra-5-235t-sff-35w",
        rated_tdp_w=35.0,
        firmware_default_pl1_w=35.0,
        firmware_default_pl2_w=114.0,
        recommended_safe_pl1_w=35.0,
        recommended_safe_pl2_w=55.0,
        cooler_dissipation_w=55.0,
        idle_wall_w=18.0,
        psu_efficiency=0.88,
        tj_max_c=105.0,
        safe_steady_temp_c=80.0,
    ),
    CpuRaplProfile(
        sku_id="intel-core-i7-13700-micro-65w",
        rated_tdp_w=65.0,
        firmware_default_pl1_w=85.0,
        firmware_default_pl2_w=219.0,
        recommended_safe_pl1_w=55.0,
        recommended_safe_pl2_w=75.0,
        cooler_dissipation_w=75.0,
        idle_wall_w=22.0,
        psu_efficiency=0.87,
        tj_max_c=100.0,
        safe_steady_temp_c=80.0,
    ),
    CpuRaplProfile(
        sku_id="intel-core-i7-12700-micro-65w",
        rated_tdp_w=65.0,
        firmware_default_pl1_w=65.0,
        firmware_default_pl2_w=180.0,
        recommended_safe_pl1_w=55.0,
        recommended_safe_pl2_w=75.0,
        cooler_dissipation_w=75.0,
        idle_wall_w=24.0,
        psu_efficiency=0.87,
        tj_max_c=100.0,
        safe_steady_temp_c=80.0,
    ),
)

REFERENCE_GPU_PROFILES: Final[tuple[GpuThermalPowerProfile, ...]] = (
    GpuThermalPowerProfile(
        sku_id="nvidia-tesla-t4-16g-sm75",
        architecture="Turing sm_75",
        tdp_w=70.0,
        idle_pstate="P8",
        idle_power_w=10.0,
        vram_total_mib=16384,
        vram_usable_mib=15109,
        unmanaged_vbios_thermal_hazard=True,
        requires_persistence_daemon=True,
        max_safe_temp_c=82.0,
    ),
)

_CPU_CATALOG_BY_ID: Final[dict[str, CpuRaplProfile]] = {
    profile.sku_id: profile for profile in REFERENCE_CPU_PROFILES
}
_GPU_CATALOG_BY_ID: Final[dict[str, GpuThermalPowerProfile]] = {
    profile.sku_id: profile for profile in REFERENCE_GPU_PROFILES
}


def get_reference_cpu_profile(sku_id: str) -> CpuRaplProfile:
    """Return a sanitized commercial reference ``CpuRaplProfile`` by ``sku_id``."""
    return _CPU_CATALOG_BY_ID[sku_id]


def get_reference_gpu_profile(sku_id: str) -> GpuThermalPowerProfile:
    """Return a sanitized commercial reference ``GpuThermalPowerProfile`` by ``sku_id``."""
    return _GPU_CATALOG_BY_ID[sku_id]


def list_reference_sku_ids() -> dict[str, tuple[str, ...]]:
    """Return immutable tuples of all built-in sanitized reference SKU identifiers."""
    return {
        "cpu": tuple(profile.sku_id for profile in REFERENCE_CPU_PROFILES),
        "gpu": tuple(profile.sku_id for profile in REFERENCE_GPU_PROFILES),
    }


def get_reference_envelope(
    *,
    cooling_ceiling_w: float | None = None,
    envelope_id: str = "boylenet-atlas-reference-catalog-v1",
) -> HardwareCapabilityEnvelope:
    """Build the sanitized reference ``HardwareCapabilityEnvelope`` from public SKU specs."""
    return HardwareCapabilityEnvelope(
        cpu_profiles=REFERENCE_CPU_PROFILES,
        gpu_profiles=REFERENCE_GPU_PROFILES,
        cooling_ceiling_w=cooling_ceiling_w,
        envelope_id=envelope_id,
    )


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
    "canonical_envelope_json_bytes",
    "dumps_strict_envelope_json",
    "get_reference_cpu_profile",
    "get_reference_envelope",
    "get_reference_gpu_profile",
    "list_reference_sku_ids",
    "parse_strict_envelope_json",
    "validate_envelope_dict",
    "validate_envelope_json",
]
