# Boylenet Atlas (v0.1 Prototype)

Portable, strictly validated hardware capability, topology reconciliation, and OPSEC-sanitized manifest tooling implementing `atlas.v1` (`schemas/atlas_node_v1.schema.json`).

## Scope (v0.1)

- **Strict validation (`atlas/schema.py`)**: RFC 8259 JSON parsing (`allow_nan=False`, duplicate-key rejection), Draft 2020-12 schema validation against the bundled `atlas_node_v1.schema.json`, strict UTC RFC 3339 `date-time` checking, cross-field semantic checks (NUMA matrix shape, `device_ref` resolution, RoCEv2 GID usability), and canonical 5-tier SHA-256 fingerprinting (`hardware_fp`, `firmware_fp`, `software_fp`, `topology_fp`, `roofline_fp`, plus `cluster_topology_fp`).
- **Modular read-only probes (`atlas/probes/`)**:
  - `cpu_numa.py`: Parsers for `/proc/cpuinfo`, `lscpu -J`, Linux sysfs CPU cache/topology, and NUMA nodes; detects hybrid P/E core asymmetry, sparse or cross-socket `core_id` reuse, legacy `CPUID 0x4` APIC-stride cache-sharing discrepancies (Xbyak under-reporting), virtualization/EVC ISA masking, and vPMU availability (`COULD_NOT_LOOK` when blocked by `perf_event_paranoid`).
  - `accelerators.py`: Pure offline parsers for NVIDIA `nvidia-smi` CSV (SM compute capability, binary `MiB`/`GiB`, opt-in shared memory, P8 idle / thermal throttle gate), Vulkan `vulkaninfo --summary` + memory properties (excludes software rasterizers such as `llvmpipe`, flags single-allocation heap limits vs total UMA `GiB`, detects single-heap write-combining traps), and Intel NPU/OpenVINO metadata (compiler version, loader-path mismatch, known errata flags including `openvino#40411` and `MatMulInteger int32->f16`). Returns graceful `UNAVAILABLE` / `COULD_NOT_LOOK` with Rule 7 positive controls when hardware or binaries are absent.
  - `fabric_links.py`: Pure parsers for `rdma link show`, `ibv_devinfo -v` (RoCEv2 GID v1/v2 classification stripping raw GID/IP bytes), `RLIMIT_MEMLOCK`, USB-C `xhci_dbc` (tying hardware CRC32C to CPU `sse4_2`), `ip -j link` (dropping MAC addresses), and pairwise inter-node capability links with anonymous IDs (`node_a`, `node_b`, ...).
  - `sanitizer.py`: Mandatory Rule 116 OPSEC sanitizer and leak scanner stripping/hashing private IPv4/IPv6 addresses, partial LAN octets, internal hostnames, MACs, GPU UUIDs, serial numbers, local user paths, credentials, and non-noreply emails before emitting `PUBLIC_SANITIZED` manifests.
- **Drift diff & NFD export**: `atlas diff` classifies capability, masking, ABI/loader, topology, thermal, errata, and >5% roofline changes. `atlas export-nfd` emits a read-only Kubernetes NFD label and DRA `ResourceSlice` preview.
- **Thermal-power capability envelopes (`atlas/thermal_power_envelope.py`)**: Pure-stdlib, advisory-only (`advisory_only=True`, `live_hardware_writes=0`), frozen-dataclass RAPL CPU and GPU thermal-power profiles (`CpuRaplProfile`, `GpuThermalPowerProfile`, `HardwareCapabilityEnvelope`, schema `boylenet.atlas.thermal_power_envelope.v1`) with fail-closed invariant validation, anti-forgery checks across `dataclasses.replace()` and strict RFC 8259 JSON, deterministic SHA-256 fingerprinting, a sanitized commercial reference SKU catalog, and portable `export_for_grid_simulation()` output with zero coupling to sibling repositories.

## Non-Goals (v0.1)

- Read-only observation only: no GPU kernel execution, no sysctl/BIOS/MTU/memlock mutation, and no remote SSH transport.
- Active Tier 2 roofline sweeps (STREAM/GEMM/PCIe/RDMA payload ladders) are deferred beyond this v0.1 prototype.

## Quickstart

```bash
# Install editable with dev tools
python3 -m pip install -e ".[dev]"

# Read-only sanitized local Tier 0 probe
atlas probe --local --sanitize --out local_node.json

# Validate strict RFC 8259 + Draft 2020-12 + semantics + OPSEC
atlas validate examples/sample_heterogeneous_cluster.json --json

# Diff two manifests (node or cluster)
atlas diff baseline.json candidate.json --json

# Export Kubernetes NFD labels & DRA preview
atlas export-nfd examples/sample_heterogeneous_cluster.json --out nfd_preview.json

# Emit, validate, and export sanitized thermal-power capability envelopes
atlas envelope catalog --out reference_envelope.json
atlas envelope validate reference_envelope.json --json
atlas envelope export-grid --file reference_envelope.json --cooling-ceiling-w 300 --out grid_export.json
```

## Development Checks

```bash
ruff check
mypy --strict atlas
pytest -v
```

## Author & License

- Author: Matthew Boyle `<132790785+mcboyle@users.noreply.github.com>`
- License: Apache-2.0
