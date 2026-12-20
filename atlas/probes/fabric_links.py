"""Pure-parser fabric probes for RDMA/RoCEv2, USB-C xhci_dbc, Ethernet, and pairwise links."""

from __future__ import annotations

import os
import re
import resource
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from atlas.probes.sanitizer import hash_identifier
from atlas.schema import parse_strict_json

_PCI_SPEED_GEN: Final[dict[float, int]] = {
    2.5: 1,
    5.0: 2,
    8.0: 3,
    16.0: 4,
    32.0: 5,
    64.0: 6,
    128.0: 7,
}
_VALID_PCI_WIDTHS: Final[tuple[int, ...]] = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True, slots=True)
class RdmaLinkEntry:
    """Single parsed `rdma link show` row."""

    hca_name: str
    port: int
    state: str
    physical_state: str
    netdev: str | None


@dataclass(frozen=True, slots=True)
class IbvHcaInfo:
    """Sanitized parsed `ibv_devinfo -v` record (raw GIDs/IPs stripped)."""

    hca_name: str
    transport: str
    link_layer: str
    active_mtu_bytes: int | None
    gid_table: tuple[dict[str, Any], ...]
    selected_gid_index: int | None


@dataclass(frozen=True, slots=True)
class UsbcDbcInfo:
    """USB-C xhci_dbc capability summary."""

    kernel_module: str
    superframe_protocol_version: str
    mtu_bytes: int
    link_speed_gbps: float
    crc32c_hw_sse42: bool
    tso_enabled: bool
    xdp_devmap_hash: bool
    bfd_liveness_capable: bool


def parse_rlimit_memlock(
    soft_bytes: int | None,
    hard_bytes: int | None,
    *,
    ibv_reg_mr_probe_ok: bool | None = None,
) -> dict[str, Any]:
    """Convert Linux RLIMIT_MEMLOCK values (bytes or RLIM_INFINITY) into schema format."""
    inf = resource.RLIM_INFINITY
    soft_inf = soft_bytes is not None and (soft_bytes < 0 or soft_bytes == inf)
    hard_inf = hard_bytes is not None and (hard_bytes < 0 or hard_bytes == inf)
    unlimited = soft_inf and hard_inf
    return {
        "soft_mib": None
        if (soft_bytes is None or soft_inf)
        else max(0, soft_bytes // (1024 * 1024)),
        "hard_mib": None
        if (hard_bytes is None or hard_inf)
        else max(0, hard_bytes // (1024 * 1024)),
        "unlimited": unlimited,
        "ibv_reg_mr_probe_ok": ibv_reg_mr_probe_ok,
    }


def read_local_rlimit_memlock() -> dict[str, Any]:
    """Read current process RLIMIT_MEMLOCK (read-only)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return parse_rlimit_memlock(soft, hard, ibv_reg_mr_probe_ok=None)


def parse_rdma_link(text: str) -> list[RdmaLinkEntry]:
    """Parse `rdma link show` output lines."""
    entries: list[RdmaLinkEntry] = []
    line_re = re.compile(
        r"link\s+(?P<hca>\S+?)/(?P<port>\d+)\s+state\s+(?P<state>\S+)"
        r"\s+physical_state\s+(?P<pstate>\S+)(?:\s+netdev\s+(?P<netdev>\S+))?"
    )
    for line in text.splitlines():
        match = line_re.search(line.strip())
        if not match:
            continue
        entries.append(
            RdmaLinkEntry(
                hca_name=match.group("hca"),
                port=int(match.group("port")),
                state=match.group("state"),
                physical_state=match.group("pstate"),
                netdev=match.group("netdev"),
            )
        )
    return entries


def _classify_gid_addr_family(raw_gid: str) -> str:
    lower = raw_gid.strip().lower()
    if not lower or lower in {"0000:0000:0000:0000:0000:0000:0000:0000", "::"}:
        return "UNKNOWN"
    if "0000:0000:0000:0000:0000:ffff:" in lower or "::ffff:" in lower:
        return "IPV4_MAPPED"
    if lower.startswith("fe80:"):
        return "IPV6_LINK_LOCAL"
    return "IPV6_GLOBAL"


def _parse_ibv_mtu(raw: str) -> int | None:
    match = re.search(r"(\d+)", raw)
    if not match:
        return None
    val = int(match.group(1))
    return max(576, min(65535, val))


def parse_ibv_devinfo(text: str) -> list[IbvHcaInfo]:
    """Parse `ibv_devinfo -v` output, stripping all raw GID/IP bytes."""
    blocks = re.split(r"(?m)^(?=hca_id:\s*)", text.strip())
    results: list[IbvHcaInfo] = []
    gid_re = re.compile(
        r"GID\[\s*(\d+)\]\s*=\s*([0-9a-fA-F:.]+)(?:,\s*(.*))?",
        re.IGNORECASE,
    )
    for block in blocks:
        hca_m = re.search(r"hca_id:\s*(\S+)", block)
        if not hca_m:
            continue
        hca_name = hca_m.group(1)
        trans_m = re.search(r"transport:\s*([^\n]+)", block)
        layer_m = re.search(r"link_layer:\s*(\S+)", block)
        mtu_m = re.search(r"active_mtu:\s*(\d+)", block)

        gid_entries: list[dict[str, Any]] = []
        for gm in gid_re.finditer(block):
            idx = int(gm.group(1))
            raw_gid = gm.group(2)
            meta = (gm.group(3) or "").lower()
            if "roce v2" in meta or "rocev2" in meta:
                roce_ver = "ROCE_V2"
            elif "roce v1" in meta or "ib/roce v1" in meta or re.search(r"\bib\b", meta):
                roce_ver = "IB_ROCE_V1"
            else:
                roce_ver = "UNKNOWN"
            addr_fam = _classify_gid_addr_family(raw_gid)
            if addr_fam == "UNKNOWN":
                continue
            usable = roce_ver == "ROCE_V2" and addr_fam in {
                "IPV4_MAPPED",
                "IPV6_LINK_LOCAL",
                "IPV6_GLOBAL",
            }
            gid_entries.append(
                {
                    "gid_index": idx,
                    "roce_version": roce_ver,
                    "addr_family": addr_fam,
                    "usable_for_rocev2": usable,
                }
            )

        # Prefer IPv4-mapped RoCEv2 GID (never silently hardcode index 0 / RoCEv1).
        selected_gid: int | None = None
        for entry in gid_entries:
            if entry["usable_for_rocev2"] and entry["addr_family"] == "IPV4_MAPPED":
                selected_gid = int(entry["gid_index"])
                break
        if selected_gid is None:
            for entry in gid_entries:
                if entry["usable_for_rocev2"]:
                    selected_gid = int(entry["gid_index"])
                    break

        results.append(
            IbvHcaInfo(
                hca_name=hca_name,
                transport=trans_m.group(1).strip() if trans_m else "UNKNOWN",
                link_layer=layer_m.group(1).strip() if layer_m else "UNKNOWN",
                active_mtu_bytes=_parse_ibv_mtu(mtu_m.group(1)) if mtu_m else None,
                gid_table=tuple(gid_entries),
                selected_gid_index=selected_gid,
            )
        )
    return results


def parse_xhci_dbc(
    text: str,
    *,
    cpu_advertised_features: Sequence[str] = (),
) -> UsbcDbcInfo | None:
    """Detect USB-C `xhci_dbc` link metadata and tie SSE4.2 CRC32C to CPU flags."""
    if "xhci_dbc" not in text.lower():
        return None
    ver_m = re.search(
        r"(?:superframe(?:_protocol_version)?|protocol)\s*[:=]\s*(v?\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    mtu_m = re.search(r"mtu(?:_bytes)?\s*[:=]\s*(\d+)", text, re.IGNORECASE)
    spd_m = re.search(
        r"(?:speed(?:_gbps)?|link_speed)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE
    )
    tso = bool(re.search(r"tso(?:_enabled)?\s*[:=]\s*(?:on|true|1|enabled)", text, re.IGNORECASE))
    xdp = bool(
        re.search(
            r"(?:xdp_devmap_hash|devmap_hash)\s*[:=]\s*(?:on|true|1|enabled)", text, re.IGNORECASE
        )
    )
    bfd = bool(
        re.search(
            r"bfd(?:_liveness(?:_capable)?)?\s*[:=]\s*(?:on|true|1|enabled)", text, re.IGNORECASE
        )
    )

    crc_cpu = "sse4_2" in {f.lower() for f in cpu_advertised_features}
    mtu_val = int(mtu_m.group(1)) if mtu_m else 16384
    speed_val = float(spd_m.group(1)) if spd_m else 10.0
    return UsbcDbcInfo(
        kernel_module="xhci_dbc",
        superframe_protocol_version=ver_m.group(1) if ver_m else "v5",
        mtu_bytes=max(576, min(65535, mtu_val)),
        link_speed_gbps=max(0.1, speed_val),
        crc32c_hw_sse42=crc_cpu,
        tso_enabled=tso,
        xdp_devmap_hash=xdp,
        bfd_liveness_capable=bfd,
    )


def parse_ip_link_json(raw_json: str | bytes) -> list[dict[str, Any]]:
    """Parse `ip -j link show` retaining only sanitized link/MTU/type fields (no MACs)."""
    parsed = parse_strict_json(raw_json)
    if not isinstance(parsed, list):
        return []
    out: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            continue
        ifname = str(item.get("ifname", ""))
        if not ifname or ifname == "lo":
            continue
        mtu = item.get("mtu")
        mtu_int = int(mtu) if isinstance(mtu, int) and 576 <= mtu <= 65535 else 1500
        out.append(
            {
                "ifname": ifname,
                "mtu_bytes": mtu_int,
                "operstate": str(item.get("operstate", "UNKNOWN")),
                "link_type": str(item.get("link_type", "unknown")),
            }
        )
    return out


def _parse_pci_link_gen(raw: str | None) -> int:
    if not raw:
        return 1
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*GT/s", raw)
    if not match:
        return 1
    speed = float(match.group(1))
    return _PCI_SPEED_GEN.get(speed, 1)


def _normalize_pci_width(raw: str | None) -> int:
    if not raw or not raw.strip().isdigit():
        return 1
    val = int(raw.strip())
    if val in _VALID_PCI_WIDTHS:
        return val
    return min(_VALID_PCI_WIDTHS, key=lambda w: abs(w - val))


def _read_text_opt(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _classify_pci_class(cls_hex: str) -> str:
    low = cls_hex.lower()
    if low.startswith(("0x0200", "0x0280")):
        return "ETH_NIC"
    if low.startswith("0x0207"):
        return "RDMA_NIC"
    if low.startswith("0x0c03"):
        return "USB_HOST_CTRL"
    if low.startswith("0x0108"):
        return "NVME"
    if low.startswith("0x03"):
        return "DISCRETE_GPU"
    if low.startswith("0x12"):
        return "NPU"
    if low.startswith("0x0604"):
        return "SWITCH_BRIDGE"
    return "OTHER"


def build_rdma_nic_manifest(
    *,
    nic_id: str,
    device_ref: str,
    l2_segment: str,
    link_speed_gbps: float,
    mtu_bytes: int,
    hca_info: IbvHcaInfo,
    rlimit_memlock: dict[str, Any],
    pfc_enabled: bool | None = None,
    ecn_enabled: bool | None = None,
    dscp_trust: bool | None = None,
    netdevs_seen: int = 1,
) -> dict[str, Any]:
    """Assemble a schema-valid RoCEv2 RDMA network interface entry."""
    return {
        "nic_id": nic_id,
        "device_ref": device_ref,
        "transport_class": "ROCEV2_RDMA",
        "l2_segment": l2_segment,
        "link_speed_gbps": max(0.1, link_speed_gbps),
        "mtu_bytes": max(576, min(65535, mtu_bytes)),
        "xdp_native_supported": None,
        "mptcp_eligible": False,
        "rlimit_memlock": rlimit_memlock,
        "rdma": {
            "hca_class": hca_info.hca_name[:64],
            "selected_gid_index": hca_info.selected_gid_index,
            "gid_table": list(hca_info.gid_table),
            "pfc_enabled": pfc_enabled,
            "ecn_enabled": ecn_enabled,
            "dscp_trust": dscp_trust,
        },
        "usbc_dbc": None,
        "probe_envelope": {
            "status": "FOUND",
            "count": 1,
            "error_reason": None,
            "poison_sentinel_checked": False,
            "positive_control": {
                "probe_name": "ibv_devinfo_and_netdev_control",
                "control_metric": "netdevs_seen",
                "observed_value": netdevs_seen,
                "passed": netdevs_seen >= 1,
                "note": (
                    f"Enumerated {len(hca_info.gid_table)} GID(s); selected RoCEv2 index="
                    f"{hca_info.selected_gid_index}."
                ),
            },
        },
    }


def _node_label_sequence(count: int) -> list[str]:
    labels: list[str] = []
    for idx in range(count):
        if idx < 26:
            labels.append(f"node_{chr(ord('a') + idx)}")
        else:
            labels.append(f"node_{idx}")
    return labels


def infer_pairwise_links(
    nodes: Sequence[Mapping[str, Any]],
    *,
    anonymize_node_ids: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build sanitized pairwise inter-node link capability entries (`node_a`, `node_b`, ...)."""
    anon_map: dict[str, str] = {}
    labels = _node_label_sequence(len(nodes))
    for node, label in zip(nodes, labels, strict=True):
        nid = str(node.get("node_id", label))
        anon_map[nid] = label if anonymize_node_ids else nid

    links: list[dict[str, Any]] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            node_a = nodes[i]
            node_b = nodes[j]
            nid_a = anon_map[str(node_a.get("node_id", labels[i]))]
            nid_b = anon_map[str(node_b.get("node_id", labels[j]))]
            nics_a = list(node_a.get("network_interfaces") or [])
            nics_b = list(node_b.get("network_interfaces") or [])
            for nic_a in nics_a:
                for nic_b in nics_b:
                    t_a = str(nic_a.get("transport_class", "ETHERNET"))
                    t_b = str(nic_b.get("transport_class", "ETHERNET"))
                    mtu_a = int(nic_a.get("mtu_bytes", 1500))
                    mtu_b = int(nic_b.get("mtu_bytes", 1500))
                    eff_mtu = min(mtu_a, mtu_b)
                    mtu_match = mtu_a == mtu_b
                    l2_adj = nic_a.get("l2_segment") == nic_b.get("l2_segment")

                    mem_a = nic_a.get("rlimit_memlock") or {}
                    mem_b = nic_b.get("rlimit_memlock") or {}
                    memlock_ready = bool(
                        (mem_a.get("unlimited") or (mem_a.get("soft_mib") or 0) > 64)
                        and (mem_b.get("unlimited") or (mem_b.get("soft_mib") or 0) > 64)
                    )

                    if t_a == "USB_C_XHCI_DBC" or t_b == "USB_C_XHCI_DBC":
                        if t_a == t_b:
                            transport = "USB_C_XHCI_DBC"
                            status = "REACHABLE_OPTIMAL" if mtu_match else "DEGRADED_MTU_MISMATCH"
                            roce_ok: bool | None = None
                        else:
                            continue
                    elif t_a == "ROCEV2_RDMA" or t_b == "ROCEV2_RDMA":
                        rdma_a = nic_a.get("rdma") or {}
                        rdma_b = nic_b.get("rdma") or {}
                        gid_a_ok = any(
                            g.get("usable_for_rocev2") for g in (rdma_a.get("gid_table") or [])
                        )
                        gid_b_ok = any(
                            g.get("usable_for_rocev2") for g in (rdma_b.get("gid_table") or [])
                        )
                        roce_ok = gid_a_ok and gid_b_ok
                        transport = "ROCEV2_RDMA"
                        if not memlock_ready:
                            status = "BLOCKED_MEMLOCK"
                        elif not roce_ok:
                            status = "BLOCKED_GID_MISMATCH"
                        elif not mtu_match:
                            status = "DEGRADED_MTU_MISMATCH"
                        else:
                            status = "REACHABLE_OPTIMAL"
                    else:
                        transport = "TCP_ETHERNET"
                        roce_ok = False
                        status = "REACHABLE_TCP_ONLY" if mtu_match else "DEGRADED_MTU_MISMATCH"

                    link_slug = hash_identifier(
                        f"{nid_a}:{nic_a['nic_id']}:{nid_b}:{nic_b['nic_id']}:{transport}",
                        prefix="link",
                    )
                    probe_stat = (
                        "FOUND"
                        if status
                        in {"REACHABLE_OPTIMAL", "REACHABLE_TCP_ONLY", "DEGRADED_MTU_MISMATCH"}
                        else "FOUND_NONE"
                    )
                    links.append(
                        {
                            "link_id": link_slug,
                            "src_node_id": nid_a,
                            "src_nic_id": str(nic_a["nic_id"]),
                            "dst_node_id": nid_b,
                            "dst_nic_id": str(nic_b["nic_id"]),
                            "transport": transport,
                            "l2_adjacent": l2_adj,
                            "mtu_match": mtu_match,
                            "effective_mtu_bytes": eff_mtu,
                            "rocev2_gid_compatible": roce_ok,
                            "memlock_ready": memlock_ready,
                            "reachability_status": status,
                            "payload_ladder": [],
                            "probe_envelope": {
                                "status": probe_stat,
                                "count": 1 if probe_stat == "FOUND" else 0,
                                "error_reason": None,
                                "poison_sentinel_checked": False,
                                "positive_control": {
                                    "probe_name": "pairwise_capability_synthesis",
                                    "control_metric": "endpoint_nics_compared",
                                    "observed_value": 2,
                                    "passed": True,
                                    "note": (
                                        f"Compared {nid_a} vs {nid_b} ({transport}): "
                                        f"eff_mtu={eff_mtu}, memlock_ready={memlock_ready}, "
                                        f"status={status}."
                                    ),
                                },
                            },
                        }
                    )
    return links, anon_map


def _is_virtual_noise_ifname(name: str) -> bool:
    return name == "lo" or name.startswith(
        ("veth", "br-", "docker", "wg", "tailscale", "virbr", "tun", "tap", "cni", "flannel")
    )


_PCI_BDF_DIR_RE: Final[re.Pattern[str]] = re.compile(
    r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$"
)


def _resolve_pci_ancestor(dev_link: Path) -> Path | None:
    """Walk parent directories from a netdev `device` symlink to the nearest PCI BDF dir."""
    if not dev_link.is_symlink() and not dev_link.exists():
        return None
    resolved = dev_link.resolve(strict=False)
    for candidate in (resolved, *resolved.parents):
        if _PCI_BDF_DIR_RE.fullmatch(candidate.name):
            return candidate
        if candidate.name == "devices" and candidate.parent.name == "sys":
            break
    return None


def probe_local_fabric_passive(
    *,
    salt: str = "atlas-v1",
    sys_net_root: Path = Path("/sys/class/net"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read-only Tier 0 local PCIe NIC & network interface inventory (zero MACs/IPs)."""
    rlimit = read_local_rlimit_memlock()
    rdma_text = ""
    rdma_ok = False
    rdma_error: str | None = None
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    try:
        proc = subprocess.run(
            ["rdma", "link", "show"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
            env=env,
        )
        if proc.returncode == 0:
            rdma_text = proc.stdout
            rdma_ok = True
        else:
            rdma_error = f"rdma link show exited {proc.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        rdma_error = f"rdma link show failed: {type(exc).__name__}"
    rdma_links = parse_rdma_link(rdma_text) if rdma_ok else []
    rdma_by_netdev = {r.netdev: r for r in rdma_links if r.netdev}

    net_root = sys_net_root
    all_netdevs = sorted(p.name for p in net_root.iterdir()) if net_root.is_dir() else []
    netdevs_seen = len(all_netdevs)

    pcie_devices: list[dict[str, Any]] = []
    seen_bdfs: dict[str, str] = {}
    nics: list[dict[str, Any]] = []

    kept_ifnames = [n for n in all_netdevs if not _is_virtual_noise_ifname(n)]
    for ifname in kept_ifnames:
        if_dir = net_root / ifname
        if not if_dir.is_dir():
            continue
        dev_link = if_dir / "device"
        if not dev_link.is_symlink():
            continue
        nic_id = hash_identifier(ifname, prefix="nic", salt=salt)

        mtu_raw = _read_text_opt(if_dir / "mtu")
        mtu_bytes = int(mtu_raw) if mtu_raw and mtu_raw.isdigit() else 1500
        mtu_bytes = max(576, min(65535, mtu_bytes))

        speed_raw = _read_text_opt(if_dir / "speed")
        if speed_raw and speed_raw.lstrip("-").isdigit() and int(speed_raw) > 0:
            speed_gbps = max(0.01, round(int(speed_raw) / 1000.0, 3))
        else:
            speed_gbps = 1.0

        pci_dir = _resolve_pci_ancestor(dev_link)
        if pci_dir is None:
            # Retain non-PCI netdevs (e.g. VMBus hv_netvsc) with explicit COULD_NOT_LOOK,
            # without emitting fake PCIe entries.
            dev_ref = hash_identifier(ifname, prefix="nonpci", salt=salt)
            seg_id = hash_identifier(f"nonpci:{mtu_bytes}:{nic_id}", prefix="seg", salt=salt)
            nonpci_reason = (
                f"No PCI ancestor found for netdev {nic_id} in sysfs; PCIe metadata unavailable."
            )
            if not rdma_ok and rdma_error:
                nonpci_reason = f"{nonpci_reason} Also {rdma_error}."
            nics.append(
                {
                    "nic_id": nic_id,
                    "device_ref": dev_ref,
                    "transport_class": "VIRTUAL_NIC",
                    "l2_segment": seg_id,
                    "link_speed_gbps": speed_gbps,
                    "mtu_bytes": mtu_bytes,
                    "xdp_native_supported": None,
                    "mptcp_eligible": False,
                    "rlimit_memlock": dict(rlimit),
                    "rdma": None,
                    "usbc_dbc": None,
                    "probe_envelope": {
                        "status": "COULD_NOT_LOOK",
                        "count": None,
                        "error_reason": nonpci_reason,
                        "poison_sentinel_checked": False,
                        "positive_control": {
                            "probe_name": "sysfs_netdev_pci_ancestor_walk",
                            "control_metric": "netdevs_seen",
                            "observed_value": netdevs_seen,
                            "passed": netdevs_seen >= 1,
                            "note": (
                                f"Retained non-PCI netdev {nic_id} without fake PCIe entry "
                                f"after parent walk found no PCI BDF."
                            ),
                        },
                    },
                }
            )
            continue

        bdf = pci_dir.name
        dev_ref = f"pci-{bdf.replace(':', '-').replace('.', '-')}"
        if bdf not in seen_bdfs:
            seen_bdfs[bdf] = dev_ref
            vend = (
                (_read_text_opt(pci_dir / "vendor") or "0x0000").removeprefix("0x").lower().zfill(4)
            )
            dev_id = (
                (_read_text_opt(pci_dir / "device") or "0x0000").removeprefix("0x").lower().zfill(4)
            )
            cls_hex = _read_text_opt(pci_dir / "class") or "0x020000"
            drv_link = pci_dir / "driver"
            drv_name = drv_link.resolve(strict=False).name if drv_link.is_symlink() else None
            numa_raw = _read_text_opt(pci_dir / "numa_node")
            numa_int = int(numa_raw) if numa_raw and re.fullmatch(r"-?[0-9]+", numa_raw) else -1
            max_gen = _parse_pci_link_gen(_read_text_opt(pci_dir / "max_link_speed"))
            cur_gen = _parse_pci_link_gen(_read_text_opt(pci_dir / "current_link_speed"))
            max_w = _normalize_pci_width(_read_text_opt(pci_dir / "max_link_width"))
            cur_w = _normalize_pci_width(_read_text_opt(pci_dir / "current_link_width"))
            iommu_link = pci_dir / "iommu_group"
            iommu_grp = (
                int(iommu_link.resolve(strict=False).name)
                if iommu_link.is_symlink() and iommu_link.resolve(strict=False).name.isdigit()
                else None
            )
            sriov_total_raw = _read_text_opt(pci_dir / "sriov_totalvfs")
            sriov_num_raw = _read_text_opt(pci_dir / "sriov_numvfs")
            sriov_max = int(sriov_total_raw) if sriov_total_raw and sriov_total_raw.isdigit() else 0
            sriov_num = int(sriov_num_raw) if sriov_num_raw and sriov_num_raw.isdigit() else 0
            pcie_devices.append(
                {
                    "device_ref": dev_ref,
                    "bdf": bdf,
                    "vendor_device": f"{vend}:{dev_id}",
                    "class_label": _classify_pci_class(cls_hex),
                    "driver": drv_name[:64] if drv_name else None,
                    "numa_node_id": numa_int if numa_int >= 0 else None,
                    "numa_node_sysfs_unknown": numa_int < 0,
                    "max_link": {"generation": max_gen, "width_lanes": max_w},
                    "current_link": {"generation": cur_gen, "width_lanes": cur_w},
                    "link_downgraded": cur_gen < max_gen or cur_w < max_w,
                    "iommu_group": iommu_grp,
                    "iommu_mode": "UNKNOWN" if iommu_grp is not None else "DISABLED",
                    "acs_blocks_p2p": None,
                    "sriov_capable": sriov_max > 0,
                    "sriov_num_vfs": sriov_num,
                    "sriov_max_vfs": sriov_max,
                }
            )
        # Prefer the netdev's direct device driver (e.g. virtio_net) when classifying transport.
        netdev_drv_link = dev_link / "driver"
        netdev_drv = (
            netdev_drv_link.resolve(strict=False).name if netdev_drv_link.is_symlink() else None
        )
        driver_val = netdev_drv or next(
            (d["driver"] for d in pcie_devices if d["device_ref"] == dev_ref), None
        )
        is_virt = driver_val in {"vmxnet3", "virtio_net", "hv_netvsc", "ena"}
        t_class = (
            "ROCEV2_RDMA"
            if (rdma_ok and ifname in rdma_by_netdev)
            else "VIRTUAL_NIC"
            if is_virt
            else "ETHERNET"
        )

        # Hash segment by stable BDF + class + MTU (not enum index).
        seg_id = hash_identifier(f"{t_class}:{mtu_bytes}:{bdf}", prefix="seg", salt=salt)
        if not rdma_ok:
            probe_status = "COULD_NOT_LOOK"
            probe_count: int | None = None
            probe_err: str | None = rdma_error or "rdma command unavailable"
            pc_dict: dict[str, Any] = {
                "probe_name": "rdma_link_command",
                "control_metric": "rdma_command_executed",
                "observed_value": False,
                "passed": False,
                "note": f"{probe_err}; sysfs netdevs={netdevs_seen} (RDMA status unknown).",
            }
        elif ifname in rdma_by_netdev:
            probe_status = "FOUND"
            probe_count = 1
            probe_err = None
            pc_dict = {
                "probe_name": "rdma_link_command",
                "control_metric": "rdma_command_exit_zero",
                "observed_value": True,
                "passed": True,
                "note": f"RDMA link active on anonymized interface {nic_id}.",
            }
        else:
            probe_status = "FOUND_NONE"
            probe_count = 0
            probe_err = None
            pc_dict = {
                "probe_name": "rdma_link_command",
                "control_metric": "rdma_command_exit_zero",
                "observed_value": True,
                "passed": True,
                "note": (
                    f"rdma link show exited 0 with no HCA bound to {nic_id} "
                    f"(sysfs netdevs={netdevs_seen})."
                ),
            }
        nics.append(
            {
                "nic_id": nic_id,
                "device_ref": dev_ref,
                "transport_class": t_class,
                "l2_segment": seg_id,
                "link_speed_gbps": speed_gbps,
                "mtu_bytes": mtu_bytes,
                "xdp_native_supported": None,
                "mptcp_eligible": t_class in {"ETHERNET", "VIRTUAL_NIC"},
                "rlimit_memlock": dict(rlimit),
                "rdma": None,
                "usbc_dbc": None,
                "probe_envelope": {
                    "status": probe_status,
                    "count": probe_count,
                    "error_reason": probe_err,
                    "poison_sentinel_checked": False,
                    "positive_control": pc_dict,
                },
            }
        )

    return pcie_devices, nics
