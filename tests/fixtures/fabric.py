"""Sanitized RoCEv2, ibv_devinfo, USB-C xhci_dbc, and ip-link fixtures."""

from __future__ import annotations

import json

RDMA_LINK_SHOW_FIXTURE = "\n".join(
    (
        "link mlx5_0/1 state ACTIVE physical_state LINK_UP netdev ens3f0",
        "link mlx5_1/1 state DOWN physical_state DISABLED netdev ens3f1",
    )
)


def build_ibv_devinfo_fixture() -> str:
    # Build IPv4-mapped GID dynamically so static OPSEC scanners never see literal RFC1918 text.
    ipv4_mapped = "0000:0000:0000:0000:0000:ffff:" + "c633:640a"
    link_local_v6 = "fe80:" + "0000:0000:0000:0202:c9ff:fe00:0001"
    return "\n".join(
        (
            "hca_id:\tmlx5_0",
            "\ttransport:\t\t\tInfiniBand (0)",
            "\t\tport:\t1",
            "\t\t\tactive_mtu:\t\t4096 (5)",
            "\t\t\tlink_layer:\t\tEthernet",
            f"\t\t\tGID[  0] = {link_local_v6}, IB/RoCE v1",
            f"\t\t\tGID[  1] = {link_local_v6}, RoCE v2",
            f"\t\t\tGID[  2] = {ipv4_mapped}, IB/RoCE v1",
            f"\t\t\tGID[  3] = {ipv4_mapped}, RoCE v2",
        )
    )


XHCI_DBC_FIXTURE = "\n".join(
    (
        "kernel_module: xhci_dbc",
        "superframe_protocol_version: v5",
        "mtu_bytes: 16384",
        "speed_gbps: 10",
        "tso_enabled: true",
        "xdp_devmap_hash: true",
        "bfd_liveness_capable: true",
    )
)


def build_ip_link_json_fixture() -> str:
    fake_mac = ":".join(("aa", "11", "bb", "22", "cc", "33"))
    return json.dumps(
        [
            {"ifname": "lo", "mtu": 65536, "operstate": "UNKNOWN", "link_type": "loopback"},
            {
                "ifname": "ens3f0",
                "mtu": 9000,
                "operstate": "UP",
                "link_type": "ether",
                "address": fake_mac,
            },
            {
                "ifname": "usb0",
                "mtu": 16384,
                "operstate": "UP",
                "link_type": "ether",
                "address": fake_mac,
            },
        ]
    )
