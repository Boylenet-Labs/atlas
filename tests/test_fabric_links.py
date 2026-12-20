"""Tests for RoCEv2 GID selection, memlock gating, USB-C xhci_dbc, Ethernet, and pairwise links."""

from __future__ import annotations

import resource

from atlas.probes.fabric_links import (
    build_rdma_nic_manifest,
    infer_pairwise_links,
    parse_ibv_devinfo,
    parse_ip_link_json,
    parse_rdma_link,
    parse_rlimit_memlock,
    parse_xhci_dbc,
)

from tests.fixtures.fabric import (
    RDMA_LINK_SHOW_FIXTURE,
    XHCI_DBC_FIXTURE,
    build_ibv_devinfo_fixture,
    build_ip_link_json_fixture,
)


def test_rdma_link_and_ibv_devinfo_gid_selection_strips_raw_addrs() -> None:
    links = parse_rdma_link(RDMA_LINK_SHOW_FIXTURE)
    assert len(links) == 2
    assert links[0].hca_name == "mlx5_0"
    assert links[0].state == "ACTIVE"
    assert links[0].netdev == "ens3f0"

    raw_ibv = build_ibv_devinfo_fixture()
    hcas = parse_ibv_devinfo(raw_ibv)
    assert len(hcas) == 1
    hca = hcas[0]
    assert hca.active_mtu_bytes == 4096
    # Must select IPv4-mapped RoCEv2 GID index 3 (NEVER index 0 / IB_ROCE_V1).
    assert hca.selected_gid_index == 3
    assert hca.gid_table[0]["roce_version"] == "IB_ROCE_V1"
    assert hca.gid_table[0]["usable_for_rocev2"] is False
    assert hca.gid_table[3]["roce_version"] == "ROCE_V2"
    assert hca.gid_table[3]["addr_family"] == "IPV4_MAPPED"
    # Raw hex GID bytes must not persist in parsed output.
    serialized = str(hca.gid_table)
    assert "c633" not in serialized
    assert "fe80" not in serialized


def test_rlimit_memlock_and_xhci_dbc_and_ip_link_sanitized() -> None:
    m_lim = parse_rlimit_memlock(64 * 1024 * 1024, 64 * 1024 * 1024)
    assert m_lim["unlimited"] is False
    assert m_lim["soft_mib"] == 64

    m_inf = parse_rlimit_memlock(
        resource.RLIM_INFINITY, resource.RLIM_INFINITY, ibv_reg_mr_probe_ok=True
    )
    assert m_inf["unlimited"] is True
    assert m_inf["soft_mib"] is None
    assert m_inf["ibv_reg_mr_probe_ok"] is True

    dbc_no_sse = parse_xhci_dbc(XHCI_DBC_FIXTURE, cpu_advertised_features=("avx",))
    assert dbc_no_sse is not None
    assert dbc_no_sse.crc32c_hw_sse42 is False
    dbc_sse = parse_xhci_dbc(XHCI_DBC_FIXTURE, cpu_advertised_features=("sse4_2", "avx2"))
    assert dbc_sse is not None
    assert dbc_sse.superframe_protocol_version == "v5"
    assert dbc_sse.mtu_bytes == 16384
    assert dbc_sse.crc32c_hw_sse42 is True
    assert dbc_sse.tso_enabled is True
    assert dbc_sse.xdp_devmap_hash is True
    assert dbc_sse.bfd_liveness_capable is True

    ip_links = parse_ip_link_json(build_ip_link_json_fixture())
    assert [x["ifname"] for x in ip_links] == ["ens3f0", "usb0"]
    assert all("address" not in x for x in ip_links)


def test_pairwise_links_anonymous_node_ids_and_status() -> None:
    hca = parse_ibv_devinfo(build_ibv_devinfo_fixture())[0]
    nic_roce_ok = build_rdma_nic_manifest(
        nic_id="nic-0",
        device_ref="pci-0",
        l2_segment="seg-a",
        link_speed_gbps=25.0,
        mtu_bytes=9000,
        hca_info=hca,
        rlimit_memlock=parse_rlimit_memlock(resource.RLIM_INFINITY, resource.RLIM_INFINITY),
        pfc_enabled=True,
        ecn_enabled=True,
        dscp_trust=True,
    )
    nic_roce_low_mem = build_rdma_nic_manifest(
        nic_id="nic-0",
        device_ref="pci-0",
        l2_segment="seg-a",
        link_speed_gbps=25.0,
        mtu_bytes=1500,
        hca_info=hca,
        rlimit_memlock=parse_rlimit_memlock(64 * 1024 * 1024, 64 * 1024 * 1024),
    )

    nodes = [
        {"node_id": "secret-alpha", "network_interfaces": [nic_roce_ok]},
        {"node_id": "secret-beta", "network_interfaces": [nic_roce_low_mem]},
    ]
    links, anon_map = infer_pairwise_links(nodes, anonymize_node_ids=True)
    assert anon_map == {"secret-alpha": "node_a", "secret-beta": "node_b"}
    assert len(links) == 1
    lnk = links[0]
    assert lnk["src_node_id"] == "node_a"
    assert lnk["dst_node_id"] == "node_b"
    assert lnk["transport"] == "ROCEV2_RDMA"
    assert lnk["mtu_match"] is False
    assert lnk["effective_mtu_bytes"] == 1500
    assert lnk["memlock_ready"] is False
    assert lnk["reachability_status"] == "BLOCKED_MEMLOCK"
