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


def test_b2_missing_rdma_command_reports_could_not_look(
    tmp_path: object, monkeypatch: object
) -> None:
    import subprocess
    from pathlib import Path

    import pytest
    from atlas.probes.fabric_links import probe_local_fabric_passive

    assert isinstance(tmp_path, Path)
    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    # Use a synthetic PCI netdev so VMBus-only CI runners still exercise the RDMA branch.
    sys_net = tmp_path / "sys" / "class" / "net"
    sys_net.mkdir(parents=True)
    pci_dev = tmp_path / "sys" / "devices" / "pci0000:00" / "0000:00:03.0"
    pci_dev.mkdir(parents=True)
    (pci_dev / "vendor").write_text("0x1af4\n", encoding="utf-8")
    (pci_dev / "device").write_text("0x1000\n", encoding="utf-8")
    (pci_dev / "class").write_text("0x020000\n", encoding="utf-8")
    eth0 = sys_net / "eth0"
    eth0.mkdir()
    (eth0 / "device").symlink_to(pci_dev)
    (eth0 / "mtu").write_text("1500\n", encoding="utf-8")

    def _fail_rdma(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("rdma")

    monkeypatch.setattr(subprocess, "run", _fail_rdma)
    _pcie, nics = probe_local_fabric_passive(sys_net_root=sys_net)
    assert nics
    env = nics[0]["probe_envelope"]
    assert env["status"] == "COULD_NOT_LOOK"
    assert env["count"] is None
    assert env["error_reason"]
    assert env["positive_control"]["passed"] is False


def test_ibv_devinfo_ib_word_boundary() -> None:
    raw = (
        "hca_id:\tmlx5_0\n"
        "\tport:\t1\n"
        "\t\tactive_mtu:\t4096\n"
        "\t\tGID[  0] = fe80:" + "0000:0000:0000:0202:c9ff:fe00:0001, compatible_mode\n"
    )
    hca = parse_ibv_devinfo(raw)[0]
    assert hca.gid_table[0]["roce_version"] == "UNKNOWN"


def test_b8_device_ref_keyed_on_bdf_ignores_virtual_netdevs(tmp_path: object) -> None:
    from pathlib import Path

    from atlas.probes.fabric_links import _is_virtual_noise_ifname, probe_local_fabric_passive

    assert isinstance(tmp_path, Path)
    assert _is_virtual_noise_ifname("cni0") is True
    assert _is_virtual_noise_ifname("wg-fleet") is True
    assert _is_virtual_noise_ifname("tailscale0") is True
    assert _is_virtual_noise_ifname("virbr0") is True
    assert _is_virtual_noise_ifname("eth0") is False

    # Synthetic sysfs avoids depending on host runner NIC bus type (e.g., VMBus vs PCI).
    sys_net = tmp_path / "sys" / "class" / "net"
    sys_net.mkdir(parents=True)
    pci_dev = tmp_path / "sys" / "devices" / "pci0000:00" / "0000:00:03.0"
    pci_dev.mkdir(parents=True)
    (pci_dev / "vendor").write_text("0x1af4\n", encoding="utf-8")
    (pci_dev / "device").write_text("0x1000\n", encoding="utf-8")
    (pci_dev / "class").write_text("0x020000\n", encoding="utf-8")
    eth0 = sys_net / "eth0"
    eth0.mkdir()
    (eth0 / "device").symlink_to(pci_dev)
    (eth0 / "mtu").write_text("1500\n", encoding="utf-8")
    for noise_name in ("cni0", "wg-fleet", "tailscale0", "virbr0"):
        noise_dir = sys_net / noise_name
        noise_dir.mkdir()
        (noise_dir / "device").symlink_to(pci_dev)

    pcie, nics = probe_local_fabric_passive(sys_net_root=sys_net)
    assert pcie and nics
    assert len(nics) == 1
    for dev in pcie:
        expected_ref = f"pci-{dev['bdf'].replace(':', '-').replace('.', '-')}"
        assert dev["device_ref"] == expected_ref


def test_n1_non_pci_and_ancestor_walk_netdevs(tmp_path: object, monkeypatch: object) -> None:
    import subprocess
    from pathlib import Path

    import pytest
    from atlas.probes.fabric_links import probe_local_fabric_passive

    assert isinstance(tmp_path, Path)
    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    # Mock `rdma link show` cleanly exiting 0 with no HCAs.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="", stderr=""),
    )

    sys_net = tmp_path / "sys" / "class" / "net"
    sys_net.mkdir(parents=True)

    # 1. KVM virtio_net whose `device` symlink points to virtio0 under a PCI BDF parent.
    virtio_pci = tmp_path / "sys" / "devices" / "pci0000:00" / "0000:00:03.0"
    virtio_dev = virtio_pci / "virtio0"
    virtio_drv = tmp_path / "sys" / "bus" / "virtio" / "drivers" / "virtio_net"
    virtio_drv.mkdir(parents=True)
    virtio_dev.mkdir(parents=True)
    (virtio_dev / "driver").symlink_to(virtio_drv)
    (virtio_pci / "vendor").write_text("0x1af4\n", encoding="utf-8")
    (virtio_pci / "device").write_text("0x1000\n", encoding="utf-8")
    (virtio_pci / "class").write_text("0x020000\n", encoding="utf-8")
    eth_v = sys_net / "ens3"
    eth_v.mkdir()
    (eth_v / "device").symlink_to(virtio_dev)
    (eth_v / "mtu").write_text("1500\n", encoding="utf-8")

    # 2. USB Ethernet nested under a PCI xHCI controller.
    usb_pci = tmp_path / "sys" / "devices" / "pci0000:00" / "0000:00:0d.0"
    usb_dev = usb_pci / "usb2" / "2-1" / "2-1:1.0"
    usb_drv = tmp_path / "sys" / "bus" / "usb" / "drivers" / "r8152"
    usb_drv.mkdir(parents=True)
    usb_dev.mkdir(parents=True)
    (usb_dev / "driver").symlink_to(usb_drv)
    (usb_pci / "vendor").write_text("0x8086\n", encoding="utf-8")
    (usb_pci / "device").write_text("0x7ec0\n", encoding="utf-8")
    (usb_pci / "class").write_text("0x0c0330\n", encoding="utf-8")
    # Explicitly locally-administered IEEE 02 dummy MAC prefix.
    eth_u = sys_net / "enx02005e005301"
    eth_u.mkdir()
    (eth_u / "device").symlink_to(usb_dev)
    (eth_u / "mtu").write_text("1500\n", encoding="utf-8")

    # 3. Truly non-PCI VMBus netdev (no PCI ancestor anywhere).
    vmbus_dev = tmp_path / "sys" / "devices" / "LNXSYSTM:00" / "vmbus_0"
    vmbus_dev.mkdir(parents=True)
    eth_hv = sys_net / "eth_hv0"
    eth_hv.mkdir()
    (eth_hv / "device").symlink_to(vmbus_dev)
    (eth_hv / "mtu").write_text("1500\n", encoding="utf-8")

    # 4. N4: regular file (bonding_masters) and pure software netdev (bond0, no device symlink).
    (sys_net / "bonding_masters").write_text("bond0\n", encoding="utf-8")
    bond0 = sys_net / "bond0"
    bond0.mkdir()
    (bond0 / "mtu").write_text("1500\n", encoding="utf-8")

    pcie, nics = probe_local_fabric_passive(sys_net_root=sys_net)
    assert {d["bdf"] for d in pcie} == {"0000:00:03.0", "0000:00:0d.0"}
    assert len(nics) == 3

    by_ref = {n["device_ref"]: n for n in nics}
    assert by_ref["pci-0000-00-03-0"]["transport_class"] == "VIRTUAL_NIC"
    assert by_ref["pci-0000-00-0d-0"]["transport_class"] == "ETHERNET"

    nonpci_nics = [n for n in nics if n["device_ref"].startswith("nonpci-")]
    assert len(nonpci_nics) == 1
    assert nonpci_nics[0]["mptcp_eligible"] is False
    assert nonpci_nics[0]["probe_envelope"]["status"] == "COULD_NOT_LOOK"
    assert nonpci_nics[0]["probe_envelope"]["count"] is None
    assert "No PCI ancestor" in nonpci_nics[0]["probe_envelope"]["error_reason"]

    # Full NodeManifest with non-PCI COULD_NOT_LOOK NIC must pass semantic + schema validation.
    import copy
    import json

    from atlas.schema import stamp_node_fingerprints, validate_manifest

    sample = json.loads(
        (
            Path(__file__).resolve().parent.parent
            / "examples"
            / "sample_heterogeneous_cluster.json"
        ).read_text(encoding="utf-8")
    )
    node = copy.deepcopy(sample["nodes"][2])
    node["pcie_devices"] = pcie
    node["network_interfaces"] = nics
    node = stamp_node_fingerprints(node)
    rep = validate_manifest(node, semantic_checks=True, verify_fingerprints=True)
    assert rep.valid, rep.errors
