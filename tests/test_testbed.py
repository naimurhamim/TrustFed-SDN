"""Step 07 unit tests for safety target guard, multi-tenant topology, and flow extractor."""

from __future__ import annotations

import socket
import struct
from pathlib import Path

import pytest

from testbed.capture.flow_extractor import (
    extract_features_for_dataset,
    extract_flows_from_pcap,
    parse_openflow_stats_jsonl,
    verify_feature_alignment,
)
from testbed.topology.multi_tenant_topo import (
    CORE_SWITCH_SPEC,
    TOPOLOGY_SPEC,
    get_all_host_ips,
    render_ovs_core_isolation_commands,
)
from testbed.traffic.attack_traffic import run_attack_traffic
from testbed.traffic.safety_guard import SafetyGuardError, validate_testbed_target
from trustfed.models import (
    CoralDomainAligner,
    TemperatureCalibrator,
    build_model,
    compute_ece,
    compute_live_roc_curve,
    fit_temperature_and_threshold,
    wilson_ci,
)


def _build_eth_ipv4_tcp_frame(
    src_ip: str,
    dst_ip: str,
    sport: int,
    dport: int,
    payload: bytes,
    *,
    win: int = 64240,
    flags: int = 0x18,
) -> bytes:
    """Construct a valid Ethernet + IPv4 + TCP frame for unit testing."""
    eth = b"\x00\x00\x00\x01\x00\x50\x00\x00\x00\x01\x00\x10\x08\x00"
    tcp_hdr_len = 20
    ip_total_len = 20 + tcp_hdr_len + len(payload)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        ip_total_len,
        1,
        0,
        64,
        6,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    offset_flags = (5 << 12) | flags
    tcp_hdr = struct.pack(
        "!HHIIHHHH",
        sport,
        dport,
        1000,
        2000,
        offset_flags,
        win,
        0,
        0,
    )
    return eth + ip_hdr + tcp_hdr + payload


def _build_eth_ipv4_udp_frame(
    src_ip: str,
    dst_ip: str,
    sport: int,
    dport: int,
    payload: bytes,
) -> bytes:
    """Construct a valid Ethernet + IPv4 + UDP frame for unit testing."""
    eth = b"\x00\x00\x00\x02\x00\x50\x00\x00\x00\x02\x00\x10\x08\x00"
    udp_len = 8 + len(payload)
    ip_total_len = 20 + udp_len
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        ip_total_len,
        2,
        0,
        64,
        17,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    udp_hdr = struct.pack("!HHHH", sport, dport, udp_len, 0)
    return eth + ip_hdr + udp_hdr + payload


def _write_test_pcap(path: Path, packets: list[tuple[int, int, bytes]]) -> None:
    """Write classic little-endian microsecond libpcap file."""
    header = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    chunks = [header]
    for ts_sec, ts_usec, frame in packets:
        chunks.append(struct.pack("<IIII", ts_sec, ts_usec, len(frame), len(frame)))
        chunks.append(frame)
    path.write_bytes(b"".join(chunks))


def test_safety_guard_accepts_valid_tenant_targets() -> None:
    """Every benign/victim/attacker IP inside 10.10.1-3.0/24 passes validation."""
    assert (
        str(validate_testbed_target("10.10.1.50", tenant_id="tenant_1_finance", verbose=False))
        == "10.10.1.50"
    )
    assert (
        str(validate_testbed_target("10.10.2.100", tenant_id="tenant_2_healthcare", verbose=False))
        == "10.10.2.100"
    )
    assert (
        str(validate_testbed_target("10.10.3.10", tenant_id="tenant_3_education", verbose=False))
        == "10.10.3.10"
    )


@pytest.mark.parametrize(
    "bad_ip",
    [
        "8.8.8.8",
        "1.1.1.1",
        "192.168.1.1",
        "127.0.0.1",
        "10.10.4.50",
        "10.10.1.0",
        "10.10.1.255",
        "not-an-ip",
        "::1",
    ],
)
def test_safety_guard_rejects_outside_and_invalid_targets(bad_ip: str) -> None:
    """Any IP outside 10.10.1-3.0/24 or malformed must fail immediately."""
    with pytest.raises(SafetyGuardError):
        validate_testbed_target(bad_ip, verbose=False)


def test_safety_guard_rejects_tenant_mismatch_and_blocks_attack() -> None:
    """Attack generator refuses wrong-tenant or external IP before emitting traffic."""
    with pytest.raises(SafetyGuardError):
        validate_testbed_target("10.10.2.50", tenant_id="tenant_1_finance", verbose=False)
    with pytest.raises(SafetyGuardError):
        run_attack_traffic("8.8.8.8", attack_type="syn_flood", count=5)


def test_topology_spec_and_isolation_commands() -> None:
    """Multi-tenant topology defines 3 isolated tenants, 9 hosts, and drop rules."""
    assert CORE_SWITCH_SPEC["switch_name"] == "s0"
    assert len(TOPOLOGY_SPEC) == 3
    all_ips = get_all_host_ips()
    assert len(all_ips) == 9
    assert len(set(all_ips.values())) == 9
    for host_name, ip_str in all_ips.items():
        # Linux kernel IFNAMSIZ-1 interface name length limit (15 chars) for <host>-eth0
        assert len(f"{host_name}-eth0") <= 15
        validate_testbed_target(ip_str, verbose=False)

    cmds = render_ovs_core_isolation_commands()
    # 1 default drop + 6 directed pairs * 2 (IP + ARP) = 13 OVS flow commands
    assert len(cmds) == 13


def test_hybrid_flow_extractor_matches_step01_features(tmp_path: Path) -> None:
    """Extracted PCAP flows match exact names, order, and units of Step 01 configs."""
    pcap_file = tmp_path / "sample.pcap"
    frames = [
        (
            1700000000,
            0,
            _build_eth_ipv4_tcp_frame(
                "10.10.1.10",
                "10.10.1.50",
                41000,
                8080,
                b"GET / HTTP/1.1\r\n",
                win=64240,
                flags=0x02,
            ),
        ),
        (
            1700000000,
            1000,
            _build_eth_ipv4_tcp_frame(
                "10.10.1.50",
                "10.10.1.10",
                8080,
                41000,
                b"HTTP/1.1 200 OK\r\n" * 4,
                win=65535,
                flags=0x12,
            ),
        ),
        (
            1700000000,
            4000,
            _build_eth_ipv4_tcp_frame(
                "10.10.1.10", "10.10.1.50", 41000, 8080, b"", win=64240, flags=0x11
            ),
        ),
        (
            1700000001,
            0,
            _build_eth_ipv4_udp_frame("10.10.2.100", "10.10.2.50", 51000, 5353, b"X" * 128),
        ),
        (
            1700000001,
            2500,
            _build_eth_ipv4_udp_frame("10.10.2.100", "10.10.2.50", 51000, 5353, b"X" * 128),
        ),
    ]
    _write_test_pcap(pcap_file, frames)

    df = extract_flows_from_pcap(pcap_file)
    assert len(df) == 2

    root = Path(__file__).resolve().parents[1]
    for yaml_rel in (
        "configs/data/features_insdn.yaml",
        "configs/data/features_aseados_sdn_iot.yaml",
    ):
        report = verify_feature_alignment(df, root / yaml_rel)
        assert report["exact_names_and_order"] is True
        assert report["nan_count"] == 0
        assert report["inf_count"] == 0
        sub = extract_features_for_dataset(df, root / yaml_rel)
        assert len(sub) == 2

    tcp_row = df[df["Protocol"] == 6].iloc[0]
    assert tcp_row["Flow Duration"] == pytest.approx(4000.0)
    assert tcp_row["Init Bwd Win Byts"] == pytest.approx(65535.0)
    assert tcp_row["Fwd Header Len"] == pytest.approx(40.0)
    assert tcp_row["Bwd Header Len"] == pytest.approx(20.0)

    udp_row = df[df["Protocol"] == 17].iloc[0]
    assert udp_row["Init Bwd Win Byts"] == pytest.approx(-1.0)
    assert udp_row["Flow Pkts/s"] == pytest.approx(2.0 / 0.0025)

    # Also test OpenFlow stats JSONL summary helper
    jsonl_file = tmp_path / "stats.jsonl"
    jsonl_file.write_text(
        '{"type":"flow_stats","dpid":1,"flows":[{"priority":10},{"priority":10}]}\n'
        '{"type":"port_stats","dpid":1,"ports":[{"port_no":1,"rx_bytes":2048}]}\n',
        encoding="utf-8",
    )
    of_summary = parse_openflow_stats_jsonl(jsonl_file)
    assert of_summary["max_active_flows"] == 2
    assert of_summary["max_port_rx_bytes"] == 2048


def test_temperature_calibration_and_interior_threshold() -> None:
    """Verify TemperatureCalibrator lowers ECE, finds interior threshold, and computes ROC."""
    import numpy as np
    import torch

    rng = np.random.default_rng(7)
    y_cal = np.array([0] * 120 + [1] * 120, dtype=np.int64)
    # Construct severely overconfident logits mimicking zero-shot domain shift
    logits = np.zeros((len(y_cal), 2), dtype=np.float64)
    margins = np.where(y_cal == 1, 5.5, 2.6) + rng.normal(0.0, 0.7, size=len(y_cal))
    logits[:, 1] = margins
    raw_exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    raw_probs = (raw_exps / np.sum(raw_exps, axis=1, keepdims=True))[:, 1]
    ece_raw = compute_ece(raw_probs, y_cal)

    cal = TemperatureCalibrator().fit(logits, y_cal)
    cal_probs = cal.predict_proba(logits)
    ece_cal = compute_ece(cal_probs, y_cal)
    assert cal.temperature != 1.0
    assert ece_cal < ece_raw

    roc = compute_live_roc_curve(y_cal, cal_probs)
    assert roc["roc_auc"] > 0.90
    assert len(roc["operating_points"]) == 5

    model = build_model("gru", input_dim=12, num_classes=2, hidden_dim=16, num_layers=1)
    y_syn = np.array([0] * 60 + [1] * 60, dtype=np.int64)
    X_syn = rng.normal(0.0, 1.0, size=(120, 12)).astype(np.float32)
    X_syn[y_syn == 1] += 1.4
    opt = torch.optim.Adam(model.parameters(), lr=5e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    xb = torch.from_numpy(X_syn)
    yb = torch.from_numpy(y_syn)
    for _ in range(15):
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    cal_res = fit_temperature_and_threshold(model, X_syn, y_syn, max_fpr=0.05)
    assert 0.05 < cal_res.threshold < 0.999
    assert cal_res.threshold_interior is True


def test_coral_domain_aligner_unsupervised_disjoint() -> None:
    """Verify CoralDomainAligner closes target mean/covariance shift without labels."""
    import numpy as np

    rng = np.random.default_rng(19)
    X_src = rng.normal(0.0, 1.0, size=(300, 8)).astype(np.float32)
    X_tgt_cal = (rng.normal(0.0, 1.0, size=(150, 8)) * 4.5 + 12.0).astype(np.float32)
    X_tgt_eval = (rng.normal(0.0, 1.0, size=(150, 8)) * 4.5 + 12.0).astype(np.float32)

    aligner = CoralDomainAligner(reg=0.1).fit(X_src, X_tgt_cal)
    X_aligned = aligner.transform_target(X_tgt_eval)
    assert X_aligned.shape == X_tgt_eval.shape
    assert np.isfinite(X_aligned).all()
    assert np.mean(np.abs(np.mean(X_aligned, axis=0) - np.mean(X_src, axis=0))) < 0.6


def test_numpy_gru_matches_pytorch_gru(tmp_path: Path) -> None:
    """Verify zero-PyTorch NumpyGRUClassifier matches PyTorch GRU within 1e-4."""
    import numpy as np
    import torch

    from testbed.ryu_apps.numpy_inference import NumpyGRUClassifier, export_gru_to_npz

    torch.manual_seed(11)
    model = build_model(
        "gru",
        input_dim=19,
        num_classes=2,
        hidden_dim=32,
        num_layers=2,
        dropout=0.0,
        seq_mode="feature_chunks",
        num_chunks=4,
    )
    model.eval()
    rng = np.random.default_rng(11)
    scaler_mean = rng.normal(0.0, 2.0, size=19)
    scaler_scale = rng.uniform(0.5, 5.0, size=19)
    npz_path = tmp_path / "gru_export.npz"
    export_gru_to_npz(
        model,
        npz_path,
        feature_names=[f"f{i}" for i in range(19)],
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        temperature=1.75,
        threshold=0.62,
    )

    np_clf = NumpyGRUClassifier.from_npz(npz_path)
    X_raw = rng.normal(1.0, 3.0, size=(16, 19)).astype(np.float64)
    X_scaled = ((X_raw - scaler_mean) / scaler_scale).astype(np.float32)
    with torch.no_grad():
        pt_probs = torch.softmax(model(torch.from_numpy(X_scaled)) / 1.75, dim=-1)[:, 1].numpy()
    np_probs = np_clf.predict_proba(X_raw, apply_scaler=True)
    assert np.allclose(np_probs, pt_probs, atol=1e-4)
    pred, prob, infer_ms = np_clf.classify_flow(X_raw[0], apply_scaler=True)
    assert pred in (0, 1)
    assert 0.0 <= prob <= 1.0
    assert infer_ms >= 0.0


def test_wilson_ci_bounds() -> None:
    """Verify exact Wilson 95% CI behavior for 6/6 vs 30/30 episodes."""
    lo_6, hi_6 = wilson_ci(6, 6)
    lo_30, hi_30 = wilson_ci(30, 30)
    assert hi_6 == pytest.approx(1.0)
    assert hi_30 == pytest.approx(1.0)
    assert 0.55 < lo_6 < 0.70
    assert lo_30 >= 0.88
