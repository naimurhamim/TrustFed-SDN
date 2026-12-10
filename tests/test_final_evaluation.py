"""Step 09 unit and artifact tests (`tests/test_final_evaluation.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from trustfed.aggregation import SecureAggregator, build_aggregator
from trustfed.fl.aggregator import ClientUpdate
from trustfed.verify import create_local_tenant_agents

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_secure_robust_aggregator_filters_malicious_and_verifies() -> None:
    """Verify SecureAggregator(robust_screening=True) rejects outlier then verifies honest sum."""
    agg = build_aggregator("secure_robust", scale_bits=20, seed=7)
    assert isinstance(agg, SecureAggregator)
    assert agg.robust_screening is True
    assert agg.insecure_deterministic_keys is False
    assert agg.has_private_keys is False

    torch.manual_seed(42)
    global_w = torch.zeros(128, dtype=torch.float32)
    honest_delta = torch.ones(128, dtype=torch.float32) * 0.05

    updates = [
        ClientUpdate(
            client_id=f"tenant_0{i}",
            flat_params=global_w + honest_delta + 0.002 * torch.randn(128),
            flat_delta=honest_delta,
            num_samples=500,
            train_loss=0.25,
            local_train_time_sec=0.01,
            upload_bytes=536,
            round_idx=1,
        )
        for i in range(1, 5)
    ]
    # Poisoned scaling + sign-flip tenant
    updates.append(
        ClientUpdate(
            client_id="tenant_05",
            flat_params=global_w - 10.0 * honest_delta,
            flat_delta=-10.0 * honest_delta,
            num_samples=500,
            train_loss=0.90,
            local_train_time_sec=0.01,
            upload_bytes=536,
            round_idx=1,
        )
    )

    with pytest.raises(RuntimeError, match="never generates or stores"):
        agg.aggregate(global_w, updates)

    agents, registry = create_local_tenant_agents([u.client_id for u in updates])
    agg.set_registry(registry)

    res1 = agg.aggregate(global_w, updates, client_agents=agents)
    assert "tenant_05" in res1.rejected_clients
    assert len(res1.accepted_clients) == 4
    assert res1.metadata["verified"] is True
    assert res1.metadata["screening_mode"] == "two_server_2pc_beaver"
    assert res1.metadata["screen_consistency_max_diff"] < 1e-3
    assert agg.has_private_keys is False
    assert torch.mean(res1.new_global_flat_params).item() > 0.03

    # Round 2 with active subset registered in first round must also verify cleanly
    updates_r2 = [
        ClientUpdate(
            client_id=u.client_id,
            flat_params=u.flat_params + 0.01,
            flat_delta=u.flat_delta,
            num_samples=u.num_samples,
            train_loss=u.train_loss,
            local_train_time_sec=u.local_train_time_sec,
            upload_bytes=u.upload_bytes,
            round_idx=2,
        )
        for u in updates
    ]
    res2 = agg.aggregate(res1.new_global_flat_params, updates_r2, client_agents=agents)
    assert "tenant_05" in res2.rejected_clients
    assert res2.metadata["verified"] is True
    assert agg.has_private_keys is False


@pytest.mark.parametrize("attack_type", ["scaling", "label_flip_opposing"])
@pytest.mark.parametrize("num_tenants", [3, 10])
def test_l01_two_server_rejects_scaling_and_label_flip_outliers(
    num_tenants: int,
    attack_type: str,
) -> None:
    """Confirm 2PC screening achieves 100% malicious rejection & 0% false rejection."""
    torch.manual_seed(100 + num_tenants)
    dim = 1024
    global_w = torch.zeros(dim, dtype=torch.float32)
    honest_dir = torch.randn(dim, dtype=torch.float32)
    honest_dir = honest_dir / torch.linalg.vector_norm(honest_dir) * 0.25

    n_mal = 1 if num_tenants == 3 else 2
    client_ids = [f"tenant_{i:02d}" for i in range(num_tenants)]
    mal_set = set(client_ids[-n_mal:])
    agents, registry = create_local_tenant_agents(client_ids)

    updates = []
    for cid in client_ids:
        noise = 0.015 * torch.randn(dim, dtype=torch.float32)
        if cid in mal_set:
            if attack_type == "scaling":
                delta = -10.0 * honest_dir + noise
            else:
                delta = -1.0 * honest_dir + noise
        else:
            delta = honest_dir + noise
        updates.append(
            ClientUpdate(
                client_id=cid,
                flat_params=global_w + delta,
                flat_delta=delta,
                num_samples=400,
                train_loss=0.3,
                local_train_time_sec=0.01,
                upload_bytes=24 + 4 * dim,
                round_idx=1,
            )
        )

    agg = build_aggregator("secure_robust", scale_bits=20, registry=registry)
    res = agg.aggregate(global_w, updates, client_agents=agents)
    assert set(res.rejected_clients) == mal_set
    assert set(res.accepted_clients) == set(client_ids) - mal_set
    assert res.metadata["verified"] is True


def test_final_experiment_configs_valid() -> None:
    """Verify all Step 09 final YAML configs parse and reference E1..E10."""
    final_cfg_dir = REPO_ROOT / "configs" / "experiments" / "final"
    expected_yamls = [
        "e1_baselines_fedavg.yaml",
        "e2_non_iid.yaml",
        "e3_poisoning_robust.yaml",
        "e4_adaptive_dp_mia.yaml",
        "e5_verifiable_secagg.yaml",
        "e6_ablation_ladder.yaml",
        "e7_live_testbed.yaml",
        "e8_scalability.yaml",
        "e9_cross_dataset.yaml",
        "e10_sensitivity.yaml",
        "reproduce_all.yaml",
    ]
    for name in expected_yamls:
        path = final_cfg_dir / name
        assert path.exists(), f"Missing final config: {path}"
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        assert len(parsed) > 0

    master = yaml.safe_load((final_cfg_dir / "reproduce_all.yaml").read_text(encoding="utf-8"))
    for eid in [f"E{i}" for i in range(1, 11)]:
        assert eid in master["experiments"]


def test_step09_artifacts_generated() -> None:
    """Verify final results, figures (PDF+PNG), LaTeX tables, and key_numbers exist."""
    fin_dir = REPO_ROOT / "results" / "final"
    summary_path = fin_dir / "summary.json"
    if not summary_path.exists():
        # Unit test skips artifact presence check before `make reproduce` has run
        return

    key_nums = json.loads((fin_dir / "key_numbers.json").read_text(encoding="utf-8"))
    assert "live_testbed" in key_nums
    assert "secagg_tamper_detection_pct" in key_nums

    for stem in [
        "fig01_e1_e2_baselines_non_iid",
        "fig02_e3_poisoning_robustness",
        "fig03_e4_adaptive_dp_mia",
        "fig04_e5_verifiable_secagg",
        "fig05_e6_ablation_ladder",
        "fig06_e7_live_sdn_testbed",
        "fig07_e8_scalability",
        "fig08_e9_e10_transfer_sensitivity",
    ]:
        assert (REPO_ROOT / "figures" / f"{stem}.pdf").stat().st_size > 1024
        assert (REPO_ROOT / "figures" / f"{stem}.png").stat().st_size > 1024

    for tab_name in [
        "tab01_datasets_and_partitions.tex",
        "tab02_e1_e2_baselines_non_iid.tex",
        "tab03_e3_poisoning_robustness.tex",
        "tab04_e4_adaptive_dp_mia.tex",
        "tab05_e5_verifiable_secagg.tex",
        "tab06_e6_ablation_ladder.tex",
        "tab07_e7_live_testbed.tex",
        "tab08_e8_e9_e10_scalability_sensitivity.tex",
        "tab09_statistical_tests_and_targets.tex",
    ]:
        tex_path = REPO_ROOT / "tables" / tab_name
        txt = tex_path.read_text(encoding="utf-8")
        assert "\\toprule" in txt
        assert "\\bottomrule" in txt


def test_step10_qr_docs_site_and_release() -> None:
    """Verify Step 10 QR decoder, release docs, LICENSE, CITATION, and website key_numbers sync."""
    from scripts.make_qr import DEFAULT_URL, decode_and_verify_qr

    qr_dir = REPO_ROOT / "figures" / "qr"
    for fname in ("trustfed_qr.png", "trustfed_qr.svg", "trustfed_qr.pdf", "qr_verification.json"):
        p = qr_dir / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing QR asset: {p}"

    decoded = decode_and_verify_qr(qr_dir / "trustfed_qr.png", expected_url=DEFAULT_URL)
    assert decoded["decoded_url"] == DEFAULT_URL
    assert decoded["rs_syndromes_zero"] is True

    for rel_path in (
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "docs/ARCHITECTURE.md",
        "docs/REPRODUCE.md",
        "docs/FINAL_AUDIT.md",
        "docs/DEVIATIONS.md",
        "results/final/key_numbers.json",
    ):
        p = REPO_ROOT / rel_path
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty release artifact: {p}"

    assert not (REPO_ROOT / "site").exists()
    assert "DEV-004" in (REPO_ROOT / "docs" / "DEVIATIONS.md").read_text(encoding="utf-8")

    final_kn_path = REPO_ROOT / "results" / "final" / "key_numbers.json"
    final_kn_text = final_kn_path.read_text(encoding="utf-8")
    final_kn = json.loads(final_kn_text)

    site_repo = REPO_ROOT.parent / "07_Website" / "trustfed-sdn-site"
    if site_repo.exists():
        assert (site_repo / "index.html").exists()
        site_kn_path = site_repo / "data" / "key_numbers.json"
        site_kn_text = site_kn_path.read_text(encoding="utf-8")
        assert site_kn_text == final_kn_text
        assert json.loads(site_kn_text) == final_kn


def test_sync_website_numbers_detects_drift_and_repairs(tmp_path: Path) -> None:
    """Verify website key_numbers sync detects drift, repairs it, and matches real site."""
    from scripts.sync_website_numbers import DEFAULT_DST, sync_key_numbers

    src = tmp_path / "src.json"
    dst = tmp_path / "site" / "data" / "key_numbers.json"
    src.write_text('{"r4_f1_pct": 76.04}\n', encoding="utf-8")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text('{"r4_f1_pct": 99.13}\n', encoding="utf-8")

    ok_before, _ = sync_key_numbers(src, dst, check_only=True)
    assert ok_before is False

    synced, _ = sync_key_numbers(src, dst, check_only=False)
    assert synced is True

    ok_after, _ = sync_key_numbers(src, dst, check_only=True)
    assert ok_after is True
    assert dst.read_text(encoding="utf-8") == src.read_text(encoding="utf-8")

    if DEFAULT_DST.parent.exists():
        real_ok, real_msg = sync_key_numbers(check_only=True)
        assert real_ok is True, real_msg
