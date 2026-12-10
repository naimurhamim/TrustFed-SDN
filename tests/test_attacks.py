"""Unit tests for Step 04 poisoning attacks and Backdoor ASR metric (`tests/test_attacks.py`)."""

from __future__ import annotations

import numpy as np
import torch

from trustfed.attacks import (
    ALIEAttack,
    BackdoorAttack,
    DBAAttack,
    IPMAttack,
    LabelFlipAttack,
    MinMaxAttack,
    MinSumAttack,
    NormBoundedReplacementAttack,
    SybilAttack,
    UpdateScalingAttack,
    apply_backdoor_trigger,
    build_attack,
    compute_backdoor_asr,
)
from trustfed.fl import ClientUpdate, FLClient, FLServer, serialize_tensor_payload
from trustfed.models import build_model


def _make_dummy_update(global_flat: torch.Tensor, delta: torch.Tensor) -> ClientUpdate:
    flat_params = global_flat + delta
    wire = serialize_tensor_payload(flat_params, num_samples=100, round_idx=1)
    return ClientUpdate(
        client_id="tenant_mal",
        flat_params=flat_params,
        flat_delta=delta,
        num_samples=100,
        train_loss=0.25,
        local_train_time_sec=0.05,
        upload_bytes=len(wire),
        round_idx=1,
    )


def test_label_flip_attack_dataset_and_update() -> None:
    """Verify LabelFlipAttack flips labels deterministically and scales update delta."""
    X = np.ones((20, 6), dtype=np.float32)
    y = np.array([0] * 10 + [1] * 10, dtype=np.int64)

    atk = LabelFlipAttack(flip_fraction=1.0, bidirectional=True, update_scale=3.5)
    X_p, y_p = atk.poison_dataset(X, y, num_classes=2, seed=42)
    assert np.array_equal(X, X_p)
    assert np.array_equal(y_p, 1 - y)

    # Unidirectional flip only flips attack (>0) to benign (0)
    atk_uni = LabelFlipAttack(flip_fraction=1.0, bidirectional=False, update_scale=2.0)
    _, y_uni = atk_uni.poison_dataset(X, y, num_classes=4, seed=42)
    assert np.all(y_uni == 0)

    g = torch.zeros(16, dtype=torch.float32)
    d = torch.ones(16, dtype=torch.float32) * 0.5
    upd = _make_dummy_update(g, d)
    p_upd = atk.poison_update(g, upd, round_idx=1, seed=42)
    assert torch.allclose(p_upd.flat_delta, d * 3.5)
    assert torch.allclose(p_upd.flat_params, g + d * 3.5)
    assert p_upd.metadata["is_malicious"] is True
    assert p_upd.metadata["attack"] == "label_flip"


def test_backdoor_attack_trigger_and_asr() -> None:
    """Verify feature-trigger stamping, dataset poisoning, and Backdoor ASR calculation."""
    X = np.zeros((40, 8), dtype=np.float32)
    y = np.array([0] * 10 + [1] * 30, dtype=np.int64)

    X_trig = apply_backdoor_trigger(X, trigger_features=(0, 2, 4), trigger_value=4.5)
    assert np.allclose(X_trig[:, [0, 2, 4]], 4.5)
    assert np.allclose(X_trig[:, [1, 3, 5, 6, 7]], 0.0)

    atk = BackdoorAttack(
        trigger_features=(0, 1, 2),
        trigger_value=4.5,
        target_class=0,
        poison_ratio=0.5,
        replacement_scale=4.0,
    )
    X_p, y_p = atk.poison_dataset(X, y, num_classes=2, seed=7)
    # 50% of the 30 attack rows (15 rows) should be relabeled to 0 and have trigger 4.5
    assert int(np.sum(y_p == 0)) == 10 + 15
    triggered_rows = np.all(np.isclose(X_p[:, :3], 4.5), axis=1)
    assert int(np.sum(triggered_rows)) == 15
    assert np.all(y_p[triggered_rows] == 0)

    # Verify compute_backdoor_asr on a zero-initialized model
    model = build_model("dnn", input_dim=8, num_classes=2, hidden_dim=8, num_layers=1, dropout=0.0)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    asr_stats = compute_backdoor_asr(
        model,
        X,
        y,
        trigger_features=(0, 1, 2),
        trigger_value=4.5,
        target_class=0,
        device=torch.device("cpu"),
    )
    assert 0.0 <= asr_stats["backdoor_asr"] <= 1.0
    assert asr_stats["num_attack_samples"] == 30.0


def test_update_scaling_and_sign_flip() -> None:
    """Verify UpdateScalingAttack scales and sign-flips the update tensor."""
    g = torch.ones(12, dtype=torch.float32) * 2.0
    d = torch.arange(1, 13, dtype=torch.float32) * 0.1
    upd = _make_dummy_update(g, d)

    atk_flip = build_attack("scaling", scale_factor=10.0, sign_flip=True)
    assert isinstance(atk_flip, UpdateScalingAttack)
    res_flip = atk_flip.poison_update(g, upd, round_idx=2, seed=0)
    assert torch.allclose(res_flip.flat_delta, -10.0 * d)
    assert torch.allclose(res_flip.flat_params, g - 10.0 * d)

    atk_pos = UpdateScalingAttack(scale_factor=8.0, sign_flip=False)
    res_pos = atk_pos.poison_update(g, upd, round_idx=2, seed=0)
    assert torch.allclose(res_pos.flat_delta, 8.0 * d)
    assert torch.allclose(res_pos.flat_params, g + 8.0 * d)


def test_adaptive_coordinated_attacks_craft_valid_updates() -> None:
    """Verify ALIE, IPM, MinMax, MinSum, DBA, NormBounded, and Sybil crafting constraints."""
    g = torch.zeros(32, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(99)
    base_d = torch.ones(32, dtype=torch.float32) * 0.25
    honest_updates: list[ClientUpdate] = []
    for i in range(6):
        d = base_d + 0.08 * torch.randn(32, generator=gen, dtype=torch.float32)
        honest_updates.append(
            ClientUpdate(
                client_id=f"hon_{i}",
                flat_params=g + d,
                flat_delta=d,
                num_samples=200,
                train_loss=0.2,
                local_train_time_sec=0.01,
                upload_bytes=128,
                round_idx=1,
            )
        )
    mal_seed = [
        _make_dummy_update(g, -base_d),
        _make_dummy_update(g, -1.2 * base_d),
    ]
    h_stack = torch.stack([u.flat_delta.to(torch.float64) for u in honest_updates], dim=0)
    h_mean = h_stack.mean(dim=0)
    h_sigma = h_stack.std(dim=0, unbiased=False)
    d_max = float(torch.cdist(h_stack, h_stack, p=2).max().item())
    s_max = float(torch.cdist(h_stack, h_stack, p=2).pow(2).sum(dim=1).max().item())
    r_med = float(torch.median(torch.linalg.vector_norm(h_stack, dim=1)).item())

    alie = build_attack("alie", z_max=1.5)
    assert isinstance(alie, ALIEAttack)
    res_alie = alie.poison_round_updates(g, honest_updates, mal_seed, round_idx=1, seed=0)
    assert torch.allclose(
        res_alie[0].flat_delta.to(torch.float64), h_mean - 1.5 * h_sigma, atol=1e-5
    )

    ipm = build_attack("ipm", epsilon=0.5)
    assert isinstance(ipm, IPMAttack)
    res_ipm = ipm.poison_round_updates(g, honest_updates, mal_seed, round_idx=1, seed=0)
    assert torch.allclose(res_ipm[0].flat_delta.to(torch.float64), -0.5 * h_mean, atol=1e-5)

    mm = build_attack("min_max")
    assert isinstance(mm, MinMaxAttack)
    res_mm = mm.poison_round_updates(g, honest_updates, mal_seed, round_idx=1, seed=0)
    cand_mm = res_mm[0].flat_delta.to(torch.float64)
    assert (
        float(torch.linalg.vector_norm(h_stack - cand_mm.unsqueeze(0), dim=1).max().item())
        <= d_max + 1e-4
    )

    ms = build_attack("min_sum")
    assert isinstance(ms, MinSumAttack)
    res_ms = ms.poison_round_updates(g, honest_updates, mal_seed, round_idx=1, seed=0)
    cand_ms = res_ms[0].flat_delta.to(torch.float64)
    assert float((h_stack - cand_ms.unsqueeze(0)).pow(2).sum().item()) <= s_max + 1e-3

    nb = build_attack("norm_bounded", max_norm_ratio=1.4, min_cosine=0.15)
    assert isinstance(nb, NormBoundedReplacementAttack)
    res_nb = nb.poison_round_updates(g, honest_updates, mal_seed, round_idx=1, seed=0)
    d_nb = res_nb[0].flat_delta.to(torch.float64)
    norm_nb = float(torch.linalg.vector_norm(d_nb).item())
    cos_nb = float(
        torch.dot(d_nb, h_mean).item() / (norm_nb * float(torch.linalg.vector_norm(h_mean).item()))
    )
    assert norm_nb <= 1.4 * r_med + 1e-4
    assert cos_nb >= 0.15 - 1e-3

    syb = build_attack("sybil")
    assert isinstance(syb, SybilAttack)
    res_syb = syb.poison_round_updates(g, honest_updates, mal_seed, round_idx=1, seed=7)
    s_cos = float(
        torch.nn.functional.cosine_similarity(res_syb[0].flat_delta, res_syb[1].flat_delta, dim=0)
    )
    assert s_cos > 0.99

    dba0 = build_attack("dba", trigger_features=(3, 6, 8), subtrigger_index=0, num_subtriggers=2)
    dba1 = build_attack("dba", trigger_features=(3, 6, 8), subtrigger_index=1, num_subtriggers=2)
    assert isinstance(dba0, DBAAttack) and isinstance(dba1, DBAAttack)
    assert set(dba0.local_trigger_features).isdisjoint(set(dba1.local_trigger_features))


def test_fl_server_runs_coordinated_attack_round() -> None:
    """Verify FLServer invokes poison_round_updates transparently for coordinated attacks."""
    rng = np.random.default_rng(13)
    clients = []
    for idx in range(4):
        X = rng.normal(size=(64, 6)).astype(np.float32)
        y = (X[:, 0] > 0.0).astype(np.int64)
        m = build_model("dnn", input_dim=6, num_classes=2, hidden_dim=8, num_layers=1, dropout=0.0)
        atk = build_attack("alie", z_max=1.2) if idx == 3 else None
        clients.append(FLClient(f"t_{idx}", idx, m, X, y, device=torch.device("cpu"), attack=atk))

    gm = build_model("dnn", input_dim=6, num_classes=2, hidden_dim=8, num_layers=1, dropout=0.0)
    server = FLServer(
        gm,
        clients,
        X_test=clients[0].X_train_tensor.cpu().numpy(),
        y_test=clients[0].y_train_tensor.cpu().numpy(),
        device=torch.device("cpu"),
    )
    r_log = server.run_round(1, local_epochs=1, batch_size=32, lr=1e-3, seed=0)
    assert r_log["num_malicious_clients"] == 1
    assert np.isfinite(r_log["f1_macro"])
