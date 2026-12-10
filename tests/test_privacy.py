"""Unit tests for Step 05 Adaptive Per-Tenant Differential Privacy (`tests/test_privacy.py`)."""

from __future__ import annotations

import numpy as np
import torch

from trustfed.aggregation import SecureAggregator
from trustfed.fl import FLServer
from trustfed.models import build_model
from trustfed.privacy import (
    DPConfig,
    DPFLClient,
    DPStandardScaler,
    RDPAccountant,
    add_gaussian_noise,
    allocate_budgets,
    calibrate_noise_multiplier,
    clip_and_sum_per_sample_grads,
    compute_data_driven_sensitivity_scores,
    compute_epsilon,
    compute_per_sample_grads,
    compute_sensitivity_scores,
    evaluate_gradient_inversion_defenses,
    evaluate_membership_inference,
    functional_gru_forward,
    run_lira_attack,
    train_shadow_classifier,
)
from trustfed.verify import create_local_tenant_agents


def test_rdp_accountant_monotonicity_and_calibration() -> None:
    """Verify RDP accountant output is strictly monotonic in steps and decreases with sigma."""
    acc = RDPAccountant()
    q = 0.05
    sigma = 1.5
    delta = 1e-5

    eps_history: list[float] = []
    for _ in range(10):
        acc.step(q, sigma, num_steps=5)
        eps_history.append(acc.get_epsilon(delta))

    # Monotonically increasing with number of steps/rounds
    for prev, curr in zip(eps_history[:-1], eps_history[1:], strict=True):
        assert curr > prev > 0.0

    # Higher noise multiplier yields smaller epsilon
    e_low_noise = compute_epsilon(q=0.05, noise_multiplier=1.0, steps=100, delta=delta)
    e_high_noise = compute_epsilon(q=0.05, noise_multiplier=2.5, steps=100, delta=delta)
    assert e_low_noise > e_high_noise > 0.0

    # Calibration finds sigma whose achieved epsilon is <= target_epsilon and close to target
    target_eps = 2.0
    cal_sigma = calibrate_noise_multiplier(target_eps, q=0.05, steps=120, delta=delta)
    achieved_eps = compute_epsilon(q=0.05, noise_multiplier=cal_sigma, steps=120, delta=delta)
    assert achieved_eps <= target_eps + 1e-3
    assert achieved_eps >= target_eps * 0.95


def test_per_sample_gradient_clipping_bounds_norm() -> None:
    """Verify per-sample gradient clipping bounds every sample's L2 norm to <= C."""
    model = build_model(
        "gru",
        input_dim=8,
        num_classes=2,
        hidden_dim=16,
        num_layers=2,
        dropout=0.0,
        seq_mode="single_step",
        num_chunks=1,
    )
    params = {k: v.detach() for k, v in model.named_parameters()}
    x = torch.randn(16, 8) * 5.0
    y = torch.randint(0, 2, (16,))

    # Verify functional_gru_forward matches GRUClassifier.forward
    with torch.no_grad():
        ref_logits = model(x)
        func_logits = functional_gru_forward(model, params, x)
        assert torch.allclose(ref_logits, func_logits, atol=1e-5)

    per_sample = compute_per_sample_grads(model, params, x, y)
    clip_norm = 0.75

    # Check single-sample clipped norm bound by testing 1-sample batches
    for idx in range(4):
        single_ps = {k: v[idx : idx + 1] for k, v in per_sample.items()}
        summed_single, orig_norm = clip_and_sum_per_sample_grads(single_ps, clip_norm)
        clipped_sq = sum(float(t.pow(2).sum().item()) for t in summed_single.values())
        clipped_l2 = float(np.sqrt(clipped_sq))
        assert clipped_l2 <= clip_norm + 1e-5
        if float(orig_norm[0].item()) > clip_norm:
            assert np.isclose(clipped_l2, clip_norm, atol=1e-4)


def test_gaussian_noise_scale_matches_formula() -> None:
    """Verify added Gaussian noise empirical std matches sigma * C."""
    zero_grad = {"w": torch.zeros(20000, dtype=torch.float32)}
    sigma = 1.8
    clip_c = 1.25
    gen = torch.Generator(device="cpu")
    gen.manual_seed(12345)

    noisy = add_gaussian_noise(
        zero_grad, noise_multiplier=sigma, max_grad_norm=clip_c, generator=gen
    )
    empirical_std = float(noisy["w"].std().item())
    expected_std = sigma * clip_c
    assert abs(empirical_std - expected_std) / expected_std < 0.03


def test_sensitivity_scores_and_budget_sum_constraint() -> None:
    """Verify sensitivity scores in [0.5, 1.0], budget sum, and inverse-sensitivity ordering."""
    rng = np.random.default_rng(42)
    tenant_labels = {
        "tenant_1_finance": np.concatenate(
            [
                np.zeros(700, dtype=np.int64),
                np.full(250, 4, dtype=np.int64),
                np.full(50, 7, dtype=np.int64),
            ]
        ),
        "tenant_2_healthcare": np.concatenate(
            [
                np.zeros(600, dtype=np.int64),
                np.full(380, 1, dtype=np.int64),
                np.full(20, 6, dtype=np.int64),
            ]
        ),
        "tenant_3_education": rng.integers(0, 5, size=1000, dtype=np.int64),
    }
    sens = compute_sensitivity_scores(tenant_labels, num_classes=8)
    for ts in sens.values():
        assert 0.5 <= ts.score <= 1.0
    # Finance and Healthcare have higher domain profile (1.0) than Education (0.5)
    assert sens["tenant_1_finance"].score > sens["tenant_3_education"].score
    assert sens["tenant_2_healthcare"].score > sens["tenant_3_education"].score

    scores_map = {k: v.score for k, v in sens.items()}
    eps_total = 6.0
    adaptive_eps = allocate_budgets(scores_map, eps_total, policy="adaptive")
    uniform_eps = allocate_budgets(scores_map, eps_total, policy="uniform")

    assert np.isclose(sum(adaptive_eps.values()), eps_total, atol=1e-9)
    assert np.isclose(sum(uniform_eps.values()), eps_total, atol=1e-9)

    # Higher sensitivity score receives strictly smaller epsilon (stronger privacy)
    assert adaptive_eps["tenant_1_finance"] < adaptive_eps["tenant_3_education"]
    assert adaptive_eps["tenant_2_healthcare"] < adaptive_eps["tenant_3_education"]


def test_dp_fl_client_and_mia_evaluation() -> None:
    """Verify DPFLClient trains, tracks epsilon <= target, and MIA returns valid metrics."""
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(160, 6)).astype(np.float32)
    y_tr = (X_tr[:, 0] + X_tr[:, 1] > 0).astype(np.int64)
    X_te = rng.normal(size=(80, 6)).astype(np.float32)
    y_te = (X_te[:, 0] + X_te[:, 1] > 0).astype(np.int64)

    model = build_model(
        "gru",
        input_dim=6,
        num_classes=2,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        seq_mode="single_step",
        num_chunks=1,
    )
    dp_cfg = DPConfig(target_epsilon=4.0, delta=1e-5, max_grad_norm=1.0, expected_batch_size=32)
    client = DPFLClient(
        client_id="tenant_1_finance",
        client_index=0,
        model=model,
        X_train=X_tr,
        y_train=y_tr,
        dp_config=dp_cfg,
        rounds=2,
        local_epochs=1,
        X_test=X_te,
        y_test=y_te,
        device=torch.device("cpu"),
    )
    init_flat = model.get_flat_params()
    upd1 = client.local_train(init_flat, round_idx=1, local_epochs=1, lr=1e-3, seed=0)
    upd2 = client.local_train(upd1.flat_params, round_idx=2, local_epochs=1, lr=1e-3, seed=0)

    assert upd2.metadata["dp"] is True
    assert 0.0 < client.epsilon_spent <= 4.0 + 1e-2

    mia_res = evaluate_membership_inference(
        client.model,
        X_tr,
        y_tr,
        X_te,
        y_te,
        device=torch.device("cpu"),
    )
    assert 0.5 <= mia_res["mia_auc"] <= 1.0
    assert 0.5 <= mia_res["mia_accuracy"] <= 1.0


def test_p02_dp_scaler_and_end_to_end_accountant_composition() -> None:
    """Verify DPStandardScaler moments are bounded, finite, and compose cleanly with DPFLClient."""
    rng = np.random.default_rng(19)
    raw_t1 = rng.exponential(scale=5000.0, size=(600, 8)).astype(np.float64)
    raw_t1[:, 0] -= 1e4
    raw_t2 = rng.exponential(scale=8000.0, size=(700, 8)).astype(np.float64)
    raw_t2[:, 1] += 1e6

    acc_single = RDPAccountant()
    scaler_s = DPStandardScaler(epsilon_scaler=0.25, clip_bound=20.0, seed=1).fit_dp(
        raw_t1, accountant=acc_single
    )
    assert acc_single.steps == 3
    assert 0.0 < scaler_s.epsilon_spent_ <= 0.25 + 1e-3
    x_s = scaler_s.transform(raw_t1)
    assert np.isfinite(x_s).all()

    accs = {"t1": RDPAccountant(), "t2": RDPAccountant()}
    fed_scaler = DPStandardScaler.fit_federated_dp(
        {"t1": raw_t1, "t2": raw_t2},
        accountants=accs,
        epsilon_scaler=0.25,
        clip_bound=20.0,
        seed=5,
    )
    assert accs["t1"].steps == 3 and accs["t2"].steps == 3
    assert np.isfinite(fed_scaler.transform(raw_t1)).all()

    y_tr = (raw_t1[:, 0] > np.median(raw_t1[:, 0])).astype(np.int64)
    model = build_model(
        "gru",
        input_dim=8,
        num_classes=2,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        seq_mode="single_step",
        num_chunks=1,
    )
    dp_cfg = DPConfig(
        target_epsilon=4.0,
        delta=1e-5,
        max_grad_norm=1.0,
        expected_batch_size=64,
        steps_per_round=2,
    )
    client = DPFLClient(
        client_id="t1",
        client_index=0,
        model=model,
        X_train=fed_scaler.transform(raw_t1),
        y_train=y_tr,
        dp_config=dp_cfg,
        rounds=3,
        local_epochs=1,
        device=torch.device("cpu"),
        initial_accountant=accs["t1"],
    )
    assert client.planned_steps == 6
    init_flat = model.get_flat_params()
    for r in range(1, 4):
        client.local_train(init_flat, round_idx=r, lr=1e-3, seed=r)
    assert client.accountant.steps == 9  # 3 scaler + 6 DP-SGD steps
    assert client.epsilon_spent <= 4.0 + 1e-2


def test_l03_steps_per_round_and_server_momentum() -> None:
    """Verify server_momentum + DPFLClient(steps_per_round) compose cleanly with R4."""
    rng = np.random.default_rng(23)
    cids = ["c0", "c1", "c2"]
    agents, registry = create_local_tenant_agents(cids)
    clients = []
    for idx, cid in enumerate(cids):
        X = rng.normal(size=(128, 6)).astype(np.float32)
        y = (X[:, 0] > 0.0).astype(np.int64)
        X[y == 1] += 1.5
        cm = build_model(
            "gru",
            input_dim=6,
            num_classes=2,
            hidden_dim=16,
            num_layers=1,
            dropout=0.0,
            seq_mode="single_step",
            num_chunks=1,
        )
        dp_cfg = DPConfig(
            target_epsilon=4.0,
            delta=1e-5,
            max_grad_norm=1.0,
            expected_batch_size=32,
            steps_per_round=2,
        )
        c = DPFLClient(
            cid,
            idx,
            cm,
            X,
            y,
            dp_config=dp_cfg,
            rounds=2,
            local_epochs=1,
            X_test=X,
            y_test=y,
            device=torch.device("cpu"),
        )
        c._crypto_agent = agents[cid]
        clients.append(c)

    agg = SecureAggregator(robust_screening=True, registry=registry)
    g_model = build_model(
        "gru",
        input_dim=6,
        num_classes=2,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        seq_mode="single_step",
        num_chunks=1,
    )
    server = FLServer(
        g_model,
        clients,
        aggregator=agg,
        X_test=clients[0].X_test,
        y_test=clients[0].y_test,
        device=torch.device("cpu"),
        server_momentum=0.5,
    )
    hist = server.fit(rounds=2, local_epochs=1, batch_size=32, lr=5e-3, seed=0)
    assert hist["rounds"] == 2
    assert all(c.accountant.steps == 4 for c in clients)
    assert agg.last_verdict is not None and agg.last_verdict.ok is True


def test_p03_lira_and_gradient_inversion_attacks() -> None:
    """Verify LiRA shadow attack and DLG gradient inversion execute and rank defenses."""
    rng = np.random.default_rng(101)
    X_pool = rng.normal(0.0, 0.8, size=(80, 6)).astype(np.float32)
    y_pool = (X_pool[:, 0] + 0.7 * X_pool[:, 1] > 0.0).astype(np.int64)
    member_mask = np.zeros(80, dtype=bool)
    member_mask[:40] = True

    def _mk() -> torch.nn.Module:
        return build_model(
            "gru",
            input_dim=6,
            num_classes=2,
            hidden_dim=16,
            num_layers=1,
            dropout=0.0,
            seq_mode="single_step",
            num_chunks=1,
        )

    target = train_shadow_classifier(
        _mk,
        X_pool[member_mask],
        y_pool[member_mask],
        epochs=8,
        batch_size=16,
        lr=5e-3,
        seed=7,
        device=torch.device("cpu"),
    )
    lira = run_lira_attack(
        _mk,
        target,
        X_pool,
        y_pool,
        member_mask,
        num_shadow_models=6,
        shadow_epochs=8,
        shadow_batch_size=16,
        shadow_lr=5e-3,
        seed=11,
        device=torch.device("cpu"),
    )
    assert lira["num_shadow_models"] == 6
    assert 0.0 <= lira["lira_auc"] <= 1.0
    assert 0.0 <= lira["tpr_at_0_1pct_fpr"] <= 1.0
    assert 0.0 <= lira["tpr_at_1pct_fpr"] <= 1.0

    inv = evaluate_gradient_inversion_defenses(
        _mk().to(torch.device("cpu")),
        X_pool[:3],
        y_pool[:3],
        dp_sigmas=(0.0, 5.0),
        clip_norm=1.0,
        steps=60,
        seed=5,
        device=torch.device("cpu"),
    )
    assert (
        inv["plaintext_no_dp"]["feature_cosine_sim_mean"]
        > inv["secagg_masked"]["feature_cosine_sim_mean"]
    )
    assert inv["dp_sigma_5.0"]["reconstruction_mse_mean"] >= 0.0


def test_p04_data_driven_sensitivity_scores_and_ordering() -> None:
    """Verify data-driven sensitivity needs zero domain hints and protects smaller rare cohort."""
    rng = np.random.default_rng(77)
    labels = {
        "alpha": np.concatenate([np.zeros(120, dtype=np.int64), np.full(80, 5, dtype=np.int64)]),
        "beta": np.concatenate([np.zeros(900, dtype=np.int64), np.full(100, 1, dtype=np.int64)]),
        "gamma": rng.integers(0, 3, size=3000, dtype=np.int64),
    }
    sens = compute_data_driven_sensitivity_scores(labels, num_classes=6)
    for ts in sens.values():
        assert 0.5 <= ts.score <= 1.0
        assert ts.domain_profile == 0.0
    assert sens["alpha"].score > sens["gamma"].score
    alloc = allocate_budgets({k: v.score for k, v in sens.items()}, 9.0, policy="adaptive")
    assert np.isclose(sum(alloc.values()), 9.0, atol=1e-9)
    assert alloc["alpha"] < alloc["gamma"]
