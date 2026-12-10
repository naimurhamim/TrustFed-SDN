"""Unit tests for Step 04 robust aggregators (`tests/test_aggregation.py`)."""

from __future__ import annotations

import numpy as np
import torch

from trustfed.aggregation import (
    BulyanAggregator,
    CenteredClippingAggregator,
    CosineClusteringAggregator,
    FLAMEAggregator,
    FLTrustAggregator,
    FoolsGoldAggregator,
    KrumAggregator,
    MedianAggregator,
    MultiKrumAggregator,
    RFAAggregator,
    StaticWeightAggregator,
    TrimmedMeanAggregator,
    build_aggregator,
)
from trustfed.fl import ClientUpdate, serialize_tensor_payload
from trustfed.models import build_model


def _make_client_update(
    cid: str,
    global_flat: torch.Tensor,
    flat_params: torch.Tensor,
    num_samples: int = 100,
    train_loss: float = 0.2,
) -> ClientUpdate:
    delta = flat_params - global_flat
    wire = serialize_tensor_payload(flat_params, num_samples=num_samples, round_idx=1)
    return ClientUpdate(
        client_id=cid,
        flat_params=flat_params,
        flat_delta=delta,
        num_samples=num_samples,
        train_loss=train_loss,
        local_train_time_sec=0.02,
        upload_bytes=len(wire),
        round_idx=1,
    )


def test_trimmed_mean_beta_zero_equals_plain_mean() -> None:
    """Task 7: Trimmed mean with beta = 0 must equal the plain coordinate-wise mean."""
    g = torch.zeros(8, dtype=torch.float32)
    vecs = [
        torch.tensor([1.0, 2.0, -1.0, 0.5, 3.0, 4.0, -2.0, 1.5], dtype=torch.float32),
        torch.tensor([3.0, 4.0, 1.0, 1.5, 5.0, 2.0, 0.0, 2.5], dtype=torch.float32),
        torch.tensor([5.0, 0.0, 3.0, 2.5, 1.0, 6.0, 2.0, 3.5], dtype=torch.float32),
        torch.tensor([7.0, 6.0, 5.0, 3.5, 7.0, 0.0, 4.0, 0.5], dtype=torch.float32),
    ]
    updates = [_make_client_update(f"c{i}", g, v) for i, v in enumerate(vecs)]

    agg_zero = TrimmedMeanAggregator(beta=0.0)
    res = agg_zero.aggregate(g, updates)
    expected_mean = torch.stack(vecs, dim=0).mean(dim=0)
    assert torch.allclose(res.new_global_flat_params, expected_mean, atol=1e-6)


def test_trimmed_mean_and_median_on_known_outliers() -> None:
    """Task 7: Test each aggregator on toy vectors with known extreme outliers."""
    g = torch.zeros(5, dtype=torch.float32)
    honest_val = torch.tensor([1.0, -2.0, 3.0, 0.5, -1.5], dtype=torch.float32)

    # 8 honest clients near honest_val + 2 extreme outliers (+1e5 and -1e5) -> N = 10
    updates: list[ClientUpdate] = []
    for i in range(8):
        jitter = (float(i) - 3.5) * 0.01
        updates.append(_make_client_update(f"honest_{i}", g, honest_val + jitter))
    updates.append(_make_client_update("mal_high", g, torch.full((5,), 1e5, dtype=torch.float32)))
    updates.append(_make_client_update("mal_low", g, torch.full((5,), -1e5, dtype=torch.float32)))

    res_tm10 = TrimmedMeanAggregator(beta=0.1).aggregate(g, updates)
    res_tm20 = TrimmedMeanAggregator(beta=0.2).aggregate(g, updates)
    res_med = MedianAggregator().aggregate(g, updates)

    assert torch.allclose(res_tm10.new_global_flat_params, honest_val, atol=1e-4)
    assert torch.allclose(res_tm20.new_global_flat_params, honest_val, atol=1e-4)
    assert torch.allclose(res_med.new_global_flat_params, honest_val, atol=1e-4)


def test_clustering_removes_huge_and_sign_flipped_updates() -> None:
    """Task 7: A tenant that sends a huge update or sign-flipped update is removed by clustering."""
    g = torch.ones(10, dtype=torch.float32)
    base_delta = torch.tensor(
        [0.2, -0.3, 0.4, 0.1, -0.2, 0.5, -0.1, 0.3, 0.2, -0.4], dtype=torch.float32
    )

    updates: list[ClientUpdate] = []
    for i in range(8):
        scale = 1.0 + 0.05 * (i - 3.5)
        updates.append(_make_client_update(f"honest_{i}", g, g + scale * base_delta))

    # Malicious tenant 1: sends a huge update (50x magnitude)
    updates.append(_make_client_update("mal_huge", g, g + 50.0 * base_delta))
    # Malicious tenant 2: sends a sign-flipped update (-5x direction)
    updates.append(_make_client_update("mal_flip", g, g - 5.0 * base_delta))

    agg = CosineClusteringAggregator(
        max_norm_factor=2.5,
        clip_norm_factor=1.5,
        min_cosine_to_median=0.0,
        post_trim_beta=0.0,
    )
    res = agg.aggregate(g, updates)

    assert "mal_huge" in res.rejected_clients
    assert "mal_flip" in res.rejected_clients
    assert len(res.accepted_clients) == 8
    assert torch.allclose(res.new_global_flat_params, g + base_delta, atol=0.05)


def test_static_weight_aggregator_freezes_weights() -> None:
    """Verify StaticWeightAggregator calibrates once on validation data and freezes weights."""
    model = build_model("dnn", input_dim=6, num_classes=2, hidden_dim=8, num_layers=1, dropout=0.0)
    g = model.get_flat_params()
    X_val = np.random.default_rng(0).standard_normal((64, 6)).astype(np.float32)
    y_val = np.array([0] * 32 + [1] * 32, dtype=np.int64)

    u1 = _make_client_update("t1", g, g + 0.01, num_samples=200)
    u2 = _make_client_update("t2", g, g - 0.01, num_samples=100)

    agg = build_aggregator("static_weight", val_model=model, X_val=X_val, y_val=y_val)
    assert isinstance(agg, StaticWeightAggregator)

    r1 = agg.aggregate(g, [u1, u2])
    frozen_after_r1 = dict(r1.weights)
    assert abs(sum(frozen_after_r1.values()) - 1.0) < 1e-6

    # Even if num_samples changes in round 2, frozen_weights remain locked
    u1_r2 = _make_client_update("t1", g, g + 0.5, num_samples=10)
    u2_r2 = _make_client_update("t2", g, g - 0.5, num_samples=990)
    r2 = agg.aggregate(g, [u1_r2, u2_r2])
    assert r2.weights == frozen_after_r1


def test_sota_aggregators_reject_extreme_outliers() -> None:
    """Verify Krum, Multi-Krum, Bulyan, RFA, CenteredClipping, and FLAME survive 20% outliers."""
    g = torch.zeros(12, dtype=torch.float32)
    honest_val = torch.linspace(-1.0, 2.0, steps=12, dtype=torch.float32)
    updates: list[ClientUpdate] = []
    for i in range(8):
        jitter = (float(i) - 3.5) * 0.01
        updates.append(_make_client_update(f"honest_{i}", g, honest_val + jitter))
    updates.append(_make_client_update("mal_high", g, torch.full((12,), 1e4, dtype=torch.float32)))
    updates.append(_make_client_update("mal_low", g, torch.full((12,), -1e4, dtype=torch.float32)))

    for agg_name, kwargs in (
        ("krum", {"byzantine_fraction": 0.2}),
        ("multi_krum", {"byzantine_fraction": 0.2}),
        ("bulyan", {"byzantine_fraction": 0.2}),
        ("rfa", {"max_iter": 10}),
        ("centered_clipping", {"clip_factor": 1.5, "num_iters": 4}),
        ("flame", {"noise_scale": 0.0}),
    ):
        agg = build_aggregator(agg_name, **kwargs)
        assert isinstance(
            agg,
            (
                KrumAggregator,
                MultiKrumAggregator,
                BulyanAggregator,
                RFAAggregator,
                CenteredClippingAggregator,
                FLAMEAggregator,
            ),
        )
        res = agg.aggregate(g, updates)
        assert torch.allclose(res.new_global_flat_params, honest_val, atol=0.15), agg_name


def test_foolsgold_suppresses_sybil_clones() -> None:
    """Verify FoolsGold suppresses near-identical Sybil clones below 10% of honest weight."""
    g = torch.zeros(16, dtype=torch.float32)
    fg = build_aggregator("foolsgold")
    assert isinstance(fg, FoolsGoldAggregator)

    hon_dirs = [
        torch.tensor([1.0 if j % 3 == 0 else 0.0 for j in range(16)], dtype=torch.float32),
        torch.tensor([1.0 if j % 3 == 1 else 0.0 for j in range(16)], dtype=torch.float32),
        torch.tensor([1.0 if j % 3 == 2 else 0.0 for j in range(16)], dtype=torch.float32),
    ]
    sybil_base = torch.ones(16, dtype=torch.float32) * -1.0

    last_res = None
    for r in range(1, 4):
        ups = [
            _make_client_update(f"hon_{i}", g, g + d * (0.2 + 0.05 * r))
            for i, d in enumerate(hon_dirs)
        ]
        for s_idx in range(3):
            ups.append(
                _make_client_update(
                    f"syb_{s_idx}",
                    g,
                    g + sybil_base + 1e-4 * (s_idx + 1),
                )
            )
        last_res = fg.aggregate(g, ups)

    assert last_res is not None
    hon_mean_w = float(np.mean([last_res.weights[f"hon_{i}"] for i in range(3)]))
    for s_idx in range(3):
        assert last_res.weights[f"syb_{s_idx}"] < 0.1 * hon_mean_w
        assert f"syb_{s_idx}" in last_res.rejected_clients


def test_fltrust_survives_majority_byzantine() -> None:
    """Verify FLTrust rejects 60% sign-flipped Byzantine updates via clean root direction."""
    rng = np.random.default_rng(21)
    X_root = rng.normal(size=(80, 6)).astype(np.float32)
    y_root = (X_root[:, 0] > 0.0).astype(np.int64)
    root_model = build_model(
        "dnn", input_dim=6, num_classes=2, hidden_dim=8, num_layers=1, dropout=0.0
    )
    g = root_model.get_flat_params()

    fltrust = build_aggregator(
        "fltrust",
        root_model=root_model,
        X_root=X_root,
        y_root=y_root,
        root_epochs=3,
        root_lr=5e-3,
        device=torch.device("cpu"),
    )
    assert isinstance(fltrust, FLTrustAggregator)
    true_root_delta = fltrust._compute_root_delta(g, 1).to(torch.float32)
    assert float(torch.linalg.vector_norm(true_root_delta).item()) > 1e-4

    # 4 honest aligned updates + 6 opposing malicious updates (60% Byzantine!)
    updates = [_make_client_update(f"hon_{i}", g, g + true_root_delta) for i in range(4)]
    for m in range(6):
        updates.append(_make_client_update(f"mal_{m}", g, g - 5.0 * true_root_delta))

    res = fltrust.aggregate(g, updates)
    assert len(res.rejected_clients) == 6
    assert set(res.accepted_clients) == {f"hon_{i}" for i in range(4)}
    agg_delta = res.new_global_flat_params - g
    assert float(torch.dot(agg_delta, true_root_delta).item()) > 0.0


def test_adaptive_cosine_clustering_non_iid_and_attack() -> None:
    """Verify clustering_adaptive retains skewed honest updates while rejecting true outliers."""
    torch.manual_seed(7)
    g = torch.zeros(32, dtype=torch.float32)
    u0 = torch.zeros(32, dtype=torch.float32)
    u0[:8] = 1.0
    u0 = u0 / torch.linalg.vector_norm(u0)

    # Create 6 core-aligned honest clients + 2 skewed honest clients (cos = -0.15)
    orth1 = torch.zeros(32, dtype=torch.float32)
    orth1[8:16] = 1.0
    orth1 = orth1 / torch.linalg.vector_norm(orth1)
    orth2 = torch.zeros(32, dtype=torch.float32)
    orth2[16:24] = 1.0
    orth2 = orth2 / torch.linalg.vector_norm(orth2)

    updates = []
    # Mix directions so MAD of cosines spans [-0.15, +0.9]
    hon_deltas = [
        u0 * 0.4,
        (0.85 * u0 + 0.52 * orth1) * 0.4,
        (0.85 * u0 - 0.52 * orth1) * 0.4,
        (0.45 * u0 + 0.89 * orth2) * 0.4,
        (0.25 * u0 + 0.97 * orth1) * 0.4,
        (0.10 * u0 + 0.99 * orth2) * 0.4,
        (-0.14 * u0 + 0.99 * orth1) * 0.4,
        (-0.14 * u0 + 0.99 * orth2) * 0.4,
    ]
    for i, d in enumerate(hon_deltas):
        updates.append(_make_client_update(f"hon_{i}", g, g + d))

    updates.append(_make_client_update("mal_scale", g, g + 10.0 * u0))
    updates.append(_make_client_update("mal_flip", g, g - 1.0 * u0))

    agg_adap = build_aggregator("clustering_adaptive", post_trim_beta=0.0)
    res_adap = agg_adap.aggregate(g, updates)
    assert "mal_scale" in res_adap.rejected_clients
    assert "mal_flip" in res_adap.rejected_clients
    assert "hon_6" in res_adap.accepted_clients
    assert "hon_7" in res_adap.accepted_clients
