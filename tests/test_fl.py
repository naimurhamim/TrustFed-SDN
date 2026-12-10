"""Unit tests for Step 03 Federated Learning simulation core and FedAvg baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sim.run_experiment import run_experiment_from_config
from trustfed.fl import (
    ClientUpdate,
    FedAvgAggregator,
    FLClient,
    FLServer,
    deserialize_tensor_payload,
    serialize_tensor_payload,
)
from trustfed.models import build_model, set_all_seeds


def test_serialize_and_deserialize_tensor_payload_exact_bytes() -> None:
    """Verify actual wire serialization byte count (`24 + 4 * numel`) and lossless round-trip."""
    vec = torch.tensor([1.25, -3.5, 0.0, 42.125, -100.75], dtype=torch.float32)
    payload = serialize_tensor_payload(vec, num_samples=1500, round_idx=7)

    assert isinstance(payload, bytes)
    assert len(payload) == 24 + 4 * vec.numel()

    recovered, num_samples, round_idx = deserialize_tensor_payload(payload)
    assert num_samples == 1500
    assert round_idx == 7
    assert torch.equal(vec, recovered)


def test_fedavg_aggregator_matches_manual_weighted_mean() -> None:
    """Verify `FedAvgAggregator` equals a manual sample-count weighted mean on a toy example."""
    global_params = torch.zeros(4, dtype=torch.float32)

    w1 = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    w2 = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32)
    w3 = torch.tensor([100.0, 200.0, 300.0, 400.0], dtype=torch.float32)

    updates = [
        ClientUpdate(
            client_id="tenant_1",
            flat_params=w1,
            flat_delta=w1 - global_params,
            num_samples=10,
            train_loss=0.5,
            local_train_time_sec=0.01,
            upload_bytes=40,
            round_idx=1,
        ),
        ClientUpdate(
            client_id="tenant_2",
            flat_params=w2,
            flat_delta=w2 - global_params,
            num_samples=30,
            train_loss=0.4,
            local_train_time_sec=0.02,
            upload_bytes=40,
            round_idx=1,
        ),
        ClientUpdate(
            client_id="tenant_3",
            flat_params=w3,
            flat_delta=w3 - global_params,
            num_samples=60,
            train_loss=0.3,
            local_train_time_sec=0.03,
            upload_bytes=40,
            round_idx=1,
        ),
    ]

    agg = FedAvgAggregator()
    res = agg.aggregate(global_params, updates)

    expected = 0.10 * w1 + 0.30 * w2 + 0.60 * w3
    assert torch.allclose(res.new_global_flat_params, expected, atol=1e-6, rtol=1e-6)
    assert pytest.approx(res.weights["tenant_1"]) == 0.10
    assert pytest.approx(res.weights["tenant_2"]) == 0.30
    assert pytest.approx(res.weights["tenant_3"]) == 0.60
    assert res.accepted_clients == ["tenant_1", "tenant_2", "tenant_3"]
    assert res.rejected_clients == []


def test_fl_server_determinism_same_seed() -> None:
    """Verify two FLServer runs with the same seed produce bit-for-bit identical parameters."""
    rng = np.random.default_rng(123)
    input_dim = 12
    num_classes = 2
    X_test = rng.standard_normal((80, input_dim)).astype(np.float32)
    y_test = rng.integers(0, num_classes, size=80, dtype=np.int64)

    tenant_data = [
        (
            f"tenant_{i + 1}",
            rng.standard_normal((64 + 16 * i, input_dim)).astype(np.float32),
            rng.integers(0, num_classes, size=64 + 16 * i, dtype=np.int64),
        )
        for i in range(3)
    ]

    def _run_once(seed_val: int) -> tuple[torch.Tensor, dict]:
        set_all_seeds(seed_val)
        device = torch.device("cpu")
        g_model = build_model(
            "gru",
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=16,
            num_layers=1,
            dropout=0.0,
            seq_mode="single_step",
        ).to(device)
        init_flat = g_model.get_flat_params()

        clients = []
        for idx, (cid, X_tr, y_tr) in enumerate(tenant_data):
            c_model = build_model(
                "gru",
                input_dim=input_dim,
                num_classes=num_classes,
                hidden_dim=16,
                num_layers=1,
                dropout=0.0,
                seq_mode="single_step",
            ).to(device)
            c_model.set_flat_params(init_flat)
            clients.append(
                FLClient(
                    client_id=cid,
                    client_index=idx,
                    model=c_model,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_test[:25],
                    y_test=y_test[:25],
                    device=device,
                )
            )

        server = FLServer(
            global_model=g_model,
            clients=clients,
            aggregator=FedAvgAggregator(),
            X_test=X_test,
            y_test=y_test,
            device=device,
        )
        out = server.fit(rounds=4, local_epochs=2, batch_size=32, lr=1e-3, seed=seed_val)
        return server.get_global_flat_params(), out

    flat_a, res_a = _run_once(42)
    flat_b, res_b = _run_once(42)
    flat_c, _ = _run_once(99)

    assert torch.equal(flat_a, flat_b)
    assert res_a["final_metrics"]["f1_macro"] == res_b["final_metrics"]["f1_macro"]
    assert res_a["total_comm_bytes"] == res_b["total_comm_bytes"]
    assert res_a["bytes_per_round"] == 3 * 2 * (24 + 4 * flat_a.numel())
    assert not torch.equal(flat_a, flat_c)


def test_runner_reproduces_saved_result(tmp_path: Path) -> None:
    """Verify `sim/run_experiment.py` reproduces a saved result identically."""
    out_dir_1 = tmp_path / "run1"
    out_dir_2 = tmp_path / "run2"

    base_cfg = {
        "experiment_id": "test_repro_insdn",
        "dataset": "insdn",
        "task": "binary",
        "partition_type": "natural",
        "num_tenants": 3,
        "aggregator": "fedavg",
        "rounds": 2,
        "local_epochs": 1,
        "batch_size": 256,
        "lr": 1e-3,
        "seeds": [0],
        "max_train_samples": 600,
        "eval_every": 1,
        "eval_per_tenant_every": 2,
        "model": {
            "type": "gru",
            "hidden_dim": 16,
            "num_layers": 1,
            "dropout": 0.0,
            "seq_mode": "single_step",
            "num_chunks": 1,
        },
    }

    cfg1 = {**base_cfg, "output_dir": str(out_dir_1)}
    cfg2 = {**base_cfg, "output_dir": str(out_dir_2)}

    res1 = run_experiment_from_config(cfg1, device=torch.device("cpu"))
    res2 = run_experiment_from_config(cfg2, device=torch.device("cpu"))

    saved1 = json.loads((out_dir_1 / "summary_test_repro_insdn.json").read_text(encoding="utf-8"))
    saved2 = json.loads((out_dir_2 / "summary_test_repro_insdn.json").read_text(encoding="utf-8"))

    assert saved1["metrics"]["f1_macro"]["mean"] == saved2["metrics"]["f1_macro"]["mean"]
    assert saved1["metrics"]["accuracy"]["mean"] == saved2["metrics"]["accuracy"]["mean"]
    assert (
        saved1["metrics"]["bytes_per_round"]["mean"] == saved2["metrics"]["bytes_per_round"]["mean"]
    )
    assert torch.equal(
        res1["seed_runs"][0]["global_final_flat_params"],
        res2["seed_runs"][0]["global_final_flat_params"],
    )


def _make_noniid_toy_clients_data(
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    shards = []
    X_all, y_all = [], []
    # Covariate shift across clients while remaining globally separable (>0.85 global F1)
    for _k, shift in enumerate([-0.6, 0.0, 0.6]):
        c_shift = np.array(
            [shift, -shift, shift * 0.5, -shift * 0.5, 0.0, 0.0, shift, -shift],
            dtype=np.float32,
        )
        X0 = rng.normal(loc=-1.2, scale=0.55, size=(60, 8)).astype(np.float32) + c_shift
        X1 = rng.normal(loc=1.2, scale=0.55, size=(60, 8)).astype(np.float32) + c_shift
        X_k = np.vstack([X0, X1])
        y_k = np.array([0] * 60 + [1] * 60, dtype=np.int64)
        perm = rng.permutation(len(X_k))
        X_k, y_k = X_k[perm], y_k[perm]
        shards.append((X_k[:90], y_k[:90], X_k[90:], y_k[90:]))
        X_all.append(X_k[90:])
        y_all.append(y_k[90:])
    return np.vstack(X_all), np.concatenate(y_all), shards


def test_personalized_fl_methods_fedprox_fedadam_scaffold_ditto_fedbn() -> None:
    """Verify FedProx, FedAdam, SCAFFOLD, Ditto, and FedBN mechanics & wire sizes."""
    from trustfed.fl import (
        DittoClient,
        FedAdamAggregator,
        FedBNAggregator,
        FedBNClient,
        FedProxClient,
        SCAFFOLDClient,
        SCAFFOLDServer,
        evaluate_personalized_cohort,
        get_norm_param_mask,
    )

    cpu = torch.device("cpu")
    X_te, y_te, shards = _make_noniid_toy_clients_data()

    def _build_gru(norm_type: str = "layernorm") -> torch.nn.Module:
        set_all_seeds(0)
        return build_model(
            "gru",
            input_dim=8,
            num_classes=2,
            hidden_dim=24,
            num_layers=1,
            dropout=0.0,
            seq_mode="single_step",
            norm_type=norm_type,
        ).to(cpu)

    # 1. FedProx + FedAdam
    g_prox = _build_gru()
    c_prox = [
        FedProxClient(
            f"t_{i}", i, _build_gru(), xtr, ytr, X_test=xte, y_test=yte, device=cpu, prox_mu=0.05
        )
        for i, (xtr, ytr, xte, yte) in enumerate(shards)
    ]
    srv_adam = FLServer(
        g_prox,
        c_prox,
        aggregator=FedAdamAggregator(server_lr=0.05, tau=1e-2),
        X_test=X_te,
        y_test=y_te,
        device=cpu,
    )
    res_adam = srv_adam.fit(rounds=6, local_epochs=2, batch_size=32, lr=5e-3, seed=0)
    assert res_adam["final_metrics"]["f1_macro"] > 0.70

    # 2. SCAFFOLD (SGD + Option II control variates)
    g_scaf = _build_gru()
    c_scaf = [
        SCAFFOLDClient(f"t_{i}", i, _build_gru(), xtr, ytr, X_test=xte, y_test=yte, device=cpu)
        for i, (xtr, ytr, xte, yte) in enumerate(shards)
    ]
    srv_scaf = SCAFFOLDServer(g_scaf, c_scaf, X_test=X_te, y_test=y_te, device=cpu)
    res_scaf = srv_scaf.fit(rounds=5, local_epochs=2, batch_size=32, lr=0.05, seed=0)
    assert not torch.allclose(srv_scaf.server_control, torch.zeros_like(srv_scaf.server_control))
    assert res_scaf["final_metrics"]["f1_macro"] > 0.70
    # Upload carries w + delta_c (2x full parameter payload)
    expected_w_bytes = 24 + 4 * g_scaf.count_parameters()
    assert res_scaf["bytes_per_round"] == 3 * 2 * (2 * expected_w_bytes)

    # 3. Ditto personalized models stay private & specialize per tenant
    g_dit = _build_gru()
    c_dit = [
        DittoClient(
            f"t_{i}",
            i,
            _build_gru(),
            xtr,
            ytr,
            X_test=xte,
            y_test=yte,
            device=cpu,
            ditto_lambda=0.05,
            personal_epochs=2,
        )
        for i, (xtr, ytr, xte, yte) in enumerate(shards)
    ]
    srv_dit = FLServer(g_dit, c_dit, X_test=X_te, y_test=y_te, device=cpu)
    res_dit = srv_dit.fit(rounds=5, local_epochs=2, batch_size=32, lr=5e-3, seed=0)
    assert res_dit["bytes_per_round"] == 3 * 2 * expected_w_bytes
    assert not torch.equal(
        c_dit[0].personal_model.get_flat_params(), c_dit[1].personal_model.get_flat_params()
    )
    pers_dit = evaluate_personalized_cohort(srv_dit)
    assert pers_dit["personalized_tenant_f1_mean"] >= 0.75

    # 4. FedBN keeps norm params local and strictly reduces upload bytes
    g_bn = _build_gru(norm_type="batchnorm")
    norm_mask = get_norm_param_mask(g_bn)
    assert int(norm_mask.sum().item()) > 0
    c_bn = [
        FedBNClient(
            f"t_{i}",
            i,
            _build_gru(norm_type="batchnorm"),
            xtr,
            ytr,
            X_test=xte,
            y_test=yte,
            device=cpu,
        )
        for i, (xtr, ytr, xte, yte) in enumerate(shards)
    ]
    srv_bn = FLServer(
        g_bn,
        c_bn,
        aggregator=FedBNAggregator(norm_mask=norm_mask),
        X_test=X_te,
        y_test=y_te,
        device=cpu,
    )
    res_bn = srv_bn.fit(rounds=4, local_epochs=2, batch_size=32, lr=5e-3, seed=0)
    # Norm parameters remain identical on global model & strictly smaller wire bytes
    assert res_bn["final_metrics"]["upload_bytes"] < 3 * expected_w_bytes
    assert not torch.equal(c_bn[0].local_norm_params, c_bn[1].local_norm_params)
    pers_bn = evaluate_personalized_cohort(srv_bn)
    assert pers_bn["personalized_tenant_f1_mean"] >= 0.70


def test_personalized_fl_dp_and_secagg_compatibility() -> None:
    """Verify DP-SGD + SecAgg compose with FedProx, FedAdam, Ditto, FedBN-LN, and SCAFFOLD."""
    from trustfed.aggregation import SecureAggregator
    from trustfed.fl import (
        FedAdamAggregator,
        FedBNAggregator,
        SCAFFOLDServer,
        evaluate_personalized_cohort,
        get_norm_param_mask,
    )
    from trustfed.privacy import (
        DPConfig,
        DPDittoClient,
        DPFedBNClient,
        DPFedProxClient,
        DPSCAFFOLDClient,
    )

    cpu = torch.device("cpu")
    X_te, y_te, shards = _make_noniid_toy_clients_data(seed=99)
    dp_cfg = DPConfig(
        target_epsilon=5.0,
        delta=1e-5,
        max_grad_norm=1.0,
        expected_batch_size=32,
        steps_per_round=2,
    )

    def _m(norm_type: str = "layernorm") -> torch.nn.Module:
        set_all_seeds(0)
        return build_model(
            "gru",
            input_dim=8,
            num_classes=2,
            hidden_dim=16,
            num_layers=1,
            dropout=0.0,
            seq_mode="single_step",
            norm_type=norm_type,
        ).to(cpu)

    # BatchNorm under DP must be rejected
    with pytest.raises(ValueError, match="BatchNorm"):
        DPFedBNClient(
            "t_0",
            0,
            _m("batchnorm"),
            shards[0][0],
            shards[0][1],
            dp_config=dp_cfg,
            rounds=2,
            local_epochs=1,
            device=cpu,
        )

    # DP + FedProx + FedAdam(SecureAggregator)
    c_dp_prox = [
        DPFedProxClient(
            f"t_{i}",
            i,
            _m(),
            xtr,
            ytr,
            dp_config=dp_cfg,
            rounds=2,
            local_epochs=1,
            X_test=xte,
            y_test=yte,
            device=cpu,
            prox_mu=0.01,
        )
        for i, (xtr, ytr, xte, yte) in enumerate(shards)
    ]
    sec1 = SecureAggregator(scale_bits=18, verify_on_aggregate=True, raise_on_tamper=True)
    srv1 = FLServer(
        _m(),
        c_dp_prox,
        aggregator=FedAdamAggregator(server_lr=0.01, inner_aggregator=sec1),
        X_test=X_te,
        y_test=y_te,
        device=cpu,
    )
    srv1.fit(rounds=2, local_epochs=1, batch_size=32, lr=5e-3, seed=0)
    assert sec1.last_verdict is not None and sec1.last_verdict.ok is True
    assert all(0.0 < c.epsilon_spent <= 5.05 for c in c_dp_prox)

    # DP + Ditto + SecureAggregator
    c_dp_ditto = [
        DPDittoClient(
            f"t_{i}",
            i,
            _m(),
            xtr,
            ytr,
            dp_config=dp_cfg,
            rounds=2,
            local_epochs=1,
            X_test=xte,
            y_test=yte,
            device=cpu,
            ditto_lambda=0.1,
            personal_epochs=1,
        )
        for i, (xtr, ytr, xte, yte) in enumerate(shards)
    ]
    sec2 = SecureAggregator(scale_bits=18, verify_on_aggregate=True, raise_on_tamper=True)
    srv2 = FLServer(_m(), c_dp_ditto, aggregator=sec2, X_test=X_te, y_test=y_te, device=cpu)
    srv2.fit(rounds=2, local_epochs=1, batch_size=32, lr=5e-3, seed=0)
    assert sec2.last_verdict is not None and sec2.last_verdict.ok is True
    assert evaluate_personalized_cohort(srv2)["personalized_tenant_f1_mean"] > 0.40

    # DP + FedBN(LayerNorm) + SecureAggregator
    g_ln = _m("layernorm")
    norm_mask = get_norm_param_mask(g_ln)
    c_dp_bn = [
        DPFedBNClient(
            f"t_{i}",
            i,
            _m("layernorm"),
            xtr,
            ytr,
            dp_config=dp_cfg,
            rounds=2,
            local_epochs=1,
            X_test=xte,
            y_test=yte,
            device=cpu,
        )
        for i, (xtr, ytr, xte, yte) in enumerate(shards)
    ]
    sec3 = SecureAggregator(scale_bits=18, verify_on_aggregate=True, raise_on_tamper=True)
    srv3 = FLServer(
        g_ln,
        c_dp_bn,
        aggregator=FedBNAggregator(norm_mask=norm_mask, inner_aggregator=sec3),
        X_test=X_te,
        y_test=y_te,
        device=cpu,
    )
    srv3.fit(rounds=2, local_epochs=1, batch_size=32, lr=5e-3, seed=0)
    assert sec3.last_verdict is not None and sec3.last_verdict.ok is True
    assert evaluate_personalized_cohort(srv3)["personalized_tenant_f1_mean"] > 0.40

    # DP + SCAFFOLD + SecureAggregator
    c_dp_scaf = [
        DPSCAFFOLDClient(
            f"t_{i}",
            i,
            _m(),
            xtr,
            ytr,
            dp_config=dp_cfg,
            rounds=2,
            local_epochs=1,
            X_test=xte,
            y_test=yte,
            device=cpu,
        )
        for i, (xtr, ytr, xte, yte) in enumerate(shards)
    ]
    sec4 = SecureAggregator(scale_bits=18, verify_on_aggregate=True, raise_on_tamper=True)
    srv4 = SCAFFOLDServer(_m(), c_dp_scaf, aggregator=sec4, X_test=X_te, y_test=y_te, device=cpu)
    srv4.fit(rounds=2, local_epochs=1, batch_size=32, lr=0.05, seed=0)
    assert sec4.last_verdict is not None and sec4.last_verdict.ok is True
    assert srv4._control_secagg is not None
    assert srv4._control_secagg.last_verdict is not None
    assert srv4._control_secagg.last_verdict.ok is True
