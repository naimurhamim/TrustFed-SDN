"""Unit tests for Verifiable Secure Aggregation (`Step 06` + `L-02` Commit-Reveal)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519

from trustfed.aggregation import (
    CosineClusteringAggregator,
    SecureAggregator,
    TwoServerSecureScreener,
    build_aggregator,
)
from trustfed.fl import ClientUpdate, FedAvgAggregator, FLClient, FLServer
from trustfed.models import build_model
from trustfed.verify import (
    DEFAULT_SCALE_BITS,
    MODULUS_M,
    MerkleTree,
    TenantCryptoAgent,
    TenantKeyMaterial,
    TenantRoundSecret,
    create_local_tenant_agents,
    generate_local_tenant_key,
    generate_tenant_keys,
    mask_integer_update,
    measure_quantization_error,
    pack_masked_48bit,
    quantize_weighted_update,
    server_commit_aggregate,
    server_finalize_proof,
    server_secure_aggregate,
    tamper_colluding_server_forgery,
    tamper_dropped_tenant,
    tamper_modified_aggregate,
    tamper_pre_reveal_modified_aggregate,
    tamper_replayed_update,
    tamper_substituted_update,
    unmask_modular_sum,
    unpack_masked_48bit,
    verify_aggregate,
    verify_merkle_proof,
)


def _walk_has_forbidden_secrets(obj: Any, visited: set[int] | None = None) -> bool:
    """Recursively verify no private key/secret objects reside anywhere on an aggregator."""
    if visited is None:
        visited = set()
    oid = id(obj)
    if oid in visited:
        return False
    visited.add(oid)
    forbidden = (
        x25519.X25519PrivateKey,
        ed25519.Ed25519PrivateKey,
        TenantKeyMaterial,
        TenantCryptoAgent,
        TenantRoundSecret,
    )
    if isinstance(obj, forbidden):
        return True
    if isinstance(obj, dict):
        return any(
            _walk_has_forbidden_secrets(k, visited) or _walk_has_forbidden_secrets(v, visited)
            for k, v in obj.items()
        )
    if isinstance(obj, (list, tuple, set)):
        return any(_walk_has_forbidden_secrets(item, visited) for item in obj)
    if hasattr(obj, "__dict__"):
        return _walk_has_forbidden_secrets(vars(obj), visited)
    return False


def test_quantization_round_trip_precision() -> None:
    """Verify 20-bit fixed-point quantization achieves <= 1e-6 max error and > 100 dB SNR."""
    model = build_model("gru", input_dim=48, num_classes=2, seq_mode="single_step", num_chunks=1)
    flat = model.get_flat_params()
    stats = measure_quantization_error(flat, scale_bits=DEFAULT_SCALE_BITS)

    assert stats["scale_bits"] == float(DEFAULT_SCALE_BITS)
    assert stats["max_abs_error"] <= 1.0 / float(1 << (DEFAULT_SCALE_BITS + 1)) + 1e-12
    assert stats["max_abs_error"] <= 1e-6
    assert stats["snr_db"] > 100.0


@pytest.mark.parametrize("num_tenants", [3, 5, 10])
def test_pairwise_masking_exact_cancellation(num_tenants: int) -> None:
    """Verify pairwise masks generated from OS-random local keys cancel bit-for-bit."""
    client_ids = [f"tenant_{i}" for i in range(num_tenants)]
    materials, registry = generate_tenant_keys(client_ids)

    gen = torch.Generator(device="cpu").manual_seed(100 + num_tenants)
    dim = 1024
    weights = [torch.randn(dim, generator=gen) * 0.5 for _ in range(num_tenants)]
    sample_counts = [500 + 250 * i for i in range(num_tenants)]

    quant_updates = [
        quantize_weighted_update(w, n, scale_bits=DEFAULT_SCALE_BITS)
        for w, n in zip(weights, sample_counts, strict=True)
    ]
    exact_sum = sum(quant_updates, torch.zeros(dim, dtype=torch.int64))

    masked_updates = []
    for cid, q_u in zip(client_ids, quant_updates, strict=True):
        y_i = mask_integer_update(
            cid,
            q_u,
            round_idx=3,
            key_material=materials[cid],
            registry=registry,
        )
        assert float(y_i.to(torch.float64).std().item()) > 1e13
        packed = pack_masked_48bit(y_i)
        assert len(packed) == 6 * dim
        unpacked = unpack_masked_48bit(packed, dim)
        assert torch.equal(y_i, unpacked)
        masked_updates.append(unpacked)

    recovered_sum = unmask_modular_sum(masked_updates, modulus=MODULUS_M)
    max_int_diff = int((recovered_sum - exact_sum).abs().max().item())
    assert max_int_diff == 0


def test_local_os_random_keys_and_no_server_private_keys() -> None:
    """Verify default keygen uses OS randomness and SecureAggregator holds zero private keys."""
    k1 = generate_local_tenant_key("tenant_0")
    k2 = generate_local_tenant_key("tenant_0")
    assert k1.x25519_public_bytes != k2.x25519_public_bytes
    assert k1.ed25519_public_bytes != k2.ed25519_public_bytes

    kd1 = generate_local_tenant_key("tenant_0", insecure_deterministic_seed=7)
    kd2 = generate_local_tenant_key("tenant_0", insecure_deterministic_seed=7)
    assert kd1.x25519_public_bytes == kd2.x25519_public_bytes
    assert kd1.ed25519_public_bytes == kd2.ed25519_public_bytes

    dim = 128
    client_ids = ["t0", "t1", "t2"]
    init_global = torch.zeros(dim, dtype=torch.float32)
    updates = [
        ClientUpdate(
            client_id=cid,
            flat_params=torch.ones(dim, dtype=torch.float32) * (0.1 + 0.01 * idx),
            flat_delta=torch.zeros(dim, dtype=torch.float32),
            num_samples=200,
            train_loss=0.2,
            local_train_time_sec=0.01,
            upload_bytes=24 + 4 * dim,
            round_idx=1,
        )
        for idx, cid in enumerate(client_ids)
    ]

    sec_agg = build_aggregator("secure_fedavg", scale_bits=20)
    assert isinstance(sec_agg, SecureAggregator)
    assert sec_agg.insecure_deterministic_keys is False
    assert sec_agg.has_private_keys is False
    assert not _walk_has_forbidden_secrets(sec_agg)

    # Calling SecureAggregator without client_agents must fail closed in secure mode
    with pytest.raises(RuntimeError, match="never generates or stores"):
        sec_agg.aggregate(init_global, updates)

    # Providing external OS-random client_agents runs cleanly without leaking private keys to server
    agents, registry = create_local_tenant_agents(client_ids)
    sec_agg.set_registry(registry)
    res = sec_agg.aggregate(init_global, updates, client_agents=agents)
    assert res.metadata["verified"] is True
    assert sec_agg.has_private_keys is False
    assert not _walk_has_forbidden_secrets(sec_agg)

    # End-to-end FLServer wires client-owned OS-random keys without storing secrets on aggregator
    rng = np.random.default_rng(5)
    clients = []
    for idx, cid in enumerate(client_ids):
        X = rng.normal(size=(40, 12)).astype(np.float32)
        y = np.array([0] * 20 + [1] * 20, dtype=np.int64)
        m = build_model("gru", input_dim=12, num_classes=2, hidden_dim=16, num_layers=1)
        clients.append(FLClient(cid, idx, m, X, y, device=torch.device("cpu")))
    srv_agg = build_aggregator("secure_fedavg", scale_bits=20)
    assert isinstance(srv_agg, SecureAggregator)
    srv = FLServer(
        build_model("gru", input_dim=12, num_classes=2, hidden_dim=16, num_layers=1),
        clients,
        aggregator=srv_agg,
        device=torch.device("cpu"),
    )
    log = srv.run_round(1, local_epochs=1, batch_size=16, evaluate=False, eval_per_tenant=False)
    assert log["accepted_clients"] == 3
    assert srv_agg.has_private_keys is False
    assert not _walk_has_forbidden_secrets(srv_agg)


def test_merkle_tree_and_all_tamper_attacks_detected() -> None:
    """Verify Merkle proofs and 100% detection of post/pre-reveal tamper attacks."""
    client_ids = [f"tenant_{i}" for i in range(5)]
    agents, registry = create_local_tenant_agents(client_ids)
    gen = torch.Generator(device="cpu").manual_seed(77)
    dim = 512

    # Round 1 (earlier round kept by attacker for replay test)
    subs_r1 = [
        agents[cid].prepare_phase1(
            torch.randn(dim, generator=gen) * 0.25,
            num_samples=400 + 50 * i,
            round_idx=1,
        )
        for i, cid in enumerate(client_ids)
    ]
    server_nonces: set[tuple[str, bytes]] = set()
    client_nonces: set[tuple[str, bytes]] = set()
    proof_r1 = server_secure_aggregate(
        subs_r1, registry, round_idx=1, client_agents=agents, seen_nonces=server_nonces
    )
    verdict_r1 = verify_aggregate(
        proof_r1,
        registry,
        expected_round_idx=1,
        seen_nonces=client_nonces,
    )
    assert verdict_r1.ok is True

    # Merkle inclusion check passes for valid leaf and fails for modified leaf
    tree = MerkleTree([s.header.leaf_bytes() for s in subs_r1])
    mp0 = tree.get_proof(0)
    assert verify_merkle_proof(subs_r1[0].header.leaf_bytes(), mp0, tree.root) is True
    assert verify_merkle_proof(subs_r1[1].header.leaf_bytes(), mp0, tree.root) is False

    # Round 2 honest submissions
    subs_r2 = [
        agents[cid].prepare_phase1(
            torch.randn(dim, generator=gen) * 0.25,
            num_samples=400 + 50 * i,
            round_idx=2,
        )
        for i, cid in enumerate(client_ids)
    ]
    commit_r2 = server_commit_aggregate(subs_r2, registry, round_idx=2, seen_nonces=server_nonces)
    revs_r2 = {cid: agents[cid].reveal_beacon(commit_r2) for cid in client_ids}
    atts_r2 = {cid: agents[cid].attest_checksum(commit_r2, revs_r2)[0] for cid in client_ids}
    proof_r2 = server_finalize_proof(commit_r2, revs_r2, atts_r2, registry)

    # 1a. Tamper: post-reveal modified aggregate (float shift)
    bad_mod_float = tamper_modified_aggregate(proof_r2, lsb_only=False, delta_float=0.05)
    v_mod_float = verify_aggregate(bad_mod_float, registry, expected_round_idx=2)
    assert v_mod_float.ok is False

    # 1b. Tamper: post-reveal modified aggregate (+1 LSB)
    bad_mod_lsb = tamper_modified_aggregate(proof_r2, lsb_only=True)
    v_mod_lsb = verify_aggregate(bad_mod_lsb, registry, expected_round_idx=2)
    assert v_mod_lsb.ok is False
    assert "aggregate_sha256" in v_mod_lsb.reason

    # 1c. Tamper: pre-reveal modified aggregate (+1 LSB + updated aggregate_sha256)
    bad_pre_lsb = tamper_pre_reveal_modified_aggregate(
        subs_r2, agents, registry, round_idx=2, lsb_only=True
    )
    v_pre_lsb = verify_aggregate(bad_pre_lsb, registry, expected_round_idx=2)
    assert v_pre_lsb.ok is False
    assert "checksum" in v_pre_lsb.reason

    # 2. Tamper: dropped tenant
    bad_drop = tamper_dropped_tenant(
        subs_r2, round_idx=2, drop_index=2, secrets_map=agents, registry=registry
    )
    v_drop = verify_aggregate(bad_drop, registry, expected_round_idx=2)
    assert v_drop.ok is False
    assert "dropped" in v_drop.reason

    # 3. Tamper: replayed old update from Round 1
    bad_replay = tamper_replayed_update(subs_r2, subs_r1[0], round_idx=2)
    v_replay = verify_aggregate(
        bad_replay, registry, expected_round_idx=2, seen_nonces=client_nonces
    )
    assert v_replay.ok is False
    assert "replay" in v_replay.reason

    # 4. Tamper: substituted update (with honest Phase-2 execution -> caught by linear checksum)
    bad_sub = tamper_substituted_update(
        subs_r2, round_idx=2, replace_index=1, seed=999, secrets_map=agents, registry=registry
    )
    v_sub = verify_aggregate(bad_sub, registry, expected_round_idx=2)
    assert v_sub.ok is False
    assert "checksum" in v_sub.reason


def test_server_plus_one_colluding_tenant_forgery_300_trials() -> None:
    """Verify Server + 1 Colluding Tenant forgery is detected 100% over 300 trials (`L-02`)."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    dim = 512
    attack_modes = ("post_reveal_kernel", "pre_reveal_guess", "beacon_bias")
    tenant_counts = (3, 5, 10)
    trials_per_combo = 100
    detected = 0
    total_trials = 0

    for idx_mode, mode in enumerate(attack_modes):
        n_clients = tenant_counts[idx_mode % len(tenant_counts)]
        client_ids = [f"tenant_{i}" for i in range(n_clients)]
        agents, registry = create_local_tenant_agents(client_ids)

        for trial in range(trials_per_combo):
            round_idx = trial + 1
            subs = [
                agents[cid].prepare_phase1(
                    torch.randn(dim, generator=gen) * 0.25,
                    num_samples=400 + 100 * i,
                    round_idx=round_idx,
                )
                for i, cid in enumerate(client_ids)
            ]
            col_id = client_ids[trial % n_clients]
            forged = tamper_colluding_server_forgery(
                subs,
                agents,
                colluder_id=col_id,
                colluder_key=agents[col_id].key_material,
                registry=registry,
                round_idx=round_idx,
                attack_mode=mode,
                seed=trial + idx_mode * 1000,
            )
            verdict = verify_aggregate(forged, registry, expected_round_idx=round_idx)
            total_trials += 1
            if not verdict.ok:
                detected += 1

    assert total_trials == 300
    assert detected == 300


def test_100_honest_rounds_zero_false_alarms() -> None:
    """Confirm 0 false alarms across 100 consecutive honest rounds with OS-random keys."""
    client_ids = ["tenant_1_finance", "tenant_2_healthcare", "tenant_3_education"]
    agents, registry = create_local_tenant_agents(client_ids)
    server_nonces: set[tuple[str, bytes]] = set()
    client_nonces: set[tuple[str, bytes]] = set()
    gen = torch.Generator(device="cpu").manual_seed(123)
    dim = 1024

    for round_idx in range(1, 101):
        subs = [
            agents[cid].prepare_phase1(
                torch.randn(dim, generator=gen) * 0.3,
                num_samples=800 + 300 * idx,
                round_idx=round_idx,
            )
            for idx, cid in enumerate(client_ids)
        ]
        proof = server_secure_aggregate(
            subs,
            registry,
            round_idx=round_idx,
            client_agents=agents,
            seen_nonces=server_nonces,
        )
        verdict = verify_aggregate(
            proof,
            registry,
            expected_round_idx=round_idx,
            seen_nonces=client_nonces,
        )
        assert verdict.ok is True, f"False alarm on honest round {round_idx}: {verdict.reason}"

    assert len(client_nonces) == 300


def test_secure_aggregator_accuracy_equivalence_with_fedavg() -> None:
    """Verify SecureAggregator with local OS-random keys matches FedAvgAggregator."""
    gen = torch.Generator(device="cpu").manual_seed(9)
    dim = 2048
    init_global = torch.zeros(dim, dtype=torch.float32)
    client_ids = [f"tenant_{i}" for i in range(3)]
    agents, registry = create_local_tenant_agents(client_ids)

    updates = [
        ClientUpdate(
            client_id=cid,
            flat_params=torch.randn(dim, generator=gen) * 0.4,
            flat_delta=torch.zeros(dim, dtype=torch.float32),
            num_samples=500 + 400 * i,
            train_loss=0.25,
            local_train_time_sec=0.1,
            upload_bytes=24 + 4 * dim,
            round_idx=1,
        )
        for i, cid in enumerate(client_ids)
    ]

    plain_res = FedAvgAggregator().aggregate(init_global, updates)
    sec_agg = build_aggregator("secure_fedavg", scale_bits=20, registry=registry)
    assert isinstance(sec_agg, SecureAggregator)
    sec_res = sec_agg.aggregate(init_global, updates, client_agents=agents)

    max_diff = float(
        (plain_res.new_global_flat_params - sec_res.new_global_flat_params).abs().max().item()
    )
    assert max_diff < 1e-5
    assert sec_res.metadata["verified"] is True
    assert sec_res.metadata["upload_overhead_ratio"] > 1.0
    assert sec_agg.has_private_keys is False

    # Verify mid-round dropout aborts as specified in Checkpoint 06.1
    with pytest.raises(RuntimeError, match="dropout"):
        sec_agg.aggregate(
            init_global,
            [ClientUpdate(**{**u.__dict__, "round_idx": 2}) for u in updates[:2]],
            client_agents=agents,
        )


def _walk_has_plaintext_screener(obj: Any, visited: set[int] | None = None) -> bool:
    if visited is None:
        visited = set()
    oid = id(obj)
    if oid in visited:
        return False
    visited.add(oid)
    if isinstance(obj, CosineClusteringAggregator):
        return True
    if isinstance(obj, dict):
        return any(
            _walk_has_plaintext_screener(k, visited) or _walk_has_plaintext_screener(v, visited)
            for k, v in obj.items()
        )
    if isinstance(obj, (list, tuple, set)):
        return any(_walk_has_plaintext_screener(item, visited) for item in obj)
    if hasattr(obj, "__dict__"):
        return _walk_has_plaintext_screener(vars(obj), visited)
    return False


def test_l01_two_server_screening_zero_plaintext_and_uniform_views() -> None:
    """Prove Server A, Server B, and Beaver views leak no individual update and screen cleanly."""
    sec_agg = build_aggregator("secure_robust", scale_bits=20)
    assert isinstance(sec_agg, SecureAggregator)
    assert sec_agg.has_private_keys is False
    assert not _walk_has_plaintext_screener(sec_agg)

    dim = 4096
    client_ids = ["t0", "t1", "t2", "t3_mal"]
    agents, registry = create_local_tenant_agents(client_ids)
    sec_agg.set_registry(registry)

    gen = torch.Generator(device="cpu").manual_seed(77)
    global_w = torch.zeros(dim, dtype=torch.float32)
    base_dir = torch.randn(dim, generator=gen) * 0.05
    raw_params = {
        "t0": global_w + base_dir + 0.004 * torch.randn(dim, generator=gen),
        "t1": global_w + base_dir + 0.004 * torch.randn(dim, generator=gen),
        "t2": global_w + base_dir + 0.004 * torch.randn(dim, generator=gen),
        "t3_mal": global_w - 8.0 * base_dir,
    }
    num_samples_map = {cid: 400 + 50 * i for i, cid in enumerate(client_ids)}

    shares_a = {}
    shares_b = {}
    for cid in client_ids:
        sa, sb = agents[cid].create_screening_shares(
            raw_params[cid], global_w, num_samples=num_samples_map[cid], round_idx=1
        )
        shares_a[cid] = sa
        shares_b[cid] = sb

    # 1. Inspect Server A view, Server B view, and opened Beaver E: all uncorrelated with raw delta
    screener = TwoServerSecureScreener()
    audit_outcome = screener.screen_shares(
        shares_a, shares_b, registry=registry, round_idx=1, record_audit_views=True
    )
    assert audit_outcome.last_opened_e_sample is not None
    assert audit_outcome.rejected_clients == ["t3_mal"]
    assert set(audit_outcome.accepted_clients) == {"t0", "t1", "t2"}

    deltas_np = np.stack(
        [(raw_params[cid] - global_w).numpy().astype(np.float64) for cid in client_ids], axis=0
    )
    exact_gram = deltas_np @ deltas_np.T
    exact_norms = np.sqrt(np.diag(exact_gram))
    exact_cos = exact_gram / np.outer(exact_norms, exact_norms)
    obs_norms = np.array([audit_outcome.norms[cid] for cid in client_ids], dtype=np.float64)
    obs_cos = audit_outcome.gram_matrix / np.outer(obs_norms, obs_norms)
    assert np.max(np.abs(obs_norms - exact_norms)) < 1e-3
    assert np.max(np.abs(obs_cos - exact_cos)) < 1e-4

    for idx, cid in enumerate(client_ids):
        d_raw = deltas_np[idx]
        view_a = shares_a[cid].expand_u64().view(np.int64).astype(np.float64)
        view_b = shares_b[cid].share_b_u64.view(np.int64).astype(np.float64)
        view_e = audit_outcome.last_opened_e_sample[idx].view(np.int64).astype(np.float64)
        for view in (view_a, view_b, view_e):
            corr = abs(float(np.corrcoef(d_raw, view)[0, 1]))
            assert corr < 0.06, f"Unexpected information leakage corr={corr:.4f} for {cid}"

    # 2. Execute strictly blinded end-to-end R4 round without passing any ClientUpdate to server
    res = sec_agg.aggregate_blinded(
        global_w,
        round_idx=1,
        participant_ids=client_ids,
        num_samples_map=num_samples_map,
        shares_a=shares_a,
        shares_b=shares_b,
        prepare_phase1_fn=lambda cohort: [
            agents[c].prepare_phase1(
                raw_params[c],
                num_samples=num_samples_map[c],
                round_idx=1,
                participants=cohort,
            )
            for c in cohort
        ],
        reveal_beacon_fn=lambda commit: {
            c: agents[c].reveal_beacon(commit) for c in commit.included_client_ids
        },
        attest_checksum_fn=lambda commit, revs: (
            {c: agents[c].attest_checksum(commit, revs)[0] for c in commit.included_client_ids},
            [0.5 for _ in commit.included_client_ids],
        ),
    )
    assert res.accepted_clients == ["t0", "t1", "t2"]
    assert res.rejected_clients == ["t3_mal"]
    assert res.metadata["screening_mode"] == "two_server_2pc_beaver"
    assert res.metadata["verified"] is True
    assert res.metadata["screen_consistency_max_diff"] < 1e-3


def test_l01_equivocation_screen_vs_secagg_detected() -> None:
    """Confirm cross-stage equivocation (honest screening shares + poisoned SecAgg) aborts."""
    dim = 256
    client_ids = ["t0", "t1", "t2"]
    agents, registry = create_local_tenant_agents(client_ids)
    sec_agg = build_aggregator("secure_robust", scale_bits=20, registry=registry)
    assert isinstance(sec_agg, SecureAggregator)

    global_w = torch.zeros(dim, dtype=torch.float32)
    honest_w = {cid: torch.ones(dim, dtype=torch.float32) * 0.05 for cid in client_ids}
    n_map = {cid: 300 for cid in client_ids}

    shares_a = {}
    shares_b = {}
    for cid in client_ids:
        sa, sb = agents[cid].create_screening_shares(
            honest_w[cid], global_w, num_samples=n_map[cid], round_idx=1
        )
        shares_a[cid] = sa
        shares_b[cid] = sb

    poisoned_phase1 = dict(honest_w)
    poisoned_phase1["t2"] = torch.ones(dim, dtype=torch.float32) * 2.5

    with pytest.raises(RuntimeError, match="screening_aggregate_mismatch"):
        sec_agg.aggregate_blinded(
            global_w,
            round_idx=1,
            participant_ids=client_ids,
            num_samples_map=n_map,
            shares_a=shares_a,
            shares_b=shares_b,
            prepare_phase1_fn=lambda cohort: [
                agents[c].prepare_phase1(
                    poisoned_phase1[c], num_samples=n_map[c], round_idx=1, participants=cohort
                )
                for c in cohort
            ],
            reveal_beacon_fn=lambda commit: {
                c: agents[c].reveal_beacon(commit) for c in commit.included_client_ids
            },
            attest_checksum_fn=lambda commit, revs: (
                {c: agents[c].attest_checksum(commit, revs)[0] for c in commit.included_client_ids},
                [0.2 for _ in commit.included_client_ids],
            ),
        )
