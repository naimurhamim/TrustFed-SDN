"""Unit and integration tests for Step 08 live SDN FL & mitigation pipeline."""

from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

from testbed.fl import (
    LiveAggregationHTTPServer,
    LiveAggregationServer,
    LiveHelperHTTPClient,
    LiveHelperHTTPServer,
    LiveTenantFLClient,
    LiveTenantHTTPClient,
    TLSConfig,
    build_live_gru,
    complete_verifiable_round,
    generate_mtls_bundle,
    generate_untrusted_client_cert,
    submission_to_wire_dict,
)
from testbed.ryu_apps.model_deploy import (
    AntiSpoofingGuard,
    AsyncFlowInferenceWorker,
    FlowClassificationJob,
    MitigationPolicyManager,
    PortPacketInRateLimiter,
    TTMTimelineRecord,
)
from testbed.traffic.safety_guard import SafetyGuardError
from trustfed.verify import build_public_registry, generate_local_tenant_key

TENANTS = ("tenant_1_finance", "tenant_2_healthcare", "tenant_3_education")


def _make_synthetic_clients(
    *,
    attack_tenant: str | None = None,
    attack_name: str | None = None,
    seed: int = 42,
) -> tuple[dict[str, LiveTenantFLClient], LiveAggregationServer, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    materials = {tid: generate_local_tenant_key(tid) for tid in TENANTS}
    registry = build_public_registry([materials[tid].public_bundle() for tid in TENANTS])

    clients: dict[str, LiveTenantFLClient] = {}
    X_test_list: list[np.ndarray] = []
    y_test_list: list[np.ndarray] = []

    for idx, tid in enumerate(TENANTS):
        n_tr = 96
        n_te = 24
        y_tr = np.array([0] * (n_tr // 2) + [1] * (n_tr // 2), dtype=np.int64)
        y_te = np.array([0] * (n_te // 2) + [1] * (n_te // 2), dtype=np.int64)
        X_tr = rng.normal(loc=0.0, scale=0.4, size=(n_tr, 19)).astype(np.float32)
        X_te = rng.normal(loc=0.0, scale=0.4, size=(n_te, 19)).astype(np.float32)
        X_tr[y_tr == 1] += 2.2
        X_te[y_te == 1] += 2.2

        is_atk_t = attack_tenant == tid and attack_name is not None
        clients[tid] = LiveTenantFLClient(
            tenant_id=tid,
            client_index=idx,
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            key_material=materials[tid],
            registry=registry,
            rounds=5,
            local_epochs=2,
            dp_epsilon=None,
            attack_name=attack_name if is_atk_t else None,
            attack_kwargs={"scale_factor": 10.0, "sign_flip": True} if is_atk_t else None,
            device=torch.device("cpu"),
        )
        X_test_list.append(X_te)
        y_test_list.append(y_te)

    server = LiveAggregationServer(
        build_live_gru(19),
        registry=registry,
        robust_defense=True,
        device=torch.device("cpu"),
    )
    return clients, server, np.concatenate(X_test_list), np.concatenate(y_test_list)


def test_live_http_three_tenant_honest_round() -> None:
    clients, agg_server, X_te, y_te = _make_synthetic_clients(seed=11)
    with LiveAggregationHTTPServer(agg_server, host="127.0.0.1", port=0) as http_srv:
        rpc = LiveTenantHTTPClient(http_srv.base_url)
        global_flat, cur_round, _, _ = rpc.fetch_global_model()
        assert cur_round == 0

        round_idx = 1
        for tid in TENANTS:
            res = clients[tid].train_and_prepare_submission(
                global_flat, round_idx=round_idx, participants=list(TENANTS), seed=11
            )
            up_ms, up_bytes = rpc.submit_update(
                res.submission, res.update, share_a=res.share_a, share_b=res.share_b
            )
            assert up_ms >= 0.0
            assert up_bytes > 0

        agg_resp = complete_verifiable_round(rpc, clients, round_idx)
        assert agg_resp["accepted_clients"] == list(TENANTS)
        assert agg_resp["rejected_clients"] == []
        assert http_srv.has_any_plaintext_update is False
        proof = agg_resp["proof_obj"]

        for tid in TENANTS:
            verdict = clients[tid].verify_and_deploy(
                proof, expected_round_idx=round_idx, expected_clients=list(TENANTS)
            )
            assert verdict.ok
            assert clients[tid].verified_round == round_idx

        metrics = agg_server.evaluate_global(X_te, y_te)
        assert metrics["f1_macro"] > 0.70


def test_live_malicious_tenant_filtering_over_http() -> None:
    clients, agg_server, _, _ = _make_synthetic_clients(
        attack_tenant="tenant_3_education", attack_name="scaling", seed=17
    )
    with LiveAggregationHTTPServer(agg_server, host="127.0.0.1", port=0) as http_srv:
        rpc = LiveTenantHTTPClient(http_srv.base_url)
        global_flat, _, _, _ = rpc.fetch_global_model()
        round_idx = 1

        subs_by_tid = {}
        for tid in TENANTS:
            res = clients[tid].train_and_prepare_submission(
                global_flat, round_idx=round_idx, participants=list(TENANTS), seed=17
            )
            subs_by_tid[tid] = res
            assert "model_b64" not in submission_to_wire_dict(res.submission, res.update)
            rpc.submit_update(res.submission, res.update, share_a=res.share_a, share_b=res.share_b)

        assert http_srv.has_any_plaintext_update is False
        screen = rpc.screen_round(round_idx)
        assert screen["screening_mode"] == "two_server_2pc_beaver"
        assert "tenant_3_education" in screen["rejected_clients"]
        honest_cohort = screen["accepted_clients"]
        assert len(honest_cohort) == 2

        for tid in honest_cohort:
            resigned = clients[tid].resign_for_cohort(
                subs_by_tid[tid].update.flat_params,
                num_samples=subs_by_tid[tid].update.num_samples,
                round_idx=round_idx,
                participants=honest_cohort,
                seed=17,
            )
            rpc.submit_resigned_cohort(resigned)

        agg_resp = complete_verifiable_round(rpc, clients, round_idx)
        proof = agg_resp["proof_obj"]
        for tid in honest_cohort:
            verdict = clients[tid].verify_and_deploy(
                proof, expected_round_idx=round_idx, expected_clients=honest_cohort
            )
            assert verdict.ok


@pytest.mark.parametrize(
    "tamper_mode",
    [
        "modified_aggregate",
        "dropped_tenant",
        "replayed_update",
        "substituted_update",
        "collusion_forgery",
    ],
)
def test_live_tampered_aggregate_rejected_and_preserves_weights(tamper_mode: str) -> None:
    clients, agg_server, _, _ = _make_synthetic_clients(seed=23)
    with LiveAggregationHTTPServer(agg_server, host="127.0.0.1", port=0) as http_srv:
        rpc = LiveTenantHTTPClient(http_srv.base_url)

        # Round 1 (honest) populates verified baseline + previous submissions for replay test
        g1, _, _, _ = rpc.fetch_global_model()
        for tid in TENANTS:
            res1 = clients[tid].train_and_prepare_submission(
                g1, round_idx=1, participants=list(TENANTS), seed=23
            )
            rpc.submit_update(
                res1.submission, res1.update, share_a=res1.share_a, share_b=res1.share_b
            )
        r1 = complete_verifiable_round(rpc, clients, 1)
        for tid in TENANTS:
            assert (
                clients[tid]
                .verify_and_deploy(
                    r1["proof_obj"], expected_round_idx=1, expected_clients=list(TENANTS)
                )
                .ok
            )

        baseline_weights = clients["tenant_1_finance"].deployed_flat_params.clone()

        # Round 2 injects requested server tamper or collusion attack
        g2, _, _, _ = rpc.fetch_global_model()
        for tid in TENANTS:
            res2 = clients[tid].train_and_prepare_submission(
                g2, round_idx=2, participants=list(TENANTS), seed=23
            )
            rpc.submit_update(
                res2.submission, res2.update, share_a=res2.share_a, share_b=res2.share_b
            )
        col_id = TENANTS[0] if tamper_mode == "collusion_forgery" else None
        col_ed = clients[col_id].key_material.ed25519_private if col_id else None
        r2 = complete_verifiable_round(
            rpc,
            clients,
            2,
            tamper_mode=tamper_mode,
            colluder_id=col_id,
            colluder_ed25519_private=col_ed,
        )
        for tid in TENANTS:
            verdict = clients[tid].verify_and_deploy(
                r2["proof_obj"], expected_round_idx=2, expected_clients=list(TENANTS)
            )
            assert not verdict.ok
            assert clients[tid].verified_round == 1
        assert torch.allclose(clients["tenant_1_finance"].deployed_flat_params, baseline_weights)


def test_async_flow_worker_and_mitigation_policy(tmp_path: Path) -> None:
    blocklist_file = tmp_path / "blocklist_t1.json"
    policy = MitigationPolicyManager(
        blocklist_path=blocklist_file,
        ovs_bridge="s1",
        apply_ovs_cli=False,
        hard_timeout=30,
    )

    with pytest.raises(SafetyGuardError):
        policy.enforce_drop_rule(tenant_id="tenant_1_finance", ipv4_src="8.8.8.8", prob_attack=0.99)
    with pytest.raises(SafetyGuardError):
        policy.enforce_drop_rule(
            tenant_id="tenant_1_finance", ipv4_src="192.168.1.50", prob_attack=0.99
        )

    model = build_live_gru(19)
    worker = AsyncFlowInferenceWorker(model, policy, attack_threshold=0.0)
    worker.start()
    try:
        deploy_ms = worker.update_model_weights(model.get_flat_params(), round_idx=3)
        assert deploy_ms >= 0.0
        assert worker.deployed_round == 3

        worker.submit_flow(
            FlowClassificationJob(
                flow_id="flow_atk_1",
                tenant_id="tenant_1_finance",
                src_ip="10.10.1.100",
                dst_ip="10.10.1.50",
                feature_vector=np.ones(19, dtype=np.float32),
                bridge="s1",
                ground_truth_label=1,
            )
        )
        worker.wait_until_empty(timeout=5.0)
    finally:
        worker.stop()

    summary = worker.summarize_mitigation()
    assert summary["total_flows"] == 1
    assert summary["true_positive_blocks"] == 1
    assert blocklist_file.exists()
    rules = json.loads(blocklist_file.read_text(encoding="utf-8"))
    assert len(rules) == 1 and rules[0]["ipv4_src"] == "10.10.1.100"

    # Verify automatic TTL expiry purges the temporary rule cleanly
    expired = policy.purge_expired(now_ts=time.time() + 60.0)
    assert len(expired) == 1
    assert len(policy.active_rules) == 0
    assert json.loads(blocklist_file.read_text(encoding="utf-8")) == []


def test_live_incomplete_round_abort_and_clean_retry() -> None:
    import urllib.error

    clients, agg_server, _, _ = _make_synthetic_clients(seed=29)
    with LiveAggregationHTTPServer(agg_server, host="127.0.0.1", port=0) as http_srv:
        rpc = LiveTenantHTTPClient(http_srv.base_url)

        # Complete Honest Round 1 to establish verified reference weights
        g1, _, _, _ = rpc.fetch_global_model()
        for tid in TENANTS:
            res1 = clients[tid].train_and_prepare_submission(
                g1, round_idx=1, participants=list(TENANTS), seed=29
            )
            rpc.submit_update(
                res1.submission, res1.update, share_a=res1.share_a, share_b=res1.share_b
            )
        r1 = complete_verifiable_round(rpc, clients, 1, expected_clients=list(TENANTS))
        for tid in TENANTS:
            assert (
                clients[tid]
                .verify_and_deploy(
                    r1["proof_obj"], expected_round_idx=1, expected_clients=list(TENANTS)
                )
                .ok
            )

        ref_weights = clients["tenant_1_finance"].deployed_flat_params.clone()

        # Round 2 attempt #1: simulate tenant dropout (only 2 of 3 tenants submit)
        g2, _, _, _ = rpc.fetch_global_model()
        for tid in TENANTS[:2]:
            res_partial = clients[tid].train_and_prepare_submission(
                g2, round_idx=2, participants=list(TENANTS), seed=29
            )
            rpc.submit_update(
                res_partial.submission,
                res_partial.update,
                share_a=res_partial.share_a,
                share_b=res_partial.share_b,
            )

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            rpc.commit_round(2, expected_clients=list(TENANTS))
        assert exc_info.value.code == 409
        assert agg_server.current_round == 1
        assert torch.allclose(agg_server.get_global_flat_params(), ref_weights)

        # Round 2 attempt #2 (clean retry after explicit abort): all 3 tenants submit and commit
        abort_resp = rpc.abort_round(2)
        assert abort_resp["ok"] is True
        g2_retry, cur_r, _, _ = rpc.fetch_global_model()
        assert cur_r == 1
        for tid in TENANTS:
            res2 = clients[tid].train_and_prepare_submission(
                g2_retry, round_idx=2, participants=list(TENANTS), seed=29
            )
            rpc.submit_update(
                res2.submission, res2.update, share_a=res2.share_a, share_b=res2.share_b
            )

        r2 = complete_verifiable_round(rpc, clients, 2, expected_clients=list(TENANTS))
        for tid in TENANTS:
            assert (
                clients[tid]
                .verify_and_deploy(
                    r2["proof_obj"], expected_round_idx=2, expected_clients=list(TENANTS)
                )
                .ok
            )
            assert clients[tid].verified_round == 2
        assert agg_server.current_round == 2


def test_live_mtls_two_server_round_and_rejects_unauthorized_client(tmp_path: Path) -> None:
    """Verify mutual TLS across Helper Server A + Server B and reject rogue clients (`S-05`)."""
    certs = generate_mtls_bundle(tmp_path / "certs")
    ca_crt = certs["ca_cert"]
    srv_tls = TLSConfig(
        ca_cert_path=ca_crt, cert_path=certs["server_cert"], key_path=certs["server_key"]
    )
    hlp_tls = TLSConfig(
        ca_cert_path=ca_crt, cert_path=certs["helper_cert"], key_path=certs["helper_key"]
    )
    cli_tls = TLSConfig(
        ca_cert_path=ca_crt, cert_path=certs["client_cert"], key_path=certs["client_key"]
    )

    clients, agg_server, _, _ = _make_synthetic_clients(
        attack_tenant="tenant_3_education", attack_name="scaling", seed=41
    )

    with LiveHelperHTTPServer(
        registry=agg_server.registry, host="127.0.0.1", port=0, tls_config=hlp_tls
    ) as helper_srv:
        helper_rpc = LiveHelperHTTPClient(helper_srv.base_url, tls_config=cli_tls)
        with LiveAggregationHTTPServer(
            agg_server,
            host="127.0.0.1",
            port=0,
            tls_config=srv_tls,
            helper_client=helper_rpc,
        ) as http_srv:
            assert helper_srv.base_url.startswith("https://")
            assert http_srv.base_url.startswith("https://")

            # 1a. Client with NO client cert must be rejected at TLS handshake
            no_cert_ctx = ssl.create_default_context(cafile=str(ca_crt))
            with pytest.raises((ssl.SSLError, urllib.error.URLError, OSError)):
                with urllib.request.urlopen(
                    f"{http_srv.base_url}/health", timeout=3.0, context=no_cert_ctx
                ):
                    pass

            # 1b. Client with untrusted rogue CA cert must be rejected
            rogue_crt, rogue_key = generate_untrusted_client_cert(tmp_path / "rogue")
            rogue_tls = TLSConfig(ca_cert_path=ca_crt, cert_path=rogue_crt, key_path=rogue_key)
            rogue_rpc = LiveTenantHTTPClient(http_srv.base_url, timeout=3.0, tls_config=rogue_tls)
            with pytest.raises((ssl.SSLError, urllib.error.URLError, OSError)):
                rogue_rpc.fetch_global_model()

            for _ in range(25):
                if http_srv.tls_rejected_count >= 2:
                    break
                time.sleep(0.02)
            assert http_srv.tls_rejected_count >= 2

            # 2. Authorized mTLS round across Server A + Server B completes cleanly
            rpc = LiveTenantHTTPClient(http_srv.base_url, tls_config=cli_tls)
            g_flat, _, _, _ = rpc.fetch_global_model()
            subs_by_tid = {}
            for tid in TENANTS:
                res = clients[tid].train_and_prepare_submission(
                    g_flat, round_idx=1, participants=list(TENANTS), seed=41
                )
                subs_by_tid[tid] = res
                rpc.submit_update(
                    res.submission,
                    res.update,
                    include_plaintext=False,
                    share_a=res.share_a,
                    share_b=res.share_b,
                    helper_client=helper_rpc,
                )

            assert http_srv.has_any_plaintext_update is False
            screen = rpc.screen_round(1)
            assert screen["screening_mode"] == "two_server_2pc_beaver"
            assert screen["rejected_clients"] == ["tenant_3_education"]
            honest_cohort = screen["accepted_clients"]
            assert len(honest_cohort) == 2

            for tid in honest_cohort:
                resigned = clients[tid].resign_for_cohort(
                    subs_by_tid[tid].update.flat_params,
                    num_samples=subs_by_tid[tid].update.num_samples,
                    round_idx=1,
                    participants=honest_cohort,
                    seed=41,
                )
                rpc.submit_resigned_cohort(resigned)

            agg_resp = complete_verifiable_round(rpc, clients, 1)
            proof = agg_resp["proof_obj"]
            for tid in honest_cohort:
                verdict = clients[tid].verify_and_deploy(
                    proof, expected_round_idx=1, expected_clients=honest_cohort
                )
                assert verdict.ok
                assert clients[tid].verified_round == 1


def test_antispoofing_guard_and_bound_tiered_mitigation(tmp_path: Path) -> None:
    """Verify IP/MAC/port anti-spoofing and confidence-tiered bound rules (`S-07`)."""
    guard = AntiSpoofingGuard()
    ok_ben, reason_ben = guard.validate_packet(
        dpid=1, ipv4_src="10.10.1.10", eth_src="00:00:00:01:00:10", in_port=2
    )
    assert ok_ben and reason_ben == "ok"

    # Attacker on port 4 spoofing benign host's IP with attacker MAC
    ok_ip_spoof, reason_ip = guard.validate_packet(
        dpid=1, ipv4_src="10.10.1.10", eth_src="00:00:00:01:01:00", in_port=4
    )
    assert not ok_ip_spoof and reason_ip == "ip_spoof_mac_mismatch"

    # Attacker on port 4 spoofing benign host's IP + MAC
    ok_mac_spoof, reason_mac = guard.validate_packet(
        dpid=1, ipv4_src="10.10.1.10", eth_src="00:00:00:01:00:10", in_port=4
    )
    assert not ok_mac_spoof and reason_mac == "mac_spoof_port_mismatch"
    assert guard.spoofed_dropped == 2

    policy = MitigationPolicyManager(
        blocklist_path=tmp_path / "tiered_blocklist.json",
        ovs_bridge="s1",
        apply_ovs_cli=False,
    )
    rule_rl, _, new_rl = policy.enforce_drop_rule(
        tenant_id="tenant_1_finance",
        ipv4_src="10.10.1.100",
        prob_attack=0.65,
        eth_src="00:00:00:01:01:00",
        in_port=4,
        action_tier="rate_limit",
    )
    assert new_rl and rule_rl.action_tier == "rate_limit" and rule_rl.in_port == 4
    rule_drop, _, new_drop = policy.enforce_drop_rule(
        tenant_id="tenant_1_finance",
        ipv4_src="10.10.1.100",
        prob_attack=0.98,
        eth_src="00:00:00:01:01:00",
        in_port=4,
        action_tier="drop",
    )
    assert new_drop and rule_drop.action_tier == "drop"
    assert rule_drop.eth_src == "00:00:00:01:01:00"


def test_mitigation_rule_cap_lru_and_prefix_aggregation() -> None:
    """Verify `/28` prefix collapse (excluding benign IPs) and strict LRU cap (`S-08`)."""
    policy = MitigationPolicyManager(
        ovs_bridge="s1",
        apply_ovs_cli=False,
        max_rules=20,
        prefix_agg_threshold=8,
        prefix_agg_bits=28,
        protected_ips=("10.10.1.10", "10.10.1.50"),
    )
    # 1. Flooding 10 IPs inside 10.10.1.160/28 triggers automatic collapse to 1 prefix rule
    for offset in range(160, 170):
        policy.enforce_drop_rule(
            tenant_id="tenant_1_finance",
            ipv4_src=f"10.10.1.{offset}",
            prob_attack=0.95,
        )
    assert policy.aggregated_prefixes_count >= 1
    assert any(r.prefix_cidr == "10.10.1.160/28" for r in policy.active_rules.values())

    # 2. Protected /28 (containing 10.10.1.10) must NOT collapse into prefix rule
    for offset in range(11, 16):
        policy.enforce_drop_rule(
            tenant_id="tenant_1_finance",
            ipv4_src=f"10.10.1.{offset}",
            prob_attack=0.95,
        )
    assert not any(r.prefix_cidr == "10.10.1.0/28" for r in policy.active_rules.values())

    # 3. Flooding isolated IPs across distinct /28 prefixes enforces max_rules via LRU eviction
    for step_idx in range(1, 15):
        base = step_idx * 16 + 1
        for tenant_id, prefix in (
            ("tenant_1_finance", f"10.10.1.{base}"),
            ("tenant_2_healthcare", f"10.10.2.{base}"),
        ):
            policy.enforce_drop_rule(
                tenant_id=tenant_id,
                ipv4_src=prefix,
                prob_attack=0.96,
            )
    assert len(policy.active_rules) <= 20
    assert policy.evicted_rules_count > 0


def test_packet_in_rate_limiter_and_ttm_record() -> None:
    """Verify per-port token bucket rate limiter and TTM timeline calculations (`S-08`, `T-04`)."""
    limiter = PortPacketInRateLimiter(rate_pps=50.0, burst=10.0)
    t0 = 100.0
    allowed = [limiter.allow(1, 4, now_ts=t0) for _ in range(15)]
    assert sum(allowed) == 10
    assert limiter.total_dropped == 5
    # After 0.1s, 5 new tokens replenish cleanly
    assert limiter.allow(1, 4, now_ts=t0 + 0.1) is True

    rec = TTMTimelineRecord(
        episode_id="ep_01",
        tenant_id="tenant_1_finance",
        attack_type="syn_flood",
        poll_interval_sec=1.0,
        t_attack_start=10.0,
        t_poll_detected=10.45,
        t_infer_done=10.452,
        t_rule_installed=10.475,
        t_traffic_stopped=10.505,
        dropped_packets_observed=12,
    )
    assert rec.detection_wait_ms == pytest.approx(450.0)
    assert rec.e2e_ttm_ms == pytest.approx(505.0)
    assert rec.to_dict()["e2e_ttm_ms"] == pytest.approx(505.0)
