"""Empirical verification suite for Roadmap Step 3 (`L-01` 2PC Screen + `S-05` mTLS)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _step09_experiments import run_ablation_single_seed  # noqa: E402

from sim.run_experiment import benchmark_step06_overhead, load_dataset_artifacts  # noqa: E402
from testbed.fl import (  # noqa: E402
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
)
from trustfed.aggregation import SecureAggregator, build_aggregator  # noqa: E402
from trustfed.fl import ClientUpdate  # noqa: E402
from trustfed.verify import create_local_tenant_agents  # noqa: E402


def _measure_l01_overhead(param_dim: int = 43554) -> dict[str, Any]:
    """Compare wire and latency overhead for pure SecAgg vs Two-Server R4 on `d=43,554`."""
    _, pure_by_n = benchmark_step06_overhead(
        param_dim=param_dim, tenant_counts=(3, 5, 10), num_timed_rounds=10
    )
    r4_by_n: dict[str, Any] = {}
    for n_tenants in (3, 5, 10):
        client_ids = [f"tenant_{i:02d}" for i in range(n_tenants)]
        agents, registry = create_local_tenant_agents(client_ids)
        agg = build_aggregator("secure_robust", scale_bits=20, registry=registry)
        assert isinstance(agg, SecureAggregator)
        gen = torch.Generator(device="cpu").manual_seed(900 + n_tenants)
        global_w = torch.zeros(param_dim, dtype=torch.float32)

        total_times_ms: list[float] = []
        screen_times_ms: list[float] = []
        meta_sample: dict[str, Any] = {}

        for r_idx in range(1, 11):
            base = torch.randn(param_dim, generator=gen) * 0.05
            updates = [
                ClientUpdate(
                    client_id=cid,
                    flat_params=global_w + base + 0.002 * torch.randn(param_dim, generator=gen),
                    flat_delta=torch.zeros(param_dim, dtype=torch.float32),
                    num_samples=1000,
                    train_loss=0.25,
                    local_train_time_sec=0.01,
                    upload_bytes=24 + 4 * param_dim,
                    round_idx=r_idx,
                )
                for cid in client_ids
            ]
            t0 = time.perf_counter()
            res = agg.aggregate(global_w, updates, client_agents=agents)
            total_times_ms.append((time.perf_counter() - t0) * 1000.0)
            screen_times_ms.append(float(res.metadata["robust_screen_ms"]))
            meta_sample = dict(res.metadata)

        plain_b = int(meta_sample["plain_upload_bytes_per_tenant"])
        secagg_up_b = int(meta_sample["secure_upload_bytes_per_tenant"])
        sa_b = int(meta_sample["screen_share_a_bytes_per_tenant"])
        sb_b = int(meta_sample["screen_share_b_bytes_per_tenant"])
        s2s_b = int(meta_sample["screen_s2s_bytes_per_tenant"])
        proof_b = int(meta_sample["proof_wire_bytes"])

        # Exclude initial warmup timing spike
        timed_total = total_times_ms[2:]
        timed_screen = screen_times_ms[2:]
        pure_row = pure_by_n[f"n{n_tenants}"]
        plain_rt = 2 * plain_b
        r4_client_rt_with_full_proof = secagg_up_b + sa_b + sb_b + plain_b + proof_b
        r4_by_n[str(n_tenants)] = {
            "num_tenants": n_tenants,
            "param_dim": param_dim,
            "pure_secagg_round_trip_ratio": float(pure_row["roundtrip_ratio_48bit"]),
            "pure_secagg_protocol_ms": float(pure_row["total_secure_protocol_ms"]),
            "plain_upload_bytes_per_tenant": plain_b,
            "secagg_upload_bytes_per_tenant": secagg_up_b,
            "screen_share_a_bytes_per_tenant": sa_b,
            "screen_share_b_bytes_per_tenant": sb_b,
            "total_client_upload_bytes_per_tenant": secagg_up_b + sa_b + sb_b,
            "proof_wire_bytes_total": proof_b,
            "total_round_trip_overhead_ratio_per_tenant_proof": float(
                meta_sample["total_round_trip_overhead_ratio"]
            ),
            "total_round_trip_overhead_ratio_full_proof": float(r4_client_rt_with_full_proof)
            / float(plain_rt),
            "s2s_beaver_bytes_per_tenant": s2s_b,
            "screen_2pc_ms_mean": round(float(np.mean(timed_screen)), 3),
            "total_r4_agg_ms_mean": round(float(np.mean(timed_total)), 3),
            "screen_consistency_max_diff": float(meta_sample["screen_consistency_max_diff"]),
        }
    return {"pure_secagg": pure_by_n, "r4_2pc": r4_by_n}


def _run_l01_insdn_robustness() -> dict[str, Any]:
    """Run 5-seed E6 R4 on InSDN (`clean`, `scaling`, `label_flip`) with 2PC screening."""
    bundle = load_dataset_artifacts("insdn")
    conditions: dict[str, Any] = {}
    for cond in ("clean", "scaling", "label_flip"):
        runs: list[dict[str, Any]] = []
        for seed in range(5):
            row = run_ablation_single_seed(
                bundle,
                rung="R4_Full_Sim_Verifiable",
                condition=cond,
                seed=seed,
            )
            runs.append(row)
            print(
                f"  [L-01 InSDN {cond:10s} s={seed}] "
                f"F1={row['f1_macro']*100:.2f}% | "
                f"MRR={row['malicious_rejection_rate']*100:.1f}% | "
                f"FRR={row['honest_false_rejection_rate']*100:.1f}%",
                flush=True,
            )
        f1s = [r["f1_macro"] * 100.0 for r in runs]
        mrrs = [r["malicious_rejection_rate"] * 100.0 for r in runs]
        frrs = [r["honest_false_rejection_rate"] * 100.0 for r in runs]
        conditions[cond] = {
            "f1_macro_pct_mean": round(float(np.mean(f1s)), 2),
            "f1_macro_pct_std": round(float(np.std(f1s, ddof=1)), 2),
            "malicious_rejection_rate_pct_mean": round(float(np.mean(mrrs)), 2),
            "honest_false_rejection_rate_pct_mean": round(float(np.mean(frrs)), 2),
            "seeds": runs,
        }
    return conditions


def _measure_mtls_latency(num_warmup: int = 3, num_measured: int = 10) -> dict[str, Any]:
    """Benchmark plain HTTP vs mTLS over full `d=43,554` 3-tenant two-server live rounds."""
    rng = np.random.default_rng(7)
    tenants = ("tenant_1_finance", "tenant_2_healthcare", "tenant_3_education")
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        certs = generate_mtls_bundle(Path(tmp) / "certs")
        ca = certs["ca_cert"]
        srv_tls = TLSConfig(
            ca_cert_path=ca, cert_path=certs["server_cert"], key_path=certs["server_key"]
        )
        hlp_tls = TLSConfig(
            ca_cert_path=ca, cert_path=certs["helper_cert"], key_path=certs["helper_key"]
        )
        cli_tls = TLSConfig(
            ca_cert_path=ca, cert_path=certs["client_cert"], key_path=certs["client_key"]
        )

        for mode_name, use_tls in (("http", False), ("mtls", True)):
            agents, registry = create_local_tenant_agents(tenants)
            clients: dict[str, LiveTenantFLClient] = {}
            for idx, tid in enumerate(tenants):
                y_tr = np.array([0] * 32 + [1] * 32, dtype=np.int64)
                X_tr = rng.normal(0.0, 0.4, size=(64, 19)).astype(np.float32)
                X_tr[y_tr == 1] += 2.0
                clients[tid] = LiveTenantFLClient(
                    tenant_id=tid,
                    client_index=idx,
                    X_train=X_tr,
                    y_train=y_tr,
                    key_material=agents[tid].key_material,
                    registry=registry,
                    rounds=num_warmup + num_measured,
                    local_epochs=1,
                    device=torch.device("cpu"),
                )
            agg_srv = LiveAggregationServer(
                build_live_gru(19), registry=registry, robust_defense=True
            )
            hlp_cfg = hlp_tls if use_tls else None
            srv_cfg = srv_tls if use_tls else None
            cli_cfg = cli_tls if use_tls else None

            round_latencies_ms: list[float] = []
            with LiveHelperHTTPServer(
                registry=registry, host="127.0.0.1", port=0, tls_config=hlp_cfg
            ) as helper_srv:
                helper_rpc = LiveHelperHTTPClient(helper_srv.base_url, tls_config=cli_cfg)
                with LiveAggregationHTTPServer(
                    agg_srv,
                    host="127.0.0.1",
                    port=0,
                    tls_config=srv_cfg,
                    helper_client=helper_rpc,
                ) as http_srv:
                    rpc = LiveTenantHTTPClient(http_srv.base_url, tls_config=cli_cfg)
                    g_ref = agg_srv.get_global_flat_params()
                    # Train once to obtain realistic delta magnitude/direction on d=43,554
                    base_preps = {
                        tid: clients[tid].train_and_prepare_submission(
                            g_ref, round_idx=1, participants=list(tenants), seed=7
                        )
                        for tid in tenants
                    }
                    base_delta = base_preps[tenants[0]].update.flat_params - g_ref
                    for r_idx in range(1, num_warmup + num_measured + 1):
                        g_cur = agg_srv.get_global_flat_params()
                        round_preps = {}
                        for idx_t, tid in enumerate(tenants):
                            upd = base_preps[tid].update
                            # Aligned realistic honest step from current g_cur
                            step = base_delta + (0.001 * (idx_t + 1)) * torch.ones_like(base_delta)
                            w_i = g_cur + step
                            sa, sb = clients[tid].crypto_agent.create_screening_shares(
                                w_i,
                                g_cur,
                                num_samples=upd.num_samples,
                                round_idx=r_idx,
                            )
                            sub = clients[tid].resign_for_cohort(
                                w_i,
                                num_samples=upd.num_samples,
                                round_idx=r_idx,
                                participants=list(tenants),
                            )
                            round_preps[tid] = (sub, upd, sa, sb)

                        t_rpc0 = time.perf_counter()
                        rpc.fetch_global_model()
                        for tid in tenants:
                            sub, upd, sa, sb = round_preps[tid]
                            rpc.submit_update(
                                sub,
                                upd,
                                include_plaintext=False,
                                share_a=sa,
                                share_b=sb,
                                helper_client=helper_rpc,
                            )
                        scr = rpc.screen_round(r_idx)
                        assert len(scr["accepted_clients"]) == 3
                        agg_resp = complete_verifiable_round(rpc, clients, r_idx)
                        for tid in tenants:
                            v = clients[tid].verify_and_deploy(
                                agg_resp["proof_obj"],
                                expected_round_idx=r_idx,
                                expected_clients=list(tenants),
                            )
                            assert v.ok
                        elapsed_ms = (time.perf_counter() - t_rpc0) * 1000.0
                        if r_idx > num_warmup:
                            round_latencies_ms.append(elapsed_ms)

            arr = np.asarray(round_latencies_ms, dtype=np.float64)
            results[mode_name] = {
                "rounds_measured": num_measured,
                "mean_ms": round(float(np.mean(arr)), 3),
                "median_ms": round(float(np.median(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "std_ms": round(float(np.std(arr, ddof=1)), 3),
                "raw_ms": [round(float(x), 3) for x in round_latencies_ms],
            }

    delta_mean = results["mtls"]["mean_ms"] - results["http"]["mean_ms"]
    delta_med = results["mtls"]["median_ms"] - results["http"]["median_ms"]
    return {
        "param_dim": 43554,
        "num_tenants": 3,
        "cipher_suite_note": "ECDSA P-256 CA + ServerB + HelperA + Client mTLS (TLSv1.2+)",
        "http": results["http"],
        "mtls": results["mtls"],
        "added_latency_mean_ms": round(float(delta_mean), 3),
        "added_latency_median_ms": round(float(delta_med), 3),
        "relative_ratio": round(float(results["mtls"]["mean_ms"] / results["http"]["mean_ms"]), 3),
    }


def main() -> int:
    l01_out = REPO_ROOT / "results" / "improve" / "L01" / "summary.json"
    if "--mtls-only" in sys.argv and l01_out.exists():
        print(f"[Step 3 Verify] Reusing existing {l01_out} for --mtls-only...")
    else:
        print("[Step 3 Verify] 1/3 Measuring L-01 wire & 2PC screening overhead (d=43,554)...")
        overhead = _measure_l01_overhead(param_dim=43554)
        for n_key, stats in overhead["r4_2pc"].items():
            print(
                f"  N={n_key:2s} | screen={stats['screen_2pc_ms_mean']:.2f}ms | "
                f"total_agg={stats['total_r4_agg_ms_mean']:.2f}ms | "
                f"client_rt_ratio={stats['total_round_trip_overhead_ratio_full_proof']:.3f}x | "
                f"s2s={stats['s2s_beaver_bytes_per_tenant']:,} B/tenant",
                flush=True,
            )

        print("[Step 3 Verify] 2/3 Running L-01 5-seed InSDN R4 robustness evaluation...")
        insdn = _run_l01_insdn_robustness()
        assert insdn["scaling"]["malicious_rejection_rate_pct_mean"] >= 95.0
        assert insdn["label_flip"]["malicious_rejection_rate_pct_mean"] >= 95.0
        assert insdn["clean"]["honest_false_rejection_rate_pct_mean"] <= 5.0

        l01_out.parent.mkdir(parents=True, exist_ok=True)
        l01_out.write_text(
            json.dumps({"overhead_d43554": overhead, "insdn_5seed_r4": insdn}, indent=2),
            encoding="utf-8",
        )
        print(f"  Saved {l01_out}", flush=True)

    print("[Step 3 Verify] 3/3 Measuring S-05 mTLS vs HTTP two-server RPC latency...")
    mtls_res = _measure_mtls_latency(num_warmup=3, num_measured=10)
    print(
        f"  HTTP mean={mtls_res['http']['mean_ms']:.2f}ms | "
        f"mTLS mean={mtls_res['mtls']['mean_ms']:.2f}ms | "
        f"delta={mtls_res['added_latency_mean_ms']:+.2f}ms ({mtls_res['relative_ratio']:.2f}x)",
        flush=True,
    )
    s05_out = REPO_ROOT / "results" / "improve" / "S05" / "mtls_latency.json"
    s05_out.parent.mkdir(parents=True, exist_ok=True)
    s05_out.write_text(json.dumps(mtls_res, indent=2), encoding="utf-8")
    print(f"  Saved {s05_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
