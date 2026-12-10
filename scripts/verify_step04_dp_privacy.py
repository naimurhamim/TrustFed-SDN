"""Empirical verification suite for Roadmap Step 4 (`L-03`, `P-02`, `P-03`, `P-04`).

Generates artifacts under:
  - `results/improve/L03/summary.json` & `pareto_r4.{png,pdf}`
  - `results/improve/P02/dp_scaler_comparison.json`
  - `results/improve/P03/lira_and_inversion.json`
  - `results/improve/P04/adaptive_vs_uniform_regime.json`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _step09_experiments import (  # noqa: E402
    ABLATION_ATTACK_SPECS,
    NATURAL_N10_PROFILE,
    compute_paired_wilcoxon,
)

from sim.run_experiment import (  # noqa: E402
    load_dataset_artifacts,
    resolve_tenant_partitions,
    subsample_tenant_indices_stratified,
)
from trustfed.aggregation import SecureAggregator, build_aggregator  # noqa: E402
from trustfed.attacks import build_attack  # noqa: E402
from trustfed.fl import FLClient, FLServer  # noqa: E402
from trustfed.models import build_model, get_default_device, set_all_seeds  # noqa: E402
from trustfed.privacy import (  # noqa: E402
    DPConfig,
    DPFLClient,
    DPStandardScaler,
    RDPAccountant,
    allocate_budgets,
    compute_data_driven_sensitivity_scores,
    compute_sensitivity_scores,
    evaluate_gradient_inversion_defenses,
    evaluate_membership_inference,
    run_lira_attack,
    train_shadow_classifier,
)
from trustfed.verify import create_local_tenant_agents  # noqa: E402


def _make_gru(input_dim: int, device: torch.device | None = None) -> torch.nn.Module:
    model = build_model(
        "gru",
        input_dim=int(input_dim),
        num_classes=2,
        hidden_dim=64,
        num_layers=2,
        dropout=0.0,
        seq_mode="single_step",
        num_chunks=1,
    )
    return model.to(device) if device is not None else model


def run_v2_r4_single(
    bundle: dict[str, Any],
    *,
    condition: str = "clean",
    seed: int = 0,
    mean_epsilon: float | None = 4.0,
    scaler_mode: str = "federated_dp",
    epsilon_scaler: float = 0.25,
    clip_bound_scaler: float = 20.0,
    min_std_scaler: float = 0.5,
    min_cosine_to_median: float = -0.03,
    rounds: int = 30,
    steps_per_round: int = 3,
    batch_size: int = 1024,
    max_grad_norm: float = 1.0,
    lr: float = 0.004,
    server_momentum: float = 0.5,
    delta: float = 1e-5,
    aggregator_name: str = "secure_robust",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute one full-data v2.0 `R4` run with P-02 scaler, L-01 2PC, and L-02 Commit-Reveal."""
    dev = device if device is not None else get_default_device(prefer_gpu=True)
    sp = bundle["splits"]
    attack_name, poison_frac, atk_kwargs = ABLATION_ATTACK_SPECS[condition]

    tr_map, te_map = resolve_tenant_partitions(
        bundle, partition_type="natural", num_tenants=10, dirichlet_alpha=0.5, seed=42
    )
    t_names = sorted(tr_map.keys())
    n_total = len(t_names)
    y_train_all = sp["y_bin_train"]
    y_val_all = sp["y_bin_val"]
    y_test_all = sp["y_bin_test"]

    accountants = {t: RDPAccountant() for t in t_names}
    eff_eps_scaler = 0.0
    if scaler_mode == "non_dp_global":
        X_tr_all = sp["X_train_global_scaled"]
        X_va_all = sp["X_val_global_scaled"]
        X_te_all = sp["X_test_global_scaled"]
        X_tr_by_t = {t: X_tr_all[tr_map[t]] for t in t_names}
    elif scaler_mode == "federated_dp":
        raw_by_t = {t: sp["X_train_raw"][tr_map[t]] for t in t_names}
        fed_scaler = DPStandardScaler.fit_federated_dp(
            raw_by_t,
            accountants=accountants if mean_epsilon is not None else None,
            clip_bound=float(clip_bound_scaler),
            use_signed_log1p=True,
            epsilon_scaler=float(epsilon_scaler),
            delta=float(delta),
            min_std=float(min_std_scaler),
            seed=1000 + int(seed),
        )
        eff_eps_scaler = float(fed_scaler.epsilon_spent_)
        X_tr_by_t = {t: fed_scaler.transform(raw_by_t[t]) for t in t_names}
        X_va_all = fed_scaler.transform(sp["X_val_raw"])
        X_te_all = fed_scaler.transform(sp["X_test_raw"])
    elif scaler_mode == "local_dp":
        X_tr_by_t = {}
        local_scalers: list[DPStandardScaler] = []
        for idx_t, t in enumerate(t_names):
            sc_i = DPStandardScaler(
                clip_bound=float(clip_bound_scaler),
                use_signed_log1p=True,
                epsilon_scaler=float(epsilon_scaler),
                delta=float(delta),
                min_std=float(min_std_scaler),
                seed=2000 + 37 * int(seed) + idx_t,
            ).fit_dp(
                sp["X_train_raw"][tr_map[t]],
                accountant=accountants[t] if mean_epsilon is not None else None,
            )
            X_tr_by_t[t] = sc_i.transform(sp["X_train_raw"][tr_map[t]])
            local_scalers.append(sc_i)
        # Evaluate test flows using average DP location/scale across tenants
        mean_avg = np.mean([s.mean_ for s in local_scalers if s.mean_ is not None], axis=0)
        std_avg = np.mean([s.std_ for s in local_scalers if s.std_ is not None], axis=0)
        ref_sc = DPStandardScaler(
            clip_bound=float(clip_bound_scaler),
            use_signed_log1p=True,
            min_std=float(min_std_scaler),
        )
        ref_sc.mean_ = mean_avg
        ref_sc.std_ = np.maximum(float(min_std_scaler), std_avg)
        X_va_all = ref_sc.transform(sp["X_val_raw"])
        X_te_all = ref_sc.transform(sp["X_test_raw"])
        eff_eps_scaler = float(np.mean([s.epsilon_spent_ for s in local_scalers]))
    else:
        raise ValueError(f"Unknown scaler_mode '{scaler_mode}'.")

    input_dim = int(X_te_all.shape[1])
    if mean_epsilon is not None:
        sens = compute_sensitivity_scores(
            {t: sp["y_mul_train"][tr_map[t]] for t in t_names},
            num_classes=len(bundle["class_order"]),
            profile=NATURAL_N10_PROFILE,
        )
        alloc_eps = allocate_budgets(
            {t: sens[t].score for t in t_names},
            float(n_total) * float(mean_epsilon),
            policy="adaptive",
        )
    else:
        alloc_eps = {t: float("inf") for t in t_names}

    n_mal = int(np.round(float(poison_frac) * n_total)) if attack_name != "none" else 0
    rng_mal = np.random.default_rng(int(seed) * 1009 + 17)
    mal_indices = (
        set(rng_mal.choice(n_total, size=n_mal, replace=False).tolist()) if n_mal > 0 else set()
    )

    set_all_seeds(int(seed))
    g_model = _make_gru(input_dim, dev)
    init_flat = g_model.get_flat_params()
    agents, registry = create_local_tenant_agents(t_names)

    clients: list[FLClient] = []
    for idx, t in enumerate(t_names):
        c_model = _make_gru(input_dim, dev)
        c_model.set_flat_params(init_flat)
        atk = build_attack(attack_name, **dict(atk_kwargs or {})) if idx in mal_indices else None
        te_idx = te_map.get(t, np.empty(0, dtype=np.int64))
        x_te_t = X_te_all[te_idx] if len(te_idx) > 0 else None
        y_te_t = y_test_all[te_idx] if len(te_idx) > 0 else None

        if mean_epsilon is not None:
            dpcfg = DPConfig(
                target_epsilon=float(alloc_eps[t]),
                delta=float(delta),
                max_grad_norm=float(max_grad_norm),
                expected_batch_size=int(batch_size),
                steps_per_round=int(steps_per_round),
            )
            cl: FLClient = DPFLClient(
                client_id=t,
                client_index=idx,
                model=c_model,
                X_train=X_tr_by_t[t],
                y_train=y_train_all[tr_map[t]],
                dp_config=dpcfg,
                rounds=int(rounds),
                local_epochs=1,
                X_test=x_te_t,
                y_test=y_te_t,
                device=dev,
                attack=atk,
                initial_accountant=accountants[t],
            )
        else:
            cl = FLClient(
                client_id=t,
                client_index=idx,
                model=c_model,
                X_train=X_tr_by_t[t],
                y_train=y_train_all[tr_map[t]],
                X_test=x_te_t,
                y_test=y_te_t,
                device=dev,
                attack=atk,
            )
        cl._crypto_agent = agents[t]
        clients.append(cl)

    if aggregator_name == "secure_robust":
        agg = build_aggregator(
            "secure_robust",
            scale_bits=20,
            seed=int(seed),
            registry=registry,
            min_cosine_to_median=float(min_cosine_to_median),
        )
        assert isinstance(agg, SecureAggregator)
    else:
        agg = build_aggregator(aggregator_name)
    server = FLServer(
        global_model=g_model,
        clients=clients,
        aggregator=agg,
        X_test=X_te_all,
        y_test=y_test_all,
        X_val=X_va_all,
        y_val=y_val_all,
        class_names=["Benign", "Attack"],
        device=dev,
        server_momentum=float(server_momentum),
    )
    fit_res = server.fit(
        rounds=int(rounds),
        local_epochs=1,
        batch_size=int(batch_size),
        lr=float(lr),
        weight_decay=1e-4,
        seed=int(seed),
        eval_every=int(rounds),
        eval_per_tenant_every=int(rounds),
    )
    fm = fit_res["final_metrics"]
    eps_spent_list = [c.epsilon_spent for c in clients if isinstance(c, DPFLClient)]
    return {
        "dataset": str(bundle["dataset"]),
        "condition": condition,
        "scaler_mode": scaler_mode,
        "seed": int(seed),
        "target_mean_epsilon": mean_epsilon,
        "epsilon_scaler_spent": float(eff_eps_scaler),
        "mean_epsilon_spent": float(np.mean(eps_spent_list)) if eps_spent_list else None,
        "max_epsilon_spent": float(np.max(eps_spent_list)) if eps_spent_list else None,
        "accuracy": float(fm["accuracy"]),
        "f1_macro": float(fm["f1_macro"]),
        "attack_detection_rate": float(fm["attack_detection_rate"]),
        "false_positive_rate": float(fm["false_positive_rate"]),
        "roc_auc": float(fm["roc_auc"]),
        "malicious_rejection_rate": float(fit_res["mean_malicious_rejection_rate"]),
        "honest_false_rejection_rate": float(fit_res["mean_honest_false_rejection_rate"]),
        "wall_time_sec": float(fit_res["total_wall_time_sec"]),
    }


def run_p02_benchmark(insdn: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Compare non-DP, federated DP, and local DP scalers on 3-seed InSDN R4."""
    print("[Step 4 — P-02] Comparing feature scalers across 3 InSDN seeds...", flush=True)
    modes = ("non_dp_global", "federated_dp", "local_dp")
    out: dict[str, Any] = {}
    for mode in modes:
        runs = [
            run_v2_r4_single(
                insdn,
                condition="clean",
                seed=s,
                mean_epsilon=4.0,
                scaler_mode=mode,
                lr=0.004,
                device=dev,
            )
            for s in range(3)
        ]
        f1s = [r["f1_macro"] * 100.0 for r in runs]
        eps_s = [r["epsilon_scaler_spent"] for r in runs]
        eps_t = [r["mean_epsilon_spent"] for r in runs]
        out[mode] = {
            "f1_macro_pct_mean": round(float(np.mean(f1s)), 2),
            "f1_macro_pct_std": round(float(np.std(f1s, ddof=1)), 2),
            "scaler_epsilon_mean": round(float(np.mean(eps_s)), 4),
            "end_to_end_epsilon_mean": round(float(np.mean(eps_t)), 4),
            "runs": runs,
        }
        print(
            f"  [P-02 {mode:14s}] F1={out[mode]['f1_macro_pct_mean']:.2f}% | "
            f"eps_scaler={out[mode]['scaler_epsilon_mean']:.3f} | "
            f"eps_total={out[mode]['end_to_end_epsilon_mean']:.3f}",
            flush=True,
        )
    path = REPO_ROOT / "results" / "improve" / "P02" / "dp_scaler_comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _plot_pareto(pareto_rows: list[dict[str, Any]], out_stem: Path) -> None:
    eps_labels = [
        ("inf" if r["target_mean_epsilon"] is None else f"{r['target_mean_epsilon']:.1f}")
        for r in pareto_rows
    ]
    means = [r["f1_macro_pct_mean"] for r in pareto_rows]
    stds = [r["f1_macro_pct_std"] for r in pareto_rows]

    fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=160)
    x = np.arange(len(pareto_rows))
    ax.errorbar(
        x,
        means,
        yerr=stds,
        marker="o",
        linewidth=2.2,
        capsize=4,
        color="#1f77b4",
        label="v2.0 R4 (Full 2PC Screen + SecAgg + DPStandardScaler + FedAvgM)",
    )
    ax.axhline(90.0, color="#2ca02c", linestyle="--", linewidth=1.3, label="90.0% L-03 Target")
    ax.axhline(
        76.04, color="#d62728", linestyle=":", linewidth=1.4, label="v1.0 R4 Baseline (76.04%)"
    )
    for xi, mv in zip(x, means, strict=True):
        ax.text(xi, mv + 1.8, f"{mv:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"eps={lbl}" for lbl in eps_labels])
    ax.set_ylabel("InSDN N=10 Clean Macro-F1 (%)")
    ax.set_title("TrustFed-SDN v2.0 Full-Stack R4 Utility-Privacy Pareto Curve", fontweight="bold")
    ax.set_ylim(50.0, 105.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def run_l03_benchmark(
    insdn: dict[str, Any],
    aseados: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Run 5-seed L-03 full-data R4 benchmarks on InSDN + ASEADOS plus InSDN Pareto curve."""
    print("[Step 4 — L-03] Running 5-seed high-utility R4 evaluation...", flush=True)
    results: dict[str, Any] = {"insdn": {}, "aseados_sdn_iot": {}, "pareto_insdn": []}

    for ds_key, bundle, lr_val, conds in (
        ("insdn", insdn, 0.004, ("clean", "scaling", "label_flip")),
        ("aseados_sdn_iot", aseados, 0.005, ("clean", "scaling")),
    ):
        for cond in conds:
            runs = [
                run_v2_r4_single(
                    bundle,
                    condition=cond,
                    seed=s,
                    mean_epsilon=4.0,
                    scaler_mode="federated_dp",
                    lr=lr_val,
                    device=dev,
                )
                for s in range(5)
            ]
            f1s = [r["f1_macro"] * 100.0 for r in runs]
            mrrs = [r["malicious_rejection_rate"] * 100.0 for r in runs]
            frrs = [r["honest_false_rejection_rate"] * 100.0 for r in runs]
            max_eps = max(float(r["max_epsilon_spent"] or 0.0) for r in runs)
            results[ds_key][cond] = {
                "f1_macro_pct_mean": round(float(np.mean(f1s)), 2),
                "f1_macro_pct_std": round(float(np.std(f1s, ddof=1)), 2),
                "malicious_rejection_rate_pct_mean": round(float(np.mean(mrrs)), 2),
                "honest_false_rejection_rate_pct_mean": round(float(np.mean(frrs)), 2),
                "max_end_to_end_epsilon_spent": round(max_eps, 4),
                "runs": runs,
            }
            row_summary = results[ds_key][cond]
            print(
                f"  [L-03 {ds_key:15s} {cond:10s}] "
                f"F1={row_summary['f1_macro_pct_mean']:.2f}% "
                f"+/- {row_summary['f1_macro_pct_std']:.2f}% | "
                f"MRR={row_summary['malicious_rejection_rate_pct_mean']:.1f}% | "
                f"FRR={row_summary['honest_false_rejection_rate_pct_mean']:.1f}%",
                flush=True,
            )

    assert results["insdn"]["clean"]["f1_macro_pct_mean"] >= 90.0
    assert results["aseados_sdn_iot"]["clean"]["f1_macro_pct_mean"] >= 75.0
    assert results["insdn"]["scaling"]["malicious_rejection_rate_pct_mean"] >= 95.0
    assert results["insdn"]["label_flip"]["malicious_rejection_rate_pct_mean"] >= 95.0
    assert results["aseados_sdn_iot"]["scaling"]["malicious_rejection_rate_pct_mean"] >= 95.0
    assert results["insdn"]["clean"]["honest_false_rejection_rate_pct_mean"] <= 5.0

    # Utility-privacy Pareto curve across target_mean_epsilon on InSDN R4 (3 seeds each)
    pareto_rows: list[dict[str, Any]] = []
    cached_eps4 = results["insdn"]["clean"]["runs"][:3]
    for eps_target in (0.5, 1.0, 2.0, 4.0, 8.0, None):
        if eps_target == 4.0:
            p_runs = cached_eps4
        else:
            eff_scale_eps = 0.05 if eps_target == 0.5 else (0.10 if eps_target == 1.0 else 0.25)
            p_runs = [
                run_v2_r4_single(
                    insdn,
                    condition="clean",
                    seed=s,
                    mean_epsilon=eps_target,
                    scaler_mode="federated_dp",
                    epsilon_scaler=eff_scale_eps,
                    lr=0.004,
                    device=dev,
                )
                for s in range(3)
            ]
        f1s = [r["f1_macro"] * 100.0 for r in p_runs]
        row = {
            "target_mean_epsilon": eps_target,
            "f1_macro_pct_mean": round(float(np.mean(f1s)), 2),
            "f1_macro_pct_std": round(float(np.std(f1s, ddof=1)), 2),
            "runs": p_runs,
        }
        pareto_rows.append(row)
        print(
            f"  [Pareto eps={str(eps_target):4s}] InSDN R4 F1={row['f1_macro_pct_mean']:.2f}%",
            flush=True,
        )

    results["pareto_insdn"] = pareto_rows
    l03_dir = REPO_ROOT / "results" / "improve" / "L03"
    l03_dir.mkdir(parents=True, exist_ok=True)
    _plot_pareto(pareto_rows, l03_dir / "pareto_r4")
    (l03_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _plot_p03(
    lira_results: dict[str, Any],
    inv_results: dict[str, Any],
    out_stem: Path,
) -> None:
    """Save 2-panel P-03 audit figure (LiRA MIA vs DLG Gradient Inversion)."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=160)

    l_keys = list(lira_results.keys())
    l_labels = [
        k.replace("uniform_", "Uniform\n")
        .replace("adaptive_finance_", "Adaptive\n")
        .replace("no_dp", "No-DP")
        for k in l_keys
    ]
    aucs = [float(lira_results[k]["lira_auc"]) * 100.0 for k in l_keys]
    tprs = [float(lira_results[k]["tpr_at_1pct_fpr"]) * 100.0 for k in l_keys]
    x_l = np.arange(len(l_keys))
    w_l = 0.36
    b1 = ax_l.bar(x_l - w_l / 2.0, aucs, width=w_l, color="#1f77b4", label="LiRA AUC (%)")
    b2 = ax_l.bar(x_l + w_l / 2.0, tprs, width=w_l, color="#ff7f0e", label="TPR @ 1% FPR (%)")
    ax_l.axhline(50.0, color="#666666", linestyle="--", linewidth=1.1, label="Random (50%)")
    for bar, val in zip(list(b1) + list(b2), aucs + tprs, strict=True):
        ax_l.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax_l.set_xticks(x_l)
    ax_l.set_xticklabels(l_labels, fontsize=8.2)
    ax_l.set_ylabel("Percentage (%)")
    ax_l.set_title("LiRA Shadow-Model MIA (16 Shadows)", fontweight="bold", fontsize=10.2)
    ax_l.set_ylim(0.0, max(72.0, max(aucs + tprs) + 12.0))
    ax_l.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_l.legend(loc="upper right", fontsize=8.0)

    d_keys = list(inv_results.keys())
    d_labels = [
        k.replace("plaintext_no_dp", "Plaintext\nNo-DP")
        .replace("dp_sigma_", "DP\nsigma=")
        .replace("secagg_masked", "SecAgg\nMasked")
        for k in d_keys
    ]
    coss = [float(inv_results[k]["feature_cosine_sim_mean"]) for k in d_keys]
    coss_std = [float(inv_results[k]["feature_cosine_sim_std"]) for k in d_keys]
    x_r = np.arange(len(d_keys))
    colors_r = ["#d62728" if k == "plaintext_no_dp" else "#2ca02c" for k in d_keys]
    bars_r = ax_r.bar(x_r, coss, yerr=coss_std, capsize=3.5, width=0.56, color=colors_r, alpha=0.88)
    ax_r.axhline(0.0, color="#555555", linewidth=0.9)
    for bar, val in zip(bars_r, coss, strict=True):
        y_pos = val + 0.04 if val >= 0.0 else val - 0.07
        ax_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{val:.3f}",
            ha="center",
            va="bottom" if val >= 0.0 else "top",
            fontsize=8.0,
            fontweight="bold",
        )
    ax_r.set_xticks(x_r)
    ax_r.set_xticklabels(d_labels, fontsize=8.2)
    ax_r.set_ylabel("Reconstructed Feature Cosine Sim.")
    ax_r.set_title("DLG Gradient Inversion Defense Ranking", fontweight="bold", fontsize=10.2)
    ax_r.set_ylim(min(-0.25, min(coss) - 0.2), max(0.85, max(coss) + 0.2))
    ax_r.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def run_p03_benchmark(insdn: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Run LiRA (16 shadow models) + DLG gradient inversion on InSDN."""
    print("[Step 4 — P-03] Running LiRA (16 shadows) & DLG gradient inversion...", flush=True)
    sp = insdn["splits"]
    X_all = sp["X_train_global_scaled"]
    y_all = sp["y_bin_train"]
    input_dim = int(X_all.shape[1])

    def _mk() -> torch.nn.Module:
        return _make_gru(input_dim)

    # High-memorization small/rare cohort pool (`400` flows: 200 members / 200 non-members)
    rng = np.random.default_rng(77)
    pool_idx = rng.choice(len(X_all), size=400, replace=False)
    X_pool = X_all[pool_idx]
    y_pool = y_all[pool_idx]
    mem_mask = np.zeros(400, dtype=bool)
    mem_mask[:200] = True

    lira_regimes = (
        ("no_dp", None),
        ("uniform_eps_4.0", 4.0),
        ("adaptive_finance_eps_2.85", 2.8476),
        ("adaptive_finance_eps_1.42", 1.4238),
    )
    lira_results: dict[str, Any] = {}
    for label, eps_val in lira_regimes:
        dp_cfg = (
            DPConfig(
                target_epsilon=float(eps_val),
                delta=1e-5,
                max_grad_norm=1.0,
                expected_batch_size=64,
            )
            if eps_val is not None
            else None
        )
        t_model = train_shadow_classifier(
            _mk,
            X_pool[mem_mask],
            y_pool[mem_mask],
            epochs=25,
            batch_size=64,
            lr=3e-3,
            dp_config=dp_cfg,
            seed=99,
            device=dev,
        )
        res = run_lira_attack(
            _mk,
            t_model,
            X_pool,
            y_pool,
            mem_mask,
            num_shadow_models=16,
            shadow_epochs=25,
            shadow_batch_size=64,
            shadow_lr=3e-3,
            shadow_dp_config=dp_cfg,
            seed=123,
            device=dev,
        )
        lira_results[label] = res
        print(
            f"  [LiRA {label:25s}] AUC={res['lira_auc']:.4f} | "
            f"TPR@0.1%FPR={res['tpr_at_0_1pct_fpr']*100:.2f}% | "
            f"TPR@1%FPR={res['tpr_at_1pct_fpr']*100:.2f}%",
            flush=True,
        )

    # DLG gradient inversion on 10 individual flows (CPU functional_gru_forward)
    base_model = _make_gru(input_dim, torch.device("cpu"))
    inv_idx = rng.choice(len(X_all), size=10, replace=False)
    inv_results = evaluate_gradient_inversion_defenses(
        base_model,
        X_all[inv_idx],
        y_all[inv_idx],
        dp_sigmas=(0.0, 1.25, 2.5, 5.0),
        clip_norm=1.0,
        steps=200,
        seed=42,
        device=torch.device("cpu"),
    )
    for reg, stats in inv_results.items():
        print(
            f"  [DLG {reg:16s}] cos={stats['feature_cosine_sim_mean']:.4f} | "
            f"MSE={stats['reconstruction_mse_mean']:.4f}",
            flush=True,
        )

    p03_dir = REPO_ROOT / "results" / "improve" / "P03"
    p03_dir.mkdir(parents=True, exist_ok=True)
    _plot_p03(lira_results, inv_results, p03_dir / "p03_lira_inversion")
    out = {"lira_small_cohort": lira_results, "gradient_inversion": inv_results}
    (p03_dir / "lira_and_inversion.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_p04_benchmark(insdn: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Run 10-seed Data-Driven Adaptive vs Uniform DP regime study on InSDN natural N=3."""
    print("[Step 4 — P-04] Running 10-seed Data-Driven Adaptive vs Uniform DP...", flush=True)
    sp = insdn["splits"]
    X_tr = sp["X_train_global_scaled"]
    X_va = sp["X_val_global_scaled"]
    X_te = sp["X_test_global_scaled"]
    y_tr = sp["y_bin_train"]
    y_te = sp["y_bin_test"]
    input_dim = int(X_tr.shape[1])

    tr_raw, te_map = resolve_tenant_partitions(
        insdn, partition_type="natural", num_tenants=3, dirichlet_alpha=0.5, seed=42
    )
    regimes: dict[str, Any] = {}

    for eps_bar in (1.0, 2.0, 4.0):
        policy_rows: dict[str, list[dict[str, float]]] = {"adaptive": [], "uniform": []}
        for seed in range(10):
            tr_map = subsample_tenant_indices_stratified(
                tr_raw, sp["y_mul_train"], max_total_samples=12000, seed=42 + seed
            )
            t_names = sorted(tr_map.keys())
            dd_sens = compute_data_driven_sensitivity_scores(
                {t: sp["y_mul_train"][tr_map[t]] for t in t_names},
                num_classes=len(insdn["class_order"]),
            )
            scores_map = {t: dd_sens[t].score for t in t_names}

            for policy in ("adaptive", "uniform"):
                alloc = allocate_budgets(scores_map, 3.0 * float(eps_bar), policy=policy)
                set_all_seeds(seed)
                g_model = _make_gru(input_dim, dev)
                init_flat = g_model.get_flat_params()
                clients: list[FLClient] = []
                for idx, t in enumerate(t_names):
                    cm = _make_gru(input_dim, dev)
                    cm.set_flat_params(init_flat)
                    te_idx = te_map.get(t, np.empty(0, dtype=np.int64))
                    dpcfg = DPConfig(
                        target_epsilon=float(alloc[t]),
                        delta=1e-5,
                        max_grad_norm=0.5,
                        expected_batch_size=512,
                    )
                    clients.append(
                        DPFLClient(
                            t,
                            idx,
                            cm,
                            X_tr[tr_map[t]],
                            y_tr[tr_map[t]],
                            dp_config=dpcfg,
                            rounds=12,
                            local_epochs=1,
                            X_test=X_te[te_idx] if len(te_idx) > 0 else None,
                            y_test=y_te[te_idx] if len(te_idx) > 0 else None,
                            device=dev,
                        )
                    )
                server = FLServer(
                    g_model,
                    clients,
                    X_test=X_te,
                    y_test=y_te,
                    X_val=X_va,
                    y_val=sp["y_bin_val"],
                    device=dev,
                )
                fit_res = server.fit(
                    rounds=12,
                    local_epochs=1,
                    batch_size=512,
                    lr=0.0025,
                    seed=seed,
                    eval_every=12,
                    eval_per_tenant_every=12,
                )
                # Evaluate worst-case MIA exposure on rare tenant_1_finance local model
                t1_c = clients[0]
                mia_t1 = evaluate_membership_inference(
                    t1_c.model,
                    X_tr[tr_map[t_names[0]]],
                    y_tr[tr_map[t_names[0]]],
                    X_te[te_map[t_names[0]]],
                    y_te[te_map[t_names[0]]],
                    device=dev,
                    seed=seed,
                )
                policy_rows[policy].append(
                    {
                        "f1_macro": float(fit_res["final_metrics"]["f1_macro"]),
                        "t1_eps": float(alloc[t_names[0]]),
                        "t1_mia_auc": float(mia_t1["mia_auc"]),
                        "t1_mia_tpr5": float(mia_t1["mia_tpr_at_5pct_fpr"]),
                    }
                )

        adap_f1 = [r["f1_macro"] * 100.0 for r in policy_rows["adaptive"]]
        unif_f1 = [r["f1_macro"] * 100.0 for r in policy_rows["uniform"]]
        adap_mia = [r["t1_mia_auc"] * 100.0 for r in policy_rows["adaptive"]]
        unif_mia = [r["t1_mia_auc"] * 100.0 for r in policy_rows["uniform"]]
        w_f1 = compute_paired_wilcoxon(adap_f1, unif_f1)
        w_mia = compute_paired_wilcoxon(unif_mia, adap_mia)  # positive diff = adaptive lowers MIA

        regimes[f"eps_{eps_bar}"] = {
            "adaptive_f1_mean": round(float(np.mean(adap_f1)), 2),
            "uniform_f1_mean": round(float(np.mean(unif_f1)), 2),
            "f1_wilcoxon_p": round(float(w_f1["p_value"]), 4),
            "adaptive_t1_eps": round(
                float(np.mean([r["t1_eps"] for r in policy_rows["adaptive"]])), 3
            ),
            "uniform_t1_eps": round(float(eps_bar), 3),
            "adaptive_t1_mia_auc_mean": round(float(np.mean(adap_mia)), 2),
            "uniform_t1_mia_auc_mean": round(float(np.mean(unif_mia)), 2),
            "mia_wilcoxon_p": round(float(w_mia["p_value"]), 4),
            "adaptive_wins_f1": int(w_f1["wins_a_gt_b"]),
            "adaptive_wins_mia": int(w_mia["wins_a_gt_b"]),
        }
        r_info = regimes[f"eps_{eps_bar}"]
        print(
            f"  [P-04 eps={eps_bar:.1f} n=10] F1 Adap={r_info['adaptive_f1_mean']:.2f}% vs "
            f"Unif={r_info['uniform_f1_mean']:.2f}% (p={r_info['f1_wilcoxon_p']:.4f}) | "
            f"t1_eps={r_info['adaptive_t1_eps']:.2f} vs {r_info['uniform_t1_eps']:.2f} | "
            f"MIA Adap={r_info['adaptive_t1_mia_auc_mean']:.2f}% vs "
            f"Unif={r_info['uniform_t1_mia_auc_mean']:.2f}% (p={r_info['mia_wilcoxon_p']:.4f})",
            flush=True,
        )

    path = REPO_ROOT / "results" / "improve" / "P04" / "adaptive_vs_uniform_regime.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(regimes, indent=2), encoding="utf-8")
    return regimes


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 4 DP Utility & Privacy Audit Benchmarks")
    parser.add_argument(
        "--part",
        choices=("all", "l03", "p02", "p03", "p04"),
        default="all",
        help="Subset of Step 4 benchmarks to execute.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = get_default_device(prefer_gpu=True)
    insdn = load_dataset_artifacts("insdn")
    aseados = load_dataset_artifacts("aseados_sdn_iot") if args.part in ("all", "l03") else {}

    if args.part in ("all", "p02"):
        run_p02_benchmark(insdn, dev)
    if args.part in ("all", "l03"):
        run_l03_benchmark(insdn, aseados, dev)
    if args.part in ("all", "p03"):
        run_p03_benchmark(insdn, dev)
    if args.part in ("all", "p04"):
        run_p04_benchmark(insdn, dev)

    print(f"[Step 4 Benchmarks] Completed ({args.part}) in {time.perf_counter() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
