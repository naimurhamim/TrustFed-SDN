"""Empirical verification suite for Roadmap Step 5 (`S-01`, `S-02`, `S-03`, `D-06`).

Generates artifacts under:
  - `results/improve/S03/non_iid_and_aseados_asr.json` & `fig_s03_non_iid_frr.{png,pdf}`
  - `results/improve/S02/sybil_boundary.json` & `fig_s02_sybil_boundary.{png,pdf}`
  - `results/improve/D06/sota_baselines_e3.{json,csv}`, `fig_d06_sota_baselines.{png,pdf}`,
    and `tables/tab03_e3_sota_extended.tex`
  - `results/improve/S01/adaptive_attacks.{json,csv}`, `fig_s01_adaptive_attacks.{png,pdf}`,
    and `tables/tab03b_adaptive_attacks.tex`
"""

from __future__ import annotations

import argparse
import csv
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

from sim.run_experiment import (  # noqa: E402
    load_dataset_artifacts,
    resolve_tenant_partitions,
    subsample_tenant_indices_stratified,
)
from trustfed.aggregation import Aggregator, build_aggregator  # noqa: E402
from trustfed.attacks import PoisoningAttack, build_attack, compute_backdoor_asr  # noqa: E402
from trustfed.fl import FLClient, FLServer  # noqa: E402
from trustfed.models import build_model, get_default_device, set_all_seeds  # noqa: E402
from trustfed.privacy import signed_log1p  # noqa: E402

E3_ATTACK_SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "label_flip": (
        "label_flip",
        {"flip_fraction": 1.0, "bidirectional": True, "update_scale": 8.5},
    ),
    "scaling": (
        "scaling",
        {"scale_factor": 10.0, "sign_flip": True},
    ),
    "backdoor": (
        "backdoor",
        {
            "trigger_features": (3, 6, 8),
            "trigger_value": 4.5,
            "target_class": 0,
            "poison_ratio": 0.5,
            "replacement_scale": 6.0,
            "collateral_flip_ratio": 0.5,
        },
    ),
}

ADAPTIVE_ATTACK_SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "alie": ("alie", {}),
    "ipm": ("ipm", {"epsilon": 0.5}),
    "min_max": ("min_max", {"perturbation": "unit_neg_mean"}),
    "min_sum": ("min_sum", {"perturbation": "unit_neg_mean"}),
    "dba": (
        "dba",
        {
            "trigger_features": (3, 6, 8),
            "trigger_value": 4.5,
            "target_class": 0,
            "poison_ratio": 0.5,
            "replacement_scale": 1.8,
        },
    ),
    "norm_bounded": (
        "norm_bounded",
        {
            "inner_attack": "backdoor",
            "max_norm_ratio": 1.4,
            "min_cosine": 0.15,
            "trigger_features": (3, 6, 8),
            "trigger_value": 4.5,
            "poison_ratio": 0.5,
            "replacement_scale": 3.0,
        },
    ),
}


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


def _sample_stratified_root(
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_root: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a clean balanced server root subset strictly from validation split (`X_val`)."""
    rng = np.random.default_rng(int(seed))
    idx_0 = np.flatnonzero(y_val == 0)
    idx_1 = np.flatnonzero(y_val == 1)
    n0 = min(len(idx_0), n_root // 2)
    n1 = min(len(idx_1), n_root - n0)
    c0 = rng.choice(idx_0, size=n0, replace=False) if n0 > 0 else np.empty(0, dtype=np.int64)
    c1 = rng.choice(idx_1, size=n1, replace=False) if n1 > 0 else np.empty(0, dtype=np.int64)
    sel = np.concatenate([c0, c1])
    rng.shuffle(sel)
    return X_val[sel], y_val[sel]


def _make_aggregator(
    agg_name: str,
    *,
    poison_frac: float = 0.2,
    input_dim: int,
    X_root: np.ndarray | None = None,
    y_root: np.ndarray | None = None,
    dev: torch.device | None = None,
    seed: int = 0,
) -> Aggregator:
    norm = agg_name.strip().lower()
    if norm in ("krum", "multi_krum", "bulyan"):
        return build_aggregator(norm, byzantine_fraction=float(poison_frac))
    if norm == "fltrust":
        assert X_root is not None and y_root is not None
        rm = _make_gru(input_dim, dev)
        return build_aggregator(
            "fltrust",
            root_model=rm,
            X_root=X_root,
            y_root=y_root,
            root_epochs=2,
            root_batch_size=64,
            root_lr=2e-3,
            device=dev,
            seed=int(seed),
        )
    if norm == "flame":
        return build_aggregator("flame", seed=int(seed))
    return build_aggregator(norm)


def _scale_log_bounded(
    X_tr_raw: np.ndarray,
    X_te_raw: np.ndarray,
    X_va_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    z_tr = np.clip(signed_log1p(X_tr_raw), -20.0, 20.0)
    mu = np.mean(z_tr, axis=0)
    sd = np.maximum(0.5, np.std(z_tr, axis=0))
    X_tr = np.nan_to_num((z_tr - mu) / sd, nan=0.0).astype(np.float32)
    z_te = np.clip(signed_log1p(X_te_raw), -20.0, 20.0)
    X_te = np.nan_to_num((z_te - mu) / sd, nan=0.0).astype(np.float32)
    X_va = None
    if X_va_raw is not None:
        z_va = np.clip(signed_log1p(X_va_raw), -20.0, 20.0)
        X_va = np.nan_to_num((z_va - mu) / sd, nan=0.0).astype(np.float32)
    return X_tr, X_te, X_va


def _run_poisoned_fl(
    *,
    tr_raw: dict[str, np.ndarray],
    y_mul_train: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    X_root: np.ndarray | None = None,
    y_root: np.ndarray | None = None,
    agg_name: str,
    attack_name: str | None,
    attack_kwargs: dict[str, Any] | None = None,
    poison_frac: float = 0.0,
    max_train_samples: int = 6000,
    rounds: int = 16,
    local_epochs: int = 2,
    batch_size: int = 256,
    lr: float = 0.0015,
    weight_decay: float = 1e-4,
    seed: int = 0,
    dev: torch.device,
    eval_asr: bool = False,
    trigger_features: tuple[int, ...] = (3, 6, 8),
    trigger_value: float = 4.5,
) -> dict[str, float]:
    t_map = subsample_tenant_indices_stratified(
        tr_raw,
        y_mul_train,
        max_total_samples=int(max_train_samples),
        seed=42 + int(seed),
    )
    t_names = sorted(t_map.keys())
    n_total = len(t_names)
    n_mal = int(np.round(float(poison_frac) * n_total)) if attack_name else 0
    rng_mal = np.random.default_rng(int(seed) * 1009 + 17)
    mal_indices = (
        sorted(rng_mal.choice(n_total, size=n_mal, replace=False).tolist()) if n_mal > 0 else []
    )
    mal_set = set(mal_indices)
    input_dim = int(X_te.shape[1])

    set_all_seeds(int(seed))
    g_model = _make_gru(input_dim, dev)
    init_flat = g_model.get_flat_params()

    clients: list[FLClient] = []
    for idx, t in enumerate(t_names):
        cm = _make_gru(input_dim, dev)
        cm.set_flat_params(init_flat)
        atk: PoisoningAttack | None = None
        if idx in mal_set and attack_name:
            kw = dict(attack_kwargs or {})
            if attack_name == "alie":
                kw.setdefault("num_total_clients", n_total)
                kw.setdefault("num_malicious", n_mal)
            elif attack_name == "dba":
                kw["subtrigger_index"] = mal_indices.index(idx)
                kw["num_subtriggers"] = max(2, len(mal_indices))
            atk = build_attack(attack_name, **kw)
        clients.append(FLClient(t, idx, cm, X_tr[t_map[t]], y_tr[t_map[t]], device=dev, attack=atk))

    agg = _make_aggregator(
        agg_name,
        poison_frac=max(float(poison_frac), 0.1),
        input_dim=input_dim,
        X_root=X_root,
        y_root=y_root,
        dev=dev,
        seed=int(seed),
    )
    server = FLServer(g_model, clients, aggregator=agg, X_test=X_te, y_test=y_te, device=dev)
    res = server.fit(
        rounds=int(rounds),
        local_epochs=int(local_epochs),
        batch_size=int(batch_size),
        lr=float(lr),
        weight_decay=float(weight_decay),
        seed=int(seed),
        eval_every=int(rounds),
        eval_per_tenant_every=0,
    )
    fm = dict(res["final_metrics"])
    asr_val = 0.0
    if eval_asr:
        asr_stats = compute_backdoor_asr(
            g_model,
            X_te,
            y_te,
            trigger_features=trigger_features,
            trigger_value=trigger_value,
            target_class=0,
            device=dev,
        )
        asr_val = float(asr_stats["backdoor_asr"]) * 100.0
    return {
        "f1_macro_pct": float(fm["f1_macro"]) * 100.0,
        "accuracy_pct": float(fm["accuracy"]) * 100.0,
        "backdoor_asr_pct": asr_val,
        "mrr_pct": float(res["mean_malicious_rejection_rate"]) * 100.0,
        "frr_pct": float(res["mean_honest_false_rejection_rate"]) * 100.0,
        "agg_ms": float(res["mean_round_aggregation_time_sec"]) * 1000.0,
    }


def _agg_stats(rows: list[dict[str, float]]) -> dict[str, Any]:
    return {
        "f1_mean": round(float(np.mean([r["f1_macro_pct"] for r in rows])), 2),
        "f1_std": round(float(np.std([r["f1_macro_pct"] for r in rows], ddof=1)), 2),
        "asr_mean": round(float(np.mean([r["backdoor_asr_pct"] for r in rows])), 2),
        "asr_std": round(float(np.std([r["backdoor_asr_pct"] for r in rows], ddof=1)), 2),
        "mrr_mean": round(float(np.mean([r["mrr_pct"] for r in rows])), 2),
        "frr_mean": round(float(np.mean([r["frr_pct"] for r in rows])), 2),
        "agg_ms_mean": round(float(np.mean([r["agg_ms"] for r in rows])), 2),
        "runs": rows,
    }


def _plot_s03(non_iid: dict[str, Any], asr_comp: dict[str, Any], out_stem: Path) -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=160)
    alphas = ["0.1", "0.3", "0.5", "1.0"]
    x_l = np.arange(len(alphas))
    frr_v1 = [non_iid[a]["clustering"]["frr_mean"] for a in alphas]
    frr_v2 = [non_iid[a]["clustering_adaptive"]["frr_mean"] for a in alphas]
    w = 0.35
    b1 = ax_l.bar(x_l - w / 2, frr_v1, width=w, color="#d62728", label="v1.0 Clustering")
    b2 = ax_l.bar(x_l + w / 2, frr_v2, width=w, color="#2ca02c", label="v2.0 Adaptive Clustering")
    ax_l.axhline(5.0, color="#333333", linestyle="--", linewidth=1.1, label="5.0% FRR Target")
    for bar, val in zip(list(b1) + list(b2), frr_v1 + frr_v2, strict=True):
        ax_l.text(
            bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", fontsize=8
        )
    ax_l.set_xticks(x_l)
    ax_l.set_xticklabels([f"alpha={a}" for a in alphas])
    ax_l.set_ylabel("Honest False Rejection Rate (%)")
    ax_l.set_title("InSDN Non-IID Honest FRR Across Dirichlet alpha", fontweight="bold")
    ax_l.set_ylim(0.0, max(12.0, max(frr_v1 + frr_v2) + 8.0))
    ax_l.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_l.legend(loc="upper right", fontsize=8.0)

    cfgs = ["v1_linear_6k_clustering", "v2_log_bounded_24k_adaptive", "v2_log_bounded_24k_flame"]
    labels = [
        "v1.0 Clustering\n(Linear 6k)",
        "v2.0 Adaptive\n(Log-Bounded 24k)",
        "FLAME HDBSCAN\n(Log-Bounded 24k)",
    ]
    stds = [asr_comp[c]["attack_20pct"]["asr_std"] for c in cfgs]
    gains = [asr_comp[c]["true_backdoor_gain_mean"] for c in cfgs]
    x_r = np.arange(len(cfgs))
    bars_r = ax_r.bar(
        x_r - 0.18,
        stds,
        width=0.34,
        color=["#d62728", "#1f77b4", "#9467bd"],
        label="Cross-Seed ASR Std (%)",
    )
    bars_g = ax_r.bar(
        x_r + 0.18,
        [abs(g) for g in gains],
        width=0.34,
        color="#ff7f0e",
        alpha=0.85,
        label="|Attack - Clean ASR| (%)",
    )
    for bar, val in zip(bars_r, stds, strict=True):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontsize=8
        )
    for bar, val in zip(bars_g, gains, strict=True):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2,
            abs(val) + 1.2,
            f"{val:+.2f}%",
            ha="center",
            fontsize=8,
        )
    ax_r.set_xticks(x_r)
    ax_r.set_xticklabels(labels, fontsize=8.2)
    ax_r.set_ylabel("Percentage (%)")
    ax_r.set_title("ASEADOS 20% Backdoor: Raw ASR Std vs True Poisoning Gain", fontweight="bold")
    ax_r.set_ylim(0.0, max(65.0, max(stds) + 12.0))
    ax_r.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_r.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def run_s03_benchmark(
    insdn: dict[str, Any], aseados: dict[str, Any], dev: torch.device
) -> dict[str, Any]:
    """Run S-03 Non-IID FRR sweep + ASEADOS Backdoor ASR variance evaluation."""
    print("[Step 5 — S-03] Running Non-IID FRR sweep & ASEADOS Backdoor variance...", flush=True)
    sp = insdn["splits"]
    non_iid: dict[str, Any] = {}
    for alpha in (0.1, 0.3, 0.5, 1.0):
        tr_raw, _ = resolve_tenant_partitions(
            insdn, partition_type="dirichlet", num_tenants=10, dirichlet_alpha=alpha, seed=42
        )
        non_iid[str(alpha)] = {}
        for agg_n in ("fedavg", "clustering", "clustering_adaptive"):
            rows = [
                _run_poisoned_fl(
                    tr_raw=tr_raw,
                    y_mul_train=sp["y_mul_train"],
                    X_tr=sp["X_train_global_scaled"],
                    y_tr=sp["y_bin_train"],
                    X_te=sp["X_test_global_scaled"],
                    y_te=sp["y_bin_test"],
                    agg_name=agg_n,
                    attack_name=None,
                    poison_frac=0.0,
                    rounds=12,
                    seed=s,
                    dev=dev,
                )
                for s in range(5)
            ]
            non_iid[str(alpha)][agg_n] = _agg_stats(rows)
        a_key = str(alpha)
        print(
            f"  [S-03 alpha={alpha}] v1 FRR={non_iid[a_key]['clustering']['frr_mean']:.1f}% -> "
            f"v2 Adaptive FRR={non_iid[a_key]['clustering_adaptive']['frr_mean']:.1f}% "
            f"(F1={non_iid[a_key]['clustering_adaptive']['f1_mean']:.2f}%)",
            flush=True,
        )

    tr_a03, _ = resolve_tenant_partitions(
        insdn, partition_type="dirichlet", num_tenants=10, dirichlet_alpha=0.3, seed=42
    )
    a03_scaling = _agg_stats(
        [
            _run_poisoned_fl(
                tr_raw=tr_a03,
                y_mul_train=sp["y_mul_train"],
                X_tr=sp["X_train_global_scaled"],
                y_tr=sp["y_bin_train"],
                X_te=sp["X_test_global_scaled"],
                y_te=sp["y_bin_test"],
                agg_name="clustering_adaptive",
                attack_name="scaling",
                attack_kwargs=E3_ATTACK_SPECS["scaling"][1],
                poison_frac=0.2,
                rounds=12,
                seed=s,
                dev=dev,
            )
            for s in range(5)
        ]
    )
    print(
        f"  [S-03 alpha=0.3 scaling] F1={a03_scaling['f1_mean']:.2f}% | "
        f"MRR={a03_scaling['mrr_mean']:.1f}% | FRR={a03_scaling['frr_mean']:.1f}%",
        flush=True,
    )

    asp = aseados["splits"]
    tr_ase, _ = resolve_tenant_partitions(
        aseados, partition_type="dirichlet", num_tenants=10, dirichlet_alpha=0.5, seed=42
    )
    X_ase_tr_log, X_ase_te_log, _ = _scale_log_bounded(asp["X_train_raw"], asp["X_test_raw"])
    asr_comp: dict[str, Any] = {}
    bd_kw = E3_ATTACK_SPECS["backdoor"][1]
    for cfg_name, Xtr_use, Xte_use, cap, rds, wd, agg_use in (
        (
            "v1_linear_6k_clustering",
            asp["X_train_global_scaled"],
            asp["X_test_global_scaled"],
            6000,
            16,
            1e-4,
            "clustering",
        ),
        (
            "v2_log_bounded_24k_adaptive",
            X_ase_tr_log,
            X_ase_te_log,
            24000,
            20,
            1e-3,
            "clustering_adaptive",
        ),
        ("v2_log_bounded_24k_flame", X_ase_tr_log, X_ase_te_log, 24000, 20, 1e-3, "flame"),
    ):
        clean_rows = [
            _run_poisoned_fl(
                tr_raw=tr_ase,
                y_mul_train=asp["y_mul_train"],
                X_tr=Xtr_use,
                y_tr=asp["y_bin_train"],
                X_te=Xte_use,
                y_te=asp["y_bin_test"],
                agg_name=agg_use,
                attack_name=None,
                poison_frac=0.0,
                max_train_samples=cap,
                rounds=rds,
                weight_decay=wd,
                seed=s,
                dev=dev,
                eval_asr=True,
            )
            for s in range(5)
        ]
        atk_rows = [
            _run_poisoned_fl(
                tr_raw=tr_ase,
                y_mul_train=asp["y_mul_train"],
                X_tr=Xtr_use,
                y_tr=asp["y_bin_train"],
                X_te=Xte_use,
                y_te=asp["y_bin_test"],
                agg_name=agg_use,
                attack_name="backdoor",
                attack_kwargs=bd_kw,
                poison_frac=0.2,
                max_train_samples=cap,
                rounds=rds,
                weight_decay=wd,
                seed=s,
                dev=dev,
                eval_asr=True,
            )
            for s in range(5)
        ]
        c_st = _agg_stats(clean_rows)
        a_st = _agg_stats(atk_rows)
        gains = [
            a["backdoor_asr_pct"] - c["backdoor_asr_pct"]
            for a, c in zip(atk_rows, clean_rows, strict=True)
        ]
        asr_comp[cfg_name] = {
            "clean_0pct": c_st,
            "attack_20pct": a_st,
            "true_backdoor_gain_mean": round(float(np.mean(gains)), 2),
            "true_backdoor_gain_std": round(float(np.std(gains, ddof=1)), 2),
        }
        tg_mean = asr_comp[cfg_name]["true_backdoor_gain_mean"]
        print(
            f"  [S-03 ASEADOS {cfg_name}] F1={a_st['f1_mean']:.2f}% | "
            f"ASR={a_st['asr_mean']:.2f}+/-{a_st['asr_std']:.2f}% | "
            f"CleanASR={c_st['asr_mean']:.2f}% | TrueGain={tg_mean:+.2f}%",
            flush=True,
        )

    out = {
        "non_iid_frr_sweep": non_iid,
        "alpha_0_3_scaling": a03_scaling,
        "aseados_backdoor": asr_comp,
    }
    s03_dir = REPO_ROOT / "results" / "improve" / "S03"
    s03_dir.mkdir(parents=True, exist_ok=True)
    _plot_s03(non_iid, asr_comp, s03_dir / "fig_s03_non_iid_frr")
    (s03_dir / "non_iid_and_aseados_asr.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )

    assert non_iid["0.3"]["clustering_adaptive"]["frr_mean"] <= 5.0
    assert a03_scaling["frr_mean"] <= 5.0 and a03_scaling["mrr_mean"] >= 95.0
    return out


def _plot_s02(syb_res: dict[str, Any], out_stem: Path) -> None:
    fracs = ["0.4", "0.5", "0.6"]
    x = [40, 50, 60]
    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=160)
    styles = {
        "fedavg": ("FedAvg", "#7f7f7f", "--", "x"),
        "trimmed_mean_b0.2": ("TrimmedMean (b=0.2)", "#ff7f0e", "-.", "s"),
        "median": ("Coord. Median", "#9467bd", ":", "d"),
        "clustering": ("Cosine Clustering (v1/2PC)", "#d62728", "-", "o"),
        "foolsgold": ("FoolsGold", "#1f77b4", "-", "^"),
        "fltrust": ("FLTrust (Root Trust)", "#2ca02c", "-", "*"),
    }
    for key, (lbl, col, ls, mk) in styles.items():
        vals = [syb_res[f][key]["f1_mean"] for f in fracs]
        errs = [syb_res[f][key]["f1_std"] for f in fracs]
        ax.errorbar(
            x,
            vals,
            yerr=errs,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.0,
            capsize=3.5,
            label=lbl,
        )
    ax.axvline(50, color="#222222", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.text(50.5, 42.0, "Honest-Majority\nBoundary (50%)", fontsize=8.2, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(["40% Sybil", "50% Sybil", "60% Sybil"])
    ax.set_ylabel("InSDN Macro-F1 (%)")
    ax.set_title("Sybil Collusion Boundary Stress Test (InSDN N=10)", fontweight="bold")
    ax.set_ylim(10.0, 105.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", ncol=2, fontsize=8.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def run_s02_benchmark(insdn: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Evaluate 40/50/60% Sybil collusion against 6 aggregators on InSDN."""
    print("[Step 5 — S-02] Running Sybil 40/50/60% boundary benchmark...", flush=True)
    sp = insdn["splits"]
    tr_raw, _ = resolve_tenant_partitions(
        insdn, partition_type="dirichlet", num_tenants=10, dirichlet_alpha=0.5, seed=42
    )
    X_root, y_root = _sample_stratified_root(
        sp["X_val_global_scaled"], sp["y_bin_val"], n_root=200, seed=42
    )
    aggs = ("fedavg", "trimmed_mean_b0.2", "median", "clustering", "foolsgold", "fltrust")
    out: dict[str, Any] = {}
    for frac in (0.4, 0.5, 0.6):
        out[str(frac)] = {}
        for agg_n in aggs:
            rows = [
                _run_poisoned_fl(
                    tr_raw=tr_raw,
                    y_mul_train=sp["y_mul_train"],
                    X_tr=sp["X_train_global_scaled"],
                    y_tr=sp["y_bin_train"],
                    X_te=sp["X_test_global_scaled"],
                    y_te=sp["y_bin_test"],
                    X_root=X_root,
                    y_root=y_root,
                    agg_name=agg_n,
                    attack_name="sybil",
                    attack_kwargs={"mode": "sign_flip", "scale_factor": 1.5, "jitter_std": 1e-3},
                    poison_frac=frac,
                    rounds=12,
                    lr=0.002,
                    seed=s,
                    dev=dev,
                )
                for s in range(5)
            ]
            out[str(frac)][agg_n] = _agg_stats(rows)
            st = out[str(frac)][agg_n]
            print(
                f"  [S-02 pf={frac:.1f} {agg_n:17s}] "
                f"F1={st['f1_mean']:.2f}+/-{st['f1_std']:.2f}% | "
                f"MRR={st['mrr_mean']:.1f}%",
                flush=True,
            )

    s02_dir = REPO_ROOT / "results" / "improve" / "S02"
    s02_dir.mkdir(parents=True, exist_ok=True)
    _plot_s02(out, s02_dir / "fig_s02_sybil_boundary")
    (s02_dir / "sybil_boundary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    assert out["0.6"]["fltrust"]["f1_mean"] >= 90.0
    return out


def _write_tab03_extended(res: dict[str, Any], path: Path) -> None:
    lines = [
        "% Generated automatically by scripts/verify_step05_security_sota.py (`D-06`)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Extended E3 SOTA Robust-Aggregation Baselines at 20\% Poisoning "
        r"(Dirichlet $\alpha=0.5$, $N=10$, 5 seeds).}",
        r"\label{tab:e3_sota_extended}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Dataset & Aggregator & Label-Flip F1 (\%) & Scaling F1 (\%) "
        r"& Backdoor F1 (\%) & Backdoor ASR (\%) \\",
        r"\midrule",
    ]
    labels = {
        "fedavg": "FedAvg",
        "trimmed_mean_b0.2": r"Trimmed Mean ($\beta=0.2$)",
        "median": "Coord. Median",
        "krum": "Krum",
        "multi_krum": "Multi-Krum",
        "bulyan": "Bulyan",
        "rfa": "RFA (Geom. Median)",
        "centered_clipping": "Centered Clipping",
        "foolsgold": "FoolsGold",
        "fltrust": "FLTrust (Root)",
        "flame": "FLAME (HDBSCAN)",
        "clustering": r"\textbf{Cosine Clustering (Ours)}",
    }
    for ds_idx, (ds_key, ds_lbl) in enumerate((("insdn", "InSDN"), ("aseados_sdn_iot", "ASEADOS"))):
        if ds_idx > 0:
            lines.append(r"\midrule")
        for agg_k, agg_lbl in labels.items():
            lf = res[ds_key]["label_flip"][agg_k]
            sc = res[ds_key]["scaling"][agg_k]
            bd = res[ds_key]["backdoor"][agg_k]
            lines.append(
                f"{ds_lbl} & {agg_lbl} & "
                f"{lf['f1_mean']:.2f} $\\pm$ {lf['f1_std']:.2f} & "
                f"{sc['f1_mean']:.2f} $\\pm$ {sc['f1_std']:.2f} & "
                f"{bd['f1_mean']:.2f} $\\pm$ {bd['f1_std']:.2f} & "
                f"{bd['asr_mean']:.2f} $\\pm$ {bd['asr_std']:.2f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_d06(res: dict[str, Any], out_stem: Path) -> None:
    aggs = [
        "fedavg",
        "trimmed_mean_b0.2",
        "median",
        "krum",
        "multi_krum",
        "bulyan",
        "rfa",
        "centered_clipping",
        "foolsgold",
        "fltrust",
        "flame",
        "clustering",
    ]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=160)
    for ax, ds_k, ttl in (
        (ax_l, "insdn", "InSDN (20% Poisoned)"),
        (ax_r, "aseados_sdn_iot", "ASEADOS-SDN-IoT (20% Poisoned)"),
    ):
        x = np.arange(len(aggs))
        w = 0.27
        v_lf = [res[ds_k]["label_flip"][a]["f1_mean"] for a in aggs]
        v_sc = [res[ds_k]["scaling"][a]["f1_mean"] for a in aggs]
        v_bd = [res[ds_k]["backdoor"][a]["f1_mean"] for a in aggs]
        ax.bar(x - w, v_lf, width=w, label="Label-Flip", color="#1f77b4")
        ax.bar(x, v_sc, width=w, label="Scaling+SignFlip", color="#ff7f0e")
        ax.bar(x + w, v_bd, width=w, label="Backdoor", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [a.replace("_", "\n") for a in aggs], rotation=35, ha="right", fontsize=7.5
        )
        ax.set_ylabel("Macro-F1 (%)")
        ax.set_title(ttl, fontweight="bold")
        ax.set_ylim(0.0, 106.0)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def run_d06_benchmark(
    insdn: dict[str, Any], aseados: dict[str, Any], dev: torch.device
) -> dict[str, Any]:
    """Run all 12 SOTA robust aggregators across InSDN & ASEADOS E3 20% poisoning (5 seeds)."""
    print("[Step 5 — D-06] Running 12-aggregator E3 SOTA benchmark...", flush=True)
    aggs = (
        "fedavg",
        "trimmed_mean_b0.2",
        "median",
        "krum",
        "multi_krum",
        "bulyan",
        "rfa",
        "centered_clipping",
        "foolsgold",
        "fltrust",
        "flame",
        "clustering",
    )
    out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for ds_key, bundle in (("insdn", insdn), ("aseados_sdn_iot", aseados)):
        sp = bundle["splits"]
        tr_raw, _ = resolve_tenant_partitions(
            bundle, partition_type="dirichlet", num_tenants=10, dirichlet_alpha=0.5, seed=42
        )
        X_root, y_root = _sample_stratified_root(
            sp["X_val_global_scaled"], sp["y_bin_val"], n_root=200, seed=42
        )
        out[ds_key] = {}
        for atk_key, (atk_name, atk_kw) in E3_ATTACK_SPECS.items():
            out[ds_key][atk_key] = {}
            for agg_n in aggs:
                rows = [
                    _run_poisoned_fl(
                        tr_raw=tr_raw,
                        y_mul_train=sp["y_mul_train"],
                        X_tr=sp["X_train_global_scaled"],
                        y_tr=sp["y_bin_train"],
                        X_te=sp["X_test_global_scaled"],
                        y_te=sp["y_bin_test"],
                        X_root=X_root,
                        y_root=y_root,
                        agg_name=agg_n,
                        attack_name=atk_name,
                        attack_kwargs=atk_kw,
                        poison_frac=0.2,
                        rounds=16,
                        seed=s,
                        dev=dev,
                        eval_asr=(atk_key == "backdoor"),
                    )
                    for s in range(5)
                ]
                st = _agg_stats(rows)
                out[ds_key][atk_key][agg_n] = st
                csv_rows.append(
                    {
                        "dataset": ds_key,
                        "attack": atk_key,
                        "aggregator": agg_n,
                        "f1_mean": st["f1_mean"],
                        "f1_std": st["f1_std"],
                        "asr_mean": st["asr_mean"],
                        "asr_std": st["asr_std"],
                        "mrr_mean": st["mrr_mean"],
                        "frr_mean": st["frr_mean"],
                        "agg_ms_mean": st["agg_ms_mean"],
                    }
                )
                print(
                    f"  [D-06 {ds_key:15s} {atk_key:10s} {agg_n:17s}] "
                    f"F1={st['f1_mean']:.2f}+/-{st['f1_std']:.2f}% | ASR={st['asr_mean']:.2f}%",
                    flush=True,
                )

    d06_dir = REPO_ROOT / "results" / "improve" / "D06"
    d06_dir.mkdir(parents=True, exist_ok=True)
    _plot_d06(out, d06_dir / "fig_d06_sota_baselines")
    _write_tab03_extended(out, REPO_ROOT / "tables" / "tab03_e3_sota_extended.tex")
    (d06_dir / "sota_baselines_e3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (d06_dir / "sota_baselines_e3.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    return out


def _write_tab03b_adaptive(res: dict[str, Any], path: Path) -> None:
    lines = [
        "% Generated automatically by scripts/verify_step05_security_sota.py (`S-01`)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Adaptive \& Stealth Poisoning Attacks (Macro-F1 \% $\pm$ std across "
        r"5 seeds; 20\% and 30\% malicious tenants, $N=10$).}",
        r"\label{tab:adaptive_attacks}",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"Dataset & Attack & Mal. & FedAvg & TrimMean & Median "
        r"& Multi-Krum & FLTrust & Clustering (Ours) \\",
        r"\midrule",
    ]
    atk_names = {
        "alie": "ALIE",
        "ipm": "IPM ($\\epsilon=0.5$)",
        "min_max": "Min-Max",
        "min_sum": "Min-Sum",
        "dba": "DBA (F1 / ASR)",
        "norm_bounded": "NormBounded (F1 / ASR)",
    }
    aggs = ("fedavg", "trimmed_mean_b0.2", "median", "multi_krum", "fltrust", "clustering")
    for ds_idx, (ds_key, ds_lbl) in enumerate((("insdn", "InSDN"), ("aseados_sdn_iot", "ASEADOS"))):
        if ds_idx > 0:
            lines.append(r"\midrule")
        for atk_k, atk_lbl in atk_names.items():
            for pf_str, pf_lbl in (("0.2", "20\\%"), ("0.3", "30\\%")):
                cells = []
                for ak in aggs:
                    st = res[ds_key][atk_k][pf_str][ak]
                    if atk_k in ("dba", "norm_bounded"):
                        cells.append(f"{st['f1_mean']:.1f} / {st['asr_mean']:.1f}")
                    else:
                        cells.append(f"{st['f1_mean']:.2f}")
                lines.append(f"{ds_lbl} & {atk_lbl} & {pf_lbl} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_s01(res: dict[str, Any], out_stem: Path) -> None:
    atks = ["alie", "ipm", "min_max", "min_sum", "dba", "norm_bounded"]
    aggs = ["fedavg", "trimmed_mean_b0.2", "median", "multi_krum", "fltrust", "clustering"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=160)
    for ax, ds_k, ttl in (
        (ax_l, "insdn", "InSDN 20% Adaptive Attacks F1 (%)"),
        (ax_r, "aseados_sdn_iot", "ASEADOS 20% Adaptive Attacks F1 (%)"),
    ):
        mat = np.array([[res[ds_k][at]["0.2"][ag]["f1_mean"] for ag in aggs] for at in atks])
        im = ax.imshow(mat, vmin=25.0, vmax=100.0, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(np.arange(len(aggs)))
        ax.set_xticklabels([a.replace("_b0.2", "").replace("_", "\n") for a in aggs], fontsize=8.0)
        ax.set_yticks(np.arange(len(atks)))
        ax.set_yticklabels(
            [a.upper() if a in ("alie", "ipm", "dba") else a for a in atks], fontsize=8.5
        )
        for i in range(len(atks)):
            for j in range(len(aggs)):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="#111111",
                )
        ax.set_title(ttl, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def run_s01_benchmark(
    insdn: dict[str, Any], aseados: dict[str, Any], dev: torch.device
) -> dict[str, Any]:
    """Run S-01 adaptive attacks (ALIE/IPM/MinMax/MinSum/DBA/NormBounded) at 10/20/30%."""
    print("[Step 5 — S-01] Running 6 adaptive attacks x 10/20/30% x 6+ aggregators...", flush=True)
    aggs_core = ("fedavg", "trimmed_mean_b0.2", "median", "multi_krum", "fltrust", "clustering")
    out: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for ds_key, bundle in (("insdn", insdn), ("aseados_sdn_iot", aseados)):
        sp = bundle["splits"]
        tr_raw, _ = resolve_tenant_partitions(
            bundle, partition_type="dirichlet", num_tenants=10, dirichlet_alpha=0.5, seed=42
        )
        X_root, y_root = _sample_stratified_root(
            sp["X_val_global_scaled"], sp["y_bin_val"], n_root=200, seed=42
        )
        out[ds_key] = {}
        for atk_key, (atk_name, atk_kw) in ADAPTIVE_ATTACK_SPECS.items():
            out[ds_key][atk_key] = {}
            is_bd = atk_key in ("dba", "norm_bounded")
            for frac in (0.1, 0.2, 0.3):
                out[ds_key][atk_key][str(frac)] = {}
                agg_list = list(aggs_core)
                if ds_key == "insdn" and frac == 0.2:
                    agg_list.extend(["rfa", "flame"])
                for agg_n in agg_list:
                    rows = [
                        _run_poisoned_fl(
                            tr_raw=tr_raw,
                            y_mul_train=sp["y_mul_train"],
                            X_tr=sp["X_train_global_scaled"],
                            y_tr=sp["y_bin_train"],
                            X_te=sp["X_test_global_scaled"],
                            y_te=sp["y_bin_test"],
                            X_root=X_root,
                            y_root=y_root,
                            agg_name=agg_n,
                            attack_name=atk_name,
                            attack_kwargs=atk_kw,
                            poison_frac=frac,
                            rounds=12,
                            local_epochs=2,
                            batch_size=512,
                            lr=0.003,
                            seed=s,
                            dev=dev,
                            eval_asr=is_bd,
                        )
                        for s in range(5)
                    ]
                    st = _agg_stats(rows)
                    out[ds_key][atk_key][str(frac)][agg_n] = st
                    csv_rows.append(
                        {
                            "dataset": ds_key,
                            "attack": atk_key,
                            "poison_fraction": frac,
                            "aggregator": agg_n,
                            "f1_mean": st["f1_mean"],
                            "f1_std": st["f1_std"],
                            "asr_mean": st["asr_mean"],
                            "asr_std": st["asr_std"],
                            "mrr_mean": st["mrr_mean"],
                            "frr_mean": st["frr_mean"],
                        }
                    )
                c_st = out[ds_key][atk_key][str(frac)]["clustering"]
                f_st = out[ds_key][atk_key][str(frac)]["fltrust"]
                print(
                    f"  [S-01 {ds_key:15s} {atk_key:12s} pf={frac:.1f}] "
                    f"Clustering F1={c_st['f1_mean']:.2f}% "
                    f"(ASR={c_st['asr_mean']:.1f}%, MRR={c_st['mrr_mean']:.1f}%) | "
                    f"FLTrust F1={f_st['f1_mean']:.2f}%",
                    flush=True,
                )

    s01_dir = REPO_ROOT / "results" / "improve" / "S01"
    s01_dir.mkdir(parents=True, exist_ok=True)
    _plot_s01(out, s01_dir / "fig_s01_adaptive_attacks")
    _write_tab03b_adaptive(out, REPO_ROOT / "tables" / "tab03b_adaptive_attacks.tex")
    (s01_dir / "adaptive_attacks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with (s01_dir / "adaptive_attacks.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Step 5 Security, Adaptive Attacks & SOTA Baselines"
    )
    parser.add_argument(
        "--part",
        choices=("all", "s03", "s02", "d06", "s01"),
        default="all",
        help="Subset of Step 5 benchmarks to execute.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev = get_default_device(prefer_gpu=True)
    insdn = load_dataset_artifacts("insdn")
    aseados = (
        load_dataset_artifacts("aseados_sdn_iot")
        if args.part in ("all", "s03", "d06", "s01")
        else {}
    )

    if args.part in ("all", "s03"):
        run_s03_benchmark(insdn, aseados, dev)
    if args.part in ("all", "s02"):
        run_s02_benchmark(insdn, dev)
    if args.part in ("all", "d06"):
        run_d06_benchmark(insdn, aseados, dev)
    if args.part in ("all", "s01"):
        run_s01_benchmark(insdn, aseados, dev)

    print(f"[Step 5 Benchmarks] Completed ({args.part}) in {time.perf_counter() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
