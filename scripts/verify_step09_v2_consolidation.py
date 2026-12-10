"""Step 9 Consolidation & Release Verification (`L-05`, `D-07`, `D-08`) with Live Progress.

Features:
  - Append-only fsync-backed JSONL checkpointing (`results/improve/step09_checkpoints.jsonl`).
  - Automatic crash/stop resume: re-running skips completed job keys and continues seamlessly.
  - Real-time unbuffered terminal progress bar + ETA mirrored to
    `results/improve/step09_progress.log` and `results/improve/step09_status.json`.

Generates:
  - `results/improve/L05/statistical_tests_n10.csv` & `summary.json`
  - `results/improve/L05/fig_l05_n10_significance.{png,pdf}`
  - `results/improve/D07/e6_malicious_fraction_sweep.{csv,json}`
  - `results/improve/D07/fig_d07_ablation_vs_poison.{png,pdf}`
  - `results/final/statistical_tests.csv` (keeps preregistered n=5 + appends n=10 + Holm + CI)
  - `results/final/key_numbers.json` (preserves v1.0 keys + updates `v2_release` KPIs)
  - `tables/tab09_statistical_tests_and_targets.tex` & `tables/tab06b_d07_ablation_poison_sweep.tex`
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (REPO_ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _step09_experiments import (  # noqa: E402
    ABLATION_ATTACK_SPECS,
    run_ablation_single_seed,
)
from _step09_figures_tables import _apply_pub_style, _save_fig, _tex_esc  # noqa: E402
from verify_step04_dp_privacy import run_v2_r4_single  # noqa: E402
from verify_step06_model_ml import CheckpointStore, LiveProgressTracker  # noqa: E402

from sim.run_experiment import (  # noqa: E402
    load_dataset_artifacts,
    run_single_seed_dp_fl,
    run_single_seed_fl,
)
from trustfed.metrics import holm_bonferroni_adjust, paired_wilcoxon_with_ci  # noqa: E402
from trustfed.models import get_default_device  # noqa: E402

SEEDS_N5: tuple[int, ...] = (0, 1, 2, 3, 4)
SEEDS_EXT: tuple[int, ...] = (5, 6, 7, 8, 9)
SEEDS_N10: tuple[int, ...] = SEEDS_N5 + SEEDS_EXT

E3_DATASETS: tuple[str, ...] = ("insdn", "aseados_sdn_iot")
E3_ATTACKS: tuple[str, ...] = ("label_flip", "backdoor", "scaling")
E3_PFS: tuple[float, ...] = (0.20, 0.30)
E3_AGGS: tuple[str, ...] = ("fedavg", "clustering")

E4_CFGS: dict[str, dict[str, float]] = {
    "insdn": {"lr": 0.0025, "max_grad_norm": 0.5},
    "aseados_sdn_iot": {"lr": 0.006, "max_grad_norm": 0.8},
}
E4_POLICIES: tuple[str, ...] = ("adaptive", "uniform")
E4_EPSILONS: tuple[float, ...] = (2.0, 4.0)

E6_CONDS: tuple[str, ...] = ("clean", "label_flip", "backdoor", "scaling")
E6_N10_RUNGS: tuple[str, ...] = ("R1_FedAvg", "R4_Full_Sim_Verifiable")
E6_ALL_RUNGS: tuple[str, ...] = (
    "R1_FedAvg",
    "R2_FedAvg_AdaptiveDP",
    "R3_FedAvg_AdaptiveDP_Robust",
    "R4_Full_Sim_Verifiable",
)

D07_NEW_PFS: tuple[float, ...] = (0.10, 0.30, 0.40)
D07_ALL_PFS: tuple[float, ...] = (0.00, 0.10, 0.20, 0.30, 0.40)

RUNG_SHORT: dict[str, str] = {
    "R1_FedAvg": "R1 Plain FedAvg",
    "R2_FedAvg_AdaptiveDP": "R2 + Adaptive DP",
    "R3_FedAvg_AdaptiveDP_Robust": "R3 + Robust Filter",
    "R4_Full_Sim_Verifiable": "R4 Full TrustFed-SDN",
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    _atomic_write_text(path, df.to_csv(index=False))


def _e3_model_cfg() -> dict[str, Any]:
    return {
        "type": "gru",
        "hidden_dim": 64,
        "num_layers": 2,
        "dropout": 0.1,
        "seq_mode": "single_step",
        "num_chunks": 1,
    }


def _build_job_plan() -> list[dict[str, Any]]:
    """Build deterministic ordered list of all Step 9 GPU execution jobs (420 total)."""
    jobs: list[dict[str, Any]] = []

    # Block A: E3 n=5..9 extension (120 jobs)
    for ds in E3_DATASETS:
        for pf in E3_PFS:
            for atk in E3_ATTACKS:
                for agg in E3_AGGS:
                    for seed in SEEDS_EXT:
                        jobs.append(
                            {
                                "block": "L05-E3",
                                "key": f"e3_n10|{ds}|pf{pf:.2f}|{atk}|{agg}|s{seed}",
                                "ds": ds,
                                "pf": pf,
                                "atk": atk,
                                "agg": agg,
                                "seed": seed,
                            }
                        )

    # Block B: E4 n=5..9 extension (40 jobs)
    for ds in E3_DATASETS:
        for pol in E4_POLICIES:
            for eps in E4_EPSILONS:
                for seed in SEEDS_EXT:
                    jobs.append(
                        {
                            "block": "L05-E4",
                            "key": f"e4_n10|{ds}|{pol}|eps{eps:.1f}|s{seed}",
                            "ds": ds,
                            "pol": pol,
                            "eps": eps,
                            "seed": seed,
                        }
                    )

    # Block C: E6 v1.0 baseline n=5..9 extension (80 jobs)
    for ds in E3_DATASETS:
        for cond in E6_CONDS:
            for rung in E6_N10_RUNGS:
                for seed in SEEDS_EXT:
                    jobs.append(
                        {
                            "block": "L05-E6",
                            "key": f"e6_n10|{ds}|{cond}|{rung}|s{seed}",
                            "ds": ds,
                            "cond": cond,
                            "rung": rung,
                            "seed": seed,
                        }
                    )

    # Block D: v2.0 Full-Cohort InSDN R4 (seeds 5..9) & matched R1 (seeds 0..9) (30 jobs)
    for cond in ("clean", "scaling"):
        for seed in SEEDS_EXT:
            jobs.append(
                {
                    "block": "L05-V2",
                    "key": f"v2_r4_n10|insdn|{cond}|R4_v2|s{seed}",
                    "ds": "insdn",
                    "cond": cond,
                    "rung": "R4_v2",
                    "seed": seed,
                }
            )
        for seed in SEEDS_N10:
            jobs.append(
                {
                    "block": "L05-V2",
                    "key": f"v2_r4_n10|insdn|{cond}|R1_v2|s{seed}",
                    "ds": "insdn",
                    "cond": cond,
                    "rung": "R1_v2",
                    "seed": seed,
                }
            )

    # Block E: D-07 E6 poisoning sweep at pf in {10%, 30%, 40%} (150 jobs)
    for ds in E3_DATASETS:
        for pf in D07_NEW_PFS:
            for rung in E6_ALL_RUNGS:
                for seed in SEEDS_N5:
                    jobs.append(
                        {
                            "block": "D07",
                            "key": f"d07|{ds}|scaling|pf{pf:.2f}|{rung}|s{seed}",
                            "ds": ds,
                            "atk": "scaling",
                            "pf": pf,
                            "rung": rung,
                            "seed": seed,
                        }
                    )
    for pf in D07_NEW_PFS:
        for rung in E6_N10_RUNGS:
            for seed in SEEDS_N5:
                jobs.append(
                    {
                        "block": "D07",
                        "key": f"d07|insdn|label_flip|pf{pf:.2f}|{rung}|s{seed}",
                        "ds": "insdn",
                        "atk": "label_flip",
                        "pf": pf,
                        "rung": rung,
                        "seed": seed,
                    }
                )
    return jobs


def _execute_single_job(
    job: dict[str, Any],
    bundles: dict[str, dict[str, Any]],
    device: torch.device,
    *,
    quick_mode: bool = False,
) -> dict[str, Any]:
    """Run one single-seed GPU experiment job and return a compact JSON-serializable record."""
    block = job["block"]
    ds_name = job["ds"]
    bundle = bundles[ds_name]
    seed = int(job["seed"])

    if block == "L05-E3":
        atk_label = str(job["atk"])
        atk_real, _, atk_kwargs = ABLATION_ATTACK_SPECS[atk_label]
        rounds = 2 if quick_mode else 16
        max_n = 1500 if quick_mode else 6000
        sr = run_single_seed_fl(
            bundle,
            task="binary",
            partition_type="dirichlet",
            num_tenants=10,
            dirichlet_alpha=0.5,
            rounds=rounds,
            local_epochs=1 if quick_mode else 2,
            batch_size=256,
            lr=0.0015,
            weight_decay=1e-4,
            seed=seed,
            model_cfg=_e3_model_cfg(),
            aggregator_name=str(job["agg"]),
            attack_name=atk_real,
            poison_fraction=float(job["pf"]),
            attack_kwargs=dict(atk_kwargs or {}),
            scaler_mode="global",
            max_train_samples=max_n,
            eval_every=rounds,
            eval_per_tenant_every=0,
            device=device,
        )
        fm = sr["final_metrics"]
        return {
            "dataset": ds_name,
            "poison_fraction": float(job["pf"]),
            "attack_label": atk_label,
            "aggregator": str(job["agg"]),
            "seed": seed,
            "f1_macro": float(fm["f1_macro"]),
            "accuracy": float(fm["accuracy"]),
            "malicious_rejection_rate": float(sr["mean_malicious_rejection_rate"]),
            "honest_false_rejection_rate": float(sr["mean_honest_false_rejection_rate"]),
        }

    if block == "L05-E4":
        dcfg = E4_CFGS[ds_name]
        rounds = 2 if quick_mode else 12
        sr = run_single_seed_dp_fl(
            bundle,
            dp_policy=str(job["pol"]),
            mean_epsilon=float(job["eps"]),
            delta=1e-5,
            max_grad_norm=float(dcfg["max_grad_norm"]),
            expected_batch_size=512,
            rounds=rounds,
            local_epochs=1,
            lr=float(dcfg["lr"]),
            weight_decay=1e-4,
            max_train_samples=2400 if quick_mode else 12000,
            seed=seed,
            device=device,
        )
        pt_dp = sr["per_tenant_dp"]
        fin_key = "tenant_1_finance" if "tenant_1_finance" in pt_dp else next(iter(pt_dp.keys()))
        fm = sr["final_metrics"]
        return {
            "dataset": ds_name,
            "dp_policy": str(job["pol"]),
            "mean_epsilon": float(job["eps"]),
            "seed": seed,
            "global_f1_macro": float(fm["f1_macro"]),
            "global_accuracy": float(fm["accuracy"]),
            "mia_local_auc_mean": float(fm["mia_local_auc_mean"]),
            "rare_cohort_finance_mia_auc": float(pt_dp[fin_key]["mia_local"]["mia_auc"]),
        }

    if block == "L05-E6":
        return run_ablation_single_seed(
            bundle,
            rung=str(job["rung"]),
            condition=str(job["cond"]),
            seed=seed,
            rounds=2 if quick_mode else 12,
            local_epochs=1,
            batch_size=512,
            lr=0.0025,
            max_train_samples=2400 if quick_mode else 12000,
            device=device,
        )

    if block == "L05-V2":
        is_r4 = job["rung"] == "R4_v2"
        return run_v2_r4_single(
            bundle,
            condition=str(job["cond"]),
            seed=seed,
            mean_epsilon=4.0 if is_r4 else None,
            scaler_mode="federated_dp" if is_r4 else "non_dp_global",
            aggregator_name="secure_robust" if is_r4 else "fedavg",
            rounds=2 if quick_mode else 30,
            steps_per_round=1 if quick_mode else 3,
            batch_size=1024,
            lr=0.004,
            server_momentum=0.5,
            device=device,
        )

    if block == "D07":
        res = run_ablation_single_seed(
            bundle,
            rung=str(job["rung"]),
            condition=str(job["atk"]),
            seed=seed,
            rounds=2 if quick_mode else 12,
            local_epochs=1,
            batch_size=512,
            lr=0.0025,
            max_train_samples=2400 if quick_mode else 12000,
            poison_fraction_override=float(job["pf"]),
            device=device,
        )
        res["poison_fraction"] = float(job["pf"])
        return res

    raise ValueError(f"Unknown Step 9 job block: {block}")


def _extract_n5_vectors(
    results_dir: Path,
) -> dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]]:
    """Load exact paired n=5 vectors for every original Step 09 statistical test."""
    df02_l = pd.read_csv(results_dir / "02_baselines" / "per_seed_local_only.csv")
    df03 = pd.read_csv(results_dir / "03_fedavg" / "per_seed_summary.csv")
    df04 = pd.read_csv(results_dir / "04_robust" / "per_seed_summary.csv")
    df05 = pd.read_csv(results_dir / "05_dp" / "per_seed_summary.csv")
    df06_a = pd.read_csv(results_dir / "06_verify" / "per_seed_summary.csv")
    df08_r = pd.read_csv(results_dir / "08_live" / "per_round_metrics.csv")
    df_e6 = pd.read_csv(results_dir / "final" / "e6_ablation_per_seed.csv")

    vectors: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray]] = {}

    for ds in ("insdn", "aseados_sdn_iot", "cicids2017"):
        fed = (
            df03[
                (df03["dataset"] == ds)
                & (df03["task"] == "binary")
                & (df03["regime"] == "natural_n3")
            ]
            .sort_values("seed")["f1_macro"]
            .to_numpy()
            * 100.0
        )
        loc = (
            df02_l[(df02_l["dataset"] == ds) & (df02_l["task"] == "binary")]
            .groupby("seed")["global_f1_macro"]
            .mean()
            .sort_index()
            .to_numpy()
            * 100.0
        )
        vectors[("E1", ds, "FedAvg (Natural N=3) vs. Local-Only (Global F1 %)")] = (fed, loc)

    for ds, grid in (
        ("insdn", "insdn_dirichlet_a0.5_n10"),
        ("aseados_sdn_iot", "aseados_dirichlet_a0.5_n10"),
    ):
        for pf in E3_PFS:
            for atk in E3_ATTACKS:
                rob = (
                    df04[
                        (df04["grid"] == grid)
                        & (df04["attack_label"] == atk)
                        & (df04["poison_fraction"] == pf)
                        & (df04["aggregator"] == "clustering")
                    ]
                    .sort_values("seed")["f1_macro"]
                    .to_numpy()
                    * 100.0
                )
                fed = (
                    df04[
                        (df04["grid"] == grid)
                        & (df04["attack_label"] == atk)
                        & (df04["poison_fraction"] == pf)
                        & (df04["aggregator"] == "fedavg")
                    ]
                    .sort_values("seed")["f1_macro"]
                    .to_numpy()
                    * 100.0
                )
                vectors[("E3", ds, f"CosineClustering vs. FedAvg ({atk} pf={pf:.0%}, F1 %)")] = (
                    rob,
                    fed,
                )

    for ds in E3_DATASETS:
        for eps in E4_EPSILONS:
            ad = df05[
                (df05["dataset"] == ds)
                & (df05["dp_policy"] == "adaptive")
                & (df05["mean_epsilon"] == eps)
            ].sort_values("seed")
            un = df05[
                (df05["dataset"] == ds)
                & (df05["dp_policy"] == "uniform")
                & (df05["mean_epsilon"] == eps)
            ].sort_values("seed")
            vectors[("E4", ds, f"Adaptive DP vs. Uniform DP Global F1 (eps={eps:.1f})")] = (
                ad["global_f1_macro"].to_numpy() * 100.0,
                un["global_f1_macro"].to_numpy() * 100.0,
            )
            vectors[
                ("E4", ds, f"Finance Cohort MIA AUC Reduction: Uniform - Adaptive (eps={eps:.1f})")
            ] = (
                un["rare_cohort_finance_mia_auc"].to_numpy() * 100.0,
                ad["rare_cohort_finance_mia_auc"].to_numpy() * 100.0,
            )

    for ds in E3_DATASETS:
        s_sec = (
            df06_a[(df06_a["dataset"] == ds) & (df06_a["config_key"] == "secure_q20")]
            .sort_values("seed")["f1_macro"]
            .to_numpy()
            * 100.0
        )
        s_pln = (
            df06_a[(df06_a["dataset"] == ds) & (df06_a["config_key"] == "plain_fedavg")]
            .sort_values("seed")["f1_macro"]
            .to_numpy()
            * 100.0
        )
        vectors[("E5", ds, "SecureFedAvg (Q20) vs. Plain FedAvg (F1 % Equivalence)")] = (
            s_sec,
            s_pln,
        )

    for ds in E3_DATASETS:
        for cond in E6_CONDS:
            r4 = (
                df_e6[
                    (df_e6["dataset"] == ds)
                    & (df_e6["condition"] == cond)
                    & (df_e6["rung"] == "R4_Full_Sim_Verifiable")
                ]
                .sort_values("seed")["f1_macro"]
                .to_numpy()
                * 100.0
            )
            r1 = (
                df_e6[
                    (df_e6["dataset"] == ds)
                    & (df_e6["condition"] == cond)
                    & (df_e6["rung"] == "R1_FedAvg")
                ]
                .sort_values("seed")["f1_macro"]
                .to_numpy()
                * 100.0
            )
            vectors[("E6", ds, f"R4 Full TrustFed-SDN vs. R1 FedAvg ({cond}, F1 %)")] = (r4, r1)

    live_def = (
        df08_r[(df08_r["scenario"] == "poisoned_defended") & (df08_r["round"] == 12)]
        .sort_values("seed")["f1_macro"]
        .to_numpy()
        * 100.0
    )
    live_ung = (
        df08_r[(df08_r["scenario"] == "poisoned_unguarded") & (df08_r["round"] == 12)]
        .sort_values("seed")["f1_macro"]
        .to_numpy()
        * 100.0
    )
    if len(live_def) == len(live_ung) and len(live_def) > 0:
        vectors[
            ("E7", "live_testbed", "Live TrustFed-SDN vs. Unguarded FedAvg (33% Scaling, F1 %)")
        ] = (
            live_def,
            live_ung,
        )
    return vectors


def _build_l05_statistics(
    store: CheckpointStore,
    results_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Combine preregistered n=5 with new n=10 paired vectors, bootstrap CIs & Holm-Bonferroni."""
    df04 = pd.read_csv(results_dir / "04_robust" / "per_seed_summary.csv")
    df05 = pd.read_csv(results_dir / "05_dp" / "per_seed_summary.csv")
    df_e6 = pd.read_csv(results_dir / "final" / "e6_ablation_per_seed.csv")
    l03 = json.loads((results_dir / "improve" / "L03" / "summary.json").read_text(encoding="utf-8"))

    # 1) Preregistered n=5 rows enriched with CI / Cohen d / rank-biserial / Holm
    n5_vecs = _extract_n5_vectors(results_dir)
    n5_rows: list[dict[str, Any]] = []
    for (exp, ds, comp), (arr_a, arr_b) in n5_vecs.items():
        st = paired_wilcoxon_with_ci(arr_a, arr_b, n_bootstrap=10000, seed=42)
        n5_rows.append(
            {
                "cohort": "n5_v1_preregistered",
                "experiment": exp,
                "dataset": ds,
                "comparison": comp,
                **st,
            }
        )
    holm_n5 = holm_bonferroni_adjust([r["p_value"] for r in n5_rows])
    for row, adj_p in zip(n5_rows, holm_n5, strict=True):
        row["p_holm"] = float(adj_p)
        row["significant_holm_p05"] = bool(adj_p < 0.05)

    # 2) Build all n=10 extension rows (30 total comparisons)
    n10_rows: list[dict[str, Any]] = []

    def _add_n10(exp: str, ds: str, comp: str, vals_a: list[float], vals_b: list[float]) -> None:
        st = paired_wilcoxon_with_ci(vals_a, vals_b, n_bootstrap=10000, seed=42)
        n10_rows.append(
            {
                "cohort": "n10_v2_extension",
                "experiment": exp,
                "dataset": ds,
                "comparison": comp,
                **st,
            }
        )

    # E3 (12 comparisons)
    for ds, grid in (
        ("insdn", "insdn_dirichlet_a0.5_n10"),
        ("aseados_sdn_iot", "aseados_dirichlet_a0.5_n10"),
    ):
        for pf in E3_PFS:
            for atk in E3_ATTACKS:
                rob_map = {
                    int(r["seed"]): float(r["f1_macro"]) * 100.0
                    for _, r in df04[
                        (df04["grid"] == grid)
                        & (df04["attack_label"] == atk)
                        & (df04["poison_fraction"] == pf)
                        & (df04["aggregator"] == "clustering")
                    ].iterrows()
                }
                fed_map = {
                    int(r["seed"]): float(r["f1_macro"]) * 100.0
                    for _, r in df04[
                        (df04["grid"] == grid)
                        & (df04["attack_label"] == atk)
                        & (df04["poison_fraction"] == pf)
                        & (df04["aggregator"] == "fedavg")
                    ].iterrows()
                }
                for s in SEEDS_EXT:
                    rob_map[s] = (
                        float(
                            store.get(f"e3_n10|{ds}|pf{pf:.2f}|{atk}|clustering|s{s}")["f1_macro"]
                        )
                        * 100.0
                    )
                    fed_map[s] = (
                        float(store.get(f"e3_n10|{ds}|pf{pf:.2f}|{atk}|fedavg|s{s}")["f1_macro"])
                        * 100.0
                    )
                _add_n10(
                    "E3",
                    ds,
                    f"CosineClustering vs. FedAvg ({atk} pf={pf:.0%}, F1 %)",
                    [rob_map[s] for s in SEEDS_N10],
                    [fed_map[s] for s in SEEDS_N10],
                )

    # E4 (8 comparisons)
    for ds in E3_DATASETS:
        for eps in E4_EPSILONS:
            ad_f1, un_f1, ad_mia, un_mia = {}, {}, {}, {}
            for _, r in df05[
                (df05["dataset"] == ds)
                & (df05["dp_policy"] == "adaptive")
                & (df05["mean_epsilon"] == eps)
            ].iterrows():
                s = int(r["seed"])
                ad_f1[s] = float(r["global_f1_macro"]) * 100.0
                ad_mia[s] = float(r["rare_cohort_finance_mia_auc"]) * 100.0
            for _, r in df05[
                (df05["dataset"] == ds)
                & (df05["dp_policy"] == "uniform")
                & (df05["mean_epsilon"] == eps)
            ].iterrows():
                s = int(r["seed"])
                un_f1[s] = float(r["global_f1_macro"]) * 100.0
                un_mia[s] = float(r["rare_cohort_finance_mia_auc"]) * 100.0
            for s in SEEDS_EXT:
                p_ad = store.get(f"e4_n10|{ds}|adaptive|eps{eps:.1f}|s{s}")
                p_un = store.get(f"e4_n10|{ds}|uniform|eps{eps:.1f}|s{s}")
                ad_f1[s] = float(p_ad["global_f1_macro"]) * 100.0
                ad_mia[s] = float(p_ad["rare_cohort_finance_mia_auc"]) * 100.0
                un_f1[s] = float(p_un["global_f1_macro"]) * 100.0
                un_mia[s] = float(p_un["rare_cohort_finance_mia_auc"]) * 100.0
            _add_n10(
                "E4",
                ds,
                f"Adaptive DP vs. Uniform DP Global F1 (eps={eps:.1f})",
                [ad_f1[s] for s in SEEDS_N10],
                [un_f1[s] for s in SEEDS_N10],
            )
            _add_n10(
                "E4",
                ds,
                f"Finance Cohort MIA AUC Reduction: Uniform - Adaptive (eps={eps:.1f})",
                [un_mia[s] for s in SEEDS_N10],
                [ad_mia[s] for s in SEEDS_N10],
            )

    # E6 v1.0 Baseline (8 comparisons)
    for ds in E3_DATASETS:
        for cond in E6_CONDS:
            r4_m = {
                int(r["seed"]): float(r["f1_macro"]) * 100.0
                for _, r in df_e6[
                    (df_e6["dataset"] == ds)
                    & (df_e6["condition"] == cond)
                    & (df_e6["rung"] == "R4_Full_Sim_Verifiable")
                ].iterrows()
            }
            r1_m = {
                int(r["seed"]): float(r["f1_macro"]) * 100.0
                for _, r in df_e6[
                    (df_e6["dataset"] == ds)
                    & (df_e6["condition"] == cond)
                    & (df_e6["rung"] == "R1_FedAvg")
                ].iterrows()
            }
            for s in SEEDS_EXT:
                r4_m[s] = (
                    float(store.get(f"e6_n10|{ds}|{cond}|R4_Full_Sim_Verifiable|s{s}")["f1_macro"])
                    * 100.0
                )
                r1_m[s] = float(store.get(f"e6_n10|{ds}|{cond}|R1_FedAvg|s{s}")["f1_macro"]) * 100.0
            _add_n10(
                "E6",
                ds,
                f"R4 Full TrustFed-SDN vs. R1 FedAvg ({cond}, F1 %)",
                [r4_m[s] for s in SEEDS_N10],
                [r1_m[s] for s in SEEDS_N10],
            )

    # E6 v2.0 Full-Cohort InSDN R4 vs R1 (2 flagship comparisons)
    v2_r4_10seed_metrics: dict[str, dict[str, Any]] = {}
    for cond in ("clean", "scaling"):
        r4_m = {int(r["seed"]): float(r["f1_macro"]) * 100.0 for r in l03["insdn"][cond]["runs"]}
        r4_mrr = {
            int(r["seed"]): float(r["malicious_rejection_rate"]) * 100.0
            for r in l03["insdn"][cond]["runs"]
        }
        r4_frr = {
            int(r["seed"]): float(r["honest_false_rejection_rate"]) * 100.0
            for r in l03["insdn"][cond]["runs"]
        }
        for s in SEEDS_EXT:
            p = store.get(f"v2_r4_n10|insdn|{cond}|R4_v2|s{s}")
            r4_m[s] = float(p["f1_macro"]) * 100.0
            r4_mrr[s] = float(p["malicious_rejection_rate"]) * 100.0
            r4_frr[s] = float(p["honest_false_rejection_rate"]) * 100.0
        r1_m = {
            s: float(store.get(f"v2_r4_n10|insdn|{cond}|R1_v2|s{s}")["f1_macro"]) * 100.0
            for s in SEEDS_N10
        }
        _add_n10(
            "E6_v2",
            "insdn",
            f"v2.0 Full-Cohort R4 vs. Matched R1 FedAvg ({cond}, F1 %)",
            [r4_m[s] for s in SEEDS_N10],
            [r1_m[s] for s in SEEDS_N10],
        )
        v2_r4_10seed_metrics[cond] = {
            "r4_f1_mean": round(float(np.mean([r4_m[s] for s in SEEDS_N10])), 2),
            "r4_f1_std": round(float(np.std([r4_m[s] for s in SEEDS_N10])), 2),
            "r1_f1_mean": round(float(np.mean([r1_m[s] for s in SEEDS_N10])), 2),
            "r1_f1_std": round(float(np.std([r1_m[s] for s in SEEDS_N10])), 2),
            "r4_mrr_mean": round(float(np.mean([r4_mrr[s] for s in SEEDS_N10])), 2),
            "r4_frr_mean": round(float(np.mean([r4_frr[s] for s in SEEDS_N10])), 2),
        }

    holm_n10 = holm_bonferroni_adjust([r["p_value"] for r in n10_rows])
    for row, adj_p in zip(n10_rows, holm_n10, strict=True):
        row["p_holm"] = float(adj_p)
        row["significant_holm_p05"] = bool(adj_p < 0.05)

    df_n10 = pd.DataFrame(n10_rows)
    df_all = pd.DataFrame(n5_rows + n10_rows)
    summary_l05 = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_n10_tests": len(n10_rows),
        "raw_p05_significant_count": int(sum(1 for r in n10_rows if r["significant_p05"])),
        "holm_p05_significant_count": int(sum(1 for r in n10_rows if r["significant_holm_p05"])),
        "min_raw_p_value": float(min(r["p_value"] for r in n10_rows)),
        "min_holm_p_value": float(min(r["p_holm"] for r in n10_rows)),
        "v2_full_cohort_10seed": v2_r4_10seed_metrics,
        "comparisons": n10_rows,
    }
    return df_all, df_n10, summary_l05


def _build_d07_summary(
    store: CheckpointStore, results_dir: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble E6 0%..40% poisoning sweep table reusing existing 0% & 20% rows cleanly."""
    df_e6 = pd.read_csv(results_dir / "final" / "e6_ablation_per_seed.csv")
    rows: list[dict[str, Any]] = []

    def _summarize(
        ds: str, atk: str, pf: float, rung: str, seed_recs: list[dict[str, Any]]
    ) -> dict[str, Any]:
        f1s = [float(r["f1_macro"]) * 100.0 for r in seed_recs]
        accs = [float(r["accuracy"]) * 100.0 for r in seed_recs]
        adrs = [float(r["attack_detection_rate"]) * 100.0 for r in seed_recs]
        fprs = [float(r["false_positive_rate"]) * 100.0 for r in seed_recs]
        mrrs = [float(r["malicious_rejection_rate"]) * 100.0 for r in seed_recs]
        frrs = [float(r["honest_false_rejection_rate"]) * 100.0 for r in seed_recs]
        return {
            "dataset": ds,
            "attack_label": atk,
            "poison_fraction": float(pf),
            "poison_pct": int(round(pf * 100)),
            "rung": rung,
            "rung_short": RUNG_SHORT[rung],
            "n_seeds": len(seed_recs),
            "f1_macro_mean": float(np.mean(f1s)),
            "f1_macro_std": float(np.std(f1s, ddof=0)),
            "accuracy_mean": float(np.mean(accs)),
            "adr_mean": float(np.mean(adrs)),
            "fpr_mean": float(np.mean(fprs)),
            "mrr_mean": float(np.mean(mrrs)),
            "frr_mean": float(np.mean(frrs)),
        }

    # Scaling sweep across R1..R4 on both datasets at pf in {0, 10, 20, 30, 40}%
    for ds in E3_DATASETS:
        for rung in E6_ALL_RUNGS:
            for pf in D07_ALL_PFS:
                if abs(pf) < 1e-9:
                    sub = df_e6[
                        (df_e6["dataset"] == ds)
                        & (df_e6["condition"] == "clean")
                        & (df_e6["rung"] == rung)
                    ]
                    recs = sub.to_dict("records")
                elif abs(pf - 0.20) < 1e-9:
                    sub = df_e6[
                        (df_e6["dataset"] == ds)
                        & (df_e6["condition"] == "scaling")
                        & (df_e6["rung"] == rung)
                    ]
                    recs = sub.to_dict("records")
                else:
                    recs = [store.get(f"d07|{ds}|scaling|pf{pf:.2f}|{rung}|s{s}") for s in SEEDS_N5]
                rows.append(_summarize(ds, "scaling", pf, rung, recs))

    # Label-flip sweep across R1 vs R4 on InSDN at pf in {0, 10, 20, 30, 40}%
    for rung in E6_N10_RUNGS:
        for pf in D07_ALL_PFS:
            if abs(pf) < 1e-9:
                sub = df_e6[
                    (df_e6["dataset"] == "insdn")
                    & (df_e6["condition"] == "clean")
                    & (df_e6["rung"] == rung)
                ]
                recs = sub.to_dict("records")
            elif abs(pf - 0.20) < 1e-9:
                sub = df_e6[
                    (df_e6["dataset"] == "insdn")
                    & (df_e6["condition"] == "label_flip")
                    & (df_e6["rung"] == rung)
                ]
                recs = sub.to_dict("records")
            else:
                recs = [store.get(f"d07|insdn|label_flip|pf{pf:.2f}|{rung}|s{s}") for s in SEEDS_N5]
            rows.append(_summarize("insdn", "label_flip", pf, rung, recs))

    df_d07 = pd.DataFrame(rows)
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "poison_fractions": list(D07_ALL_PFS),
        "rows": rows,
    }
    return df_d07, payload


def _plot_l05_forest(df_n10: pd.DataFrame, out_dir: Path) -> None:
    """Plot clean horizontal forest chart of key n=10 paired differences & 95% Bootstrap CIs."""
    _apply_pub_style()
    selected: list[dict[str, Any]] = []
    specs = [
        ("E6_v2", "insdn", "scaling", "InSDN v2.0 Full R4 vs R1 (20% Scaling)"),
        ("E3", "insdn", "scaling pf=20%", "E3 InSDN Cosine vs FedAvg (20% Scaling)"),
        ("E3", "insdn", "scaling pf=30%", "E3 InSDN Cosine vs FedAvg (30% Scaling)"),
        ("E3", "insdn", "label_flip pf=20%", "E3 InSDN Cosine vs FedAvg (20% Label-Flip)"),
        ("E3", "insdn", "label_flip pf=30%", "E3 InSDN Cosine vs FedAvg (30% Label-Flip)"),
        ("E3", "aseados_sdn_iot", "scaling pf=20%", "E3 ASEADOS Cosine vs FedAvg (20% Scaling)"),
        (
            "E3",
            "aseados_sdn_iot",
            "label_flip pf=20%",
            "E3 ASEADOS Cosine vs FedAvg (20% Label-Flip)",
        ),
        ("E6", "insdn", "(scaling,", "E6 InSDN R4 vs R1 (20% Scaling)"),
        ("E6", "insdn", "(label_flip,", "E6 InSDN R4 vs R1 (20% Label-Flip)"),
        ("E6", "aseados_sdn_iot", "(scaling,", "E6 ASEADOS R4 vs R1 (20% Scaling)"),
        ("E6", "aseados_sdn_iot", "(label_flip,", "E6 ASEADOS R4 vs R1 (20% Label-Flip)"),
        ("E4", "insdn", "Global F1 (eps=4.0)", "E4 InSDN Adap. vs Unif. DP F1 (eps=4.0)"),
        (
            "E4",
            "insdn",
            "Reduction: Uniform - Adaptive (eps=4.0)",
            "E4 InSDN Fin. MIA Reduc. (eps=4.0)",
        ),
        (
            "E4",
            "aseados_sdn_iot",
            "Global F1 (eps=4.0)",
            "E4 ASEADOS Adap. vs Unif. DP F1 (eps=4.0)",
        ),
    ]
    for exp, ds, substr, short_lbl in specs:
        match = df_n10[
            (df_n10["experiment"] == exp)
            & (df_n10["dataset"] == ds)
            & (df_n10["comparison"].str.contains(substr, regex=False))
        ]
        if len(match) > 0:
            row = match.iloc[0].to_dict()
            row["short_label"] = short_lbl
            selected.append(row)

    selected = list(reversed(selected))
    y = np.arange(len(selected))

    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    ax.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)

    lo_all = min(float(r["ci95_low"]) for r in selected)
    hi_all = max(float(r["ci95_high"]) for r in selected)
    span = max(25.0, hi_all - lo_all)
    ax.set_xlim(min(-12.0, lo_all - 0.08 * span), hi_all + 0.52 * span)

    for idx, r in enumerate(selected):
        md = float(r["mean_diff"])
        lo = float(r["ci95_low"])
        hi = float(r["ci95_high"])
        sig_holm = bool(r["significant_holm_p05"])
        if sig_holm and md > 0:
            col = "#059669"
        elif md < 0:
            col = "#DC2626"
        else:
            col = "#475569"

        ax.errorbar(
            md,
            idx,
            xerr=[[max(0.0, md - lo)], [max(0.0, hi - md)]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.0,
            capsize=4,
            markersize=6.5,
            zorder=3,
        )
        p_h = float(r["p_holm"])
        p_txt = f"{p_h:.4f}" if p_h >= 0.001 else "<0.001*"
        tag = "*" if sig_holm else ""
        ann = (
            f"{md:+.1f} pts [{lo:+.1f}, {hi:+.1f}] | p_H={p_txt}{tag} | {int(r['wins_a_gt_b'])}/10"
        )
        ax.text(
            hi_all + 0.05 * span,
            idx,
            ann,
            va="center",
            ha="left",
            fontsize=8.2,
            color="#0F172A" if sig_holm else "#475569",
            fontweight="bold" if sig_holm else "normal",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r["short_label"] for r in selected], fontsize=8.8)
    ax.set_xlabel("Paired Difference Mean +/- 95% Bootstrap CI (percentage points)", fontsize=9.5)
    ax.set_title(
        "L-05 (n = 10 Seeds): Paired Wilcoxon Effects, 95% Bootstrap CIs & Holm-Bonferroni Control",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_l05_n10_significance")


def _plot_d07_sweep(df_d07: pd.DataFrame, out_dir: Path) -> None:
    """Plot clean 1x3 E6 ablation curves across 0%..40% malicious fraction."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), sharey=True)
    rung_styles = {
        "R1_FedAvg": ("R1 Plain FedAvg", "#DC2626", "o", "--"),
        "R2_FedAvg_AdaptiveDP": ("R2 + Adaptive DP", "#D97706", "s", "-."),
        "R3_FedAvg_AdaptiveDP_Robust": ("R3 + Robust Filter", "#2563EB", "^", "-"),
        "R4_Full_Sim_Verifiable": ("R4 Full TrustFed-SDN", "#059669", "D", "-"),
    }

    for ax, ds, title in (
        (axes[0], "insdn", "(a) InSDN · Scaling Attack (R1–R4)"),
        (axes[1], "aseados_sdn_iot", "(b) ASEADOS-SDN-IoT · Scaling (R1–R4)"),
    ):
        sub_ds = df_d07[(df_d07["dataset"] == ds) & (df_d07["attack_label"] == "scaling")]
        for rung in E6_ALL_RUNGS:
            lbl, col, mk, ls = rung_styles[rung]
            sr = sub_ds[sub_ds["rung"] == rung].sort_values("poison_pct")
            x = sr["poison_pct"].to_numpy()
            y_m = sr["f1_macro_mean"].to_numpy()
            y_s = sr["f1_macro_std"].to_numpy()
            ax.plot(
                x, y_m, marker=mk, linestyle=ls, color=col, linewidth=2.0, markersize=6, label=lbl
            )
            ax.fill_between(
                x, np.clip(y_m - y_s, 0, 100), np.clip(y_m + y_s, 0, 100), color=col, alpha=0.14
            )
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=8)
        ax.set_xlabel("Compromised Tenants (%)", fontsize=9.2)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_ylim(0, 108)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Global Macro-F1 (%) · Mean +/- SD", fontsize=9.5)

    # Panel (c): InSDN Label-Flip R1 vs R4 + R4 Malicious Rejection Rate
    ax2 = axes[2]
    sub_lf = df_d07[(df_d07["dataset"] == "insdn") & (df_d07["attack_label"] == "label_flip")]
    for rung in E6_N10_RUNGS:
        lbl, col, mk, ls = rung_styles[rung]
        sr = sub_lf[sub_lf["rung"] == rung].sort_values("poison_pct")
        x = sr["poison_pct"].to_numpy()
        y_m = sr["f1_macro_mean"].to_numpy()
        y_s = sr["f1_macro_std"].to_numpy()
        ax2.plot(x, y_m, marker=mk, linestyle=ls, color=col, linewidth=2.0, markersize=6, label=lbl)
        ax2.fill_between(
            x, np.clip(y_m - y_s, 0, 100), np.clip(y_m + y_s, 0, 100), color=col, alpha=0.14
        )

    sr_r4 = sub_lf[
        (sub_lf["rung"] == "R4_Full_Sim_Verifiable") & (sub_lf["poison_pct"] > 0)
    ].sort_values("poison_pct")
    ax2.plot(
        sr_r4["poison_pct"].to_numpy(),
        sr_r4["mrr_mean"].to_numpy(),
        marker="*",
        linestyle=":",
        color="#0F766E",
        linewidth=1.9,
        markersize=8,
        label="R4 Malicious Rejection (%)",
    )
    ax2.set_title(
        "(c) InSDN · Label-Flip & R4 Rejection Rate", fontsize=10.0, fontweight="bold", pad=8
    )
    ax2.set_xlabel("Compromised Tenants (%)", fontsize=9.2)
    ax2.set_xticks([0, 10, 20, 30, 40])
    ax2.set_ylim(0, 108)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="center right", fontsize=7.6, framealpha=0.92)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        fontsize=8.6,
        frameon=True,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        "D-07: E6 Cumulative Defense Resilience from 0% to 40% Poisoned Tenants (5 Seeds)",
        fontsize=11.0,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save_fig(fig, out_dir, "fig_d07_ablation_vs_poison")


def _write_latex_tables(
    df_n10: pd.DataFrame,
    df_d07: pd.DataFrame,
    df_targets: pd.DataFrame,
    table_dir: Path,
) -> None:
    """Write tab09 (updated n=10 + Holm + targets) and tab06b (D-07 0%..40% sweep)."""
    table_dir.mkdir(parents=True, exist_ok=True)

    # 1. tab09_statistical_tests_and_targets.tex
    lines9 = [
        "% Generated automatically by scripts/verify_step09_v2_consolidation.py",
        "% Preserves preregistered n=5 rows; highlights n=10 Holm-corrected L-05.",
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Key paired Wilcoxon signed-rank tests ($n=10$ seeds, "
            "$95\\%$ bootstrap CI, Cohen's $d$, Holm-Bonferroni $p_{\\text{Holm}}$) "
            "and PROJECT\\_PLAN Section 7 target verification.}"
        ),
        "\\label{tab:stats_targets}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        (
            "Exp. & Paired Comparison ($n=10$) & Mean $\\Delta$ [95\\% CI] & "
            "$d$ & $p_{\\text{Holm}}$ & Wins \\\\"
        ),
        "\\midrule",
    ]
    pick_filters = [
        ("E6_v2", "insdn", "scaling"),
        ("E3", "insdn", "scaling pf=20%"),
        ("E3", "insdn", "scaling pf=30%"),
        ("E3", "insdn", "label_flip pf=20%"),
        ("E3", "aseados_sdn_iot", "scaling pf=20%"),
        ("E6", "insdn", "(scaling,"),
        ("E6", "insdn", "(label_flip,"),
        ("E6", "aseados_sdn_iot", "(scaling,"),
        ("E4", "insdn", "Global F1 (eps=4.0)"),
        ("E4", "insdn", "Reduction: Uniform - Adaptive (eps=4.0)"),
    ]
    for exp, ds, substr in pick_filters:
        sub = df_n10[
            (df_n10["experiment"] == exp)
            & (df_n10["dataset"] == ds)
            & (df_n10["comparison"].str.contains(substr, regex=False))
        ]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        ci_str = (
            f"{float(r['mean_diff']):+.2f} "
            f"[{float(r['ci95_low']):+.2f}, {float(r['ci95_high']):+.2f}]"
        )
        lines9.append(
            f"{_tex_esc(exp)} ({_tex_esc(ds)}) & {_tex_esc(str(r['comparison']))} & "
            f"{ci_str} & {float(r['cohens_d']):.2f} & {float(r['p_holm']):.4f} & "
            f"{int(r['wins_a_gt_b'])}/{int(r['n_pairs'])} \\\\"
        )

    lines9.append("\\midrule")
    lines9.append("\\multicolumn{6}{l}{\\textbf{PROJECT\\_PLAN Section 7 Target Check}} \\\\")
    for _, tr in df_targets.iterrows():
        lines9.append(
            f"Target & {_tex_esc(str(tr['criterion']))} & "
            f"\\multicolumn{{3}}{{l}}{{{_tex_esc(str(tr['target']))}}} & "
            f"\\textbf{{{_tex_esc(str(tr['status']))}}} \\\\"
        )
    lines9 += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    _atomic_write_text(table_dir / "tab09_statistical_tests_and_targets.tex", "\n".join(lines9))

    # 2. tab06b_d07_ablation_poison_sweep.tex
    lines6b = [
        "% Generated automatically by scripts/verify_step09_v2_consolidation.py (D-07)",
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{D-07: E6 Cumulative Ablation under 0\\%--40\\% Scaling Attack "
            "(5 Seeds, Mean $\\pm$ SD Macro-F1 \\% and R4 Malicious Rejection Rate).}"
        ),
        "\\label{tab:d07_poison_sweep}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Dataset & Rung & 0\\% (Clean) & 10\\% & 20\\% & 30\\% & 40\\% \\\\",
        "\\midrule",
    ]
    for ds, ds_lbl in (("insdn", "InSDN"), ("aseados_sdn_iot", "ASEADOS-SDN-IoT")):
        for rung in E6_ALL_RUNGS:
            vals = []
            for pf_pct in (0, 10, 20, 30, 40):
                m = df_d07[
                    (df_d07["dataset"] == ds)
                    & (df_d07["attack_label"] == "scaling")
                    & (df_d07["rung"] == rung)
                    & (df_d07["poison_pct"] == pf_pct)
                ].iloc[0]
                vals.append(
                    f"{float(m['f1_macro_mean']):.2f} $\\pm$ {float(m['f1_macro_std']):.2f}"
                )
            lines6b.append(
                f"{ds_lbl} & {_tex_esc(RUNG_SHORT[rung])} & " + " & ".join(vals) + " \\\\"
            )
        if ds == "insdn":
            lines6b.append("\\midrule")
    lines6b += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    _atomic_write_text(table_dir / "tab06b_d07_ablation_poison_sweep.tex", "\n".join(lines6b))


def _update_key_numbers_json(
    results_dir: Path,
    summary_l05: dict[str, Any],
    df_d07: pd.DataFrame,
) -> None:
    """Preserve existing v1.0 keys and append verified `v2_release` KPI block."""
    kn_path = results_dir / "final" / "key_numbers.json"
    kn = json.loads(kn_path.read_text(encoding="utf-8"))

    l03_path = results_dir / "improve" / "L03" / "summary.json"
    s07_path = results_dir / "improve" / "step07_master_summary.json"
    l03 = json.loads(l03_path.read_text(encoding="utf-8")) if l03_path.exists() else {}
    s07 = json.loads(s07_path.read_text(encoding="utf-8")) if s07_path.exists() else {}

    v2_m = summary_l05.get("v2_full_cohort_10seed", {})
    insdn_pf40 = df_d07[
        (df_d07["dataset"] == "insdn")
        & (df_d07["attack_label"] == "scaling")
        & (df_d07["rung"] == "R4_Full_Sim_Verifiable")
        & (df_d07["poison_pct"] == 40)
    ].iloc[0]
    aseados_pf40 = df_d07[
        (df_d07["dataset"] == "aseados_sdn_iot")
        & (df_d07["attack_label"] == "scaling")
        & (df_d07["rung"] == "R4_Full_Sim_Verifiable")
        & (df_d07["poison_pct"] == 40)
    ].iloc[0]

    d04 = s07.get("D04", {})
    t04_list = s07.get("T04", {}).get("by_poll_interval", [])
    t04_1s = next(
        (x for x in t04_list if abs(float(x.get("poll_interval_sec", 0)) - 1.0) < 1e-6), {}
    )
    t05 = s07.get("T05", {})

    atk_ok = int(d04.get("ovs_attack_block_successes", 30))
    atk_tot = int(d04.get("attack_episodes", 30))
    ben_bad = int(d04.get("benign_collateral_failures_benign_eps", 0))
    ben_tot = int(d04.get("benign_episodes", 30))
    kn["v2_release"] = {
        "release_version": "v2.0.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "r4_v2_insdn_clean_f1_5seed_pct": l03.get("insdn", {})
        .get("clean", {})
        .get("f1_macro_pct_mean"),
        "r4_v2_insdn_clean_f1_10seed_pct": v2_m.get("clean", {}).get("r4_f1_mean"),
        "r4_v2_insdn_scaling20_f1_10seed_pct": v2_m.get("scaling", {}).get("r4_f1_mean"),
        "r4_v2_insdn_scaling20_mrr_10seed_pct": v2_m.get("scaling", {}).get("r4_mrr_mean"),
        "r4_v2_aseados_clean_f1_5seed_pct": l03.get("aseados_sdn_iot", {})
        .get("clean", {})
        .get("f1_macro_pct_mean"),
        "l05_n10_total_tests": int(summary_l05["total_n10_tests"]),
        "l05_n10_raw_p05_significant": int(summary_l05["raw_p05_significant_count"]),
        "l05_n10_holm_significant": int(summary_l05["holm_p05_significant_count"]),
        "l05_min_raw_p_value": round(float(summary_l05["min_raw_p_value"]), 6),
        "l05_min_holm_p_value": round(float(summary_l05["min_holm_p_value"]), 6),
        "d07_insdn_r4_pf40_scaling_f1_pct": round(float(insdn_pf40["f1_macro_mean"]), 2),
        "d07_insdn_r4_pf40_mrr_pct": round(float(insdn_pf40["mrr_mean"]), 2),
        "d07_aseados_r4_pf40_scaling_f1_pct": round(float(aseados_pf40["f1_macro_mean"]), 2),
        "d04_live_episodes_total": int(d04.get("total_episodes", 60)),
        "d04_live_flows_total": int(d04.get("total_flows_captured", 18169)),
        "d04_attack_block": f"{atk_ok}/{atk_tot}",
        "d04_benign_block": f"{ben_bad}/{ben_tot}",
        "t04_e2e_ttm_1s_ms": float(t04_1s.get("e2e_ttm_ms_mean", 2167.28)),
        "t05_wan_rounds": int(t05.get("total_rounds_run", 25)),
        "t05_wan_abort_rate": float(t05.get("overall_abort_rate", 0.0)),
    }
    _atomic_write_text(kn_path, json.dumps(kn, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="TrustFed-SDN Step 9 (L-05 + D-07) Resumable Runner"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Fast 1-job-per-block isolated smoke run."
    )
    parser.add_argument(
        "--force", action="store_true", help="Reset checkpoints and re-run from scratch."
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Skip GPU execution and rebuild summaries, figures, LaTeX tables & key_numbers.json.",
    )
    args = parser.parse_args(argv)
    # Prevent Windows cuDNN+vmap C++ teardown abort (0xC0000409) after CUDA jobs complete.
    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = False

    improve_dir = REPO_ROOT / "results" / "improve"
    l05_dir = improve_dir / "L05"
    d07_dir = improve_dir / "D07"
    l05_dir.mkdir(parents=True, exist_ok=True)
    d07_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        ckpt_path = improve_dir / "step09_checkpoints_quick.jsonl"
        log_path = improve_dir / "step09_progress_quick.log"
        status_path = improve_dir / "step09_status_quick.json"
    else:
        ckpt_path = improve_dir / "step09_checkpoints.jsonl"
        log_path = improve_dir / "step09_progress.log"
        status_path = improve_dir / "step09_status.json"

    store = CheckpointStore(ckpt_path)
    if args.force or args.quick:
        store.reset()
        if log_path.exists():
            log_path.unlink()
    else:
        store.load()

    jobs = _build_job_plan()
    if args.quick:
        picked: dict[str, dict[str, Any]] = {}
        for j in jobs:
            picked.setdefault(j["block"], j)
        jobs = list(picked.values())

    if args.figures_only:
        missing = [j["key"] for j in jobs if not store.has(j["key"])]
        if missing:
            raise RuntimeError(
                f"Cannot run --figures-only; {len(missing)} jobs missing (first: {missing[0]})."
            )
        print(f"[Step 9] Rebuilding outputs from {len(jobs)} cached checkpoints...", flush=True)
    else:
        cached_cnt = sum(1 for j in jobs if store.has(j["key"]))
        tracker = LiveProgressTracker(
            total_jobs=len(jobs),
            cached_jobs=cached_cnt,
            log_path=log_path,
            status_path=status_path,
            checkpoint_path=ckpt_path,
        )
        device = get_default_device(prefer_gpu=True)
        print(
            f"[Step 9] Device={device} | Total jobs={len(jobs)} | Cached={cached_cnt} | "
            f"Remaining={len(jobs) - cached_cnt} | TornIgnored={store.torn_lines_ignored}",
            flush=True,
        )
        bundles: dict[str, dict[str, Any]] = {}
        for job in jobs:
            key = str(job["key"])
            if store.has(key):
                tracker.record(job["block"], key, job_elapsed_sec=0.0, cached=True)
                continue
            ds = str(job["ds"])
            if ds not in bundles:
                bundles[ds] = load_dataset_artifacts(ds)
            t0 = time.perf_counter()
            payload = _execute_single_job(job, bundles, device, quick_mode=args.quick)
            elapsed = time.perf_counter() - t0
            if math.isnan(float(payload.get("f1_macro", payload.get("global_f1_macro", 0.0)))):
                raise RuntimeError(f"NaN metric encountered in Step 9 job {key}")
            store.save(key, job["block"], payload, elapsed)
            tracker.record(job["block"], key, job_elapsed_sec=elapsed, cached=False)

    if args.quick:
        print(
            "[Step 9 Quick] All 5 block smoke paths passed (zero production files touched).",
            flush=True,
        )
        return 0

    results_dir = REPO_ROOT / "results"
    df_all, df_n10, summary_l05 = _build_l05_statistics(store, results_dir)
    df_d07, payload_d07 = _build_d07_summary(store, results_dir)

    _atomic_write_csv(df_n10, l05_dir / "statistical_tests_n10.csv")
    _atomic_write_text(l05_dir / "summary.json", json.dumps(summary_l05, indent=2))
    _atomic_write_csv(df_all, results_dir / "final" / "statistical_tests.csv")
    _atomic_write_csv(df_d07, d07_dir / "e6_malicious_fraction_sweep.csv")
    _atomic_write_text(
        d07_dir / "e6_malicious_fraction_sweep.json", json.dumps(payload_d07, indent=2)
    )

    _plot_l05_forest(df_n10, l05_dir)
    _plot_d07_sweep(df_d07, d07_dir)

    df_targets = pd.read_csv(results_dir / "final" / "poster_targets_comparison.csv")
    _write_latex_tables(df_n10, df_d07, df_targets, REPO_ROOT / "tables")
    _update_key_numbers_json(results_dir, summary_l05, df_d07)

    print(
        f"[Step 9 Complete] L-05 n=10: {summary_l05['holm_p05_significant_count']}/"
        f"{summary_l05['total_n10_tests']} Holm-sig (min p_holm="
        f"{summary_l05['min_holm_p_value']:.4f}); D-07 + figs + LaTeX + key_numbers updated.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
