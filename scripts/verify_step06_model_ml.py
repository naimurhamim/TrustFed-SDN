"""Step 6 Empirical Verification Suite (`M-01`, `M-03`, `M-05`) with Live Progress & Resume.

Features:
  - Append-only fsync-backed JSONL checkpointing (`results/improve/step06_checkpoints.jsonl`).
  - Automatic crash/stop resume: re-running skips completed job keys and continues seamlessly.
  - Real-time unbuffered terminal progress bar + ETA mirrored to
    `results/improve/step06_progress.log` and `results/improve/step06_status.json`.

Generates:
  - `results/improve/M01/sequence_models.{json,csv}`, `fig_m01_sequence_models.{png,pdf}`,
    and `tables/tab02b_m01_sequence_models.tex`
  - `results/improve/M03/zeroday_loao.{json,csv}`, `fig_m03_zeroday_loao.{png,pdf}`,
    and `tables/tab02c_m03_zeroday_loao.tex`
  - `results/improve/M05/personalization_noniid.{json,csv}`, `dp_secagg_compat.json`,
    `fig_m05_personalization.{png,pdf}`, and `tables/tab02d_m05_personalization.tex`
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.run_experiment import (  # noqa: E402
    load_dataset_artifacts,
    resolve_tenant_partitions,
    subsample_tenant_indices_stratified,
)
from trustfed.aggregation import SecureAggregator  # noqa: E402
from trustfed.data.sequence import (  # noqa: E402
    SequenceSplitBundle,
    prepare_temporal_base_cache,
)
from trustfed.fl import (  # noqa: E402
    DittoClient,
    FedAdamAggregator,
    FedAvgAggregator,
    FedBNAggregator,
    FedBNClient,
    FedProxClient,
    FLClient,
    FLServer,
    SCAFFOLDClient,
    SCAFFOLDServer,
    evaluate_personalized_cohort,
    get_norm_param_mask,
)
from trustfed.models import (  # noqa: E402
    build_model,
    evaluate_pytorch_model,
    evaluate_zeroday_detection,
    get_default_device,
    set_all_seeds,
    train_pytorch_model,
)
from trustfed.privacy import (  # noqa: E402
    DPConfig,
    DPDittoClient,
    DPFedBNClient,
    DPFedProxClient,
    DPFLClient,
    DPSCAFFOLDClient,
    allocate_budgets,
    compute_sensitivity_scores,
)

# ---------------------------------------------------------------------------
# Checkpoint Store & Live Terminal Progress Tracker
# ---------------------------------------------------------------------------


def _fmt_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _progress_bar(pct: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


class CheckpointStore:
    """Append-only crash-safe JSONL checkpoint store with fsync after each job."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict[str, Any]] = {}
        self.torn_lines_ignored = 0

    def load(self) -> dict[str, dict[str, Any]]:
        """Load all complete records from disk, safely ignoring any torn trailing line."""
        self._records.clear()
        self.torn_lines_ignored = 0
        if not self.path.exists():
            return self._records
        with self.path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    self.torn_lines_ignored += 1
                    continue
                if isinstance(rec, dict) and "key" in rec and "payload" in rec:
                    self._records[str(rec["key"])] = rec
        return self._records

    def reset(self) -> None:
        """Delete any existing checkpoint file for a fresh run."""
        self._records.clear()
        if self.path.exists():
            self.path.unlink()

    def has(self, key: str) -> bool:
        return key in self._records

    def get(self, key: str) -> dict[str, Any]:
        return dict(self._records[key]["payload"])

    def save(self, key: str, stage: str, payload: dict[str, Any], elapsed_sec: float) -> None:
        """Append one completed job and fsync immediately so kills never lose finished work."""
        rec = {
            "key": str(key),
            "stage": str(stage),
            "elapsed_sec": round(float(elapsed_sec), 3),
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "payload": payload,
        }
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self._records[str(key)] = rec


class LiveProgressTracker:
    """Unbuffered console progress reporter + persistent log & atomic status JSON."""

    def __init__(
        self,
        total_jobs: int,
        cached_jobs: int,
        *,
        log_path: Path,
        status_path: Path,
        checkpoint_path: Path,
    ) -> None:
        self.total_jobs = max(1, int(total_jobs))
        self.cached_jobs_initial = int(cached_jobs)
        self.log_path = log_path
        self.status_path = status_path
        self.checkpoint_path = checkpoint_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.start_wall = time.perf_counter()
        self.completed = 0
        self.executed_new = 0
        self.new_job_secs = 0.0
        self.skipped_cached = 0

    def record(
        self,
        stage: str,
        detail: str,
        *,
        job_elapsed_sec: float,
        cached: bool = False,
    ) -> None:
        """Advance progress counter, print live line, append log, and update status JSON."""
        self.completed += 1
        if cached:
            self.skipped_cached += 1
            tag = " [SKIP cached]"
        else:
            self.executed_new += 1
            self.new_job_secs += float(job_elapsed_sec)
            tag = ""

        pct = 100.0 * float(self.completed) / float(self.total_jobs)
        wall_elapsed = time.perf_counter() - self.start_wall
        rem_jobs = max(0, self.total_jobs - self.completed)
        if self.executed_new > 0:
            eta_sec = (self.new_job_secs / float(self.executed_new)) * float(rem_jobs)
            eta_str = _fmt_duration(eta_sec)
        else:
            eta_sec = 0.0
            eta_str = "--:--"

        bar = _progress_bar(pct)
        line = (
            f"[{stage:4s} | {self.completed:03d}/{self.total_jobs:03d} | {pct:5.1f}%] "
            f"{bar} Elapsed {_fmt_duration(wall_elapsed)} | ETA {eta_str} | "
            f"{detail} ({job_elapsed_sec:.1f}s){tag}"
        )
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

        status_payload = {
            "updated_utc": datetime.now(UTC).isoformat(),
            "stage": stage,
            "completed": self.completed,
            "total": self.total_jobs,
            "pct": round(pct, 2),
            "executed_new": self.executed_new,
            "skipped_cached": self.skipped_cached,
            "wall_elapsed_sec": round(wall_elapsed, 2),
            "eta_sec": round(eta_sec, 1),
            "last_detail": detail,
            "checkpoint_file": str(self.checkpoint_path),
        }
        tmp_status = self.status_path.with_suffix(".json.tmp")
        tmp_status.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
        os.replace(tmp_status, self.status_path)


# ---------------------------------------------------------------------------
# Stage Specifications & Job Builders
# ---------------------------------------------------------------------------

M01_CONFIGS: tuple[tuple[str, str, int], ...] = (
    ("dnn_w1", "dnn", 1),
    ("gru_w1", "gru", 1),
    ("cnn1d_w1", "cnn1d", 1),
    ("gru_seq_w4", "gru", 4),
    ("gru_seq_w8", "gru", 8),
    ("gru_seq_w16", "gru", 16),
    ("cnn1d_w4", "cnn1d", 4),
    ("cnn1d_w8", "cnn1d", 8),
    ("cnn1d_w16", "cnn1d", 16),
)

M03_CLASSES: dict[str, tuple[str, ...]] = {
    "insdn": ("DDoS", "Probe", "DoS", "BruteForce", "WebAttack", "Botnet", "Exploitation_U2R"),
    "aseados_sdn_iot": ("DDoS", "DoS", "Probe", "Botnet"),
}

M05_METHODS: tuple[str, ...] = (
    "local_only",
    "fedavg",
    "fedprox",
    "scaffold",
    "fedadam",
    "ditto",
    "fedbn_ln",
    "fedbn_bn",
)

M05_REGIMES: tuple[dict[str, Any], ...] = (
    {
        "regime_id": "cicids2017__natural_n3",
        "dataset": "cicids2017",
        "partition_type": "natural",
        "num_tenants": 3,
        "alpha": 0.5,
        "max_train": 120000,
        "rounds": 20,
        "local_epochs": 2,
        "batch_size": 2048,
        "batch_size_bn": 1024,
        "lr": 4e-3,
        "prox_mu": 0.005,
        "fedadam_slr": 0.08,
        "fedadam_tau": 1e-2,
        "scaffold_lr": 0.25,
        "ditto_lam": 0.05,
        "ditto_ep": 1,
    },
    {
        "regime_id": "cicids2017__dirichlet_a0.5_n10",
        "dataset": "cicids2017",
        "partition_type": "dirichlet",
        "num_tenants": 10,
        "alpha": 0.5,
        "max_train": 60000,
        "rounds": 18,
        "local_epochs": 2,
        "batch_size": 1024,
        "batch_size_bn": 512,
        "lr": 3e-3,
        "prox_mu": 0.005,
        "fedadam_slr": 0.06,
        "fedadam_tau": 1e-2,
        "scaffold_lr": 0.20,
        "ditto_lam": 0.05,
        "ditto_ep": 1,
    },
    {
        "regime_id": "aseados_sdn_iot__natural_n3",
        "dataset": "aseados_sdn_iot",
        "partition_type": "natural",
        "num_tenants": 3,
        "alpha": 0.5,
        "max_train": 48000,
        "rounds": 20,
        "local_epochs": 2,
        "batch_size": 1024,
        "batch_size_bn": 512,
        "lr": 3e-3,
        "prox_mu": 0.005,
        "fedadam_slr": 0.06,
        "fedadam_tau": 1e-2,
        "scaffold_lr": 0.20,
        "ditto_lam": 0.05,
        "ditto_ep": 1,
    },
    {
        "regime_id": "aseados_sdn_iot__dirichlet_a0.5_n10",
        "dataset": "aseados_sdn_iot",
        "partition_type": "dirichlet",
        "num_tenants": 10,
        "alpha": 0.5,
        "max_train": 48000,
        "rounds": 20,
        "local_epochs": 2,
        "batch_size": 1024,
        "batch_size_bn": 512,
        "lr": 3e-3,
        "prox_mu": 0.005,
        "fedadam_slr": 0.06,
        "fedadam_tau": 1e-2,
        "scaffold_lr": 0.20,
        "ditto_lam": 0.05,
        "ditto_ep": 1,
    },
)

M05_DP_METHODS: tuple[str, ...] = ("fedavg", "fedprox", "fedadam", "ditto", "fedbn_ln", "scaffold")


@dataclass(frozen=True)
class Step6Job:
    stage: str
    key: str
    params: dict[str, Any]


def _build_job_plan(only: str, seeds: tuple[int, ...], quick: bool) -> list[Step6Job]:
    jobs: list[Step6Job] = []
    if only in ("all", "M01"):
        ds_list = ("insdn",) if quick else ("insdn", "aseados_sdn_iot")
        cfgs = (
            (("gru_w1", "gru", 1), ("gru_seq_w8", "gru", 8), ("cnn1d_w8", "cnn1d", 8))
            if quick
            else M01_CONFIGS
        )
        for ds in ds_list:
            for cfg_id, mtype, win in cfgs:
                for s in seeds:
                    jobs.append(
                        Step6Job(
                            "M01",
                            f"M01|dst_ip|{ds}|{cfg_id}|seed={s}",
                            {
                                "kind": "main",
                                "group_by": "dst_ip",
                                "dataset": ds,
                                "cfg_id": cfg_id,
                                "model_type": mtype,
                                "window": win,
                                "seed": s,
                            },
                        )
                    )
        # Src-IP sensitivity comparison (documents spoofed-IP attack loss)
        src_seeds = seeds[:1] if quick else seeds[:3]
        for ds in ds_list:
            for cfg_id, mtype, win in (("gru_w1", "gru", 1), ("gru_seq_w8", "gru", 8)):
                for s in src_seeds:
                    jobs.append(
                        Step6Job(
                            "M01",
                            f"M01|src_ip|{ds}|{cfg_id}|seed={s}",
                            {
                                "kind": "src_ip_sensitivity",
                                "group_by": "src_ip",
                                "dataset": ds,
                                "cfg_id": cfg_id,
                                "model_type": mtype,
                                "window": win,
                                "seed": s,
                            },
                        )
                    )

    if only in ("all", "M03"):
        ds_classes = {"insdn": ("DDoS", "WebAttack")} if quick else M03_CLASSES
        for ds, cls_list in ds_classes.items():
            for cls_name in cls_list:
                for task in ("binary", "multiclass"):
                    for s in seeds:
                        jobs.append(
                            Step6Job(
                                "M03",
                                f"M03|{ds}|{cls_name}|{task}|seed={s}",
                                {
                                    "dataset": ds,
                                    "heldout_class": cls_name,
                                    "task": task,
                                    "seed": s,
                                },
                            )
                        )

    if only in ("all", "M05"):
        regimes = (M05_REGIMES[0],) if quick else M05_REGIMES
        for reg in regimes:
            for method in M05_METHODS:
                for s in seeds:
                    jobs.append(
                        Step6Job(
                            "M05",
                            f"M05|{reg['regime_id']}|{method}|seed={s}",
                            {
                                "kind": "regime",
                                "regime": reg,
                                "method": method,
                                "seed": s,
                            },
                        )
                    )
        dp_seeds = seeds[:1] if quick else tuple(s for s in seeds if s < 3) or seeds[:1]
        dp_methods = ("fedadam", "fedbn_ln") if quick else M05_DP_METHODS
        for method in dp_methods:
            for s in dp_seeds:
                jobs.append(
                    Step6Job(
                        "M05",
                        f"M05|dp_secagg|cicids2017|{method}|seed={s}",
                        {
                            "kind": "dp_secagg",
                            "method": method,
                            "seed": s,
                        },
                    )
                )
    return jobs


# ---------------------------------------------------------------------------
# Lazy Dataset & Temporal Window Cache + Stage Job Runners
# ---------------------------------------------------------------------------


class ResourceCache:
    """Lazily loads processed datasets and temporal sequence caches once per run."""

    def __init__(self) -> None:
        self.temporal: dict[tuple[str, str, int], SequenceSplitBundle] = {}
        self.artifacts: dict[str, dict[str, Any]] = {}
        self.seq_tensors: dict[tuple[str, str, int, int, int], dict[str, Any]] = {}

    def get_temporal(self, ds: str, group_by: str, max_lock: int) -> SequenceSplitBundle:
        key = (ds, group_by, max_lock)
        if key not in self.temporal:
            print(
                f"[CACHE] Loading/building temporal cache: {ds} ({group_by}, W<={max_lock})...",
                flush=True,
            )
            self.temporal[key] = prepare_temporal_base_cache(
                ds, group_by=group_by, max_window_lock=max_lock  # type: ignore[arg-type]
            )
        return self.temporal[key]

    def get_seq_arrays(
        self, ds: str, group_by: str, max_lock: int, window: int, seed: int
    ) -> dict[str, Any]:
        """Cache gathered train/val/test/noisy arrays across models of same (ds, group, W, seed)."""
        cache_key = (ds, group_by, max_lock, window, seed)
        if cache_key in self.seq_tensors:
            return self.seq_tensors[cache_key]
        bundle = self.get_temporal(ds, group_by, max_lock)
        tr_idx = bundle.subsample_end_indices(
            bundle.train_end_idx, bundle.y_mul_base, max_samples=36000, seed=42 + seed
        )
        squeeze = window == 1
        X_tr = bundle.gather_windows(tr_idx, window_size=window, squeeze_single=squeeze)
        X_va = bundle.gather_windows(bundle.val_end_idx, window_size=window, squeeze_single=squeeze)
        X_te = bundle.gather_windows(
            bundle.test_end_idx, window_size=window, squeeze_single=squeeze
        )
        rng_n = np.random.default_rng(10000 + seed)
        noise = rng_n.normal(0.0, 0.5, size=X_te.shape).astype(np.float32)
        X_te_noisy = X_te + noise
        payload = {
            "bundle": bundle,
            "X_tr": X_tr,
            "y_tr": bundle.y_bin_base[tr_idx],
            "X_va": X_va,
            "y_va": bundle.y_bin_base[bundle.val_end_idx],
            "X_te": X_te,
            "X_te_noisy": X_te_noisy,
            "y_te": bundle.y_bin_base[bundle.test_end_idx],
        }
        # Keep only current seed+window in seq_tensors to cap host RAM cleanly
        if len(self.seq_tensors) > 4:
            self.seq_tensors.clear()
        self.seq_tensors[cache_key] = payload
        return payload

    def get_artifact(self, ds: str) -> dict[str, Any]:
        if ds not in self.artifacts:
            print(f"[CACHE] Loading dataset artifacts: {ds}...", flush=True)
            self.artifacts[ds] = load_dataset_artifacts(ds)
        return self.artifacts[ds]


def _run_m01_job(params: dict[str, Any], cache: ResourceCache, dev: torch.device) -> dict[str, Any]:
    ds = str(params["dataset"])
    group_by = str(params["group_by"])
    win = int(params["window"])
    seed = int(params["seed"])
    mtype = str(params["model_type"])
    max_lock = 8 if group_by == "src_ip" else 16

    arrs = cache.get_seq_arrays(ds, group_by, max_lock, win, seed)
    bundle: SequenceSplitBundle = arrs["bundle"]
    input_dim = len(bundle.feature_names)

    set_all_seeds(seed)
    model = build_model(
        mtype,
        input_dim=input_dim,
        num_classes=2,
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
        seq_mode="single_step",
        num_chunks=1,
    ).to(dev)
    tr_info = train_pytorch_model(
        model,
        arrs["X_tr"],
        arrs["y_tr"],
        arrs["X_va"],
        arrs["y_va"],
        epochs=8,
        batch_size=512,
        lr=2e-3,
        seed=seed,
        device=dev,
        patience=3,
    )
    clean_m = evaluate_pytorch_model(model, arrs["X_te"], arrs["y_te"], batch_size=4096, device=dev)
    noisy_m = evaluate_pytorch_model(
        model, arrs["X_te_noisy"], arrs["y_te"], batch_size=4096, device=dev
    )
    return {
        "kind": params["kind"],
        "group_by": group_by,
        "dataset": ds,
        "cfg_id": params["cfg_id"],
        "model_type": mtype,
        "window": win,
        "seed": seed,
        "param_count": int(model.count_parameters()),
        "f1_macro": float(clean_m["f1_macro"]) * 100.0,
        "noisy_f1_macro": float(noisy_m["f1_macro"]) * 100.0,
        "accuracy": float(clean_m["accuracy"]) * 100.0,
        "adr": float(clean_m["attack_detection_rate"]) * 100.0,
        "fpr": float(clean_m["false_positive_rate"]) * 100.0,
        "roc_auc": float(clean_m["roc_auc"]) * 100.0,
        "inference_us_per_flow": float(clean_m["inference_us_per_flow"]),
        "train_time_sec": float(tr_info["train_time_sec"]),
        "best_epoch": int(tr_info["best_epoch"]),
        "kept_coverage_pct": float(bundle.leakage_audit["kept_coverage_pct"]),
        "n_train": int(len(arrs["X_tr"])),
        "n_test": int(len(arrs["X_te"])),
    }


def _run_m03_job(params: dict[str, Any], cache: ResourceCache, dev: torch.device) -> dict[str, Any]:
    ds = str(params["dataset"])
    cls_name = str(params["heldout_class"])
    task = str(params["task"])
    seed = int(params["seed"])

    bundle = cache.get_artifact(ds)
    sp = bundle["splits"]
    class_order: list[str] = bundle["class_order"]
    heldout_id = class_order.index(cls_name)

    tr_raw, _ = resolve_tenant_partitions(bundle, "natural", num_tenants=3, seed=42)
    tr_sub = subsample_tenant_indices_stratified(
        tr_raw, sp["y_mul_train"], max_total_samples=24000, seed=42 + seed
    )

    X_tr = sp["X_train_global_scaled"]
    X_va = sp["X_val_global_scaled"]
    X_te = sp["X_test_global_scaled"]
    y_mul_tr = sp["y_mul_train"]
    y_mul_va = sp["y_mul_val"]
    y_mul_te = sp["y_mul_test"]

    if task == "binary":
        num_classes = 2
        y_tr_target = (y_mul_tr != 0).astype(np.int64)
        use_cw = False
    else:
        kept_ids = [i for i in range(len(class_order)) if i != heldout_id]
        remap = {old: new for new, old in enumerate(kept_ids)}
        num_classes = len(kept_ids)
        y_tr_target = np.array([remap.get(int(v), 0) for v in y_mul_tr], dtype=np.int64)
        use_cw = True

    input_dim = int(X_tr.shape[1])
    set_all_seeds(seed)
    g_model = build_model(
        "gru",
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dim=64,
        num_layers=2,
        dropout=0.0,
        seq_mode="single_step",
        num_chunks=1,
    ).to(dev)
    init_flat = g_model.get_flat_params()

    clients: list[FLClient] = []
    for idx, t_name in enumerate(sorted(tr_sub.keys())):
        idx_arr = tr_sub[t_name]
        known_tr = idx_arr[y_mul_tr[idx_arr] != heldout_id]
        if len(known_tr) == 0:
            known_tr = idx_arr[y_mul_tr[idx_arr] == 0]
        cm = build_model(
            "gru",
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=64,
            num_layers=2,
            dropout=0.0,
            seq_mode="single_step",
            num_chunks=1,
        ).to(dev)
        cm.set_flat_params(init_flat)
        clients.append(
            FLClient(
                client_id=t_name,
                client_index=idx,
                model=cm,
                X_train=X_tr[known_tr],
                y_train=y_tr_target[known_tr],
                device=dev,
                use_class_weights=use_cw,
            )
        )

    srv = FLServer(g_model, clients, aggregator=FedAvgAggregator(), device=dev)
    srv.fit(
        rounds=12,
        local_epochs=2,
        batch_size=512,
        lr=2e-3,
        seed=seed,
        eval_every=0,
        eval_per_tenant_every=0,
    )

    X_val_b = X_va[y_mul_va == 0]
    X_te_b = X_te[y_mul_te == 0]
    X_te_unseen = X_te[y_mul_te == heldout_id]
    known_te_mask = y_mul_te != heldout_id
    X_te_known = X_te[known_te_mask]
    y_te_known_bin = (y_mul_te[known_te_mask] != 0).astype(np.int64)

    zd = evaluate_zeroday_detection(
        srv.global_model,
        X_val_b,
        X_te_b,
        X_te_unseen,
        X_te_known,
        y_te_known_bin,
        temperature=1.0,
        target_fpr=0.05,
        device=dev,
    )
    return {
        "dataset": ds,
        "heldout_class": cls_name,
        "task": task,
        "seed": seed,
        "n_test_unseen": int(zd["n_test_unseen"]),
        "zeroday_recall_sup": float(zd["zeroday_recall_supervised"]) * 100.0,
        "zeroday_recall_energy": float(zd["zeroday_recall_energy_only"]) * 100.0,
        "zeroday_recall_hybrid": float(zd["zeroday_recall_hybrid"]) * 100.0,
        "energy_auroc": float(zd["energy_auroc_vs_benign"]) * 100.0,
        "p_attack_auroc": float(zd["p_attack_auroc_vs_benign"]) * 100.0,
        "benign_fpr_sup": float(zd["benign_fpr_supervised"]) * 100.0,
        "benign_fpr_hybrid": float(zd["benign_fpr_hybrid"]) * 100.0,
        "known_f1_macro": float(zd["known_f1_macro"]) * 100.0,
    }


def _make_m05_gru(
    input_dim: int, dev: torch.device, norm_type: str = "layernorm"
) -> torch.nn.Module:
    return build_model(
        "gru",
        input_dim=input_dim,
        num_classes=2,
        hidden_dim=64,
        num_layers=2,
        dropout=0.0,
        seq_mode="single_step",
        num_chunks=1,
        norm_type=norm_type,
    ).to(dev)


def _run_m05_regime_job(
    params: dict[str, Any], cache: ResourceCache, dev: torch.device
) -> dict[str, Any]:
    reg = dict(params["regime"])
    method = str(params["method"])
    seed = int(params["seed"])
    ds = str(reg["dataset"])

    bundle = cache.get_artifact(ds)
    sp = bundle["splits"]
    tr_raw, te_raw = resolve_tenant_partitions(
        bundle,
        partition_type=str(reg["partition_type"]),
        num_tenants=int(reg["num_tenants"]),
        dirichlet_alpha=float(reg["alpha"]),
        seed=42,
    )
    tr_map = subsample_tenant_indices_stratified(
        tr_raw, sp["y_mul_train"], max_total_samples=int(reg["max_train"]), seed=42 + seed
    )
    X_tr, X_te = sp["X_train_global_scaled"], sp["X_test_global_scaled"]
    y_tr, y_te = sp["y_bin_train"], sp["y_bin_test"]
    d = int(X_tr.shape[1])

    norm_type = "batchnorm" if method == "fedbn_bn" else "layernorm"
    batch_size = int(
        reg["batch_size_bn"] if method in ("fedbn_bn", "fedbn_ln") else reg["batch_size"]
    )
    rounds = int(reg["rounds"])
    local_epochs = int(reg["local_epochs"])

    t0 = time.perf_counter()
    if method == "local_only":
        global_f1s: list[float] = []
        tenant_f1s: list[float] = []
        for idx, t_name in enumerate(sorted(tr_map.keys())):
            set_all_seeds(seed * 100 + idx)
            m = _make_m05_gru(d, dev, norm_type="layernorm")
            train_pytorch_model(
                m,
                X_tr[tr_map[t_name]],
                y_tr[tr_map[t_name]],
                epochs=max(8, (rounds * local_epochs) // 2),
                batch_size=batch_size,
                lr=float(reg["lr"]),
                seed=seed + idx,
                device=dev,
                patience=0,
            )
            gm = evaluate_pytorch_model(m, X_te, y_te, batch_size=8192, device=dev)
            global_f1s.append(float(gm["f1_macro"]) * 100.0)
            te_idx = te_raw.get(t_name, np.empty(0, dtype=np.int64))
            if len(te_idx) > 0:
                tm = evaluate_pytorch_model(
                    m, X_te[te_idx], y_te[te_idx], batch_size=8192, device=dev
                )
                tenant_f1s.append(float(tm["f1_macro"]) * 100.0)
        elapsed = time.perf_counter() - t0
        return {
            "kind": "regime",
            "regime_id": reg["regime_id"],
            "dataset": ds,
            "partition_type": reg["partition_type"],
            "num_tenants": int(reg["num_tenants"]),
            "method": method,
            "seed": seed,
            "global_f1_macro": float(np.mean(global_f1s)),
            "tenant_f1_macro_mean": float(np.mean(tenant_f1s)),
            "tenant_f1_macro_min": float(np.min(tenant_f1s)),
            "personalized_tenant_f1_mean": float(np.mean(tenant_f1s)),
            "personalized_tenant_f1_min": float(np.min(tenant_f1s)),
            "shared_params": 0,
            "bytes_per_round": 0,
            "wall_time_sec": float(elapsed),
        }

    set_all_seeds(seed)
    g_model = _make_m05_gru(d, dev, norm_type=norm_type)
    init_flat = g_model.get_flat_params()
    norm_mask = get_norm_param_mask(g_model)

    clients: list[FLClient] = []
    for idx, t_name in enumerate(sorted(tr_map.keys())):
        cm = _make_m05_gru(d, dev, norm_type=norm_type)
        cm.set_flat_params(init_flat)
        te_idx = te_raw.get(t_name, np.empty(0, dtype=np.int64))
        x_te_loc = X_te[te_idx] if len(te_idx) > 0 else None
        y_te_loc = y_te[te_idx] if len(te_idx) > 0 else None
        x_tr_loc, y_tr_loc = X_tr[tr_map[t_name]], y_tr[tr_map[t_name]]

        if method == "fedprox":
            c: FLClient = FedProxClient(
                t_name,
                idx,
                cm,
                x_tr_loc,
                y_tr_loc,
                X_test=x_te_loc,
                y_test=y_te_loc,
                device=dev,
                prox_mu=float(reg["prox_mu"]),
            )
        elif method == "scaffold":
            c = SCAFFOLDClient(
                t_name, idx, cm, x_tr_loc, y_tr_loc, X_test=x_te_loc, y_test=y_te_loc, device=dev
            )
        elif method == "ditto":
            c = DittoClient(
                t_name,
                idx,
                cm,
                x_tr_loc,
                y_tr_loc,
                X_test=x_te_loc,
                y_test=y_te_loc,
                device=dev,
                ditto_lambda=float(reg["ditto_lam"]),
                personal_epochs=int(reg["ditto_ep"]),
            )
        elif method in ("fedbn_ln", "fedbn_bn"):
            c = FedBNClient(
                t_name, idx, cm, x_tr_loc, y_tr_loc, X_test=x_te_loc, y_test=y_te_loc, device=dev
            )
        else:
            c = FLClient(
                t_name, idx, cm, x_tr_loc, y_tr_loc, X_test=x_te_loc, y_test=y_te_loc, device=dev
            )
        clients.append(c)

    if method == "fedadam":
        agg: Any = FedAdamAggregator(
            server_lr=float(reg["fedadam_slr"]),
            beta1=0.9,
            beta2=0.99,
            tau=float(reg["fedadam_tau"]),
        )
        srv: FLServer = FLServer(
            g_model, clients, aggregator=agg, X_test=X_te, y_test=y_te, device=dev
        )
        lr_eff = float(reg["lr"])
    elif method == "scaffold":
        srv = SCAFFOLDServer(
            g_model, clients, aggregator=FedAvgAggregator(), X_test=X_te, y_test=y_te, device=dev
        )
        lr_eff = float(reg["scaffold_lr"])
    elif method in ("fedbn_ln", "fedbn_bn"):
        srv = FLServer(
            g_model,
            clients,
            aggregator=FedBNAggregator(norm_mask=norm_mask),
            X_test=X_te,
            y_test=y_te,
            device=dev,
        )
        lr_eff = float(reg["lr"])
    else:
        srv = FLServer(
            g_model, clients, aggregator=FedAvgAggregator(), X_test=X_te, y_test=y_te, device=dev
        )
        lr_eff = float(reg["lr"])

    res = srv.fit(
        rounds=rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        lr=lr_eff,
        seed=seed,
        eval_every=0,
        eval_per_tenant_every=0,
    )
    pers = evaluate_personalized_cohort(srv, batch_size=8192)
    fm = res["final_metrics"]
    shared_p = (
        int((~norm_mask).sum().item())
        if method in ("fedbn_ln", "fedbn_bn")
        else int(g_model.count_parameters())
    )
    elapsed = time.perf_counter() - t0
    return {
        "kind": "regime",
        "regime_id": reg["regime_id"],
        "dataset": ds,
        "partition_type": reg["partition_type"],
        "num_tenants": int(reg["num_tenants"]),
        "method": method,
        "seed": seed,
        "global_f1_macro": float(fm["f1_macro"]) * 100.0,
        "tenant_f1_macro_mean": float(fm["tenant_f1_macro_mean"]) * 100.0,
        "tenant_f1_macro_min": float(fm["tenant_f1_macro_min"]) * 100.0,
        "personalized_tenant_f1_mean": float(pers["personalized_tenant_f1_mean"]) * 100.0,
        "personalized_tenant_f1_min": float(pers["personalized_tenant_f1_min"]) * 100.0,
        "shared_params": shared_p,
        "bytes_per_round": int(res["bytes_per_round"]),
        "wall_time_sec": float(elapsed),
    }


def _run_m05_dp_secagg_job(
    params: dict[str, Any], cache: ResourceCache, dev: torch.device
) -> dict[str, Any]:
    method = str(params["method"])
    seed = int(params["seed"])
    bundle = cache.get_artifact("cicids2017")
    sp = bundle["splits"]
    tr_raw, te_raw = resolve_tenant_partitions(bundle, "natural", num_tenants=3, seed=42)
    tr_map = subsample_tenant_indices_stratified(
        tr_raw, sp["y_mul_train"], max_total_samples=60000, seed=42 + seed
    )
    X_tr, X_te = sp["X_train_global_scaled"], sp["X_test_global_scaled"]
    y_tr, y_te = sp["y_bin_train"], sp["y_bin_test"]
    d = int(X_tr.shape[1])

    tenant_names = sorted(tr_map.keys())
    sens = compute_sensitivity_scores(
        {t: sp["y_mul_train"][tr_map[t]] for t in tenant_names},
        num_classes=len(bundle["class_order"]),
    )
    alloc_eps = allocate_budgets(
        {t: sens[t].score for t in tenant_names},
        float(len(tenant_names)) * 4.0,
        policy="adaptive",
    )

    rounds = 12
    steps_per_round = 3
    exp_bs = 1024
    set_all_seeds(seed)
    g_model = _make_m05_gru(d, dev, norm_type="layernorm")
    init_flat = g_model.get_flat_params()
    norm_mask = get_norm_param_mask(g_model)

    t0 = time.perf_counter()
    dp_clients: list[DPFLClient] = []
    for idx, t_name in enumerate(tenant_names):
        cm = _make_m05_gru(d, dev, norm_type="layernorm")
        cm.set_flat_params(init_flat)
        dp_cfg = DPConfig(
            target_epsilon=float(alloc_eps[t_name]),
            delta=1e-5,
            max_grad_norm=1.0,
            expected_batch_size=exp_bs,
            steps_per_round=steps_per_round,
        )
        te_idx = te_raw.get(t_name, np.empty(0, dtype=np.int64))
        x_tr_loc, y_tr_loc = X_tr[tr_map[t_name]], y_tr[tr_map[t_name]]
        x_te_loc = X_te[te_idx] if len(te_idx) > 0 else None
        y_te_loc = y_te[te_idx] if len(te_idx) > 0 else None

        if method == "fedprox":
            c: DPFLClient = DPFedProxClient(
                t_name,
                idx,
                cm,
                x_tr_loc,
                y_tr_loc,
                dp_config=dp_cfg,
                rounds=rounds,
                local_epochs=1,
                X_test=x_te_loc,
                y_test=y_te_loc,
                device=dev,
                prox_mu=0.005,
            )
        elif method == "ditto":
            c = DPDittoClient(
                t_name,
                idx,
                cm,
                x_tr_loc,
                y_tr_loc,
                dp_config=dp_cfg,
                rounds=rounds,
                local_epochs=1,
                X_test=x_te_loc,
                y_test=y_te_loc,
                device=dev,
                ditto_lambda=0.05,
                personal_epochs=1,
            )
        elif method == "fedbn_ln":
            c = DPFedBNClient(
                t_name,
                idx,
                cm,
                x_tr_loc,
                y_tr_loc,
                dp_config=dp_cfg,
                rounds=rounds,
                local_epochs=1,
                X_test=x_te_loc,
                y_test=y_te_loc,
                device=dev,
            )
        elif method == "scaffold":
            c = DPSCAFFOLDClient(
                t_name,
                idx,
                cm,
                x_tr_loc,
                y_tr_loc,
                dp_config=dp_cfg,
                rounds=rounds,
                local_epochs=1,
                X_test=x_te_loc,
                y_test=y_te_loc,
                device=dev,
            )
        else:
            c = DPFLClient(
                t_name,
                idx,
                cm,
                x_tr_loc,
                y_tr_loc,
                dp_config=dp_cfg,
                rounds=rounds,
                local_epochs=1,
                X_test=x_te_loc,
                y_test=y_te_loc,
                device=dev,
            )
        dp_clients.append(c)

    sec_agg = SecureAggregator(scale_bits=20, verify_on_aggregate=True, raise_on_tamper=True)
    if method == "fedadam":
        agg: Any = FedAdamAggregator(
            server_lr=0.08, beta1=0.9, beta2=0.99, tau=1e-2, inner_aggregator=sec_agg
        )
        srv: FLServer = FLServer(
            g_model, dp_clients, aggregator=agg, X_test=X_te, y_test=y_te, device=dev
        )
        lr_eff = 3e-3
    elif method == "fedbn_ln":
        srv = FLServer(
            g_model,
            dp_clients,
            aggregator=FedBNAggregator(norm_mask=norm_mask, inner_aggregator=sec_agg),
            X_test=X_te,
            y_test=y_te,
            device=dev,
        )
        lr_eff = 3e-3
    elif method == "scaffold":
        srv = SCAFFOLDServer(
            g_model, dp_clients, aggregator=sec_agg, X_test=X_te, y_test=y_te, device=dev
        )
        lr_eff = 0.15
    else:
        srv = FLServer(
            g_model, dp_clients, aggregator=sec_agg, X_test=X_te, y_test=y_te, device=dev
        )
        lr_eff = 3e-3

    res = srv.fit(
        rounds=rounds,
        local_epochs=1,
        batch_size=exp_bs,
        lr=lr_eff,
        seed=seed,
        eval_every=0,
        eval_per_tenant_every=0,
    )
    pers = evaluate_personalized_cohort(srv, batch_size=8192)
    fm = res["final_metrics"]
    sec_ok = bool(sec_agg.last_verdict is not None and sec_agg.last_verdict.ok)
    ctrl_ok = (
        True
        if not isinstance(srv, SCAFFOLDServer)
        else bool(
            srv._control_secagg is not None
            and srv._control_secagg.last_verdict is not None
            and srv._control_secagg.last_verdict.ok
        )
    )
    return {
        "kind": "dp_secagg",
        "method": method,
        "seed": seed,
        "global_f1_macro": float(fm["f1_macro"]) * 100.0,
        "personalized_tenant_f1_mean": float(pers["personalized_tenant_f1_mean"]) * 100.0,
        "epsilon_mean": float(np.mean([c.epsilon_spent for c in dp_clients])),
        "epsilon_max": float(np.max([c.epsilon_spent for c in dp_clients])),
        "secagg_verified": sec_ok and ctrl_ok,
        "shared_params": (
            int((~norm_mask).sum().item())
            if method == "fedbn_ln"
            else int(g_model.count_parameters())
        ),
        "bytes_per_round": int(res["bytes_per_round"]),
        "wall_time_sec": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Aggregation, Plots & LaTeX Tables
# ---------------------------------------------------------------------------


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def _save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _finalize_m01(store: CheckpointStore, seeds: tuple[int, ...], quick: bool) -> dict[str, Any]:
    out_dir = REPO_ROOT / "results" / "improve" / "M01"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_recs = [
        v["payload"]
        for v in store._records.values()
        if v.get("stage") == "M01" and v["payload"]["seed"] in seeds
    ]
    main_recs = [r for r in all_recs if r["kind"] == "main"]
    src_recs = [r for r in all_recs if r["kind"] == "src_ip_sensitivity"]

    summary: dict[str, Any] = {"dst_ip": {}, "src_ip_sensitivity": {}}
    csv_rows: list[dict[str, Any]] = []
    for ds in sorted({r["dataset"] for r in main_recs}):
        summary["dst_ip"][ds] = {}
        for cfg_id, mtype, win in M01_CONFIGS:
            sub = [r for r in main_recs if r["dataset"] == ds and r["cfg_id"] == cfg_id]
            if not sub:
                continue
            f1_m, f1_s = _mean_std([r["f1_macro"] for r in sub])
            nf1_m, nf1_s = _mean_std([r["noisy_f1_macro"] for r in sub])
            auc_m, auc_s = _mean_std([r["roc_auc"] for r in sub])
            lat_m, _ = _mean_std([r["inference_us_per_flow"] for r in sub])
            st = {
                "cfg_id": cfg_id,
                "model_type": mtype,
                "window": win,
                "n_seeds": len(sub),
                "param_count": int(sub[0]["param_count"]),
                "f1_mean": f1_m,
                "f1_std": f1_s,
                "noisy_f1_mean": nf1_m,
                "noisy_f1_std": nf1_s,
                "roc_auc_mean": auc_m,
                "roc_auc_std": auc_s,
                "inference_us_per_flow": lat_m,
                "n_test_flows": int(sub[0]["n_test"]),
                "kept_coverage_pct": float(sub[0]["kept_coverage_pct"]),
            }
            summary["dst_ip"][ds][cfg_id] = st
            csv_rows.append(st)

    for ds in sorted({r["dataset"] for r in src_recs}):
        summary["src_ip_sensitivity"][ds] = {}
        for cfg_id in sorted({r["cfg_id"] for r in src_recs if r["dataset"] == ds}):
            sub = [r for r in src_recs if r["dataset"] == ds and r["cfg_id"] == cfg_id]
            f1_m, f1_s = _mean_std([r["f1_macro"] for r in sub])
            summary["src_ip_sensitivity"][ds][cfg_id] = {
                "f1_mean": f1_m,
                "f1_std": f1_s,
                "kept_coverage_pct": float(sub[0]["kept_coverage_pct"]),
                "n_test_flows": int(sub[0]["n_test"]),
            }

    (out_dir / "sequence_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_csv([{k: v for k, v in r.items()} for r in csv_rows], out_dir / "sequence_models.csv")

    # Plot clean vs noisy Macro-F1 across architectures & window sizes
    ds_keys = [d for d in ("insdn", "aseados_sdn_iot") if d in summary["dst_ip"]]
    if ds_keys and not quick:
        fig, axes = plt.subplots(1, len(ds_keys), figsize=(6.2 * len(ds_keys), 4.6), dpi=160)
        if len(ds_keys) == 1:
            axes = [axes]
        for ax, ds in zip(axes, ds_keys, strict=True):
            cfgs = [c[0] for c in M01_CONFIGS if c[0] in summary["dst_ip"][ds]]
            clean_v = [summary["dst_ip"][ds][c]["f1_mean"] for c in cfgs]
            noisy_v = [summary["dst_ip"][ds][c]["noisy_f1_mean"] for c in cfgs]
            x = np.arange(len(cfgs))
            ax.bar(x - 0.18, clean_v, width=0.35, label="Clean Test F1", color="#2563eb")
            ax.bar(
                x + 0.18, noisy_v, width=0.35, label="Noisy Telemetry (sigma=0.5)", color="#f59e0b"
            )
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("_", "\n") for c in cfgs], fontsize=7.5)
            lo = max(0.0, min(clean_v + noisy_v) - 6.0)
            ax.set_ylim(lo, 108.0)
            ax.set_ylabel("Macro-F1 (%)")
            ax.set_title(f"{ds.upper()} — Temporal Flow Window Models", fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend(loc="upper right", ncol=2, fontsize=7.8)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"fig_m01_sequence_models.{ext}", bbox_inches="tight")
        plt.close(fig)

        # Write LaTeX table
        lines = [
            "% Generated by scripts/verify_step06_model_ml.py (M-01)",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Leakage-Safe Chronological Sequence Model Comparison "
            r"(Macro-F1 \% $\pm$ std across 5 seeds; `Dst IP` windows, locked test set).}",
            r"\label{tab:m01_sequence_models}",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Dataset & Model ($W$) & Params & Clean F1 & Noisy F1 & Latency ($\mu$s) \\",
            r"\midrule",
        ]
        for d_idx, ds in enumerate(ds_keys):
            if d_idx > 0:
                lines.append(r"\midrule")
            ds_lbl = "InSDN" if ds == "insdn" else "ASEADOS"
            for cfg_id, _, win in M01_CONFIGS:
                if cfg_id not in summary["dst_ip"][ds]:
                    continue
                st = summary["dst_ip"][ds][cfg_id]
                lbl = cfg_id.replace("_", " ").upper()
                lines.append(
                    f"{ds_lbl} & {lbl} ({win}) & {st['param_count']:,} & "
                    f"{st['f1_mean']:.2f}$\\pm${st['f1_std']:.2f} & "
                    f"{st['noisy_f1_mean']:.2f}$\\pm${st['noisy_f1_std']:.2f} & "
                    f"{st['inference_us_per_flow']:.2f} \\\\"
                )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        (REPO_ROOT / "tables" / "tab02b_m01_sequence_models.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    return summary


def _finalize_m03(store: CheckpointStore, seeds: tuple[int, ...], quick: bool) -> dict[str, Any]:
    out_dir = REPO_ROOT / "results" / "improve" / "M03"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = [
        v["payload"]
        for v in store._records.values()
        if v.get("stage") == "M03" and v["payload"]["seed"] in seeds
    ]
    summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for ds in sorted({r["dataset"] for r in recs}):
        summary[ds] = {}
        cls_order = M03_CLASSES.get(
            ds, tuple(sorted({r["heldout_class"] for r in recs if r["dataset"] == ds}))
        )
        for cls_name in cls_order:
            summary[ds][cls_name] = {}
            for task in ("binary", "multiclass"):
                sub = [
                    r
                    for r in recs
                    if r["dataset"] == ds and r["heldout_class"] == cls_name and r["task"] == task
                ]
                if not sub:
                    continue
                sup_m, sup_s = _mean_std([r["zeroday_recall_sup"] for r in sub])
                ene_m, ene_s = _mean_std([r["zeroday_recall_energy"] for r in sub])
                hyb_m, hyb_s = _mean_std([r["zeroday_recall_hybrid"] for r in sub])
                auroc_m, _ = _mean_std([r["energy_auroc"] for r in sub])
                fpr_h_m, _ = _mean_std([r["benign_fpr_hybrid"] for r in sub])
                kf1_m, _ = _mean_std([r["known_f1_macro"] for r in sub])
                st = {
                    "dataset": ds,
                    "heldout_class": cls_name,
                    "task": task,
                    "n_seeds": len(sub),
                    "n_test_unseen": int(sub[0]["n_test_unseen"]),
                    "sup_recall_mean": sup_m,
                    "sup_recall_std": sup_s,
                    "energy_recall_mean": ene_m,
                    "energy_recall_std": ene_s,
                    "hybrid_recall_mean": hyb_m,
                    "hybrid_recall_std": hyb_s,
                    "energy_auroc_mean": auroc_m,
                    "benign_fpr_hybrid_mean": fpr_h_m,
                    "known_f1_macro_mean": kf1_m,
                }
                summary[ds][cls_name][task] = st
                csv_rows.append(st)

    (out_dir / "zeroday_loao.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_csv(csv_rows, out_dir / "zeroday_loao.csv")

    if not quick and summary:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)
        for ax, ds, ttl in (
            (axes[0], "insdn", "InSDN Zero-Day LOAO Recall (%) [Binary FL]"),
            (axes[1], "aseados_sdn_iot", "ASEADOS Zero-Day LOAO Recall (%) [Binary FL]"),
        ):
            if ds not in summary:
                continue
            classes = [c for c in M03_CLASSES[ds] if "binary" in summary[ds].get(c, {})]
            sup = [summary[ds][c]["binary"]["sup_recall_mean"] for c in classes]
            ene = [summary[ds][c]["binary"]["energy_recall_mean"] for c in classes]
            hyb = [summary[ds][c]["binary"]["hybrid_recall_mean"] for c in classes]
            x = np.arange(len(classes))
            ax.bar(x - 0.25, sup, width=0.25, label="Supervised Binary", color="#3b82f6")
            ax.bar(x, ene, width=0.25, label="Energy OOD (5% FPR)", color="#f59e0b")
            ax.bar(x + 0.25, hyb, width=0.25, label="Hybrid (Sup OR Energy)", color="#10b981")
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("_U2R", "") for c in classes], rotation=20, fontsize=8.0)
            ax.set_ylim(0.0, 118.0)
            ax.set_ylabel("Zero-Day Recall (%)")
            ax.set_title(ttl, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend(loc="upper right", ncol=3, fontsize=7.5)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"fig_m03_zeroday_loao.{ext}", bbox_inches="tight")
        plt.close(fig)

        lines = [
            "% Generated by scripts/verify_step06_model_ml.py (M-03)",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Federated Leave-One-Attack-Out Zero-Day Detection Recall (\% $\pm$ std, "
            r"5 seeds; calibrated free-energy detector at 5\% validation Benign FPR).}",
            r"\label{tab:m03_zeroday_loao}",
            r"\begin{tabular}{lllrrrrr}",
            r"\toprule",
            r"Dataset & Held-Out Attack & Task & $N_{\text{unseen}}$ "
            r"& Sup. Recall & Energy Recall & Hybrid Recall & Benign FPR \\",
            r"\midrule",
        ]
        for ds_k, ds_lbl in (("insdn", "InSDN"), ("aseados_sdn_iot", "ASEADOS")):
            if ds_k not in summary:
                continue
            for cls_name in M03_CLASSES[ds_k]:
                for task in ("binary", "multiclass"):
                    st = summary[ds_k].get(cls_name, {}).get(task)
                    if st is None:
                        continue
                    c_tex = cls_name.replace("_", r"\_")
                    lines.append(
                        f"{ds_lbl} & {c_tex} & {task} & {st['n_test_unseen']} & "
                        f"{st['sup_recall_mean']:.1f} & {st['energy_recall_mean']:.1f} & "
                        f"{st['hybrid_recall_mean']:.1f} & {st['benign_fpr_hybrid_mean']:.1f} \\\\"
                    )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        (REPO_ROOT / "tables" / "tab02c_m03_zeroday_loao.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    return summary


def _finalize_m05(store: CheckpointStore, seeds: tuple[int, ...], quick: bool) -> dict[str, Any]:
    out_dir = REPO_ROOT / "results" / "improve" / "M05"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = [
        v["payload"]
        for v in store._records.values()
        if v.get("stage") == "M05" and v["payload"]["seed"] in seeds
    ]
    reg_recs = [r for r in recs if r["kind"] == "regime"]
    dp_recs = [r for r in recs if r["kind"] == "dp_secagg"]

    summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for reg in M05_REGIMES:
        rid = reg["regime_id"]
        sub_r = [r for r in reg_recs if r["regime_id"] == rid]
        if not sub_r:
            continue
        summary[rid] = {}
        for method in M05_METHODS:
            sub = [r for r in sub_r if r["method"] == method]
            if not sub:
                continue
            gf_m, gf_s = _mean_std([r["global_f1_macro"] for r in sub])
            tf_m, tf_s = _mean_std([r["tenant_f1_macro_mean"] for r in sub])
            pf_m, pf_s = _mean_std([r["personalized_tenant_f1_mean"] for r in sub])
            pmin_m, _ = _mean_std([r["personalized_tenant_f1_min"] for r in sub])
            wt_m, _ = _mean_std([r["wall_time_sec"] for r in sub])
            st = {
                "regime_id": rid,
                "dataset": reg["dataset"],
                "partition_type": reg["partition_type"],
                "num_tenants": int(reg["num_tenants"]),
                "method": method,
                "n_seeds": len(sub),
                "global_f1_mean": gf_m,
                "global_f1_std": gf_s,
                "tenant_f1_mean": tf_m,
                "tenant_f1_std": tf_s,
                "pers_f1_mean": pf_m,
                "pers_f1_std": pf_s,
                "pers_f1_min": pmin_m,
                "shared_params": int(sub[0]["shared_params"]),
                "bytes_per_round": int(sub[0]["bytes_per_round"]),
                "wall_time_sec": wt_m,
            }
            summary[rid][method] = st
            csv_rows.append(st)

    dp_summary: dict[str, Any] = {
        "fedbn_bn": {
            "compatible": False,
            "reason": (
                "BatchNorm computes cross-record mini-batch mean/variance across samples, "
                "violating record-level Poisson RDP sensitivity (enforced in DPFedBNClient)."
            ),
        }
    }
    for method in M05_DP_METHODS:
        sub = [r for r in dp_recs if r["method"] == method]
        if not sub:
            continue
        gf_m, gf_s = _mean_std([r["global_f1_macro"] for r in sub])
        pf_m, pf_s = _mean_std([r["personalized_tenant_f1_mean"] for r in sub])
        ep_m, _ = _mean_std([r["epsilon_mean"] for r in sub])
        dp_summary[method] = {
            "compatible": True,
            "n_seeds": len(sub),
            "global_f1_mean": gf_m,
            "global_f1_std": gf_s,
            "pers_f1_mean": pf_m,
            "pers_f1_std": pf_s,
            "epsilon_mean": ep_m,
            "all_secagg_verified": all(bool(r["secagg_verified"]) for r in sub),
            "shared_params": int(sub[0]["shared_params"]),
            "bytes_per_round": int(sub[0]["bytes_per_round"]),
        }

    (out_dir / "personalization_noniid.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "dp_secagg_compat.json").write_text(
        json.dumps(dp_summary, indent=2), encoding="utf-8"
    )
    _save_csv(csv_rows, out_dir / "personalization_noniid.csv")

    if not quick and summary:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)
        plot_specs = (
            (
                axes[0],
                "cicids2017__natural_n3",
                "cicids2017__dirichlet_a0.5_n10",
                "CICIDS2017 Non-IID & Personalization F1 (%)",
            ),
            (
                axes[1],
                "aseados_sdn_iot__natural_n3",
                "aseados_sdn_iot__dirichlet_a0.5_n10",
                "ASEADOS-SDN-IoT Non-IID & Personalization F1 (%)",
            ),
        )
        for ax, r_nat, r_dir, ttl in plot_specs:
            if r_nat not in summary or r_dir not in summary:
                continue
            nat_vals = [
                max(summary[r_nat][m]["global_f1_mean"], summary[r_nat][m]["pers_f1_mean"])
                for m in M05_METHODS
            ]
            dir_vals = [
                max(summary[r_dir][m]["global_f1_mean"], summary[r_dir][m]["pers_f1_mean"])
                for m in M05_METHODS
            ]
            x = np.arange(len(M05_METHODS))
            ax.bar(x - 0.18, nat_vals, width=0.35, label="Natural N=3", color="#2563eb")
            ax.bar(x + 0.18, dir_vals, width=0.35, label="Dirichlet a=0.5, N=10", color="#10b981")
            if "cicids" in r_nat:
                ax.axhline(
                    95.82,
                    color="#dc2626",
                    linestyle="--",
                    linewidth=1.3,
                    label="Step 02 Local-Only (95.82%)",
                )
            ax.set_xticks(x)
            ax.set_xticklabels([m.replace("_", "\n") for m in M05_METHODS], fontsize=7.8)
            ax.set_ylim(max(50.0, min(nat_vals + dir_vals) - 5.0), 100.5)
            ax.set_ylabel("Best Global/Personalized Macro-F1 (%)")
            ax.set_title(ttl, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend(fontsize=8)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"fig_m05_personalization.{ext}", bbox_inches="tight")
        plt.close(fig)

        lines = [
            "% Generated by scripts/verify_step06_model_ml.py (M-05)",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Non-IID Optimizers \& Personalized FL Comparison (Global / Personalized "
            r"Macro-F1 \% $\pm$ std across 5 seeds; `cicids2017` and `aseados\_sdn\_iot`).}",
            r"\label{tab:m05_personalization}",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Regime & Method & Global F1 & Tenant Mean F1 & Personalized F1 & Wire / Round \\",
            r"\midrule",
        ]
        for reg in M05_REGIMES:
            rid = reg["regime_id"]
            if rid not in summary:
                continue
            r_tex = rid.replace("_", r"\_")
            for m in M05_METHODS:
                st = summary[rid].get(m)
                if st is None:
                    continue
                m_tex = m.replace("_", r"\_")
                mb = st["bytes_per_round"] / 1e6
                lines.append(
                    f"{r_tex} & {m_tex} & "
                    f"{st['global_f1_mean']:.2f}$\\pm${st['global_f1_std']:.2f} & "
                    f"{st['tenant_f1_mean']:.2f}$\\pm${st['tenant_f1_std']:.2f} & "
                    f"{st['pers_f1_mean']:.2f}$\\pm${st['pers_f1_std']:.2f} & {mb:.2f} MB \\\\"
                )
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        lines.extend([r"\end{tabular}", r"\end{table*}"])
        (REPO_ROOT / "tables" / "tab02d_m05_personalization.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    return {"regimes": summary, "dp_secagg_compat": dp_summary}


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Step 6 (M-01/M-03/M-05) Verification Suite with Live Progress & Resume"
    )
    parser.add_argument("--only", choices=("all", "M01", "M03", "M05"), default="all")
    parser.add_argument(
        "--fresh", action="store_true", help="Ignore prior checkpoints and start fresh."
    )
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated seeds.")
    parser.add_argument("--quick", action="store_true", help="Fast 1-seed subset check.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    seeds = (
        (0,)
        if args.quick and args.seeds == "0,1,2,3,4"
        else tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    )
    dev = (
        get_default_device(prefer_gpu=True) if args.device == "auto" else torch.device(args.device)
    )

    improve_root = REPO_ROOT / "results" / "improve"
    suffix = "_quick" if args.quick else ""
    ckpt_path = improve_root / f"step06_checkpoints{suffix}.jsonl"
    log_path = improve_root / f"step06_progress{suffix}.log"
    status_path = improve_root / f"step06_status{suffix}.json"

    store = CheckpointStore(ckpt_path)
    if args.fresh:
        store.reset()
        if log_path.exists():
            log_path.unlink()
    else:
        store.load()

    jobs = _build_job_plan(args.only, seeds, args.quick)
    already_done = sum(1 for j in jobs if store.has(j.key))
    remaining = len(jobs) - already_done

    print(
        f"[STEP 6 START] device={dev} | only={args.only} | quick={args.quick} | " f"seeds={seeds}",
        flush=True,
    )
    print(
        f"[RESUME] Loaded {already_done} completed jobs from {ckpt_path} "
        f"({remaining} remaining of {len(jobs)} total; torn_lines={store.torn_lines_ignored})",
        flush=True,
    )

    tracker = LiveProgressTracker(
        len(jobs),
        already_done,
        log_path=log_path,
        status_path=status_path,
        checkpoint_path=ckpt_path,
    )
    cache = ResourceCache()

    def _flush_stage_outputs(stage_name: str) -> None:
        if stage_name == "M01":
            _finalize_m01(store, seeds, args.quick)
        elif stage_name == "M03":
            _finalize_m03(store, seeds, args.quick)
        elif stage_name == "M05":
            _finalize_m05(store, seeds, args.quick)

    prev_stage: str | None = None
    try:
        for job in jobs:
            if prev_stage is not None and job.stage != prev_stage:
                _flush_stage_outputs(prev_stage)
            prev_stage = job.stage

            if store.has(job.key):
                rec = store.get(job.key)
                m_val = rec.get(
                    "f1_macro",
                    rec.get("global_f1_macro", rec.get("zeroday_recall_hybrid", 0.0)),
                )
                tracker.record(
                    job.stage,
                    f"{job.key} -> val={m_val:.2f}%",
                    job_elapsed_sec=0.0,
                    cached=True,
                )
                continue

            t0 = time.perf_counter()
            if job.stage == "M01":
                payload = _run_m01_job(job.params, cache, dev)
                metric_str = (
                    f"F1={payload['f1_macro']:.2f}% (noisy={payload['noisy_f1_macro']:.2f}%)"
                )
            elif job.stage == "M03":
                payload = _run_m03_job(job.params, cache, dev)
                metric_str = (
                    f"ZD_hyb={payload['zeroday_recall_hybrid']:.1f}% "
                    f"(sup={payload['zeroday_recall_sup']:.1f}%)"
                )
            else:
                if job.params["kind"] == "regime":
                    payload = _run_m05_regime_job(job.params, cache, dev)
                    metric_str = (
                        f"gF1={payload['global_f1_macro']:.2f}% | "
                        f"pF1={payload['personalized_tenant_f1_mean']:.2f}%"
                    )
                else:
                    payload = _run_m05_dp_secagg_job(job.params, cache, dev)
                    metric_str = (
                        f"DP+SecAgg gF1={payload['global_f1_macro']:.2f}% "
                        f"(ok={payload['secagg_verified']})"
                    )
            elapsed = time.perf_counter() - t0
            store.save(job.key, job.stage, payload, elapsed)
            tracker.record(
                job.stage, f"{job.key} -> {metric_str}", job_elapsed_sec=elapsed, cached=False
            )
    except KeyboardInterrupt:
        print(
            f"\n[INTERRUPTED] Progress safely checkpointed ({tracker.completed}/{len(jobs)} "
            f"saved in {ckpt_path}).\nResume anytime with:\n"
            f"  .\\.venv\\Scripts\\python.exe -u scripts\\verify_step06_model_ml.py "
            f"--only {args.only}",
            flush=True,
        )
        return 130

    if prev_stage is not None:
        _flush_stage_outputs(prev_stage)

    print(
        f"[STEP 6 DONE] Completed {len(jobs)} jobs in "
        f"{_fmt_duration(time.perf_counter() - tracker.start_wall)}.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
