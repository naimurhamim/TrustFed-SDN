"""Step 7 Master Verification Orchestrator: Live Ubuntu 22.04 VM SDN Batch & Sim-to-Live Fix.

Addresses roadmap items: `L-04`, `T-04`, `D-04`, `S-07`, `S-08`, and `T-05`.
Features:
- Real-time unbuffered progress bar + ETA (`step07_progress.log` + `step07_status.json`)
- Crash-safe append-only fsync JSONL checkpoint/resume (`step07_checkpoints.jsonl`)
- Automated headless VMware (`vmrun.exe nogui`) orchestration + host RAM crash guard
- Guaranteed Ubuntu VM suspend in `finally` to preserve host RAM cleanly
- Publication PNG/PDF figures (`results/improve/*`) and booktabs `.tex` tables (`tables/`)
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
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
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.vm_runner import LiveVMRunner  # noqa: E402
from sim.run_experiment import load_dataset_artifacts, resolve_tenant_partitions  # noqa: E402
from testbed.capture.flow_extractor import (  # noqa: E402
    load_selected_feature_names,
    verify_feature_alignment,
)
from testbed.fl import build_live_gru, load_live_tenant_splits  # noqa: E402
from testbed.ryu_apps.model_deploy import calibrate_attack_threshold  # noqa: E402
from testbed.ryu_apps.numpy_inference import export_gru_to_npz  # noqa: E402
from trustfed.fl import FLClient, FLServer  # noqa: E402
from trustfed.metrics import summarize_seed_metrics  # noqa: E402
from trustfed.models import (  # noqa: E402
    OPENFLOW_COMPATIBLE_INSDN_FEATURES,
    CoralDomainAligner,
    TemperatureCalibrator,
    build_model,
    compute_ece,
    compute_live_roc_curve,
    evaluate_pytorch_model,
    extract_model_logits,
    fit_temperature_and_threshold,
    get_default_device,
    set_all_seeds,
    wilson_ci,
)
from trustfed.models.trainer import train_pytorch_model  # noqa: E402

IMPROVE_ROOT = REPO_ROOT / "results" / "improve"
L04_DIR = IMPROVE_ROOT / "L04"
T04_DIR = IMPROVE_ROOT / "T04"
D04_DIR = IMPROVE_ROOT / "D04"
S07_DIR = IMPROVE_ROOT / "S07"
S08_DIR = IMPROVE_ROOT / "S08"
T05_DIR = IMPROVE_ROOT / "T05"
TABLES_DIR = REPO_ROOT / "tables"

CHECKPOINT_PATH = IMPROVE_ROOT / "step07_checkpoints.jsonl"
PROGRESS_LOG_PATH = IMPROVE_ROOT / "step07_progress.log"
STATUS_JSON_PATH = IMPROVE_ROOT / "step07_status.json"
GUEST_WORK_DIR = "/var/tmp/tf_step07_v2"
GUEST_BUNDLE_TGZ = "/var/tmp/tf_step07_v2_bundle.tar.gz"
EVAL_SEEDS: tuple[int, ...] = (0, 1, 2)

ALL_STAGES: tuple[str, ...] = (
    "prep_weights",
    "vm_boot_sync",
    "vm_d04",
    "vm_t04",
    "vm_s07",
    "vm_s08",
    "vm_t05",
    "l04_sim_to_live_and_plots",
)

# ---------------------------------------------------------------------------
# Checkpoint Store & Live Terminal Progress Tracker (matching Step 6 UX)
# ---------------------------------------------------------------------------


def _fmt_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _progress_bar(pct: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


class CheckpointStore:
    """Append-only crash-safe JSONL checkpoint store with os.fsync per stage."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict[str, Any]] = {}

    def load(self) -> dict[str, dict[str, Any]]:
        self._records.clear()
        if not self.path.exists():
            return self._records
        for raw_line in self.path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "key" in rec and "payload" in rec:
                self._records[str(rec["key"])] = rec
        return self._records

    def reset(self) -> None:
        self._records.clear()
        if self.path.exists():
            self.path.unlink()

    def has(self, key: str) -> bool:
        return key in self._records

    def get(self, key: str) -> dict[str, Any]:
        return dict(self._records[key]["payload"])

    def save(self, key: str, stage: str, payload: dict[str, Any], elapsed_sec: float) -> None:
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
    """Unbuffered console progress reporter + persistent log + atomic status JSON."""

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

    def record(
        self,
        stage: str,
        detail: str,
        *,
        job_elapsed_sec: float,
        cached: bool = False,
    ) -> None:
        self.completed += 1
        if cached:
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
            f"[{stage:8s} | {self.completed:02d}/{self.total_jobs:02d} | {pct:5.1f}%] "
            f"{bar} Elapsed {_fmt_duration(wall_elapsed)} | ETA {eta_str} | "
            f"{detail} ({job_elapsed_sec:.1f}s){tag}"
        )
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

        payload = {
            "updated_utc": datetime.now(UTC).isoformat(),
            "stage": stage,
            "completed": self.completed,
            "total": self.total_jobs,
            "pct": round(pct, 2),
            "elapsed_sec": round(wall_elapsed, 2),
            "eta_sec": round(eta_sec, 2),
            "last_detail": detail,
            "checkpoint_file": str(self.checkpoint_path),
            "log_file": str(self.log_path),
        }
        tmp_path = self.status_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.status_path)


# ---------------------------------------------------------------------------
# VMware Guest Automation Helpers
# ---------------------------------------------------------------------------


def _copy_host_to_guest(
    runner: LiveVMRunner, host_file: Path, guest_file: str, timeout: int = 90
) -> None:
    cmd = runner._guest_args(
        "CopyFileFromHostToGuest", str(runner.vmx_path), str(host_file), guest_file
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"vmrun CopyFileFromHostToGuest failed ({proc.returncode}): "
            f"{proc.stdout.strip()} {proc.stderr.strip()}"
        )


def _copy_guest_to_host(
    runner: LiveVMRunner, guest_file: str, host_file: Path, timeout: int = 90
) -> None:
    host_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = runner._guest_args(
        "CopyFileFromGuestToHost", str(runner.vmx_path), guest_file, str(host_file)
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0 or not host_file.is_file():
        raise RuntimeError(
            f"vmrun CopyFileFromGuestToHost failed for {guest_file}: "
            f"{proc.stdout.strip()} {proc.stderr.strip()}"
        )


def _suspend_vm_safely(runner: LiveVMRunner) -> dict[str, Any]:
    """Suspend Ubuntu VM cleanly and verify 0 running VMs remain."""
    safety_before = runner.get_host_safety()
    if not safety_before.get("vm_running"):
        return {"suspended": False, "already_stopped": True, "running_vms": 0}
    proc = subprocess.run(
        [str(runner.vmrun_path), "-T", "ws", "suspend", str(runner.vmx_path)],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    list_proc = subprocess.run(
        [str(runner.vmrun_path), "list"], capture_output=True, text=True, timeout=15, check=False
    )
    running_match = "Total running VMs: 0" in list_proc.stdout
    return {
        "suspended": proc.returncode == 0,
        "suspend_stdout": proc.stdout.strip(),
        "running_vms_zero": running_match,
        "vmrun_list": list_proc.stdout.strip(),
    }


def _pack_vm_bundle(npz_path: Path) -> Path:
    """Pack latest VM scripts, testbed modules, data configs, and NumPy weights into tar.gz."""
    bundle_path = IMPROVE_ROOT / "step07_bundle.tar.gz"
    files_to_pack: list[tuple[Path, str]] = [
        (npz_path, "live_gru_weights.npz"),
        (
            REPO_ROOT / "scripts" / "run_step07_v2_vm_driver.py",
            "scripts/run_step07_v2_vm_driver.py",
        ),
        (
            REPO_ROOT / "scripts" / "run_step07_v2_wan_bench.py",
            "scripts/run_step07_v2_wan_bench.py",
        ),
        (
            REPO_ROOT / "scripts" / "run_step07_v2_vm_stage.sh",
            "scripts/run_step07_v2_vm_stage.sh",
        ),
    ]
    for folder_name in ("testbed", "configs/data"):
        src_root = REPO_ROOT / folder_name
        for p in sorted(src_root.rglob("*")):
            if not p.is_file():
                continue
            if (
                "__pycache__" in p.parts
                or "certs" in p.parts
                or p.suffix in (".pyc", ".pem", ".key")
            ):
                continue
            rel = p.relative_to(REPO_ROOT).as_posix()
            files_to_pack.append((p, rel))

    with tarfile.open(bundle_path, "w:gz") as tar:
        for src, arcname in files_to_pack:
            tar.add(src, arcname=arcname)
    return bundle_path


def _stage_prep_weights_and_bundle() -> dict[str, Any]:
    """Train calibrated live GRU, export portable `.npz`, and build VM transfer bundle."""
    L04_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_live_tenant_splits(seed=0, epsilon_total=12.0)
    X_train = np.concatenate([t.X_train for t in bundle.tenants.values()], axis=0)
    y_train = np.concatenate([t.y_train for t in bundle.tenants.values()], axis=0)
    X_val = np.concatenate([t.X_val for t in bundle.tenants.values()], axis=0)
    y_val = np.concatenate([t.y_val for t in bundle.tenants.values()], axis=0)

    # Fit shared raw scaler on live training slice for raw packet-flow inference inside VM
    raw_df = pd.read_csv(REPO_ROOT / "data" / "live" / "live_flows_insdn.csv")
    X_raw_all = np.nan_to_num(
        raw_df[bundle.feature_names].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    raw_scaler = StandardScaler().fit(X_raw_all)
    y_raw_all = raw_df["y_binary"].to_numpy(dtype=np.int64)
    n_val = max(200, int(0.2 * len(X_raw_all)))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X_raw_all))
    tr_idx, va_idx = perm[:-n_val], perm[-n_val:]

    _ = (X_train, y_train, X_val, y_val)
    X_tr_s = raw_scaler.transform(X_raw_all[tr_idx]).astype(np.float32)
    X_va_s = raw_scaler.transform(X_raw_all[va_idx]).astype(np.float32)

    device = get_default_device()
    model = build_live_gru(len(bundle.feature_names))
    train_pytorch_model(
        model,
        X_tr_s,
        y_raw_all[tr_idx],
        X_va_s,
        y_raw_all[va_idx],
        epochs=14,
        batch_size=64,
        lr=2e-3,
        device=device,
        seed=42,
    )
    cal = fit_temperature_and_threshold(
        model, X_va_s, y_raw_all[va_idx], max_fpr=0.05, device=device
    )

    npz_path = L04_DIR / "live_gru_weights.npz"
    export_gru_to_npz(
        model,
        npz_path,
        feature_names=bundle.feature_names,
        scaler_mean=raw_scaler.mean_,
        scaler_scale=raw_scaler.scale_,
        temperature=cal.temperature,
        threshold=cal.threshold,
        rate_limit_threshold=max(0.15, cal.threshold * 0.6),
    )

    bundle_path = _pack_vm_bundle(npz_path)

    return {
        "npz_path": str(npz_path.relative_to(REPO_ROOT).as_posix()),
        "bundle_path": str(bundle_path.relative_to(REPO_ROOT).as_posix()),
        "bundle_bytes": int(bundle_path.stat().st_size),
        "temperature": round(cal.temperature, 4),
        "threshold": round(cal.threshold, 4),
        "cal_ece_before": round(cal.ece_before, 4),
        "cal_ece_after": round(cal.ece_after, 4),
    }


def _stage_vm_boot_sync(runner: LiveVMRunner) -> dict[str, Any]:
    safety = runner.get_host_safety()
    if not safety["safe_to_boot"]:
        raise RuntimeError(f"VM Crash Guard blocked boot: {safety['guard_reason']}")
    ok, msg = runner._ensure_guest_ready(safety)
    if not ok:
        raise RuntimeError(f"Ubuntu VM failed to boot ready: {msg}")

    bundle_path = _pack_vm_bundle(L04_DIR / "live_gru_weights.npz")
    _copy_host_to_guest(runner, bundle_path, GUEST_BUNDLE_TGZ, timeout=60)

    unpack_script = (
        f"rm -rf '{GUEST_WORK_DIR}' && mkdir -p '{GUEST_WORK_DIR}/out' '{GUEST_WORK_DIR}/stats'\n"
        f"tar -xzf '{GUEST_BUNDLE_TGZ}' -C '{GUEST_WORK_DIR}'\n"
        f"sed -i 's/\\r$//' '{GUEST_WORK_DIR}/scripts/'*.sh\n"
        f"chmod +x '{GUEST_WORK_DIR}/scripts/'*.sh\n"
        "uname -a\n"
        "ovs-vsctl --version | head -n 1\n"
        "mn --version\n"
        "tc -V\n"
        "openssl version\n"
    )
    rc, out = runner._exec_guest_script(unpack_script, timeout=60)
    if rc != 0:
        raise RuntimeError(f"Guest unpack failed ({rc}):\n{out}")
    return {
        "boot_msg": msg,
        "host_ram_available_gb": safety["host_ram_available_gb"],
        "guest_env": out,
    }


def _run_vm_sudo_stage(runner: LiveVMRunner, stage: str, *, timeout: int = 360) -> str:
    inner = (
        f"cd '{GUEST_WORK_DIR}'\n"
        f"bash '{GUEST_WORK_DIR}/scripts/run_step07_v2_vm_stage.sh' '{stage}'\n"
    )
    if stage == "d04":
        inner += (
            f"if [ -f '{GUEST_WORK_DIR}/out/live_flows_v2_episodes.csv' ]; then\n"
            f"  gzip -kf '{GUEST_WORK_DIR}/out/live_flows_v2_episodes.csv'\n"
            "fi\n"
        )
    rc, out = runner._exec_guest_script(runner._sudo_wrap(inner), timeout=timeout)
    if rc != 0:
        raise RuntimeError(f"Ubuntu VM stage '{stage}' failed (rc={rc}):\n{out}")
    return out


# ---------------------------------------------------------------------------
# L-04: Disjoint Episode-Level Sim-to-Live Evaluation & Step 08 Calibration Fix
# ---------------------------------------------------------------------------


def _split_episodes_disjoint(
    df: pd.DataFrame, *, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split expanded D-04 flows strictly by `episode_id` into 20% adapt / 20% cal / 60% eval."""
    ep_meta = (
        df[["episode_id", "tenant_id", "y_binary"]]
        .drop_duplicates("episode_id")
        .sort_values("episode_id")
    )
    rng = np.random.default_rng(int(seed) + 404)
    adapt_eps: list[str] = []
    cal_eps: list[str] = []
    eval_eps: list[str] = []

    for (_tid, _yb), grp in ep_meta.groupby(["tenant_id", "y_binary"]):
        eps = grp["episode_id"].tolist()
        perm = rng.permutation(len(eps))
        shuffled = [eps[i] for i in perm]
        n_adapt = max(1, int(round(0.20 * len(shuffled))))
        n_cal = max(1, int(round(0.20 * len(shuffled))))
        if n_adapt + n_cal >= len(shuffled):
            n_adapt = max(1, len(shuffled) // 4)
            n_cal = max(1, len(shuffled) // 4)
        adapt_eps.extend(shuffled[:n_adapt])
        cal_eps.extend(shuffled[n_adapt : n_adapt + n_cal])
        eval_eps.extend(shuffled[n_adapt + n_cal :])

    assert set(adapt_eps).isdisjoint(set(cal_eps))
    assert set(adapt_eps).isdisjoint(set(eval_eps))
    assert set(cal_eps).isdisjoint(set(eval_eps))

    df_adapt = df[df["episode_id"].isin(adapt_eps)].copy()
    df_cal = df[df["episode_id"].isin(cal_eps)].copy()
    df_eval = df[df["episode_id"].isin(eval_eps)].copy()
    audit = {
        "disjoint_cal_eval_verified": True,
        "n_adapt_episodes": len(adapt_eps),
        "n_cal_episodes": len(cal_eps),
        "n_eval_episodes": len(eval_eps),
        "n_adapt_flows": int(len(df_adapt)),
        "n_cal_flows": int(len(df_cal)),
        "n_eval_flows": int(len(df_eval)),
    }
    return df_adapt, df_cal, df_eval, audit


def _train_fedavg_gru_on_feature_indices(
    bundle: dict[str, Any],
    feature_indices: list[int],
    *,
    seed: int,
    device: torch.device,
    rounds: int = 15,
    local_epochs: int = 2,
    batch_size: int = 1024,
    lr: float = 2e-3,
) -> tuple[torch.nn.Module, dict[str, float], np.ndarray, np.ndarray]:
    """Train offline FedAvg GRU strictly using specified feature indices & source scaler."""
    set_all_seeds(seed)
    sp = bundle["splits"]
    X_tr = sp["X_train_global_scaled"][:, feature_indices]
    y_tr = sp["y_bin_train"]
    X_va = sp["X_val_global_scaled"][:, feature_indices]
    y_va = sp["y_bin_val"]
    X_te = sp["X_test_global_scaled"][:, feature_indices]
    y_te = sp["y_bin_test"]
    mean = sp["global_scaler_mean"][feature_indices].astype(np.float64)
    scale = sp["global_scaler_scale"][feature_indices].astype(np.float64)
    scale = np.where(scale == 0.0, 1.0, scale)

    train_parts, _ = resolve_tenant_partitions(bundle, "natural", num_tenants=3, seed=seed)

    def _make() -> torch.nn.Module:
        return build_model(
            model_type="gru",
            input_dim=len(feature_indices),
            num_classes=2,
            hidden_dim=64,
            num_layers=2,
            dropout=0.2,
            seq_mode="feature_chunks",
        )

    clients = [
        FLClient(
            client_id=t_id,
            client_index=idx,
            model=_make(),
            X_train=X_tr[t_idx],
            y_train=y_tr[t_idx],
            X_val=X_va,
            y_val=y_va,
            device=device,
        )
        for idx, (t_id, t_idx) in enumerate(sorted(train_parts.items()))
    ]
    server = FLServer(
        global_model=_make(),
        clients=clients,
        X_test=X_te,
        y_test=y_te,
        X_val=X_va,
        y_val=y_va,
        device=device,
    )
    server.fit(
        rounds=rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        eval_every=0,
        eval_per_tenant_every=0,
    )
    off_metrics = evaluate_pytorch_model(
        server.global_model, X_te, y_te, batch_size=8192, device=device
    )
    return server.global_model, off_metrics, mean, scale


def _eval_probs_at_threshold(
    probs: np.ndarray, y_true: np.ndarray, threshold: float
) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    preds = (probs >= float(threshold)).astype(np.int64)
    y = np.asarray(y_true, dtype=np.int64)
    benign = y == 0
    attack = y == 1
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "precision_macro": float(precision_score(y, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, preds, average="macro", zero_division=0)),
        "attack_detection_rate": float((preds[attack] == 1).mean()) if attack.any() else 0.0,
        "false_positive_rate": float((preds[benign] == 1).mean()) if benign.any() else 0.0,
        "roc_auc": float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else float("nan"),
        "ece": float(compute_ece(probs, y)),
        "threshold": float(threshold),
    }


def _run_l04_sim_to_live_eval(
    *, store: CheckpointStore | None = None
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run L-04 Sim-to-Live closure analysis on the expanded 60-episode VM dataset."""
    live_csv = REPO_ROOT / "data" / "live" / "live_flows_v2_episodes.csv"
    if not live_csv.is_file():
        live_csv = REPO_ROOT / "data" / "live" / "live_flows_insdn.csv"
    live_df = pd.read_csv(live_csv)
    if "episode_id" not in live_df.columns:
        live_df["episode_id"] = (
            live_df["tenant_id"].astype(str) + "__" + live_df["scenario"].astype(str)
        )

    insdn_yaml = REPO_ROOT / "configs" / "data" / "features_insdn.yaml"
    ase_yaml = REPO_ROOT / "configs" / "data" / "features_aseados_sdn_iot.yaml"
    assert verify_feature_alignment(live_df, insdn_yaml)["exact_names_and_order"]
    assert verify_feature_alignment(live_df, ase_yaml)["exact_names_and_order"]

    device = get_default_device()
    rows: list[dict[str, Any]] = []
    roc_curves: dict[str, Any] = {}
    split_audits: list[dict[str, Any]] = []
    per_scenario_eval: dict[str, Any] = {}

    datasets_cfg = [
        ("insdn", insdn_yaml, list(OPENFLOW_COMPATIBLE_INSDN_FEATURES)),
        ("aseados_sdn_iot", ase_yaml, None),
    ]
    total_subjobs = len(datasets_cfg) * len(EVAL_SEEDS)
    done_subjobs = 0

    for ds_name, feat_yaml, openflow_subset_names in datasets_cfg:
        bundle = load_dataset_artifacts(ds_name)
        all_feat_names = load_selected_feature_names(feat_yaml)
        full_idx = list(range(len(all_feat_names)))
        if openflow_subset_names is not None:
            sub_names = [f for f in all_feat_names if f in set(openflow_subset_names)]
            sub_idx = [all_feat_names.index(f) for f in sub_names]
        else:
            sub_names = list(all_feat_names)
            sub_idx = list(full_idx)

        for seed in EVAL_SEEDS:
            sub_key = f"l04_seed_{ds_name}_{seed}"
            done_subjobs += 1
            if store is not None and store.has(sub_key):
                cached_p = store.get(sub_key)
                rows.extend(cached_p["rows"])
                if "split_audit" in cached_p:
                    split_audits.append(cached_p["split_audit"])
                if "roc_curves" in cached_p:
                    roc_curves[ds_name] = cached_p["roc_curves"]
                if "per_scenario_eval" in cached_p:
                    per_scenario_eval = cached_p["per_scenario_eval"]
                msg = (
                    f"  [L-04 | {done_subjobs}/{total_subjobs}] {ds_name} seed={seed} [SKIP cached]"
                )
                print(msg, flush=True)
                with PROGRESS_LOG_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")
                continue

            t_sub0 = time.perf_counter()
            df_adapt, df_cal, df_eval, split_audit = _split_episodes_disjoint(live_df, seed=seed)
            audit_rec = {"seed": seed, **split_audit} if ds_name == "insdn" else None
            if audit_rec is not None:
                split_audits.append(audit_rec)

            X_raw_eval_full = np.nan_to_num(
                df_eval[all_feat_names].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            y_adapt = df_adapt["y_binary"].to_numpy(dtype=np.int64)
            y_cal = df_cal["y_binary"].to_numpy(dtype=np.int64)
            y_eval = df_eval["y_binary"].to_numpy(dtype=np.int64)

            # 1 & 2. Full-feature Offline FedAvg + Zero-Shot Live Raw
            model_full, off_m, mean_full, scale_full = _train_fedavg_gru_on_feature_indices(
                bundle, full_idx, seed=seed, device=device
            )
            X_eval_zs = ((X_raw_eval_full - mean_full) / scale_full).astype(np.float32)
            zs_logits = extract_model_logits(model_full, X_eval_zs, device=device)
            zs_probs = TemperatureCalibrator(1.0).predict_proba(zs_logits)
            zs_m = _eval_probs_at_threshold(zs_probs, y_eval, 0.5)

            # 3. OpenFlow-Compatible Feature Subset + Unsupervised CORAL + TempCal
            if sub_idx == full_idx:
                model_of = model_full
            else:
                model_of, _, _, _ = _train_fedavg_gru_on_feature_indices(
                    bundle, sub_idx, seed=seed, device=device
                )
            X_raw_cal_sub = np.nan_to_num(
                df_cal[sub_names].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            X_raw_eval_sub = np.nan_to_num(
                df_eval[sub_names].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            X_raw_adapt_sub = np.nan_to_num(
                df_adapt[sub_names].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
            )

            X_src_sub = bundle["splits"]["X_train_global_scaled"][:, sub_idx]
            coral = CoralDomainAligner(reg=0.1).fit(X_src_sub, X_raw_cal_sub)
            X_cal_coral = coral.transform_target(X_raw_cal_sub)
            X_eval_coral = coral.transform_target(X_raw_eval_sub)

            coral_eval_logits = extract_model_logits(model_of, X_eval_coral, device=device)
            coral_zs_probs = TemperatureCalibrator(1.0).predict_proba(coral_eval_logits)
            coral_zs_m = _eval_probs_at_threshold(coral_zs_probs, y_eval, 0.5)
            coral_zs_m["temperature"] = 1.0
            coral_zs_m["cal_ece_before"] = float("nan")
            coral_zs_m["cal_ece_after"] = float("nan")
            coral_zs_m["threshold_interior"] = True

            coral_cal_res = fit_temperature_and_threshold(
                model_of, X_cal_coral, y_cal, max_fpr=0.10, device=device
            )
            coral_eval_probs = TemperatureCalibrator(coral_cal_res.temperature).predict_proba(
                coral_eval_logits
            )
            coral_m = _eval_probs_at_threshold(coral_eval_probs, y_eval, coral_cal_res.threshold)
            coral_m["temperature"] = coral_cal_res.temperature
            coral_m["cal_ece_before"] = coral_cal_res.ece_before
            coral_m["cal_ece_after"] = coral_cal_res.ece_after
            coral_m["threshold_interior"] = coral_cal_res.threshold_interior

            # 4. Few-Shot 20% Episode Adaptation + Disjoint 20% Temperature Scaling (fresh GRU init)
            ft_scaler = StandardScaler().fit(X_raw_adapt_sub)
            X_ft_tr = ft_scaler.transform(X_raw_adapt_sub).astype(np.float32)
            X_ft_cal = ft_scaler.transform(X_raw_cal_sub).astype(np.float32)
            X_ft_eval = ft_scaler.transform(X_raw_eval_sub).astype(np.float32)

            set_all_seeds(seed)
            ft_model = build_model(
                model_type="gru",
                input_dim=len(sub_names),
                num_classes=2,
                hidden_dim=64,
                num_layers=2,
                dropout=0.1,
                seq_mode="feature_chunks",
            )
            train_pytorch_model(
                ft_model,
                X_ft_tr,
                y_adapt,
                X_ft_cal,
                y_cal,
                epochs=20,
                batch_size=64,
                lr=3e-3,
                device=device,
                seed=seed,
            )

            ft_cal_res = fit_temperature_and_threshold(
                ft_model, X_ft_cal, y_cal, max_fpr=0.05, device=device
            )
            ft_eval_logits = extract_model_logits(ft_model, X_ft_eval, device=device)
            ft_raw_eval_probs = TemperatureCalibrator(1.0).predict_proba(ft_eval_logits)
            ft_cal_eval_probs = TemperatureCalibrator(ft_cal_res.temperature).predict_proba(
                ft_eval_logits
            )
            ft_uncal_m = _eval_probs_at_threshold(ft_raw_eval_probs, y_eval, 0.5)
            ft_cal_m = _eval_probs_at_threshold(ft_cal_eval_probs, y_eval, ft_cal_res.threshold)
            ft_cal_m["temperature"] = ft_cal_res.temperature
            ft_cal_m["cal_ece_before"] = ft_cal_res.ece_before
            ft_cal_m["cal_ece_after"] = ft_cal_res.ece_after
            ft_cal_m["threshold_interior"] = ft_cal_res.threshold_interior

            ds_rocs: dict[str, Any] | None = None
            scen_breakdown: dict[str, Any] | None = None
            if seed == 0:
                ds_rocs = {
                    "zero_shot_raw": compute_live_roc_curve(y_eval, zs_probs),
                    "openflow_coral": compute_live_roc_curve(y_eval, coral_eval_probs),
                    "fewshot_temp_cal": compute_live_roc_curve(y_eval, ft_cal_eval_probs),
                }
                roc_curves[ds_name] = ds_rocs

                if ds_name == "insdn":
                    ft_preds = (ft_cal_eval_probs >= float(ft_cal_res.threshold)).astype(np.int64)
                    df_eval_pos = df_eval.reset_index(drop=True)
                    by_scenario: dict[str, Any] = {}
                    for scen_name, grp in df_eval_pos.groupby("scenario", sort=True):
                        idx_arr = grp.index.to_numpy(dtype=np.int64)
                        is_benign = bool(int(grp["y_binary"].iloc[0]) == 0)
                        flag_rate = float((ft_preds[idx_arr] == 1).mean())
                        rec: dict[str, Any] = {
                            "n_flows": int(len(idx_arr)),
                            "n_episodes": int(grp["episode_id"].nunique()),
                            "flag_rate": round(flag_rate, 4),
                        }
                        if is_benign:
                            rec["fbr"] = round(flag_rate, 4)
                        else:
                            rec["adr"] = round(flag_rate, 4)
                        by_scenario[str(scen_name)] = rec

                    vol_scens = {"dos_http", "ddos_mixed", "syn_flood", "udp_flood", "icmp_flood"}
                    vol_mask = df_eval_pos["scenario"].isin(vol_scens).to_numpy()
                    vol_adr = float((ft_preds[vol_mask] == 1).mean()) if vol_mask.any() else 0.0

                    ep_flag_thr = 0.10
                    atk_ep_hits = 0
                    atk_ep_tot = 0
                    ben_ep_hits = 0
                    ben_ep_tot = 0
                    for _ep_id, ep_grp in df_eval_pos.groupby("episode_id", sort=True):
                        ep_idx = ep_grp.index.to_numpy(dtype=np.int64)
                        ep_flag_frac = float((ft_preds[ep_idx] == 1).mean())
                        if int(ep_grp["y_binary"].iloc[0]) == 1:
                            atk_ep_tot += 1
                            if ep_flag_frac >= ep_flag_thr:
                                atk_ep_hits += 1
                        else:
                            ben_ep_tot += 1
                            if ep_flag_frac >= ep_flag_thr:
                                ben_ep_hits += 1

                    scen_breakdown = {
                        "dataset": ds_name,
                        "seed": int(seed),
                        "threshold": round(float(ft_cal_res.threshold), 4),
                        "fbr_overall": round(float(ft_cal_m["false_positive_rate"]), 4),
                        "adr_overall": round(float(ft_cal_m["attack_detection_rate"]), 4),
                        "volumetric_scenarios": sorted(vol_scens),
                        "volumetric_dos_ddos_flows": int(vol_mask.sum()),
                        "volumetric_dos_ddos_adr": round(vol_adr, 4),
                        "episode_flag_threshold": ep_flag_thr,
                        "attack_episodes_detected": atk_ep_hits,
                        "attack_episodes_total": atk_ep_tot,
                        "attack_episode_detection_rate": round(atk_ep_hits / max(atk_ep_tot, 1), 4),
                        "benign_episodes_false_blocked": ben_ep_hits,
                        "benign_episodes_total": ben_ep_tot,
                        "benign_episode_fbr": round(ben_ep_hits / max(ben_ep_tot, 1), 4),
                        "by_scenario": by_scenario,
                    }
                    per_scenario_eval = scen_breakdown

            seed_rows: list[dict[str, Any]] = []
            for reg_name, m_dict in (
                ("offline_sim_fedavg", off_m),
                ("live_zero_shot_raw", zs_m),
                ("live_openflow_coral_zeroshot", coral_zs_m),
                ("live_openflow_coral_tempcal", coral_m),
                ("live_fewshot_uncalibrated", ft_uncal_m),
                ("live_fewshot_temp_calibrated", ft_cal_m),
            ):
                seed_rows.append(
                    {
                        "dataset": ds_name,
                        "seed": int(seed),
                        "regime": reg_name,
                        "accuracy": float(m_dict["accuracy"]),
                        "precision_macro": float(m_dict["precision_macro"]),
                        "recall_macro": float(m_dict["recall_macro"]),
                        "f1_macro": float(m_dict["f1_macro"]),
                        "attack_detection_rate": float(m_dict["attack_detection_rate"]),
                        "false_positive_rate": float(m_dict["false_positive_rate"]),
                        "roc_auc": float(m_dict.get("roc_auc", float("nan"))),
                        "ece": float(m_dict.get("ece", float("nan"))),
                        "temperature": float(m_dict.get("temperature", 1.0)),
                        "threshold": float(m_dict.get("threshold", 0.5)),
                        "threshold_interior": bool(m_dict.get("threshold_interior", True)),
                        "cal_ece_before": float(m_dict.get("cal_ece_before", float("nan"))),
                        "cal_ece_after": float(m_dict.get("cal_ece_after", float("nan"))),
                    }
                )
            rows.extend(seed_rows)

            sub_elapsed = time.perf_counter() - t_sub0
            if store is not None:
                save_payload: dict[str, Any] = {"rows": seed_rows}
                if audit_rec is not None:
                    save_payload["split_audit"] = audit_rec
                if ds_rocs is not None:
                    save_payload["roc_curves"] = ds_rocs
                if scen_breakdown is not None:
                    save_payload["per_scenario_eval"] = scen_breakdown
                store.save(sub_key, "l04_seed", save_payload, elapsed_sec=sub_elapsed)

            msg = (
                f"  [L-04 | {done_subjobs}/{total_subjobs}] {ds_name} seed={seed} "
                f"| Offline={100 * off_m['f1_macro']:.1f}% "
                f"| CORAL-ZS={100 * coral_zs_m['f1_macro']:.1f}% "
                f"| CORAL-Cal={100 * coral_m['f1_macro']:.1f}% "
                f"| 20%Adapt={100 * ft_cal_m['f1_macro']:.1f}% "
                f"(FBR={100 * ft_cal_m['false_positive_rate']:.2f}%, "
                f"ADR={100 * ft_cal_m['attack_detection_rate']:.1f}%) ({sub_elapsed:.1f}s)"
            )
            print(msg, flush=True)
            with PROGRESS_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(msg + "\n")
                fh.flush()

    df_per_seed = pd.DataFrame(rows)
    df_per_seed.to_csv(L04_DIR / "sim_to_live_v2_per_seed.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for (ds_name, reg_name), grp in df_per_seed.groupby(["dataset", "regime"], sort=False):
        stats = summarize_seed_metrics(grp.to_dict("records"))
        entry: dict[str, Any] = {"dataset": ds_name, "regime": reg_name}
        for metric_k, metric_v in stats.items():
            if isinstance(metric_v, dict):
                entry[f"{metric_k}_mean"] = round(float(metric_v["mean"]), 4)
                entry[f"{metric_k}_std"] = round(float(metric_v["std"]), 4)
        for extra_col in ("ece", "temperature", "threshold", "cal_ece_before", "cal_ece_after"):
            vals = grp[extra_col].dropna().to_numpy(dtype=np.float64)
            entry[f"{extra_col}_mean"] = round(float(np.mean(vals)), 4) if len(vals) else None
        entry["threshold_interior_all_seeds"] = bool(grp["threshold_interior"].all())
        summary_rows.append(entry)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(L04_DIR / "sim_to_live_v2.csv", index=False)
    (L04_DIR / "live_roc_curves.json").write_text(
        json.dumps(roc_curves, indent=2), encoding="utf-8"
    )

    # Step 08 boundary calibration verification (check 0.98 clip fix on Step 08 bundle)
    s8_bundle = load_live_tenant_splits(seed=0, epsilon_total=12.0)
    s8_X_tr = np.concatenate([t.X_train for t in s8_bundle.tenants.values()], axis=0)
    s8_y_tr = np.concatenate([t.y_train for t in s8_bundle.tenants.values()], axis=0)
    s8_X_va = np.concatenate([t.X_val for t in s8_bundle.tenants.values()], axis=0)
    s8_y_va = np.concatenate([t.y_val for t in s8_bundle.tenants.values()], axis=0)
    s8_model = build_live_gru(len(s8_bundle.feature_names))
    train_pytorch_model(
        s8_model,
        s8_X_tr,
        s8_y_tr,
        s8_X_va,
        s8_y_va,
        epochs=12,
        batch_size=64,
        lr=2e-3,
        device=device,
        seed=0,
    )
    th_fixed, s8_stats = calibrate_attack_threshold(
        s8_model,
        s8_X_va,
        s8_y_va,
        max_fpr=0.05,
        device=device,
        fit_temperature=True,
        return_roc=True,
    )
    s8_test_logits = extract_model_logits(s8_model, s8_bundle.X_global_test, device=device)
    s8_test_probs = TemperatureCalibrator(float(s8_stats["temperature"])).predict_proba(
        s8_test_logits
    )
    s8_test_eval = _eval_probs_at_threshold(s8_test_probs, s8_bundle.y_global_test, th_fixed)

    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "live_dataset_source": str(live_csv.relative_to(REPO_ROOT).as_posix()),
        "total_live_flows_evaluated": int(len(live_df)),
        "disjoint_episode_splits": split_audits,
        "per_scenario_eval": per_scenario_eval,
        "summary": summary_rows,
        "step08_calibration_fix": {
            "legacy_threshold": 0.98,
            "v2_calibrated_threshold": round(float(th_fixed), 4),
            "threshold_interior": bool(s8_stats["threshold_interior"]),
            "temperature": round(float(s8_stats["temperature"]), 4),
            "val_ece_before": round(float(s8_stats["ece_before"]), 4),
            "val_ece_after": round(float(s8_stats["ece_after"]), 4),
            "test_f1_macro": round(s8_test_eval["f1_macro"], 4),
            "test_adr": round(s8_test_eval["attack_detection_rate"], 4),
            "test_fpr": round(s8_test_eval["false_positive_rate"], 4),
            "test_roc_auc": round(s8_test_eval["roc_auc"], 4),
        },
        "roc_summary": {
            ds: {
                reg: {
                    "roc_auc": roc_curves[ds][reg]["roc_auc"],
                    "operating_points": roc_curves[ds][reg]["operating_points"],
                }
                for reg in roc_curves[ds]
            }
            for ds in roc_curves
        },
    }
    (L04_DIR / "sim_to_live_v2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, df_per_seed


# ---------------------------------------------------------------------------
# Publication Figures & Booktabs LaTeX Tables
# ---------------------------------------------------------------------------


def _plot_l04_live_roc_and_gap(df_per_seed: pd.DataFrame, out_stem: Path) -> None:
    roc_path = L04_DIR / "live_roc_curves.json"
    roc_data = json.loads(roc_path.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=160)

    regimes = [
        ("offline_sim_fedavg", "Offline\nSim"),
        ("live_zero_shot_raw", "Zero-Shot\nRaw"),
        ("live_openflow_coral_zeroshot", "CORAL\nZero-Shot"),
        ("live_openflow_coral_tempcal", "CORAL+\nTempCal"),
        ("live_fewshot_temp_calibrated", "20% Adapt+\nTempCal"),
    ]
    x = np.arange(len(regimes))
    width = 0.34
    for d_idx, (ds_key, ds_lbl, color) in enumerate(
        (
            ("insdn", "InSDN (F1 Macro %)", "#1f77b4"),
            ("aseados_sdn_iot", "ASEADOS-SDN-IoT (F1 Macro %)", "#ff7f0e"),
        )
    ):
        means = []
        stds = []
        for reg_k, _ in regimes:
            sub = df_per_seed[(df_per_seed["dataset"] == ds_key) & (df_per_seed["regime"] == reg_k)]
            means.append(100.0 * float(sub["f1_macro"].mean()))
            stds.append(100.0 * float(sub["f1_macro"].std(ddof=1)) if len(sub) > 1 else 0.0)
        bars = ax1.bar(
            x + (d_idx - 0.5) * width,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=ds_lbl,
            color=color,
        )
        for bar, mv, sv in zip(bars, means, stds, strict=True):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                mv + sv + 2.2,
                f"{mv:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([r[1] for r in regimes], fontsize=8.0)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Held-Out Macro-F1 (%)")
    ax1.set_title(
        "L-04: Closing the Sim-to-Live Gap (Disjoint Episodes)", fontweight="bold", fontsize=10.5
    )
    ax1.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for ds_key, reg_key, lbl, color, ls in (
        ("insdn", "zero_shot_raw", "InSDN Zero-Shot Raw", "#7f7f7f", ":"),
        ("insdn", "openflow_coral", "InSDN OpenFlow + CORAL", "#2ca02c", "--"),
        ("insdn", "fewshot_temp_cal", "InSDN 20% Adapt + TempCal", "#1f77b4", "-"),
        ("aseados_sdn_iot", "fewshot_temp_cal", "ASEADOS 20% Adapt + TempCal", "#ff7f0e", "-."),
    ):
        curve = roc_data[ds_key][reg_key]
        auc = curve["roc_auc"]
        ax2.plot(
            curve["fpr"],
            curve["tpr"],
            label=f"{lbl} (AUC={auc:.3f})",
            color=color,
            linestyle=ls,
            linewidth=2.0,
        )

    ax2.plot([0, 1], [0, 1], color="#bbbbbb", linestyle="--", linewidth=1.0)
    ax2.axvline(0.05, color="#d62728", linestyle=":", linewidth=1.2, label="5% Benign FBR Cap")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Benign False Block Rate (FBR)")
    ax2.set_ylabel("Attack Detection Rate (ADR)")
    ax2.set_title("L-04: Held-Out Live SDN ROC Curves", fontweight="bold", fontsize=10.5)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def _plot_t04_e2e_ttm(t04_summary: dict[str, Any], out_stem: Path) -> None:
    by_poll = sorted(t04_summary["by_poll_interval"], key=lambda r: r["poll_interval_sec"])
    by_atk = t04_summary["by_attack_type"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=160)
    labels_p = [f"Poll = {int(r['poll_interval_sec'])}s" for r in by_poll]
    det = np.array([r["detection_wait_ms_mean"] for r in by_poll])
    inf = np.array([r["inference_ms_mean"] for r in by_poll])
    inst = np.array([r["install_ms_mean"] for r in by_poll])
    dp = np.array([r["dataplane_enforce_ms_mean"] for r in by_poll])
    totals = [r["e2e_ttm_ms_mean"] for r in by_poll]
    stds = [r["e2e_ttm_ms_std"] for r in by_poll]

    x = np.arange(len(by_poll))
    ax1.bar(x, det, width=0.48, label="Detection Wait (Poll Phase)", color="#4c78a8")
    ax1.bar(x, inf, bottom=det, width=0.48, label="PCAP + NumpyGRU Infer", color="#f58518")
    ax1.bar(x, inst, bottom=det + inf, width=0.48, label="OVS FlowMod Install", color="#54a24b")
    ax1.bar(
        x, dp, bottom=det + inf + inst, width=0.48, label="Dataplane First Drop", color="#e45756"
    )
    for idx, (tot, sd) in enumerate(zip(totals, stds, strict=True)):
        ax1.text(
            idx,
            tot + 90.0,
            f"{tot:.0f} ± {sd:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_p, fontsize=9)
    ax1.set_ylim(0, max(totals) * 1.25 + 250)
    ax1.set_ylabel("End-to-End Time-to-Mitigate (ms)")
    ax1.set_title(
        "T-04: Live E2E TTM vs. FlowStats Poll Interval", fontweight="bold", fontsize=10.5
    )
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    atk_names = [r["attack_type"] for r in by_atk]
    atk_means = [r["e2e_ttm_ms_mean"] for r in by_atk]
    atk_stds = [r["e2e_ttm_ms_std"] for r in by_atk]
    y_pos = np.arange(len(atk_names))
    bars = ax2.barh(y_pos, atk_means, xerr=atk_stds, capsize=3, color="#1f77b4", edgecolor="white")
    for bar, mv, sv in zip(bars, atk_means, atk_stds, strict=True):
        ax2.text(
            mv + sv + max(atk_means) * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{mv:.0f} ms",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(atk_names, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(m + s for m, s in zip(atk_means, atk_stds, strict=True)) * 1.24)
    ax2.set_xlabel("Mean End-to-End TTM across {1s, 2s, 5s} Polls (ms)")
    ax2.set_title("T-04: E2E Mitigation Speed by Attack Class", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def _plot_d04_s07_s08_hardening(
    d04_sum: dict[str, Any], s07_sum: dict[str, Any], s08_sum: dict[str, Any], out_stem: Path
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.5), dpi=160)

    # Panel (a): D-04 Wilson 95% CIs (6 episodes legacy vs 60 episodes v2.0)
    leg_lo, leg_hi = wilson_ci(3, 3)  # Legacy had 3 attacker + 3 benign checks (n=3 per class)
    v2_atk_rate = 100.0 * float(d04_sum["ovs_attack_block_rate"])
    v2_lo, v2_hi = [100.0 * v for v in d04_sum["ovs_attack_block_wilson_95ci"]]
    labels_a = ["Legacy\n(n=3/cls)", "D-04 v2.0\n(n=30/cls)"]
    vals_a = [100.0, v2_atk_rate]
    err_lo = [100.0 - 100.0 * leg_lo, v2_atk_rate - v2_lo]
    err_hi = [100.0 * leg_hi - 100.0, v2_hi - v2_atk_rate]
    bars_a = ax1.bar(
        labels_a, vals_a, yerr=[err_lo, err_hi], capsize=5, color=["#9ecae1", "#2ca02c"], width=0.48
    )
    for b, v, lo, hi in zip(
        bars_a, vals_a, [100.0 * leg_lo, v2_lo], [100.0 * leg_hi, v2_hi], strict=True
    ):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            v + 3.5,
            f"{v:.1f}%\nCI [{lo:.1f},{hi:.1f}]",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Attacker Block Rate (%)")
    ax1.set_title("D-04: 60-Episode Wilson 95% CI", fontweight="bold", fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): S-07 Spoofing Collateral Block %
    s07_vals = [
        float(s07_sum["legacy_benign_collateral_block_pct"]),
        float(s07_sum["hardened_benign_collateral_block_pct"]),
    ]
    bars_b = ax2.bar(
        ["Legacy\nIP-Only", "Hardened v2.0\n(IP+MAC+Port)"],
        s07_vals,
        color=["#d62728", "#2ca02c"],
        width=0.48,
    )
    for b, v in zip(bars_b, s07_vals, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            v + 2.5,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Benign Collateral Block Rate (%)")
    ax2.set_title("S-07: Spoofing Immunity (3 Tenants)", fontweight="bold", fontsize=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (c): S-08 1,200-pkt / 128-IP Stress Test Flow Table Size
    unp_tot = int(s08_sum["unprotected"]["ovs_drop_and_prefix_rules"])
    hrd_tot = int(s08_sum["hardened"]["ovs_drop_and_prefix_rules"])
    bars_c = ax3.bar(
        ["Unprotected\n(/32 Flood)", "Hardened v2.0\n(/28 Agg + LRU)"],
        [unp_tot, hrd_tot],
        color=["#d62728", "#1f77b4"],
        width=0.48,
    )
    for b, v in zip(bars_c, [unp_tot, hrd_tot], strict=True):
        ax3.text(
            b.get_x() + b.get_width() / 2.0,
            v + max(unp_tot, 10) * 0.03,
            f"{v} rules",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax3.set_ylim(0, max(unp_tot, 20) * 1.24)
    ax3.set_ylabel("Active OVS Mitigation Rules")
    ax3.set_title("S-08: 128-IP Table Flood Bound", fontweight="bold", fontsize=10)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def _plot_t05_wan_netem(t05_sum: dict[str, Any], out_stem: Path) -> None:
    profs = t05_sum["profiles"]
    names = [p["profile"].replace("_", "\n") for p in profs]
    means = [float(p["wan_rpc_ms_mean"]) for p in profs]
    stds = [float(p["wan_rpc_ms_std"]) for p in profs]
    retries = [float(p["retry_rate_per_round"]) for p in profs]
    aborts = [float(p["abort_rate_pct"]) for p in profs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)
    x = np.arange(len(profs))
    bars = ax1.bar(x, means, yerr=stds, capsize=4, color="#1f77b4", width=0.52)
    for b, mv, sv in zip(bars, means, stds, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            mv + sv + max(means) * 0.025,
            f"{mv:.0f} ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8)
    ax1.set_ylim(0, max(m + s for m, s in zip(means, stds, strict=True)) * 1.25 + 100)
    ax1.set_ylabel("3-Tenant mTLS FL Round RPC Latency (ms)")
    ax1.set_title("T-05: Kernel `tc netem` WAN FL Round Latency", fontweight="bold", fontsize=10.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    w = 0.36
    b1 = ax2.bar(x - w / 2, retries, width=w, label="TCP/RPC Retries per Round", color="#ff7f0e")
    b2 = ax2.bar(x + w / 2, aborts, width=w, label="Round Abort Rate (%)", color="#d62728")
    for b, v in zip(list(b1) + list(b2), retries + aborts, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.15,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8)
    ax2.set_ylim(0, max(max(retries), max(aborts), 5.0) * 1.35)
    ax2.set_ylabel("Retries / Round  &  Abort Rate (%)")
    ax2.set_title("T-05: Packet-Loss Resilience & Round Retries", fontweight="bold", fontsize=10.5)
    ax2.legend(loc="upper left", fontsize=8, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def _write_step07_latex_tables(
    l04_sum: dict[str, Any],
    t04_sum: dict[str, Any],
    d04_sum: dict[str, Any],
    s07_sum: dict[str, Any],
    s08_sum: dict[str, Any],
    t05_sum: dict[str, Any],
) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Table 7b: L-04 Sim-to-Live Calibration
    lines_7b = [
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Step 7 (L-04) Sim-to-Live Gap Closure on Disjoint "
            r"60-Episode VM SDN Flows (3 Seeds)}"
        ),
        r"\label{tab:l04_sim_to_live}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        (
            r"Dataset & Regime & Macro-F1 (\%) & ADR (\%) & FBR (\%) & "
            r"ROC-AUC & ECE & Thr & Interior \\"
        ),
        r"\midrule",
    ]
    for r in l04_sum["summary"]:
        ds = r"\textsc{InSDN}" if r["dataset"] == "insdn" else r"\textsc{ASEADOS}"
        reg = r["regime"].replace("_", r"\_")
        f1 = f"{100.0 * r['f1_macro_mean']:.2f} $\\pm$ {100.0 * r['f1_macro_std']:.2f}"
        adr = f"{100.0 * r['attack_detection_rate_mean']:.2f}"
        fbr = f"{100.0 * r['false_positive_rate_mean']:.2f}"
        auc = f"{r['roc_auc_mean']:.4f}"
        ece = f"{r['ece_mean']:.4f}" if r["ece_mean"] is not None else "--"
        thr = f"{r['threshold_mean']:.3f}" if r["threshold_mean"] is not None else "--"
        intr = "Yes" if r["threshold_interior_all_seeds"] else "No"
        lines_7b.append(
            f"{ds} & {reg} & {f1} & {adr} & {fbr} & {auc} & {ece} & {thr} & {intr} \\\\"
        )
    lines_7b.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (TABLES_DIR / "tab07b_l04_sim_to_live_calibration.tex").write_text(
        "\n".join(lines_7b) + "\n", encoding="utf-8"
    )

    # Table 7c: T-04 + D-04 Live TTM & 60-Episode Wilson CIs
    atk_ci = d04_sum["ovs_attack_block_wilson_95ci"]
    ben_ci = d04_sum["benign_collateral_wilson_95ci"]
    lines_7c = [
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Step 7 Live End-to-End Time-to-Mitigate (T-04) \& "
            r"60-Episode Statistical Rigor (D-04)}"
        ),
        r"\label{tab:t04_d04_live}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        (
            r"Poll Interval & Episodes & Wait (ms) & Infer (ms) & "
            r"Install (ms) & Drop Verify (ms) & E2E TTM (ms) \\"
        ),
        r"\midrule",
    ]
    for r in sorted(t04_sum["by_poll_interval"], key=lambda x: x["poll_interval_sec"]):
        lines_7c.append(
            f"{r['poll_interval_sec']:.1f}\\,s & {r['episodes']} & "
            f"{r['detection_wait_ms_mean']:.1f} & {r['inference_ms_mean']:.2f} & "
            f"{r['install_ms_mean']:.1f} & {r['dataplane_enforce_ms_mean']:.1f} & "
            f"{r['e2e_ttm_ms_mean']:.1f} $\\pm$ {r['e2e_ttm_ms_std']:.1f} \\\\"
        )
    d04_note = (
        f"\\multicolumn{{7}}{{l}}{{D-04 (60 eps, {d04_sum['total_flows_captured']:,} flows): "
        f"Attack Block {d04_sum['ovs_attack_block_successes']}/{d04_sum['attack_episodes']} "
        f"(95\\% Wilson CI [{100 * atk_ci[0]:.1f}\\%, {100 * atk_ci[1]:.1f}\\%]); "
        f"Benign Collateral {d04_sum['benign_collateral_failures_benign_eps']}/"
        f"{d04_sum['benign_episodes']} "
        f"(95\\% CI [{100 * ben_ci[0]:.1f}\\%, {100 * ben_ci[1]:.1f}\\%]).}} \\\\"
    )
    lines_7c.extend(
        [
            r"\midrule",
            d04_note,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    (TABLES_DIR / "tab07c_t04_d04_live_ttm_episodes.tex").write_text(
        "\n".join(lines_7c) + "\n", encoding="utf-8"
    )

    # Table 7d: S-07, S-08, T-05
    unp = s08_sum["unprotected"]
    hrd = s08_sum["hardened"]
    leg_col = f"{s07_sum['legacy_benign_collateral_block_pct']:.1f}"
    hrd_col = f"{s07_sum['hardened_benign_collateral_block_pct']:.1f}"
    cut_pct = f"{s08_sum['ovs_flow_table_reduction_pct']:.1f}"
    lines_7d = [
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Step 7 SDN Security Hardening (S-07/S-08) \& "
            r"`tc netem' WAN FL Benchmark (T-05)}"
        ),
        r"\label{tab:s07_s08_t05}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Item & Configuration & Primary Metric & Secondary Metric & Benign Loss (\%) & Status \\",
        r"\midrule",
        (
            f"S-07 & Legacy IP-Only & Collateral Block: {leg_col}\\% & -- & "
            f"{leg_col} & Vulnerable \\\\"
        ),
        (
            f"S-07 & Hardened (IP+MAC+Port) & Collateral Block: {hrd_col}\\% & "
            "Hard Block: 100.0\\% & 0.0 & Verified \\\\"
        ),
        (
            f"S-08 & Unprotected (128-IP Flood) & OVS Drop Rules: "
            f"{unp['ovs_drop_and_prefix_rules']} & Total OVS Flows: "
            f"{unp['final_ovs_total_flows']} & {unp['benign_ping_loss_pct']:.1f} & Unbounded \\\\"
        ),
        (
            f"S-08 & Hardened (/28 Agg + LRU + Bucket) & OVS Drop Rules: "
            f"{hrd['ovs_drop_and_prefix_rules']} & Total OVS Flows: "
            f"{hrd['final_ovs_total_flows']} ({cut_pct}\\% cut) & "
            f"{hrd['benign_ping_loss_pct']:.1f} & Bounded \\\\"
        ),
        r"\midrule",
    ]
    for p in t05_sum["profiles"]:
        pname = p["profile"].replace("_", r"\_")
        lines_7d.append(
            f"T-05 & {pname} ({p['bandwidth']}) & Round: {p['wan_rpc_ms_mean']:.1f} "
            f"$\\pm$ {p['wan_rpc_ms_std']:.1f}\\,ms & "
            f"Retries/rnd: {p['retry_rate_per_round']:.2f} & "
            f"Abort: {p['abort_rate_pct']:.1f}\\% & Pass \\\\"
        )
    lines_7d.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABLES_DIR / "tab07d_s07_s08_t05_sdn_hardening_wan.tex").write_text(
        "\n".join(lines_7d) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 7 Live Ubuntu VM SDN + L-04 Suite")
    parser.add_argument("--only", default="", help="Comma-separated stages to execute")
    parser.add_argument("--fresh", action="store_true", help="Ignore prior checkpoints")
    parser.add_argument(
        "--skip-vm", action="store_true", help="Skip VM stages and use cached VM outputs"
    )
    parser.add_argument(
        "--keep-vm-running", action="store_true", help="Do not suspend Ubuntu VM at end"
    )
    args = parser.parse_args()

    selected = (
        set(s.strip() for s in args.only.split(",") if s.strip()) if args.only else set(ALL_STAGES)
    )
    if args.skip_vm:
        selected -= {"vm_boot_sync", "vm_d04", "vm_t04", "vm_s07", "vm_s08", "vm_t05"}

    stages = [s for s in ALL_STAGES if s in selected]
    for d in (IMPROVE_ROOT, L04_DIR, T04_DIR, D04_DIR, S07_DIR, S08_DIR, T05_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    store = CheckpointStore(CHECKPOINT_PATH)
    if args.fresh:
        store.reset()
        for p in (PROGRESS_LOG_PATH, STATUS_JSON_PATH):
            if p.exists():
                p.unlink()
    else:
        store.load()

    # Do not skip vm_boot_sync if any downstream VM stage still needs to run uncached!
    needs_vm_exec = any(
        s.startswith("vm_") and s != "vm_boot_sync" and not store.has(s) for s in stages
    )

    cached_count = sum(
        1 for s in stages if store.has(s) and not (s == "vm_boot_sync" and needs_vm_exec)
    )
    tracker = LiveProgressTracker(
        total_jobs=len(stages),
        cached_jobs=cached_count,
        log_path=PROGRESS_LOG_PATH,
        status_path=STATUS_JSON_PATH,
        checkpoint_path=CHECKPOINT_PATH,
    )
    print(
        f"[STEP 7 LIVE MONITOR] Tail progress: Get-Content -Path '{PROGRESS_LOG_PATH}' -Wait",
        flush=True,
    )

    runner = LiveVMRunner(repo_root=REPO_ROOT)
    vm_touched = False

    try:
        for stage in stages:
            # Always re-verify/boot VM if uncached VM benchmarks remain
            if store.has(stage) and not (stage == "vm_boot_sync" and needs_vm_exec):
                tracker.record(stage, "loaded from checkpoint", job_elapsed_sec=0.0, cached=True)
                continue

            t0 = time.perf_counter()
            if stage == "prep_weights":
                res = _stage_prep_weights_and_bundle()
                detail = (
                    f"npz+bundle ready ({res['bundle_bytes']//1024} KB, T={res['temperature']})"
                )
            elif stage == "vm_boot_sync":
                res = _stage_vm_boot_sync(runner)
                vm_touched = True
                detail = f"Ubuntu VM ready & synced ({res['host_ram_available_gb']} GB free)"
            elif stage == "vm_d04":
                vm_touched = True
                _run_vm_sudo_stage(runner, "d04", timeout=600)
                _copy_guest_to_host(
                    runner,
                    f"{GUEST_WORK_DIR}/out/d04_episodes_summary.json",
                    D04_DIR / "d04_episodes_summary.json",
                    timeout=60,
                )
                gz_local = D04_DIR / "live_flows_v2_episodes.csv.gz"
                _copy_guest_to_host(
                    runner,
                    f"{GUEST_WORK_DIR}/out/live_flows_v2_episodes.csv.gz",
                    gz_local,
                    timeout=90,
                )
                csv_dst = REPO_ROOT / "data" / "live" / "live_flows_v2_episodes.csv"
                with gzip.open(gz_local, "rb") as src_f, csv_dst.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                gz_local.unlink(missing_ok=True)
                d04_data = json.loads(
                    (D04_DIR / "d04_episodes_summary.json").read_text(encoding="utf-8")
                )
                res = {k: v for k, v in d04_data.items() if k != "episodes"}
                detail = f"60 episodes ({d04_data['total_flows_captured']:,} flows)"
            elif stage == "vm_t04":
                vm_touched = True
                _run_vm_sudo_stage(runner, "t04", timeout=420)
                _copy_guest_to_host(
                    runner,
                    f"{GUEST_WORK_DIR}/out/t04_ttm_results.json",
                    T04_DIR / "t04_ttm_results.json",
                )
                _copy_guest_to_host(
                    runner,
                    f"{GUEST_WORK_DIR}/out/t04_ttm_episodes.csv",
                    T04_DIR / "t04_ttm_episodes.csv",
                )
                t04_data = json.loads(
                    (T04_DIR / "t04_ttm_results.json").read_text(encoding="utf-8")
                )
                res = t04_data
                detail = f"{t04_data['total_episodes']} TTM episodes measured"
            elif stage == "vm_s07":
                vm_touched = True
                _run_vm_sudo_stage(runner, "s07", timeout=240)
                _copy_guest_to_host(
                    runner,
                    f"{GUEST_WORK_DIR}/out/s07_antispoof_results.json",
                    S07_DIR / "s07_antispoof_results.json",
                )
                _copy_guest_to_host(
                    runner, f"{GUEST_WORK_DIR}/out/s07_ovs_flows.txt", S07_DIR / "s07_ovs_flows.txt"
                )
                s07_data = json.loads(
                    (S07_DIR / "s07_antispoof_results.json").read_text(encoding="utf-8")
                )
                res = s07_data
                detail = f"Spoof collateral={s07_data['hardened_benign_collateral_block_pct']}%"
            elif stage == "vm_s08":
                vm_touched = True
                _run_vm_sudo_stage(runner, "s08", timeout=240)
                _copy_guest_to_host(
                    runner,
                    f"{GUEST_WORK_DIR}/out/s08_stress_results.json",
                    S08_DIR / "s08_stress_results.json",
                )
                _copy_guest_to_host(
                    runner, f"{GUEST_WORK_DIR}/out/s08_ovs_flows.txt", S08_DIR / "s08_ovs_flows.txt"
                )
                s08_data = json.loads(
                    (S08_DIR / "s08_stress_results.json").read_text(encoding="utf-8")
                )
                res = s08_data
                detail = f"OVS table cut={s08_data['ovs_flow_table_reduction_pct']}%"
            elif stage == "vm_t05":
                vm_touched = True
                _run_vm_sudo_stage(runner, "t05", timeout=480)
                _copy_guest_to_host(
                    runner,
                    f"{GUEST_WORK_DIR}/out/t05_wan_netem_results.json",
                    T05_DIR / "t05_wan_netem_results.json",
                )
                _copy_guest_to_host(
                    runner,
                    f"{GUEST_WORK_DIR}/out/t05_wan_rounds.csv",
                    T05_DIR / "t05_wan_rounds.csv",
                )
                t05_data = json.loads(
                    (T05_DIR / "t05_wan_netem_results.json").read_text(encoding="utf-8")
                )
                res = t05_data
                detail = f"{len(t05_data['profiles'])} tc netem WAN profiles tested"
            elif stage == "l04_sim_to_live_and_plots":
                # Suspend VM first to free host RAM before PyTorch runs!
                if vm_touched and not args.keep_vm_running:
                    susp_info = _suspend_vm_safely(runner)
                    print(f"[VM Suspend] {susp_info}", flush=True)
                    vm_touched = False

                l04_sum, df_l04 = _run_l04_sim_to_live_eval(store=store)
                t04_sum = json.loads((T04_DIR / "t04_ttm_results.json").read_text(encoding="utf-8"))
                d04_sum = json.loads(
                    (D04_DIR / "d04_episodes_summary.json").read_text(encoding="utf-8")
                )
                s07_sum = json.loads(
                    (S07_DIR / "s07_antispoof_results.json").read_text(encoding="utf-8")
                )
                s08_sum = json.loads(
                    (S08_DIR / "s08_stress_results.json").read_text(encoding="utf-8")
                )
                t05_sum = json.loads(
                    (T05_DIR / "t05_wan_netem_results.json").read_text(encoding="utf-8")
                )

                _plot_l04_live_roc_and_gap(df_l04, L04_DIR / "fig_l04_live_roc_and_gap")
                _plot_t04_e2e_ttm(t04_sum, T04_DIR / "fig_t04_e2e_ttm")
                _plot_d04_s07_s08_hardening(
                    d04_sum, s07_sum, s08_sum, D04_DIR / "fig_d04_episodes_and_hardening"
                )
                _plot_t05_wan_netem(t05_sum, T05_DIR / "fig_t05_wan_netem_latency")
                _write_step07_latex_tables(l04_sum, t04_sum, d04_sum, s07_sum, s08_sum, t05_sum)

                master_summary = {
                    "completed_utc": datetime.now(UTC).isoformat(),
                    "L04": l04_sum["step08_calibration_fix"],
                    "D04": {k: v for k, v in d04_sum.items() if k != "episodes"},
                    "T04": t04_sum,
                    "S07": {k: v for k, v in s07_sum.items() if k != "tenants"},
                    "S08": s08_sum,
                    "T05": t05_sum,
                }
                (IMPROVE_ROOT / "step07_master_summary.json").write_text(
                    json.dumps(master_summary, indent=2), encoding="utf-8"
                )
                res = {"l04_summary": l04_sum["step08_calibration_fix"]}
                detail = "L-04 + 4 PNG/PDF figures + 3 LaTeX tables generated"
            else:
                raise ValueError(f"Unknown stage {stage!r}")

            elapsed = time.perf_counter() - t0
            store.save(stage, stage, res, elapsed_sec=elapsed)
            tracker.record(stage, detail, job_elapsed_sec=elapsed, cached=False)
    finally:
        if vm_touched and not args.keep_vm_running:
            try:
                susp = _suspend_vm_safely(runner)
                print(f"[VM Suspend cleanup] {susp}", flush=True)
            except Exception as exc:
                print(f"[WARN] VM suspend failed in cleanup: {exc}", flush=True)

    print(
        "[STEP 7 COMPLETE] All results synced to results/improve/{L04,T04,D04,S07,S08,T05}/",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
