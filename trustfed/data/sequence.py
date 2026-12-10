"""Leakage-safe chronological flow-window sequence builder (`M-01`).

Constructs contiguous flow sequences grouped by host IP or flow pair, ordered
chronologically by packet/flow timestamp, and split strictly within each group with
a purged window boundary so that:
  1. No sliding window ever mixes flows from different hosts or different splits.
  2. StandardScaler normalization is fit strictly on training-slice flows ONLY.
  3. Target test/validation/train flow sets remain identical across all window
     lengths `W <= max_window_lock`, enabling exact apples-to-apples comparisons.
  4. IP/timestamp metadata columns are stripped before feature construction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from trustfed.data.clean import load_label_map, map_raw_label_to_canonical
from trustfed.data.load import REPO_ROOT, load_raw_dataset

GroupByMode = Literal["dst_ip", "src_ip", "flow_pair"]
VALID_GROUP_BY: tuple[str, ...] = ("dst_ip", "src_ip", "flow_pair")


@dataclass
class SequenceSplitBundle:
    """Chronologically ordered base array and leakage-audited window end indices."""

    dataset: str
    group_by: GroupByMode
    window_size: int
    max_window_lock: int
    feature_names: list[str]
    class_order: list[str]
    X_base: np.ndarray  # float32, shape (N_rows, D), scaled on train slice only
    y_bin_base: np.ndarray  # int64, shape (N_rows,)
    y_mul_base: np.ndarray  # int64, shape (N_rows,)
    train_end_idx: np.ndarray  # int64 valid window end indices in X_base
    val_end_idx: np.ndarray
    test_end_idx: np.ndarray
    leakage_audit: dict[str, Any]

    def gather_windows(
        self,
        end_indices: np.ndarray,
        *,
        window_size: int | None = None,
        squeeze_single: bool = False,
    ) -> np.ndarray:
        """Materialize `(M, W, D)` (or `(M, D)` if `W == 1` & `squeeze_single`) windows."""
        w = int(self.window_size if window_size is None else window_size)
        if w < 1 or w > self.max_window_lock:
            raise ValueError(
                f"Requested window_size={w} must be in [1, max_window_lock={self.max_window_lock}]."
            )
        ends = np.asarray(end_indices, dtype=np.int64)
        if w == 1 and squeeze_single:
            return np.ascontiguousarray(self.X_base[ends], dtype=np.float32)
        offsets = np.arange(-(w - 1), 1, dtype=np.int64)
        idx_mat = ends[:, None] + offsets[None, :]
        return np.ascontiguousarray(self.X_base[idx_mat], dtype=np.float32)

    @staticmethod
    def subsample_end_indices(
        end_indices: np.ndarray,
        y_labels: np.ndarray,
        max_samples: int | None,
        seed: int = 42,
    ) -> np.ndarray:
        """Stratified deterministic subsampling of window end indices preserving rare classes."""
        ends = np.asarray(end_indices, dtype=np.int64)
        if max_samples is None or max_samples <= 0 or len(ends) <= max_samples:
            return ends
        rng = np.random.default_rng(int(seed))
        y_sub = y_labels[ends]
        classes, counts = np.unique(y_sub, return_counts=True)
        keep: list[np.ndarray] = []
        rare_cut = max(16, int(max_samples) // max(2 * len(classes), 2))
        rem = int(max_samples)
        large: list[int] = []
        for cls_id, cnt in zip(classes, counts, strict=True):
            pos = np.flatnonzero(y_sub == cls_id)
            if int(cnt) <= rare_cut:
                keep.append(ends[pos])
                rem -= int(cnt)
            else:
                large.append(int(cls_id))
        rem = max(len(large) * 8, rem)
        large_tot = sum(int(np.sum(y_sub == c)) for c in large)
        for cls_id in large:
            pos = np.flatnonzero(y_sub == cls_id)
            take = max(8, min(len(pos), int(round(rem * (len(pos) / max(1, large_tot))))))
            chosen = rng.choice(ends[pos], size=take, replace=False)
            keep.append(np.sort(chosen))
        merged = np.concatenate(keep) if keep else ends[: int(max_samples)]
        rng.shuffle(merged)
        return merged.astype(np.int64)


def _find_stripped_column(columns: list[str], candidates: tuple[str, ...]) -> str:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"None of columns {candidates} found in DataFrame columns.")


def _clean_frame_preserve_order(
    raw_df: pd.DataFrame,
    dataset_name: str,
    selected_features: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Strip headers, remove repeated CSV headers, map canonical labels, keep needed columns."""
    ds_key = dataset_name.strip().lower()
    work = raw_df.copy()
    stripped_cols = [str(c).strip() for c in work.columns]
    work.columns = stripped_cols

    # R1: resolve duplicate pandas `.1` headers identically to clean.py
    keep_idx: list[int] = []
    seen: set[str] = set()
    for idx, col in enumerate(work.columns):
        base = col[:-2].strip() if col.endswith(".1") else col
        if base in seen:
            continue
        seen.add(base)
        keep_idx.append(idx)
    if len(keep_idx) < work.shape[1]:
        work = work.iloc[:, keep_idx].copy()

    col_list = list(work.columns)
    label_col = _find_stripped_column(col_list, ("Label",))
    src_col = _find_stripped_column(col_list, ("Src IP", "Source IP"))
    dst_col = _find_stripped_column(col_list, ("Dst IP", "Destination IP"))
    ts_col = _find_stripped_column(col_list, ("Timestamp",))

    # R2: drop embedded repeated CSV header rows
    header_mask = work[label_col].astype(str).str.strip().str.lower() == "label"
    if header_mask.any():
        work = work.loc[~header_mask].reset_index(drop=True)

    # Keep only metadata needed for chronological grouping + selected features (strictly separated)
    missing_feats = [f for f in selected_features if f not in work.columns]
    if missing_feats:
        raise KeyError(f"Selected features missing from raw DataFrame: {missing_feats}")

    keep_cols = [src_col, dst_col, ts_col, label_col, *selected_features]
    work = work[keep_cols].copy()
    work = work.rename(
        columns={
            src_col: "_src_ip",
            dst_col: "_dst_ip",
            ts_col: "_timestamp_raw",
            label_col: "_label_raw",
        }
    )

    for col in selected_features:
        if not pd.api.types.is_numeric_dtype(work[col]):
            work[col] = pd.to_numeric(work[col], errors="coerce")

    feat_mat = work[selected_features].to_numpy(dtype=np.float64, copy=False)
    if np.isinf(feat_mat).any():
        work[selected_features] = work[selected_features].replace([np.inf, -np.inf], np.nan)

    valid_mask = (~work[selected_features].isna().any(axis=1)) & work["_label_raw"].notna()
    work = work.loc[valid_mask].reset_index(drop=True)

    label_cfg = load_label_map()
    mapped = [
        map_raw_label_to_canonical(val, ds_key, label_cfg) for val in work["_label_raw"].astype(str)
    ]
    work["_label_canon"] = mapped
    work = work.loc[work["_label_canon"].notna()].reset_index(drop=True)

    class_order: list[str] = list(label_cfg["datasets"][ds_key]["class_order"])
    for lbl in sorted(work["_label_canon"].unique()):
        if lbl not in class_order:
            class_order.append(str(lbl))
    class_to_id = {name: i for i, name in enumerate(class_order)}
    work["_y_mul"] = work["_label_canon"].map(class_to_id).astype(np.int64)
    work["_y_bin"] = np.where(work["_label_canon"] == "Benign", 0, 1).astype(np.int64)
    return work, class_order


def build_temporal_sequence_dataset(
    dataset_name: str,
    *,
    group_by: GroupByMode = "dst_ip",
    window_size: int = 8,
    max_window_lock: int = 16,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    selected_features: list[str] | None = None,
    raw_df: pd.DataFrame | None = None,
    min_group_len: int | None = None,
) -> SequenceSplitBundle:
    """Build leakage-safe chronologically split flow windows for `dataset_name`."""
    ds_key = dataset_name.strip().lower()
    if group_by not in VALID_GROUP_BY:
        raise ValueError(f"Unsupported group_by '{group_by}'. Expected one of {VALID_GROUP_BY}.")
    if max_window_lock < 1:
        raise ValueError("max_window_lock must be >= 1.")
    if window_size < 1 or window_size > max_window_lock:
        raise ValueError(
            f"window_size={window_size} must satisfy "
            f"1 <= window_size <= max_window_lock={max_window_lock}."
        )
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    if selected_features is None:
        meta_path = REPO_ROOT / "data" / "processed" / ds_key / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Processed metadata missing at {meta_path}; pass `selected_features` explicitly."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        feat_names = list(meta["selected_features"])
    else:
        feat_names = list(selected_features)

    df_in = load_raw_dataset(ds_key) if raw_df is None else raw_df
    work, class_order = _clean_frame_preserve_order(df_in, ds_key, feat_names)

    if group_by == "dst_ip":
        work["_group_key"] = work["_dst_ip"].astype(str).str.strip()
    elif group_by == "src_ip":
        work["_group_key"] = work["_src_ip"].astype(str).str.strip()
    else:
        work["_group_key"] = (
            work["_src_ip"].astype(str).str.strip() + "->" + work["_dst_ip"].astype(str).str.strip()
        )

    work["_orig_idx"] = np.arange(len(work), dtype=np.int64)
    work["_ts"] = pd.to_datetime(
        work["_timestamp_raw"], dayfirst=True, errors="coerce", format="mixed"
    )
    # Fill unparseable timestamps deterministically while preserving orig_idx ordering
    work["_ts_ns"] = work["_ts"].astype("int64")
    work = work.sort_values(["_group_key", "_ts_ns", "_orig_idx"], kind="mergesort").reset_index(
        drop=True
    )

    # Minimum group size ensures every split can emit at least one full `max_window_lock` window
    eff_min_len = int(min_group_len) if min_group_len is not None else (3 * max_window_lock + 10)
    group_sizes = work.groupby("_group_key", sort=False)["_orig_idx"].transform("size")
    kept = work.loc[group_sizes >= eff_min_len].reset_index(drop=True)
    if kept.empty:
        raise RuntimeError(f"No '{group_by}' groups had >= {eff_min_len} flows in '{ds_key}'.")

    X_raw = kept[feat_names].to_numpy(dtype=np.float64, copy=True)
    y_bin_base = kept["_y_bin"].to_numpy(dtype=np.int64, copy=True)
    y_mul_base = kept["_y_mul"].to_numpy(dtype=np.int64, copy=True)
    n_rows = len(kept)

    split_id_base = np.full(n_rows, -1, dtype=np.int8)  # 0=train, 1=val, 2=test
    group_id_base = np.full(n_rows, -1, dtype=np.int64)

    train_raw_rows: list[np.ndarray] = []
    train_ends: list[np.ndarray] = []
    val_ends: list[np.ndarray] = []
    test_ends: list[np.ndarray] = []

    group_codes, _ = pd.factorize(kept["_group_key"], sort=False)
    group_id_base[:] = group_codes.astype(np.int64)

    # Identify contiguous slice runs per factorized group id
    change_pts = np.flatnonzero(group_codes[1:] != group_codes[:-1]) + 1
    starts = np.concatenate([np.array([0], dtype=np.int64), change_pts])
    ends = np.concatenate([change_pts, np.array([n_rows], dtype=np.int64)])

    for base, end in zip(starts, ends, strict=True):
        n = int(end - base)
        i1 = int(np.floor(train_ratio * n))
        i2 = int(np.floor((train_ratio + val_ratio) * n))
        if i1 < max_window_lock or (i2 - i1) < max_window_lock or (n - i2) < max_window_lock:
            continue

        split_id_base[base : base + i1] = 0
        split_id_base[base + i1 : base + i2] = 1
        split_id_base[base + i2 : end] = 2

        train_raw_rows.append(np.arange(base, base + i1, dtype=np.int64))
        # Purge `max_window_lock - 1` leading flows inside val & test splits so NO window
        # at any W <= max_window_lock can ever cross a split or host-group boundary.
        train_ends.append(np.arange(base + max_window_lock - 1, base + i1, dtype=np.int64))
        val_ends.append(np.arange(base + i1 + max_window_lock - 1, base + i2, dtype=np.int64))
        test_ends.append(np.arange(base + i2 + max_window_lock - 1, end, dtype=np.int64))

    if not train_raw_rows:
        raise RuntimeError("No groups yielded valid purged chronological splits.")

    train_fit_idx = np.concatenate(train_raw_rows)
    train_end_idx = np.concatenate(train_ends)
    val_end_idx = np.concatenate(val_ends)
    test_end_idx = np.concatenate(test_ends)

    # Fit StandardScaler strictly on training-slice flows ONLY
    scaler = StandardScaler()
    scaler.fit(X_raw[train_fit_idx])
    X_base = scaler.transform(X_raw).astype(np.float32)

    # Programmatic leakage audit across full `max_window_lock` window span
    offsets = np.arange(-(max_window_lock - 1), 1, dtype=np.int64)

    def _audit_split(end_arr: np.ndarray, expected_split: int) -> dict[str, Any]:
        mat = end_arr[:, None] + offsets[None, :]
        splits = split_id_base[mat]
        groups = group_id_base[mat]
        split_ok = bool(np.all(splits == expected_split))
        group_ok = bool(np.all(groups == group_id_base[end_arr[:, None]]))
        return {
            "count": int(len(end_arr)),
            "all_windows_within_split": split_ok,
            "all_windows_within_group": group_ok,
            "attack_rate": float(np.mean(y_bin_base[end_arr])),
        }

    tr_audit = _audit_split(train_end_idx, 0)
    va_audit = _audit_split(val_end_idx, 1)
    te_audit = _audit_split(test_end_idx, 2)
    assert tr_audit["all_windows_within_split"] and tr_audit["all_windows_within_group"]
    assert va_audit["all_windows_within_split"] and va_audit["all_windows_within_group"]
    assert te_audit["all_windows_within_split"] and te_audit["all_windows_within_group"]

    leakage_audit = {
        "group_by": group_by,
        "max_window_lock": int(max_window_lock),
        "raw_rows_cleaned": int(len(work)),
        "kept_rows": int(n_rows),
        "kept_coverage_pct": float(100.0 * n_rows / max(1, len(work))),
        "num_groups_kept": int(len(starts)),
        "scaler_fitted_rows": int(len(train_fit_idx)),
        "scaler_fitted_on": "train_slice_only",
        "metadata_features_included": False,
        "train": tr_audit,
        "val": va_audit,
        "test": te_audit,
    }

    return SequenceSplitBundle(
        dataset=ds_key,
        group_by=group_by,
        window_size=int(window_size),
        max_window_lock=int(max_window_lock),
        feature_names=feat_names,
        class_order=class_order,
        X_base=X_base,
        y_bin_base=y_bin_base,
        y_mul_base=y_mul_base,
        train_end_idx=train_end_idx,
        val_end_idx=val_end_idx,
        test_end_idx=test_end_idx,
        leakage_audit=leakage_audit,
    )


def prepare_temporal_base_cache(
    dataset_name: str,
    *,
    group_by: GroupByMode = "dst_ip",
    window_size: int = 8,
    max_window_lock: int = 16,
    cache_dir: Path | None = None,
) -> SequenceSplitBundle:
    """Load cached temporal sequence arrays from disk or build & persist once."""
    ds_key = dataset_name.strip().lower()
    base_dir = cache_dir or (REPO_ROOT / "data" / "processed" / ds_key)
    tag = f"temporal_{group_by}_lock{int(max_window_lock)}"
    npz_path = base_dir / f"{tag}.npz"
    meta_path = base_dir / f"{tag}_meta.json"

    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arrays = np.load(npz_path)
        return SequenceSplitBundle(
            dataset=ds_key,
            group_by=group_by,
            window_size=int(window_size),
            max_window_lock=int(max_window_lock),
            feature_names=list(meta["feature_names"]),
            class_order=list(meta["class_order"]),
            X_base=np.asarray(arrays["X_base"], dtype=np.float32),
            y_bin_base=np.asarray(arrays["y_bin_base"], dtype=np.int64),
            y_mul_base=np.asarray(arrays["y_mul_base"], dtype=np.int64),
            train_end_idx=np.asarray(arrays["train_end_idx"], dtype=np.int64),
            val_end_idx=np.asarray(arrays["val_end_idx"], dtype=np.int64),
            test_end_idx=np.asarray(arrays["test_end_idx"], dtype=np.int64),
            leakage_audit=dict(meta["leakage_audit"]),
        )

    bundle = build_temporal_sequence_dataset(
        ds_key,
        group_by=group_by,
        window_size=window_size,
        max_window_lock=max_window_lock,
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        npz_path,
        X_base=bundle.X_base,
        y_bin_base=bundle.y_bin_base,
        y_mul_base=bundle.y_mul_base,
        train_end_idx=bundle.train_end_idx,
        val_end_idx=bundle.val_end_idx,
        test_end_idx=bundle.test_end_idx,
    )
    meta_payload = {
        "dataset": ds_key,
        "group_by": group_by,
        "max_window_lock": int(max_window_lock),
        "feature_names": bundle.feature_names,
        "class_order": bundle.class_order,
        "leakage_audit": bundle.leakage_audit,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return bundle
