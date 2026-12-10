"""Step 01 unit tests for dataset cleaning, leakage-free splitting, training-only
feature selection and scaling, and non-IID partitioning.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trustfed.data import (
    clean_dataset,
    fit_and_apply_scalers,
    load_label_map,
    partition_dirichlet,
    partition_iid,
    partition_natural_non_iid,
    select_topk_features_per_class,
    stratified_train_val_test_split,
    verify_zero_split_overlap,
)


def _make_synthetic_raw_sdn_df(seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic raw DataFrame containing all CIC/InSDN quirks."""
    rng = np.random.default_rng(seed)
    n = 360
    labels = (
        ["Normal"] * 120
        + ["DDoS "] * 60
        + ["DoS"] * 60
        + ["Probe"] * 60
        + ["BFA"] * 30
        + ["Web-Attack"] * 30
    )
    f1 = rng.normal(loc=10.0, scale=2.0, size=n)
    f2 = rng.normal(loc=50.0, scale=10.0, size=n)
    f3 = rng.exponential(scale=5.0, size=n)
    f4 = rng.uniform(0.0, 100.0, size=n)
    f5 = rng.normal(loc=0.0, scale=1.0, size=n)
    f6 = rng.normal(loc=5.0, scale=3.0, size=n)

    # Inject class-informative signal so top-k mutual information is well-defined
    for idx, lbl in enumerate(labels):
        if "DDoS" in lbl:
            f1[idx] += 25.0
        elif lbl == "DoS":
            f2[idx] += 80.0
        elif lbl == "Probe":
            f3[idx] += 40.0
        elif lbl == "BFA":
            f4[idx] += 150.0
        elif lbl == "Web-Attack":
            f5[idx] += 15.0

    df = pd.DataFrame(
        {
            " Flow ID ": [f"10.0.0.1-10.0.0.2-{i}" for i in range(n)],
            "Src IP": ["10.10.1.10"] * n,
            "Src Port": [443] * n,
            "Dst IP": ["10.10.1.50"] * n,
            "Dst Port": [80] * n,
            "Timestamp": ["2026-01-01 00:00:00"] * n,
            " Flow Duration ": f1,
            "Tot Fwd Pkts": f2,
            "Tot Bwd Pkts": f3,
            "Flow Byts/s": f4,
            "Flow Pkts/s": f5,
            "SYN Flag Cnt": f6,
            "Fwd Header Len": f1 * 2.0,
            "Fwd Header Len.1": f1 * 2.0,  # duplicate column header quirk
            " Label ": labels,
        }
    )

    # Inject 1 embedded header row, 1 Inf row, 1 NaN row, and 2 exact duplicate rows
    header_row = pd.DataFrame([{c: c.strip() for c in df.columns}])
    inf_row = df.iloc[[0]].copy()
    inf_row["Flow Byts/s"] = np.inf
    nan_row = df.iloc[[1]].copy()
    nan_row["Flow Pkts/s"] = np.nan
    dup_rows = df.iloc[[2, 3]].copy()

    return pd.concat([df, header_row, inf_row, nan_row, dup_rows], ignore_index=True)


def test_cleaning_rules_order_and_quirk_handling() -> None:
    """Verify R1-R6 cleaning rules strip spaces, drop IDs/ports/dups/Inf/NaN, and map labels."""
    raw_df = _make_synthetic_raw_sdn_df()
    cleaned_df, records, meta = clean_dataset(raw_df, dataset_name="insdn")

    assert [r.rule_id for r in records] == ["R1", "R2", "R3", "R4", "R5", "R6"]
    # R1 dropped duplicate column 'Fwd Header Len.1'
    assert records[0].cols_before - records[0].cols_after == 1
    # R2 removed 1 embedded header row
    assert records[1].rows_removed == 1
    # R3 dropped 6 identifier & port columns
    assert records[2].cols_before - records[2].cols_after == 6
    # R4 removed 2 rows (1 Inf + 1 NaN)
    assert records[3].rows_removed == 2
    # R5 mapped all labels (0 unmapped) including trailing-space "DDoS "
    assert records[4].rows_removed == 0
    assert "DDoS" in set(cleaned_df["label_multi"])
    assert "DDoS " not in set(cleaned_df["label_multi"])
    # R6 removed the 2 exact duplicate rows
    assert records[5].rows_removed == 2
    assert meta["rows_cleaned"] == 360
    assert set(cleaned_df["y_binary"].unique()) == {0, 1}


def test_cicids2017_corrupted_web_attack_label_mapping() -> None:
    """Verify corrupted Windows-1252 en-dash in CICIDS2017 Web Attack labels maps cleanly."""
    from trustfed.data.clean import map_raw_label_to_canonical

    cfg = load_label_map()
    assert map_raw_label_to_canonical("Web Attack \ufffd XSS", "cicids2017", cfg) == "WebAttack"
    assert (
        map_raw_label_to_canonical("Web Attack \x96 Brute Force", "cicids2017", cfg) == "WebAttack"
    )
    assert map_raw_label_to_canonical("BENIGN", "cicids2017", cfg) == "Benign"


def test_zero_overlap_hash_check_and_partition_completeness() -> None:
    """Verify stratified split has zero row-hash overlap and partitions cover 100% of train."""
    raw_df = _make_synthetic_raw_sdn_df()
    cleaned_df, _, meta = clean_dataset(raw_df, dataset_name="insdn")
    splits = stratified_train_val_test_split(
        cleaned_df,
        feature_cols=meta["feature_columns"],
        class_order=meta["class_order"],
        seed=42,
    )

    overlap = verify_zero_split_overlap(splits.X_train, splits.X_val, splits.X_test)
    assert overlap["train_val_overlap"] == 0
    assert overlap["train_test_overlap"] == 0
    assert overlap["val_test_overlap"] == 0

    cfg = load_label_map()
    spec = cfg["datasets"]["insdn"]["tenant_natural_specialty"]
    nat = partition_natural_non_iid(splits.y_mul_train, splits.class_order, spec, seed=42)
    dir_p = partition_dirichlet(splits.y_mul_train, num_tenants=5, alpha=0.5, seed=42)
    iid_p = partition_iid(splits.y_mul_train, num_tenants=5, seed=42)

    for part in (nat, dir_p, iid_p):
        all_indices = np.concatenate(list(part.values()))
        assert len(all_indices) == len(splits.y_mul_train)
        assert len(np.unique(all_indices)) == len(splits.y_mul_train)


def test_selectors_and_scalers_fitted_on_training_data_only() -> None:
    """Prove that corrupting validation and test sets changes 0 bits of selectors or scalers."""
    raw_df = _make_synthetic_raw_sdn_df()
    cleaned_df, _, meta = clean_dataset(raw_df, dataset_name="insdn")
    splits = stratified_train_val_test_split(
        cleaned_df,
        feature_cols=meta["feature_columns"],
        class_order=meta["class_order"],
        seed=42,
    )

    cfg = load_label_map()
    spec = cfg["datasets"]["insdn"]["tenant_natural_specialty"]
    nat_train = partition_natural_non_iid(splits.y_mul_train, splits.class_order, spec, seed=42)

    # Run 1: Clean validation and test sets
    fs_1 = select_topk_features_per_class(
        splits.X_train,
        splits.y_mul_train,
        splits.feature_names,
        splits.class_order,
        k_per_class=2,
        seed=42,
    )
    sc_1 = fit_and_apply_scalers(
        splits.X_train,
        splits.X_val,
        splits.X_test,
        tenant_train_indices=nat_train,
    )

    # Run 2: Poison X_val and X_test with extreme +1e9 values
    X_val_poisoned = splits.X_val + 1e9
    X_test_poisoned = splits.X_test - 1e9
    fs_2 = select_topk_features_per_class(
        splits.X_train,
        splits.y_mul_train,
        splits.feature_names,
        splits.class_order,
        k_per_class=2,
        seed=42,
    )
    sc_2 = fit_and_apply_scalers(
        splits.X_train,
        X_val_poisoned,
        X_test_poisoned,
        tenant_train_indices=nat_train,
    )

    assert fs_1["selected_features"] == fs_2["selected_features"]
    assert fs_1["feature_ranking"] == fs_2["feature_ranking"]
    assert np.array_equal(
        sc_1["global_ablation"]["mean"],
        sc_2["global_ablation"]["mean"],
    )
    assert np.array_equal(
        sc_1["global_ablation"]["scale"],
        sc_2["global_ablation"]["scale"],
    )

    for t_name, idx in nat_train.items():
        m1 = sc_1["local_per_tenant"][t_name]["mean"]
        m2 = sc_2["local_per_tenant"][t_name]["mean"]
        s1 = sc_1["local_per_tenant"][t_name]["scale"]
        s2 = sc_2["local_per_tenant"][t_name]["scale"]
        assert np.array_equal(m1, m2)
        assert np.array_equal(s1, s2)
        # Prove each tenant's scaler mean equals its own local training mean (not global mean)
        assert np.allclose(m1, splits.X_train[idx].mean(axis=0))


def test_processed_artifacts_exist_when_step01_has_run() -> None:
    """If results/01_data/summary.json exists, verify its leakage hash checks passed."""
    root = Path(__file__).resolve().parents[1]
    summary_path = root / "results" / "01_data" / "summary.json"
    if not summary_path.exists():
        return
    import json

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for ds_name, ds_meta in summary["datasets"].items():
        lc = ds_meta["leakage_hash_check"]
        assert lc["train_val_overlap"] == 0, f"Leakage in {ds_name}"
        assert lc["train_test_overlap"] == 0, f"Leakage in {ds_name}"
        assert lc["val_test_overlap"] == 0, f"Leakage in {ds_name}"


def test_temporal_sequence_dataset_leakage_free_and_locked_targets() -> None:
    """Verify M-01 builder prevents split/group leaks, fits train-only scaler, and locks W."""
    from trustfed.data import build_temporal_sequence_dataset

    rng = np.random.default_rng(7)
    rows = []
    hosts = ["10.0.0.10", "10.0.0.20", "10.0.0.30"]
    for h_idx, dst in enumerate(hosts):
        for t_step in range(80):
            # Intentionally create larger val/test values to detect scaler leakage if it occurred
            shift = 100.0 if t_step >= 56 else 0.0
            is_atk = (t_step % 3) == 0
            rows.append(
                {
                    "Src IP": f"192.168.1.{1 + (t_step % 4)}",
                    "Dst IP": dst,
                    "Timestamp": (
                        f"2026-01-01 00:{h_idx * 2 + (t_step // 60):02d}:{t_step % 60:02d}"
                    ),
                    "f1": float(rng.normal(shift + (10.0 if is_atk else -10.0), 1.0)),
                    "f2": float(rng.normal(shift + (5.0 if is_atk else -5.0), 1.0)),
                    "f3": float(rng.normal(h_idx, 0.5)),
                    "Label": "DDoS" if is_atk else "Normal",
                }
            )
    raw_df = pd.DataFrame(rows)
    # Shuffle row order before calling builder to verify chronological timestamp sort works
    raw_df = raw_df.sample(frac=1.0, random_state=11).reset_index(drop=True)

    b4 = build_temporal_sequence_dataset(
        "insdn",
        group_by="dst_ip",
        window_size=4,
        max_window_lock=8,
        selected_features=["f1", "f2", "f3"],
        raw_df=raw_df,
    )
    b8 = build_temporal_sequence_dataset(
        "insdn",
        group_by="dst_ip",
        window_size=8,
        max_window_lock=8,
        selected_features=["f1", "f2", "f3"],
        raw_df=raw_df,
    )

    assert b4.leakage_audit["metadata_features_included"] is False
    assert b4.leakage_audit["scaler_fitted_on"] == "train_slice_only"
    assert b4.leakage_audit["train"]["all_windows_within_split"] is True
    assert b4.leakage_audit["val"]["all_windows_within_split"] is True
    assert b4.leakage_audit["test"]["all_windows_within_split"] is True
    assert b4.leakage_audit["train"]["all_windows_within_group"] is True

    # W=4 and W=8 share the exact same target end indices
    assert np.array_equal(b4.train_end_idx, b8.train_end_idx)
    assert np.array_equal(b4.val_end_idx, b8.val_end_idx)
    assert np.array_equal(b4.test_end_idx, b8.test_end_idx)

    # Zero index intersection of any window elements across splits
    def _all_member_rows(ends: np.ndarray, w: int) -> set[int]:
        out: set[int] = set()
        for e in ends.tolist():
            out.update(range(e - w + 1, e + 1))
        return out

    s_tr = _all_member_rows(b8.train_end_idx, 8)
    s_va = _all_member_rows(b8.val_end_idx, 8)
    s_te = _all_member_rows(b8.test_end_idx, 8)
    assert len(s_tr & s_va) == 0
    assert len(s_tr & s_te) == 0
    assert len(s_va & s_te) == 0

    X_w1 = b4.gather_windows(b4.test_end_idx, window_size=1, squeeze_single=True)
    X_w4 = b4.gather_windows(b4.test_end_idx, window_size=4)
    X_w8 = b8.gather_windows(b8.test_end_idx, window_size=8)
    assert X_w1.shape == (len(b4.test_end_idx), 3)
    assert X_w4.shape == (len(b4.test_end_idx), 4, 3)
    assert X_w8.shape == (len(b4.test_end_idx), 8, 3)
    assert np.allclose(X_w4[:, -1, :], X_w1)
    # Test set had +100 shift; since scaler fit on train only, scaled test mean must be >> 10
    assert float(X_w1[:, 0].mean()) > 10.0
