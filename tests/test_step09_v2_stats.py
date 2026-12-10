"""Unit tests for Step 9 statistics (`L-05`), E6 override (`D-07`), and checkpoint recovery."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from trustfed.metrics import holm_bonferroni_adjust, paired_wilcoxon_with_ci

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_paired_wilcoxon_with_ci_10_seeds_and_ties() -> None:
    """Verify exact Wilcoxon p < 0.005 for n=10 positive pairs, CIs, and effect sizes."""
    a = [98.5, 98.7, 98.9, 98.4, 99.1, 98.6, 98.8, 99.0, 98.3, 98.7]
    b = [72.1, 74.0, 71.5, 73.2, 70.8, 72.9, 71.1, 74.5, 72.0, 73.3]
    res = paired_wilcoxon_with_ci(a, b, n_bootstrap=2000, seed=42)
    assert res["n_pairs"] == 10
    assert res["wins_a_gt_b"] == 10
    assert res["p_value"] == pytest.approx(2.0 / (2**10), abs=1e-6)
    assert res["significant_p05"] is True
    assert res["rank_biserial_r"] == pytest.approx(1.0)
    assert res["ci95_low"] > 20.0
    assert res["ci95_high"] > res["ci95_low"]
    assert res["cohens_d"] > 5.0

    # Zero difference pairs must return safe p=1.0 and 0 effect sizes
    tie_res = paired_wilcoxon_with_ci(a, a, n_bootstrap=500)
    assert tie_res["p_value"] == pytest.approx(1.0)
    assert tie_res["cohens_d"] == pytest.approx(0.0)
    assert tie_res["rank_biserial_r"] == pytest.approx(0.0)
    assert tie_res["significant_p05"] is False

    with pytest.raises(ValueError):
        paired_wilcoxon_with_ci(a, b[:5])


def test_holm_bonferroni_adjust_analytical() -> None:
    """Verify step-down Holm-Bonferroni ordering, monotonicity, and bounds."""
    raw = [0.03, 0.001, 0.20, 0.01]
    adj = holm_bonferroni_adjust(raw)
    # Sorted raw: 0.001 (*4=0.004), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.20 (*1=0.20)
    assert adj == pytest.approx([0.06, 0.004, 0.20, 0.03], abs=1e-9)
    assert holm_bonferroni_adjust([]) == []
    assert holm_bonferroni_adjust([0.8, 0.9]) == pytest.approx([1.0, 1.0])


def test_checkpoint_store_recovers_after_torn_line(tmp_path: Path) -> None:
    """Verify JSONL checkpoint store survives torn trailing lines from sudden interruption."""
    from verify_step06_model_ml import CheckpointStore

    ckpt_path = tmp_path / "step09_checkpoints.jsonl"
    store = CheckpointStore(ckpt_path)
    store.save("job_1", "E3", {"f1_macro": 0.985}, elapsed_sec=1.2)
    store.save("job_2", "E4", {"f1_macro": 0.971}, elapsed_sec=0.8)

    # Simulate abrupt power loss / kill mid-line
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write('{"key": "job_3", "stage": "E6", "pay')

    recovered = CheckpointStore(ckpt_path)
    recs = recovered.load()
    assert len(recs) == 2
    assert recovered.torn_lines_ignored == 1
    assert recovered.has("job_1") and recovered.has("job_2")
    assert json.loads(ckpt_path.read_text(encoding="utf-8").splitlines()[0])["key"] == "job_1"
