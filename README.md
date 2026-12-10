<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.png">
  <img src="docs/assets/logo.png" width="96" alt="TrustFed-SDN Logo">
</picture>

# TrustFed-SDN

**Privacy-Preserving, Byzantine-Robust, and Cryptographically Verifiable Federated Intrusion Detection for Multi-Tenant Software-Defined Networks**

[![Release v2.0.0](https://img.shields.io/badge/release-v2.0.0-E8123C.svg?style=flat-square)](https://github.com/naimurhamim/TrustFed-SDN/releases/tag/v2.0.0)
[![CI Lint & Format](https://github.com/naimurhamim/TrustFed-SDN/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/naimurhamim/TrustFed-SDN/actions/workflows/ci.yml)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-38BDF8.svg?style=flat-square)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg?style=flat-square)](pyproject.toml)
[![OpenFlow 1.3](https://img.shields.io/badge/OpenFlow-1.3%20%2B%20OVS-0EA5E9.svg?style=flat-square)](docs/ARCHITECTURE.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg?style=flat-square)](LICENSE)
[![Companion Monograph](https://img.shields.io/badge/Monograph-trustfed.naimurrashid.dev-FF7A1A.svg?style=flat-square)](https://trustfed.naimurrashid.dev/)
[![GitHub Stars](https://img.shields.io/github/stars/naimurhamim/TrustFed-SDN?style=social)](https://github.com/naimurhamim/TrustFed-SDN/stargazers)

[Highlights](#highlights) · [Architecture](#architecture) · [Key Results](#key-results) · [Visual Gallery](#visual-gallery) · [Live Demo & QR Arena](#live-demo--qr-arena) · [Quick Start](#quick-start) · [Boundaries](#transparent-claim-boundaries) · [Citation](#citation--license)

</div>

<div align="center">
  <img src="docs/assets/trustfed_workflow_demo.gif" alt="TrustFed-SDN 4-Pillar Workflow Animation: Adaptive DP, 2PC Matrix Beaver Screening, 48-Bit Commit-Reveal SecAgg, and Live OpenFlow 1.3 OVS Mitigation" width="100%">
  <br>
  <sub><em>End-to-end 4-pillar round loop: Adaptive R&eacute;nyi DP &rarr; Two-Server 2PC Byzantine Rejection &rarr; 48-Bit Commit-Reveal SecAgg &rarr; Live OpenFlow 1.3 OVS Drop Rule.</em></sub>
</div>

---

## Highlights

Multi-tenant SDN cloud fabrics expose critical east-west and north-south telemetry. **TrustFed-SDN** enables independent tenant networks to collaboratively train a compact sequential GRU intrusion detector—without centralizing raw flows, leaking minority-tenant membership, falling victim to poisoned updates, or trusting an unverified aggregation server:

1. **Sample-Aware Adaptive Differential Privacy (`trustfed/privacy/`):** `DPStandardScaler` + R&eacute;nyi DP accounting calibrate per-tenant clipping & Gaussian noise to cohort size, keeping minority clients (e.g., `InSDN` `Finance`) near random-guess MIA exposure (`54.27%` vs `57.31%`; full-partition `51.18%`) and `0.00%` LiRA TPR@0.1%FPR while holding **`98.99 ± 0.22%`** F1 at `mean_eps = 4.0`.
2. **Two-Server 2PC Secret-Shared Byzantine Defense (`trustfed/aggregation/`):** Replaces pre-masking plaintext inspection with `TwoServerSecureScreener` (Matrix Beaver Triples over $\mathbb{Z}_{2^{64}}$ across non-colluding servers), rejecting **`100.0%`** of poisoned updates up to `40%` adversaries with neither server observing individual updates.
3. **Decentralized 48-Bit Commit-Reveal Verifiable SecAgg (`trustfed/verify/`):** Fixed-point `Q=20` quantization, tenant-owned OS-CSPRNG `X25519`+`Ed25519` keys, Two-Phase Commit-Reveal Public-Coin checksums, and canonical SHA-256 Merkle proofs detect **`1,500/1,500`** server tampers and **`300/300`** collusion trials (`0/300` false alarms).
4. **Closed-Loop Live OpenFlow 1.3 SDN Enforcement (`testbed/` & `demo/`):** Hardened Ubuntu 22.04 multi-tenant namespaces (`t1..t3`) + OVS `2.17.12` (`br_t1..br_t3`) + `os-ken 3.0.1` (`AntiSpoofingGuard` + `/28` prefix compression + `CORAL`), blocking **`30/30`** real attack episodes with **`0/30`** benign interrupts in **`2.17 s`** E2E Time-to-Mitigate (`0.0%` WAN abort across `25` kernel `tc netem` rounds), plus a 1-click **Desktop Hub & Offline-QR Mobile Arena**.

---

## Architecture

```mermaid
flowchart LR
  T["Tenants (t1..tN)\nLocal Flows -> GRU\nDPStandardScaler + Adaptive DP"] -->|"48-bit Q=20 Quantize\nOS-CSPRNG X25519 Mask\nCommit-Reveal + Ed25519 Sign"| S_A["Helper Server A\n(ECDSA P-256 mTLS)"]
  T -->|"Secret Share B\n+ Masked Aggregate Share"| S_B["Aggregation Server B\n(ECDSA P-256 mTLS)"]
  S_A <-->|"2PC Matrix Beaver\nGram Similarity (Z_2^64)"| S_B
  S_B -->|"Verified Global Weights\n+ Merkle & Commit-Reveal Proof"| CTRL["OS-Ken 3.0.1 Controller\nAntiSpoofingGuard + OVS priority=300"]
  CTRL -->|"27.38 ms Install\n2.17s E2E TTM + TTL Expiry"| OVS["OVS Switches (br_t1..br_t3)\n0/30 Benign Interrupts"]
```

---

## Key Results

> Headline numbers come strictly from [`results/final/key_numbers.json`](results/final/key_numbers.json), [`results/improve/L05/summary.json`](results/improve/L05/summary.json), [`results/improve/D07/e6_malicious_fraction_sweep.csv`](results/improve/D07/e6_malicious_fraction_sweep.csv), and `v2.0` testbed logs (`results/improve/D04/`, `T04/`, `T05/`, `L04/`). All original `v1.0` `n=5` baselines (`results/final/`) are preserved alongside `v2.0` upgrades.

| Capability | Benchmark & Regime | Verified Result (`v2.0` / `v1.0`) |
|---|---|---|
| **High-Utility Private `v2.0 R4`** | `InSDN` Full-Cohort (`n=10`, `mean_eps=4.0`) Clean / `20%` Scaling | **`98.99 ± 0.22%`** clean · **`98.92 ± 0.25%`** vs `19.95%` `R1` (**`+78.98 pts`**, `10/10` wins, `p=0.001953`) |
| **Multi-Dataset Scalability** | Centralized GRU / `FedAvg Nat N=3` (`InSDN`) · `v2.0` `ASEADOS` Clean | `99.74 ± 0.05%` / `99.13 ± 0.06%` · **`85.28 ± 0.56%`** (`85.78%` at 20% scaling, `100%` MRR) |
| **Poisoning Sweep (`0% -> 40%`, `D-07`)** | `v1.0 E6` `R4` vs `R1` (`5` seeds, `InSDN` / `ASEADOS`) | **`100.0%` MRR** up to `40%` (`InSDN` `76.04% -> 74.06%` vs `R1` `16.78%`; `ASEADOS` `65.32%` vs `28.92%`) |
| **10-Seed Statistical Rigor (`L-05`)** | `30` paired `n=10` Wilcoxon comparisons (`420` GPU jobs) | **`21/30` raw `p < 0.05`** (`min p=0.001953`, `d=7.55`) · `p_holm=0.0586` math floor (`m=30 × 2^-9`) |
| **Cryptographic Integrity (`L-02`)** | Tampered Proofs / Collusion / False Alarms | **`1,500/1,500` (100%)** tampers & **`300/300` (100%)** collusions caught · **`0/300`** false alarms |
| **Wire Cost (`E5` & `L-01`)** | Pure 48-Bit SecAgg (`N=3..20`) · Full 2PC Screening (`R4`) | **`1.256×–1.290×`** pure SecAgg · **`2.265×–2.299×`** with 2PC secret shares over mTLS |
| **Adaptive R&eacute;nyi DP Privacy (`P-04`)** | `InSDN` MIA AUC / Carlini LiRA / DLG Gradient Inversion | `51.18%` full / `54.27%` Finance · **`0.00%`** LiRA TPR@0.1%FPR · **`-0.0269`** DLG cosine |
| **Live Ubuntu VM + OVS (`D-04` / `T-04`)** | `60` real Mininet/OVS episodes (`18,169` flows) + `tc netem` WAN | **`30/30` (100%)** attack blocks · **`0/30`** benign breaks · **`2.17 s`** E2E TTM · **`0%`** WAN aborts (`25` rounds) |
| **Controller Hardening & Shift (`S-07` / `L-04`)** | IP-Spoof Guard · `/28` Flood Compression · `CORAL` Zero-Shot | Spoof collateral `100% -> 0%` · Flow flood **`-94.11%`** · Zero-shot FBR `65.86% -> 2.62%` |

---

## Visual Gallery

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/improve/L03/pareto_r4.png" alt="v2.0 L-03 Privacy-Utility Pareto Curve"><br>
      <sub><strong>Fig. L-03 (Privacy–Utility Pareto):</strong> Full-cohort <code>v2.0 R4</code> reaches <code>97.72%</code> even at strict <code>eps=0.5</code> and <code>98.94%</code> at <code>eps=4.0</code>.</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/improve/L05/fig_l05_n10_significance.png" alt="v2.0 L-05 10-Seed Forest Plot"><br>
      <sub><strong>Fig. L-05 (10-Seed Statistical Proof):</strong> Forest plot across <code>n=10</code> runs (<code>21/30</code> raw <code>p &lt; 0.05</code>, <code>10/10</code> wins, transparent <code>p_holm=0.0586</code> floor).</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="results/improve/D07/fig_d07_ablation_vs_poison.png" alt="v2.0 D-07 Ablation vs Poisoning"><br>
      <sub><strong>Fig. D-07 (0%–40% Poisoning Sweep):</strong> <code>R4</code> holds steady with <code>100%</code> MRR up to 40% attackers while <code>R1 FedAvg</code> collapses.</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/improve/D04/fig_d04_episodes_and_hardening.png" alt="v2.0 D-04 60 Live Episodes & Hardening"><br>
      <sub><strong>Fig. D-04 (Live Ubuntu Testbed):</strong> <code>30/30</code> attack blocks &amp; <code>0/30</code> benign blocks across 60 real Mininet/OVS episodes + hardening.</sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>Click to view baseline v1.0 Publication Figures (E1–E10 · fig01–fig08)</strong></summary>

- [E1–E2 Baselines & Non-IID (`fig01`)](figures/fig01_e1_e2_baselines_non_iid.png)
- [E3 Poisoning Robustness (`fig02`)](figures/fig02_e3_poisoning_robustness.png)
- [E4 Adaptive DP & MIA (`fig03`)](figures/fig03_e4_adaptive_dp_mia.png)
- [E5 Verifiable SecAgg (`fig04`)](figures/fig04_e5_verifiable_secagg.png)
- [E6 Cumulative 5-Rung Ablation Ladder (`fig05`)](figures/fig05_e6_ablation_ladder.png)
- [E7 Live Ubuntu SDN Testbed (`fig06`)](figures/fig06_e7_live_sdn_testbed.png)
- [E8 Scalability `N=3..20` (`fig07`)](figures/fig07_e8_scalability.png)
- [E9 Sim-to-Live & E10 Sensitivity (`fig08`)](figures/fig08_e9_e10_transfer_sensitivity.png)

</details>

---

## Live Demo & QR Arena

Launch the interactive 3-mode visual defense suite, Desktop Control Hub, or offline QR Mobile Defense Arena:

```powershell
# 1-Click Windows App Launcher -> http://127.0.0.1:8050/hub
.\LAUNCH_TRUSTFED_DEMO.bat

# Or launch individual modes directly via make.cmd
.\make.cmd hub              # Control Hub + Classic Visual Studio + LAN QR Arena (:8050)
.\make.cmd arena            # Lightweight Mobile QR Defense Arena only (/arena + /mobile PWA, ~45 MB RAM)
.\make.cmd studio           # Classic Visual Studio (Options A: OVS Sim, B: PCAP Autograd, C: Live Ubuntu VM)
```

For multi-device LAN experiments and live Ubuntu 22.04 OVS mitigation:
- **3-Laptop Real mTLS FL:** `.\.venv\Scripts\python.exe scripts\run_lan_fl_demo.py`
- **Ubuntu 22.04 Live Mininet + OVS Loop (`make demo`):** boots `br_t1..br_t3`, namespaces `t1..t3`, and `os-ken 3.0.1` OpenFlow 1.3 mitigation.

---

## Quick Start

### Windows / Cross-Platform Verification (`.\make.cmd`)

```powershell
git clone https://github.com/naimurhamim/TrustFed-SDN.git
cd TrustFed-SDN
py -3.12 -m venv .venv
.\make.cmd install          # Editable install + pytest, ruff, black
.\make.cmd check            # Ruff + Black + full pytest suite (124 tests) + import smoke check
.\make.cmd reproduce-quick  # Fast verification regeneration
.\make.cmd qr               # Generate & Reed-Solomon verify ISO/IEC 18004 v4-H QR assets
.\make.cmd site-preview     # Preview the 10-chapter Research Monograph locally at :8080
```

### Linux / macOS (`Makefile`)

```bash
git clone https://github.com/naimurhamim/TrustFed-SDN.git
cd TrustFed-SDN
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check                  # Ruff + Black + full pytest suite + import check
make reproduce              # Full E1-E10 GPU/CPU evaluation + figures + LaTeX tables
```

Raw third-party datasets (`InSDN`, `ASEADOS-SDN-IoT`, `CICIDS2017`) are excluded from git; see [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for download URLs, checksums, and preprocessing steps.

---

## Transparent Claim Boundaries

We explicitly document every mathematical and empirical boundary observed during evaluation:

- **Norm-Bounded Replacement (`S-01`):** Updates engineered to match benign cosine cones and norms bypass stateless per-round directional filters (`0%` MRR), motivating root-of-trust validation when stealth replacement is in scope.
- **`≥ 50%` Sybil Majority (`S-02`):** Honest-majority clustering tolerates up to `40%` poisoned clients (`D-07`, `100.0%` MRR) and degrades (`17%–38%`) once colluding attackers reach `>= 50%`; clean-server `FLTrust` holds `98.24%–98.43%` under `50%–60%` Sybils.
- **`n=10` Holm–Bonferroni Floor (`L-05`, `DEV-011`):** While `21/30` comparisons win at raw `p < 0.05` (`0.001953`, `10/10` wins), exact two-sided Wilcoxon at `n=10` floors at `2^-9 = 0.001953125`, so Holm family-wise multiplication across `30` tests mathematically floors at `0.0586` (`0/30 < 0.05`). Both values and 95% bootstrap CIs are reported without p-hacking.
- **Stateless L3/L4 Scope (`D-08`, `L-04`):** Feature extractors inspect stateless OpenFlow L3/L4 metadata without payload decryption (`83.89%` volumetric `DoS+DDoS` live flow ADR; `15/18` attack episodes; `1.76%` portless SSH `brute_force` flow ADR). Privacy-preserving TLS `JA3/JA4` and packet-timing sequence extensions remain future work ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §5).

---

## Repository Structure & Documentation

```text
TrustFed-SDN/
├── trustfed/          # Core GRU/GRU-seq, Adaptive DP, 2PC/Byzantine agg, 48-bit SecAgg & Wilcoxon stats
├── testbed/           # Ubuntu L1 namespaces, OVS mitigator, OS-Ken 3.0.1 apps, mTLS RPC & CORAL
├── demo/              # Desktop Control Hub (/hub), Visual Studio (/), LAN Arena (/arena) & Mobile PWA
├── scripts/           # Step 01-09 runners, v2 verifiers, Progress PDF builder, QR & website publisher
├── tests/             # Unit, integration, cryptographic, live-testbed & release pytest suites (124 tests)
├── configs/           # Reproducible YAML experiment specifications
├── docs/              # Architecture, Reproduce guide, Final Audit, Deviations & Defense Runbook
├── results/ & tables/ # Aggregated JSON/CSV results (key_numbers.json) & LaTeX tables
└── CITATION.cff       # Machine-readable academic citation metadata (v2.0.0)
```

| Document | Purpose |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 4-pillar threat model, 7-stage crypto/SDN loop, L1 topology & `D-08` encrypted scope |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | Dataset download, cleaning, and full `E1–E10` reproduction commands |
| [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md) | Consolidated empirical tables across `v1.0` and `v2.0` (`L-05`, `D-07`) |
| [`docs/DEFENSE_REHEARSAL_AND_FREEZE.md`](docs/DEFENSE_REHEARSAL_AND_FREEZE.md) | Thesis defense choreography, backup video script, and Examiner Q&A |
| [`docs/FINAL_AUDIT.md`](docs/FINAL_AUDIT.md) & [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) | Release verification ledger & honest deviations log (`DEV-001`–`DEV-011`) |
| [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md) & [`CHANGELOG.md`](CHANGELOG.md) | Contributor workflow, responsible disclosure & release history |

---

## Citation & License

Released under the [MIT License](LICENSE). Interactive companion monograph: **[https://trustfed.naimurrashid.dev/](https://trustfed.naimurrashid.dev/)**. If you build upon this codebase, evaluation suite, or live SDN integration, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{rashid2026trustfedsdn,
  title        = {TrustFed-SDN: Privacy-Preserving and Verifiable Federated Learning for Multi-Tenant SDN Security},
  author       = {Rashid, MD Naimur and Bhowmik, Pritom Kumar and Das, Saurav Chandra},
  year         = {2026},
  month        = dec,
  institution  = {Department of IoT and Robotics Engineering, University of Frontier Technology, Bangladesh},
  version      = {v2.0.0},
  url          = {https://github.com/naimurhamim/TrustFed-SDN},
  note         = {Companion Monograph: https://trustfed.naimurrashid.dev/}
}
```

<div align="center">
  <sub>If you find <strong>TrustFed-SDN</strong> useful in your federated learning or SDN security research, consider giving it a Star on GitHub.</sub>
</div>
