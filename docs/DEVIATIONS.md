# Plan Deviations Log

Every difference between `PROJECT_PLAN.md` / `docs/EXPERIMENT_SPEC.md` / `docs/steps/` and what was actually executed is recorded here with **what**, **why**, and **impact**.

---

## DEV-001 — Use Maintained RYU Fork (`os-ken==3.0.1`) on Python 3.10+ in `.venv-ryu`

- **Date:** 2026-10-28
- **Step:** Step 00 (`docs/steps/STEP_00_environment_and_preferences.md`, Task 4)
- **What:** Inside the Ubuntu 22.04 LTS VM's dedicated SDN controller virtualenv (`.venv-ryu`), we use **`os-ken==3.0.1`** (`osken-manager`, `os_ken.base.app_manager.OSKenApp`) rather than legacy unmaintained `ryu==4.34`.
- **Why:** Ubuntu 22.04 LTS ships with `Python 3.10.12`. During Step 00 smoke testing on the Ubuntu 22.04 VM, legacy `ryu==4.34` + `eventlet==0.30.2` failed at startup because `collections.MutableMapping` and legacy `distutils`/`wsgi` hooks were removed in Python 3.10+. `PROJECT_PLAN.md` Section 8 explicitly specifies *"use a maintained fork"* as the approved fallback for RYU Python incompatibility. `os-ken` is OpenStack Neutron's officially maintained fork of RYU with the exact same OpenFlow 1.3 event/flow API (`EventOFPSwitchFeatures`, `EventOFPPacketIn`, `OFPFlowMod`, `OFPPacketOut`). Note that `os-ken` is pinned to `3.0.1` (`<4.0`) because `os-ken 4.x` removed the `osken-manager` CLI entry point.
- **Impact:** OpenFlow 1.3 switch control, flow-stats polling, and mitigation rule installation in Steps 07–08 work natively on Ubuntu 22.04 (`Python 3.10.12`) with `0%` packet loss verified in `docs/smoke_test/mininet_pingall.log`. RYU apps under `testbed/ryu_apps/` import from `os_ken.*` instead of `ryu.*`.

---

## DEV-002 — Include Official 2026 `ASEADOS-SDN-IoT` Dataset Alongside `InSDN` (2020) and `CICIDS2017`

- **Date:** 2026-11-05
- **Step:** Step 01 (`docs/steps/STEP_01_data.md`, Task 1)
- **What:** In addition to `InSDN` (2020) and `CICIDS2017` (2017), we include **`ASEADOS-SDN-IoT` (2026)** (`data/raw/aseados_sdn_iot/ASEADOS_SDN_IoT.csv`, `242,144,496` bytes, `457,044` flow records, `83` CICFlowMeter-compatible features) published by the same University College Dublin (UCD) ASEADOS Lab (`https://aseados.ucd.ie/datasets/SDN-IoT/`, DOI: `10.1016/j.iot.2026.101891`, *Elsevier Internet of Things*, 2026).
- **Why:** The user requested including a current 2026 SDN intrusion dataset to strengthen the 2026 thesis defense while keeping classic `InSDN` (for direct literature comparison) and `CICIDS2017` (supplementary benchmark).
- **Impact:** Strictly additive — all original `InSDN` and `CICIDS2017` requirements remain intact, and the data pipeline (`trustfed/data/`) additionally supports `aseados_sdn_iot` with full profiling, cleaning, feature selection, partitioning, and scaling.

---

## DEV-003 — HTTP/JSON + Binary Wire RPC Transport in Step 08 (Instead of Flower Wrapper)

- **Date:** 2026-11-14
- **Step:** Step 08 (`docs/steps/STEP_08_live_integration.md`, Ask the User Q1)
- **What:** For live multi-tenant FL orchestration in `testbed/fl/protocol_http.py`, we implemented a direct `ThreadingHTTPServer` + `LiveTenantHTTPClient` HTTP/JSON RPC transport carrying base64-encoded 48-bit packed masked tensors, SHA-256 Merkle proofs, and Ed25519 headers rather than wrapping `trustfed/` inside `flwr` (Flower).
- **Why:** `docs/steps/STEP_08_live_integration.md` explicitly allows *"Flower with custom strategies reusing the trustfed/ aggregation code, or a simple gRPC/HTTP service"*. Direct HTTP RPC avoids introducing heavy external Flower/gRPC runtime dependencies across both the Windows `.venv` (Python `3.12.7`) and Ubuntu VM `.venv-ryu` (Python `3.10.12`), preserves exact byte-for-byte wire accounting of `VerificationProof` (`proof_wire_bytes`) and `48-bit` packed payloads, and supports clean mid-round abort/retry (`/abort` and HTTP `409` on incomplete cohorts) as required by Step 08.
- **Impact:** All core FL, Adaptive DP-SGD, CosineClustering poisoning filtering, X25519/SHAKE-256 masking, Merkle commitments, and Ed25519 verification algorithms are reused verbatim from `trustfed/` over real localhost socket RPC with exact per-stage latency and byte telemetry.

---

## DEV-004 — L1 Namespace + Per-Tenant OVS Testbed Scope, Calibrated Live Threshold & Interactive Monograph Website

- **Date:** 2026-11-15
- **Step:** Step 08 / Step 10 (`docs/steps/STEP_08_live_integration.md`, `docs/steps/STEP_10_website_docs_release.md`)
- **What:** (1) The Ubuntu 22.04 live SDN testbed validates **L1 Linux network namespace (`t1..t3`) + per-tenant Open vSwitch (`br_t1..br_t3`) isolation** inside a VMware guest rather than multi-VM L3 hypervisor isolation, and applies a validation-calibrated classification threshold (`theta = 0.98`) in live OVS mitigation (reducing False Block Rate from `64.26%` raw zero-shot to `2.70%`); (2) the companion web portal (`../07_Website/trustfed-sdn-site/`, `naimurhamim/trust-fed-website`) is delivered as a zero-build static **10-Chapter Interactive Research Monograph** HTML/CSS/JS application hydrating live KPIs from `data/key_numbers.json`.
- **Why:** Earlier proposal notes mentioned multi-VM L3 isolation and default `0.5` thresholding; `L1` namespace + per-tenant OVS switches provide full OpenFlow 1.3 data-plane packet telemetry and deterministic reproducibility inside a single Ubuntu VM, calibration resolves sim-to-live domain shift transparently, and static HTML/CSS/JS ensures effortless Cloudflare Worker / GitHub Pages deployment with zero build toolchain drift.
- **Impact:** Every published figure, live testbed metric (`results/08_live/summary.json`), website KPI card, and audit note honestly reports L1 namespace isolation and domain-shift calibration without overclaiming hypervisor-level L3 isolation.

---

## DEV-005 — Decentralized OS-Random Keygen & Two-Phase Commit-Reveal Public-Coin SecAgg (`L-02`)

- **Date:** 2026-11-30
- **Step:** Post-`v1.0` Improvement Roadmap Step 2 (`09_Limitations_and_Improvements/01_CRITICAL_TOP5.md`, `L-02`)
- **What:** Replaced centralized deterministic `generate_tenant_keys(..., seed)` and shared symmetric `group_key` in `trustfed/verify/` and `trustfed/aggregation/secure.py` with: (1) local OS-random per-tenant `X25519`/`Ed25519` generation (`generate_local_tenant_key`), public-only `TenantPublicRegistry`, and explicit `insecure_deterministic_keys=True` opt-in so `SecureAggregator` never generates or holds tenant private keys in secure mode; and (2) a **Two-Phase Commit-Reveal Public-Coin Checksum** protocol (`create_signed_submission` -> `server_commit_aggregate` -> `create_beacon_reveal` -> `create_checksum_attestation` -> `server_finalize_proof`) across both core aggregation and `testbed/fl/protocol_http.py`.
- **Why:** Shared static `group_key` + centralized key provisioning meant a `server + 1 colluding tenant` adversary could learn `(a_1, a_2)` and forge CRT kernel perturbations undetected. Commit-Reveal public-coin randomness locks `aggregate_sha256` in Phase 1.5 before any honest beacon is revealed, catching pre-reveal guesswork, post-reveal CRT kernel forgeries, and beacon-biasing `100%` (`300/300` collusion trials).
- **Impact:** `group_key` is eliminated from the production/live API, `SecureAggregator` fails closed without external `client_agents` in secure mode, and full `1,500/1,500` E5 tamper + `300/300` collusion detection pass with `0/300` honest false alarms.

---

## DEV-006 — Two-Server Additive Secret-Shared Robust Screening (`L-01`) & Mutual TLS Transport (`S-05`)

- **Date:** 2026-11-30
- **Step:** Post-`v1.0` Improvement Roadmap Step 3 (`09_Limitations_and_Improvements/01_CRITICAL_TOP5.md`, `L-01` & `02_SECURITY_THREAT_MODEL.md`, `S-05`)
- **What:** (1) Removed plaintext `CosineClusteringAggregator` from `SecureAggregator` (`trustfed/aggregation/secure.py`) and `LiveAggregationServer.commit_live_round` (`testbed/fl/aggregation_server.py`), replacing it with **`TwoServerSecureScreener`** (`trustfed/aggregation/secure_robust.py`): tenants split fixed-point update deltas over $\mathbb{Z}_{2^{64}}$ (`14`-bit scale) into PRG-compressed `ScreeningShareA` (`122 B` signed seed -> Helper Server A) and `ScreeningShareB` (`348,526 B` signed -> Server B), reconstruct ONLY the $K \times K$ Gram matrix via a single Matrix Beaver Triple (`|corr| < 0.06` between server/opened views and individual deltas), filter via core-clique cosine/norm alignment, and enforce cross-stage consistency against Commit-Reveal SecAgg (`screening_aggregate_mismatch`, observed `<= 3.0e-5`). (2) Defaulted `submission_to_wire_dict(..., include_plaintext=False)` on `/submit` and added **mutual TLS (`TLSv1.2+`, ECDSA P-256 `CERT_REQUIRED`)** via `testbed/fl/tls.py`, `scripts/generate_testbed_certs.py` (`testbed/certs/` gitignored), and independent `LiveHelperHTTPServer` / `LiveAggregationHTTPServer` endpoints (`--no-tls` retained for plain HTTP tests).
- **Why:** Resolves the core `v1.0` conceptual gap where `R4` (`robust_screening=True`) inspected plaintext DP-noised updates prior to masking, and eliminates unauthenticated plaintext HTTP metadata/payload exposure on the FL RPC plane.
- **Impact:** On 5-seed `InSDN` (`N=10`, `20%` poisoning), `TwoServerSecureScreener` preserves clean F1 (`76.06 ± 0.26%` vs `76.04%` `v1.0`), achieves `100.0%` malicious rejection and `2.71%` FRR on both `scaling` and `label_flip`, runs 2PC Gram screening in `16.61 ms` (`N=3`) to `69.53 ms` (`N=10`) with `2.265×–2.299×` client round-trip wire ratio (`731–813 KB`/tenant S2S), and adds `+267.59 ms`/round (`364.51 -> 632.10 ms`) for full mTLS across two loopback servers (`~22` TLS handshakes/round).

---

## DEV-007 — End-to-End `DPStandardScaler` (`P-02`), Full-Cohort High-Utility `R4` Configuration (`L-03`), and LiRA / DLG / Data-Driven Adaptive Privacy Audits (`P-03`, `P-04`)

- **Date:** 2026-11-30
- **Step:** Post-`v1.0` Improvement Roadmap Step 4 (`09_Limitations_and_Improvements/{01_CRITICAL_TOP5.md,03_PRIVACY_DP_MIA.md}`)
- **What:**
  1. **`P-02` (`trustfed/privacy/dp_scaler.py`, `accountant.py`, `dp_sgd.py`):** Replaced non-DP pre-scaling in the `v2.0` pipeline with **`DPStandardScaler`** (`signed_log1p` + data-independent clipping `clip_bound = 20.0`, variance floor `min_std = 0.5`, and Gaussian moment estimation for `(n, s1, s2)` at `eps_scaler = 0.25`, `delta = 1e-5`), composed directly into `RDPAccountant` before `DPFLClient` calibrates training noise (`calibrate_noise_multiplier_with_prior`).
  2. **`L-03` (`scripts/verify_step04_dp_privacy.py`, `trustfed/fl/server.py`):** Replaced `v1.0` E6's `12,000`-row cap (which discarded `91%` of `InSDN` and `96%` of `ASEADOS` training flows) with full-split natural `N=10` cohorts, `batch_size = 1024`, `steps_per_round = 3`, `rounds = 30`, `server_momentum = 0.5` (`FedAvgM` pure post-processing), and high-dimensional DP directional floor `min_cosine_to_median = -0.03` ($\approx -6 / \sqrt{d}$) in `TwoServerSecureScreener` while preserving `100%` malicious rejection.
  3. **`P-03` (`trustfed/privacy/{lira.py,inversion.py}`):** Added 16-shadow-model Carlini LiRA evaluation (`TPR @ 0.1% / 1% FPR`) and `functional_gru_forward` second-order DLG gradient inversion evaluation.
  4. **`P-04` (`trustfed/privacy/budget.py`):** Added domain-agnostic `compute_data_driven_sensitivity_scores` (`1/sqrt(n_i)`, `rare_share`, Shannon entropy imbalance) and ran a `10`-seed paired Wilcoxon regime comparison at $\bar{\varepsilon} \in \{1.0, 2.0, 4.0\}$.
- **Why:** Resolves the `v1.0` `R4` low-utility bottleneck (`76.04%` / `61.55%`), removes the non-DP global pre-processing assumption, adds state-of-the-art low-FPR/inversion privacy audits, and replaces hand-coded domain weights with measurable data-driven sensitivity.
- **Impact:**
  - `P-02` (`results/improve/P02/dp_scaler_comparison.json`): `federated_dp` achieves **`98.83 ± 0.31%`** (`local_dp`: `98.29 ± 0.17%`) vs `non_dp_global` (`98.54 ± 0.16%`) at `eps_total = 3.9998`, `0.0%` honest FRR.
  - `L-03` (`results/improve/L03/{summary.json,pareto_r4.png}`): 5-seed `v2.0 R4` (`mean_eps = 4.0`) lifts `InSDN clean` from `76.04%` to **`98.94 ± 0.28%`** (`0.0%` FRR), maintains **`98.84 ± 0.30%`** / **`100.0%` MRR** / **`0.0%` FRR** under `20%` `scaling` and `label_flip`, lifts `ASEADOS clean` from `61.55%` to **`85.28 ± 0.56%`** (`scaling`: `85.78 ± 0.46%`, `100.0%` MRR, `3.0%` FRR), and achieves **`97.72%`** (`eps=0.5`), **`98.20%`** (`eps=2.0`), and **`99.92%`** (`eps_SGD=inf`) on the `InSDN` Pareto curve.
  - `P-03` (`results/improve/P03/{lira_and_inversion.json,p03_lira_inversion.png}`): DP reduces LiRA `TPR@0.1%FPR` `0.50% -> 0.00%` and `TPR@1%FPR` `2.50% -> 0.50%`; DLG reconstructs `1.0000` feature cosine sim (`72.51 dB` SNR) from `plaintext_no_dp`, crushed to `0.1041 -> -0.0076` by DP-SGD and **`-0.0269`** (`-19.85 dB`) by `secagg_masked`.
  - `P-04` (`results/improve/P04/adaptive_vs_uniform_regime.json`): On `10` seeds, `Adaptive` statistically outperforms `Uniform` in global F1 at $\bar{\varepsilon}=2.0$ (`87.20%` vs `85.19%`, `p = 0.0020`, `10/10` wins) and $\bar{\varepsilon}=4.0$ (`97.39%` vs `96.89%`, `p = 0.0195`, `9/10` wins) while tightening vulnerable cohort $\varepsilon_1$ by `39.7%`, with empirical local MIA AUC near random (`50.55%–51.81%`, `p >= 0.1602`).

---

## DEV-008 — Adaptive Poisoning Suite (`S-01`), Sybil Boundary Stress Test (`S-02`), Non-IID Adaptive Cosine Clustering (`S-03`), and 12-Aggregator SOTA Baselines (`D-06`)

- **Date:** 2026-11-30
- **Step:** Post-`v1.0` Improvement Roadmap Step 5 (`09_Limitations_and_Improvements/{02_SECURITY_THREAT_MODEL.md,05_DATASET_EVALUATION.md}`)
- **What:**
  1. **`S-01` (`trustfed/attacks/{base.py,adaptive.py,__init__.py}`, `trustfed/fl/server.py`):** Added coordinated round attack hook `PoisoningAttack.poison_round_updates` in `FLServer.run_round` plus 6 adaptive poisoning adversaries (`ALIEAttack`, `IPMAttack`, `MinMaxAttack`, `MinSumAttack`, `DBAAttack`, `NormBoundedReplacementAttack`) evaluated at `{10%, 20%, 30%}` across 6+ aggregators on `InSDN` and `ASEADOS-SDN-IoT` (`tables/tab03b_adaptive_attacks.tex`, `results/improve/S01/`).
  2. **`S-02` (`trustfed/attacks/adaptive.py`, `trustfed/aggregation/sota.py`):** Implemented `SybilAttack` and evaluated `40/50/60%` colluding Sybils on `InSDN` across `fedavg`, `trimmed_mean_b0.2`, `median`, `clustering`, `foolsgold`, and `fltrust` (using `200` stratified clean validation flows `X_val_global_scaled` strictly separated from train/test, `results/improve/S02/`).
  3. **`S-03` (`trustfed/aggregation/clustering.py`):** Extended `CosineClusteringAggregator` with opt-in `adaptive_threshold=True` (MAD-scaled norm/cosine tolerance bounded at `-0.35`) and `ref_momentum` (`clustering_adaptive`), evaluated across `Dirichlet alpha in {0.1, 0.3, 0.5, 1.0}` and clean-vs-attacked `ASEADOS` backdoor `v1` vs `signed_log1p` `v2` (`results/improve/S03/`).
  4. **`D-06` (`trustfed/aggregation/sota.py`):** Implemented 8 canonical SOTA aggregators (`Krum`, `MultiKrum`, `Bulyan`, `RFA`, `CenteredClipping`, `FoolsGold`, `FLTrust`, `FLAME`) and benchmarked all 12 aggregators under E3 `20%` poisoning on both datasets, filling the previously missing `ASEADOS Coord. Median` entry (`tables/tab03_e3_sota_extended.tex`, `results/improve/D06/`).
- **Why:** Stress-tests `TrustFed-SDN` honestly against modern optimization/stealth/Sybil adversaries, benchmarks against standard SOTA Byzantine defenses without hiding failure modes, fills the `tab03` missing entry, and diagnoses non-IID FRR / ASEADOS backdoor variance.
- **Impact:**
  - `D-06`: On `InSDN` `20%` poisoning, `Cosine Clustering` (`98.53%` F1, `0.00%` ASR, `0.0%` FRR) matches/beats all 11 baselines cleanly while `TrimmedMean`/`Median`/`CC` leak `56.9%–99.9%` Backdoor ASR; `ASEADOS Coord. Median` reaches `78.38%` (LF), `73.01%` (Scaling), `73.72%` / `99.96%` ASR (Backdoor).
  - `S-01`: `Cosine Clustering` catches `IPM` (`100%` MRR), degrades mildly under `ALIE`/`Min-Max`/`Min-Sum` (`90.80%–97.48%` on `InSDN`; `FLTrust` holds `98.16%–98.35%`), and is explicitly bypassed by `NormBoundedReplacement` (`0%` MRR, `99.92%–99.97%` ASR) & multi-client `DBA` (`43.63%` ASR at `30%` `InSDN`), documenting the exact limits of stateless cosine+norm update filtering.
  - `S-02`: Honest-majority defenses hold at `40%` Sybil (`97.96%`) and fail at `>= 50%` (`17.00%–37.86%`), whereas `FoolsGold` (`91.48%–92.78%`) and `FLTrust` (`98.24%–98.43%`) hold up to `60%` Sybils.
  - `S-03`: `clustering_adaptive` achieves `0.0%` FRR at `alpha=0.3/0.5/1.0` (`100%` MRR, `0.0%` FRR under `20%` scaling at `alpha=0.3`), hits an honest `40.0%` FRR ceiling at `alpha=0.1`, and `v2_log_bounded_24k_adaptive` lifts `ASEADOS` backdoor F1 `72.24% -> 89.65%` (`0.0%` FRR) while cutting true poisoning gain std by `79.4%` (`60.49% -> 12.44%`).

---

## DEV-009 — Leakage-Safe Temporal Flow Windows (`M-01`), Open-Set Energy LOAO (`M-03`), and Personalized Non-IID FL + DP/SecAgg (`M-05`)

- **Date:** 2026-12-09
- **Step:** Post-`v1.0` Improvement Roadmap Step 6 (`09_Limitations_and_Improvements/04_MODEL_ML.md`)
- **What:**
  1. **`M-01` (`trustfed/data/sequence.py`, `trustfed/models/cnn1d.py`, `trustfed/models/gru.py`):** Added leakage-safe chronological flow-window construction (`Dst IP` grouping, timestamp+orig_idx sort, `70/15/15` split with `W_max=16` purge buffer, train-only `StandardScaler`, zero IP/timestamp features) and DP-safe `CNN1DClassifier` (`Conv1d` + `GroupNorm`). Evaluated `DNN`, `Single-step GRU`, `GRU-seq`, and `1D-CNN` across `W in {1, 4, 8, 16}` (`5` seeds) + `Src IP` grouping sensitivity (`results/improve/M01/`).
  2. **`M-03` (`trustfed/models/openset.py`):** Added validation-calibrated Helmholtz free-energy OOD scoring (`target_fpr = 5%` on held-out validation Benign flows) and ran Leave-One-Attack-Out FL across all 7 `InSDN` classes and all 4 `ASEADOS` classes (`binary` & `multiclass`, `5` seeds, `results/improve/M03/`).
  3. **`M-05` (`trustfed/fl/personalized.py`, `trustfed/privacy/personalized_dp.py`, `trustfed/fl/server.py`):** Implemented `FedProx`, `FedAdam`, `SCAFFOLD` (pure SGD + Option II control variates), `Ditto`, and `FedBN` (`LayerNorm` DP-safe + `BatchNorm1d` non-DP) with composable `SecureAggregator` & `DPFLClient` integration (`results/improve/M05/`).
- **Why:** Resolves reviewer objections around `W=1` GRU, missing unseen/zero-day attack generalization, and `CICIDS2017` `FedAvg < Local-Only` while maintaining honest claim boundaries on per-flow vs sequence inference, randomized `Src IP` grouping, `ASEADOS DoS` zero-day hardness, and `BatchNorm` vs record-level DP-SGD incompatibility.
- **Impact:**
  - `M-01`: `GRU-seq (W=16)` beats `W=1` by **`+20.08 pts`** on chronological `ASEADOS` (`73.42% -> 93.50%`) and **`+27.78 pts`** on noisy `InSDN` (`60.95% -> 88.73%`), while `1D-CNN (W=16)` matches clean accuracy (`99.88%` / `93.27%`) with `2.4×` fewer params; `Src IP` loses `36.4%` (`InSDN`) / `18.8%` (`ASEADOS`) of rows under spoofed DDoS/Botnet compared to `Dst IP`.
  - `M-03`: Hybrid supervised + free-energy detection achieves **`95.64%–100.0%` zero-day recall** on all 7 `InSDN` attack families (`+9.20 pts` on held-out `DoS`) and `+13.10 pts` on multi-class `ASEADOS Probe`, while exposing low `ASEADOS DoS` transfer (`21.4%–30.2%`).
  - `M-05`: `FedAdam` (`95.83 ± 0.53%`) and **`FedBN-LN`** (`96.16 ± 0.31%` Global / `95.44%` Pers) outperform BOTH matched `Local-Only` (`94.58%`) and the `v1.0` `Step 02 Local-Only` benchmark (`95.82%`) on `CICIDS2017 Natural N=3` (`#1` across all 4 regimes), and all 6 non-BN methods compose cleanly with `DP-SGD (ε̄=4.0) + Commit-Reveal SecAgg` (`100%` verified, `DPFedBNClient` enforcing strict rejection of `BatchNorm`).

---

## DEV-010 — Live SDN Hardening (`S-07`, `S-08`), 60-Episode Wilson CIs (`D-04`), E2E TTM (`T-04`), Dual-Netns Kernel `tc netem` WAN (`T-05`) & OpenFlow/CORAL/TempCal Sim-to-Live (`L-04`)

- **Date:** 2026-12-10
- **Step:** Post-`v1.0` Improvement Roadmap Step 7 (`09_Limitations_and_Improvements/{01_CRITICAL_TOP5,02_SECURITY_THREAT_MODEL,05_DATASET_EVALUATION,06_TESTBED_SYSTEMS}.md`)
- **What:**
  1. **Pure-NumPy Controller GRU & OpenFlow Hardening (`testbed/ryu_apps/{numpy_inference,model_deploy,tenant_controller_13}.py`):** Exported `GRUClassifier` weights (`export_gru_to_npz`) to run purely on NumPy inside the VM's Python 3.10 OS-Ken `.venv-ryu` without `torch`/`trustfed` imports (`< 1e-4` PyTorch logit parity); added `AntiSpoofingGuard` (`IP+MAC+in_port`, `priority=350`), confidence-tiered mitigation (`ovs_meter_rate_limit` OpenFlow 1.3 meter vs hard `ovs_cli_drop`), `PrefixRuleManager` (`/28` subnet aggregation + bounded LRU eviction), and `PortPacketInRateLimiter`.
  2. **VM Live Testbed Benchmarks (`scripts/run_step07_v2_vm_driver.py`, `run_step07_v2_wan_bench.py`):** Ran 60 real Mininet/OVS episodes (`18,169` flows, `D-04`), `45` timestamped E2E TTM episodes (`T-04`), 3-tenant IP spoofing & OpenFlow 1.3 meter verification (`S-07`), `1,200`-pkt / `126`-IP flow-table flood stress test (`S-08`), and dual-netns (`tf_wan_srv <-> tf_wan_cli`) kernel `tbf + netem` WAN mTLS FL (`T-05`).
  3. **Disjoint `L-04` Calibration & Domain Transfer (`trustfed/models/calibration.py`, `scripts/verify_step07_sdn_live.py`):** Extended `fit_temperature_and_threshold` search to `[0.05, 0.999]`, added `CoralDomainAligner` on the `18`-feature `OPENFLOW_COMPATIBLE_INSDN_FEATURES` subset, evaluated strictly episode-disjoint (`20%/20%/60%`) live adaptation + `TemperatureCalibrator`, and logged `per_scenario_eval` alongside `step08_calibration_fix`.
- **Why (Operational Quirks & Honest Flow Boundaries):**
  - *Dual-Netns `tbf + netem` (`T-05`):* Under Ubuntu 22.04's VM kernel, placing `rate` directly inside `tc qdisc ... netem rate ...` dropped `100%` of packets on `veth` pairs, and the VM host `ufw` firewall blocked root-namespace loop traffic. Separating client and server into `tf_wan_srv` and `tf_wan_cli` over `veth_fl_srv <-> veth_fl_cli` and chaining a root `tbf` rate shaper (`handle 1:`) with child `netem` delay/jitter/loss (`parent 1:1 handle 10:`) reproduced realistic WAN shaping (`LAN` through `Extreme 200ms/5%/10Mbps`) with `0` spurious drops.
  - *Episode Volume vs Flow Count (`D-04`):* While `D-04` satisfied the primary statistical requirement of `>= 30` attack and `>= 30` benign episodes (`60` real Mininet episodes -> Wilson 95% CIs `[0.8865, 1.000]` and `[0.000, 0.1135]`), real-time Mininet traffic generation across `60` episodes yielded `18,169` bidirectional flows rather than `50,000+` flows; recorded verbatim as `18,169` without synthetic padding.
  - *Portless L3/L4 `brute_force` Flow Ceiling (`L-04`):* Without port numbers or payload inspection (`D-08`), SSH `brute_force` flows (`680` eval flows) closely overlap benign SSH traffic (even an offline `200`-tree `RandomForest` oracle ceilings at `~3.5%` flow ADR at `<= 5%` FBR). Consequently `20% Adapt + TempCal` shows `51.58%` mean flow-level ADR (`73.91%` F1, `0.8612` AUC, `4.69%` FBR) overall across seeds while detecting **`83.89%`** of volumetric `DoS+DDoS` flows (`3,246` flows) and **`15/18` (`83.33%`)** attack episodes (`15/15` excluding SSH `brute_force`, `0/18` benign episode false blocks).
- **Impact:** Closes `L-04`, `T-04`, `D-04`, `S-07`, `S-08`, and `T-05` cleanly in `results/improve/{L04,T04,D04,S07,S08,T05}/`, updates `tab07b`–`tab07d`, and satisfies `make.cmd check`.

---

## `DEV-011` — `v2.0` Step 9 Statistical Consolidation (`L-05`, `n=10`), `0%–40%` Poisoning Sweep (`D-07`) & Scope Formalization (`D-08`) (`2026-12-10`)
- **Expectation (`01_CRITICAL_TOP5.md`, `05_DATASET_EVALUATION.md`):** Extend preregistered `n=5` statistical tests to `n=10` seeds (`L-05`) while preserving all original `n=5` rows, sweep E6 `R1–R4` across `{0%, 10%, 20%, 30%, 40%}` poisoning (`D-07`), and formalize L3/L4 vs encrypted/app-layer visibility (`D-08`).
- **Implemented Reality & Deviations:**
  - *Preserved `n=5` + Extended `n=10` (`L-05`):* Kept all `33` original `v1.0` `n=5` rows untouched in `results/final/statistical_tests.csv` and appended `30` `n=10` comparisons (`12` E3 + `8` E4 + `8` E6 `v1.0` + `2` E6 `v2.0` Full-Cohort InSDN; `420` GPU jobs checkpointed in `results/improve/step09_checkpoints.jsonl`), bringing `statistical_tests.csv` to `63` rows (`tab09_statistical_tests_and_targets.tex` regenerated). Flagship `v2.0 R4` (`mean_eps=4.0`, `20%` scaling) achieves **`98.92 ± 0.25%`** F1 vs Matched `R1` **`19.95 ± 9.84%`** (`+78.98 pts`, `95% CI [+71.79, +84.17]`, `10/10` wins, `Cohen's d = 7.55`, raw `p = 0.001953`).
  - *Exact Mathematical Holm–Bonferroni Floor (`p_holm = 0.0586`):* Across `m = 30` simultaneous tests, **`21 / 30`** reach raw two-sided exact Wilcoxon `p < 0.05` (`min p = 0.001953`, unanimous `10/10` wins across all 12 E3 poisoning pairs and all 6 E6 clean-vs-poisoned pairs). However, because exact two-sided Wilcoxon at `n = 10` has a discrete minimum `2 / 2^10 = 0.001953125`, Holm–Bonferroni family-wise multiplication across `30` tests mathematically floors at `30 × 0.001953125 = 0.05859375 > 0.05` (`0 / 30` survive strict family-wise `0.05`). Rather than dropping comparisons or tweaking `m`, both `p_raw` and `p_holm` plus bootstrap `95%` CIs are reported verbatim.
  - *Windows `cuDNN + vmap` Teardown Fix:* Mixing cuDNN RNN `dropout` with `torch.func.vmap` per-sample DP-SGD triggered Windows exit abort `0xC0000409`; disabled `torch.backends.cudnn.enabled = False` inside `scripts/verify_step09_v2_consolidation.py`.
  - *`D-07` Full `0%–40%` Sweep (`5` seeds):* `InSDN` Scaling `R4` holds `76.04% (0%) -> 74.06% (40%)` while `R1` collapses `96.26% -> 16.78%`; `ASEADOS` Scaling `R4` holds `61.55% -> 65.32%` while `R1` drops `71.42% -> 28.92%`, maintaining **`100.0%` MRR** across all poisoned fractions `10%–40%`.
  - *`D-08` Scope Statement:* Documented L3/L4 header-only scope vs encrypted TLS (`JA3/JA4`, packet timing sequences) in `docs/ARCHITECTURE.md` Section 5 and companion website Chapter 08.
- **Impact:** Closes `L-05`, `D-07`, and `D-08`, finalizes `results/final/key_numbers.json["v2_release"]`, updates Progress PDF Page 10 & defense runbook (`docs/DEFENSE_REHEARSAL_AND_FREEZE.md`), and freezes `v2.0`.


