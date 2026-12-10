# Changelog

All notable releases and documented improvements to **TrustFed-SDN** are recorded in this file.

---

## [v2.0.0] — 2026-12-10

### Added & Upgraded (`v2.0` Steps 1–10)
- **Decentralized OS-CSPRNG Keys & Public-Coin Commit-Reveal SecAgg (`L-02`, `S-04`, `DEV-005`):** Eliminated static shared `group_key` and server-side key generation; catches `300/300` collusion trials alongside `1,500/1,500` server tampers (`0/300` honest false alarms).
- **Two-Server 2PC Matrix Beaver Secret-Shared Screening & mTLS (`L-01`, `S-05`, `DEV-006`):** `TwoServerSecureScreener` over `Z_{2^64}` secret shares preserves `100.0%` malicious rejection (`2.71%` FRR, `76.06 ± 0.26%` clean F1) over ECDSA P-256 mTLS RPC (`2.265x–2.299x` client wire ratio).
- **Full-Cohort High-Utility Private `v2.0 R4` & Privacy Audits (`L-03`, `P-02..P-04`, `DEV-007`):** Removed the `12k` training cap and introduced `DPStandardScaler` (`98.83 ± 0.31%` at composed `eps = 3.9998`), lifting `InSDN` clean `R4` to `98.99 ± 0.22%` F1 (`98.92 ± 0.25%` under `20%` scaling, `100.0%` MRR) and `ASEADOS-SDN-IoT` to `85.28 ± 0.56%`; validated with Carlini LiRA (`0.00%` TPR@0.1%FPR) and DLG inversion defense (`-0.0269` cosine).
- **Adaptive Attacks, Sybil Stress Test & 12 SOTA Aggregators (`S-01..S-03`, `D-06`, `DEV-008`):** Benchmarked `ALIE`, `IPM`, `MinMax`, `MinSum`, `DBA`, and `NormBoundedReplacement` across `40/50/60%` Sybils (`FLTrust` `98.24%–98.43%`) and MAD-adaptive clustering.
- **Temporal `GRU-seq (W=16)`, Zero-Day LOAO & `FedBN-LN` (`M-01`, `M-03`, `M-05`, `DEV-009`):** `+20.08 pts` on `ASEADOS` and `+27.78 pts` on noisy `InSDN`, `95.64%–100.0%` InSDN Leave-One-Attack-Out recall, and `96.16 ± 0.31%` `FedBN-LN` on `CICIDS2017`.
- **60-Episode Live VM Hardening, `CORAL` Adaptation & `tc netem` WAN (`D-04`, `T-04/T-05`, `S-07/S-08`, `L-04`, `DEV-010`):** `30/30` live attack blocks / `0/30` benign interrupts across `18,169` Mininet/OVS flows, `2,167 ms` E2E TTM, `100% -> 0%` IP-spoof collateral fix, `-94.11%` `/28` table-flood compression, `25` dual-netns kernel `tc netem` WAN mTLS rounds (`0%` aborts), and unsupervised `CORAL` zero-shot FBR reduction (`65.86% -> 2.62%`).
- **Desktop Control Hub, 3-Laptop mTLS Runner & Offline-QR Mobile Defense Arena (`Step 8`):** 1-click [`LAUNCH_TRUSTFED_DEMO.bat`](LAUNCH_TRUSTFED_DEMO.bat), `/hub`, `/arena`, `/mobile` PWA, and [`scripts/run_lan_fl_demo.py`](scripts/run_lan_fl_demo.py).
- **10-Seed Statistical Consolidation (`L-05`), `0%–40%` Poison Sweep (`D-07`) & Scope Formalization (`D-08`, `DEV-011`):** `420/420` GPU jobs checkpointed in `scripts/verify_step09_v2_consolidation.py`; `21/30` `n=10` comparisons significant at raw `p < 0.05` (`min p = 0.001953`, `10/10` wins; honest `p_holm = 0.0586` mathematical floor documented), `R4` holding `100.0%` MRR up to `40%` poisoning, plus [`docs/DEFENSE_REHEARSAL_AND_FREEZE.md`](docs/DEFENSE_REHEARSAL_AND_FREEZE.md).

---

## [v1.0.0] — 2026-11-18

### Initial Release (`Steps 00–10`)
- Clean 3-dataset ingestion pipeline (`InSDN`, `ASEADOS-SDN-IoT`, `CICIDS2017` — `2.84M+` cleaned flows), centralized/local/FedAvg baselines, `GRU` architecture selection, E1–E10 `n=5` evaluation suite, 48-bit packed `Q=20` verifiable SecAgg (`1.256x–1.290x` wire ratio), Adaptive Rényi DP, live Ubuntu 22.04 `os-ken 3.0.1` + OVS 2.17.12 integration, 3-Mode Interactive Visual Studio (`demo/`), ISO/IEC 18004 QR generator (`figures/qr/`), and 10-chapter companion monograph (`https://trustfed.naimurrashid.dev/`).
