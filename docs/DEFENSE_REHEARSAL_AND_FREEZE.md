# TrustFed-SDN Defense Rehearsal & Code Freeze Runbook (`v2.0`)

> **Freeze Date:** 2026-12-10 · **Citation Metadata:** `CITATION.cff` (`v2.0.0`) · **Companion Monograph:** `https://trustfed.naimurrashid.dev/`
> **Purpose:** Complete Step 10 release freeze manifest, 10-minute live defense choreography (`LAUNCH_TRUSTFED_DEMO.bat` -> `/hub` -> `/arena` -> QR scan), 4-minute uncut backup recording plan, and examiner Q&A backed strictly by verified `v1.0` + `v2.0` artifacts.

---

## 1. Frozen `v1.0` + `v2.0` Release Manifest

| Artifact / Component | Role in Frozen Release | Verification Source |
|---|---|---|
| Core ML, Crypto & Stats (`trustfed/`) | `GRU` / `GRU-seq W=16`, `DPStandardScaler`, `TwoServerSecureScreener` (2PC Matrix Beaver), Commit-Reveal 48-bit SecAgg (`Q=20`), `paired_wilcoxon_with_ci`, `holm_bonferroni_adjust` | `.\make.cmd check` |
| Step 9 Consolidation (`scripts/verify_step09_v2_consolidation.py`) | `420/420` GPU jobs (`results/improve/step09_checkpoints.jsonl`), `30` `n=10` tests (`L-05`), `{0%, 10%, 20%, 30%, 40%}` E6 sweep (`D-07`) | `results/improve/{L05,D07}/`, `tab06b`, `tab09` |
| Live VM Testbed (`testbed/`) | L1 namespaces `t1..t3`, OVS `br_t1..br_t3`, `os-ken 3.0.1` `ModelDeployController13`, `AntiSpoofingGuard`, `/28` flood compression, `CORAL+TempCal`, `tc netem` WAN mTLS | `results/improve/{D04,T04,T05,S07,S08,L04}/` |
| Desktop Hub & QR Mobile Arena (`demo/`, `LAUNCH_TRUSTFED_DEMO.bat`) | 1-click Control Hub (`/hub`), 4-slot offline-QR Mobile Defense Arena (`/arena` + `/mobile`), Classic Visual Studio (`Options A, B, C`), 3-laptop mTLS runner (`scripts/run_lan_fl_demo.py`) | `tests/test_studio_demo.py`, `tests/test_step08_arena_and_lan.py` |
| Machine-Readable KPIs (`results/final/key_numbers.json`) | Preserves all `v1.0` top-level keys + adds `key_numbers["v2_release"]` | `scripts/publish_website.py --dry-run` |
| Progress PDF & Companion Site | `docs/TrustFed_SDN_Progress_Report_Step00_to_Step10.pdf` (with Page 10 `v2.0` summary) + `../07_Website/trustfed-sdn-site/` (`49` DOM IDs, QR `v4-H`) | `scripts/generate_progress_report_pdf.py` |

> **Golden Freeze Rule:** Do **not** modify `trustfed/`, `testbed/`, `demo/`, `results/final/key_numbers.json`, or `CITATION.cff` before defense without re-running `.\make.cmd check` and `scripts/publish_website.py`.

---

## 2. Pre-Defense Checklist (T-30 Minutes)

1. Verify clean tree & passing test gate once before heading to the defense room:
   ```powershell
   cd "d:\StudyFolder\UFTB\study backup\4th year\Thesis\TrustFed-SDN"
   .\make.cmd check
   .\.venv\Scripts\python.exe scripts\publish_website.py --dry-run
   ```
2. Connect the host laptop (and optional exam phones/laptops) to the **same dedicated Wi-Fi hotspot** (mobile hotspot works offline without internet — `/arena` QR codes encode local LAN URLs directly).
3. Launch the Ubuntu 22.04 VM in VMware Workstation (if demonstrating live OVS rules on Option C / VM Arena Daemon); keep it paused/idle on desktop if only using Option A PCAP replay + `/arena`.
4. Double-click `TrustFed-SDN\LAUNCH_TRUSTFED_DEMO.bat` (`demo/studio_server.py --lan --hub --no-browser` opening `http://127.0.0.1:8050/hub` in app window mode).
5. Confirm `TrustFed_SDN_Progress_Report_Step00_to_Step10.pdf` and `https://trustfed.naimurrashid.dev/` (or local `../07_Website/trustfed-sdn-site/index.html`) are open in a fallback tab.

---

## 3. 10-Minute Live Thesis Defense Choreography

| Time | Segment | Action on Screen / Audience Interaction | Verified Talking Point & Metric |
|---|---|---|---|
| **0:00–1:30** | **Problem & Story** | Show Bank–Hospital–University slide / Website Ch. 02–03 | Organizations need joint SDN threat detection without sharing raw flow logs (`InSDN`, `ASEADOS-SDN-IoT`, `CICIDS2017` — `2.84M` flows). |
| **1:30–3:30** | **4-Pillar Stack & `v2.0` Leap** | Point to Pareto `L-03` & Ablation `D-07` (`R1 -> R4`) | Full-cohort `v2.0 R4` lifts InSDN clean F1 **`76.04% -> 98.99%`**, holds **`98.92%`** under `20%` scaling (`+78.98 pts` vs `R1`, `10/10` wins, `p = 0.001953`), with **`100.0%` MRR** across `10%–40%` (`D-07`). |
| **3:30–7:00** | **Interactive Hub & QR Mobile Arena (`/hub` -> `/arena`)** | From `LAUNCH_TRUSTFED_DEMO.bat` Control Hub, open **Mobile Defense Arena (`/arena`)**. Have 2–4 examiners/teammates scan the offline QR cards on their phones (e.g., `Bank`, `Hospital`, `University`, or `Rogue Attacker`). | Phone `/mobile` clients connect over LAN/hotspot (zero internet required); run a normal round, then trigger an **external or insider attack** from the mobile UI and show live GRU scoring, Byzantine screening rejection (`100%` MRR), Commit-Reveal checksum verification, and OVS mitigation state updating in real time on the projector. |
| **7:00–8:30** | **Live Ubuntu VM Evidence (`D-04`, `T-04`, `S-07`, `L-04`)** | Switch to Visual Studio Option C (or show `fig_v2_d04`, `fig_v2_t04`) | Across **`60` real Mininet/OVS/OS-Ken episodes (`18,169` flows)**: **`30/30` (`100%`)** attack blocks, **`0/30`** benign interrupts, **`2.17s` E2E TTM**, **`100% -> 0%`** IP-spoof collateral fix (`S-07`), and `83.89%` volumetric `DoS+DDoS` ADR (`L-04`). |
| **8:30–10:00** | **Statistical Rigor & Honest Limits (`L-05`, `D-08`)** | Show `fig_v2_l05` forest plot & Website Ch. 08 | Explain **`21/30`** raw `p < 0.05` (`0.001953`) vs exact `n=10` Holm mathematical floor (`0.0586`), `>=50%` Sybil boundary (`FLTrust` `98.24%–98.43%`), and `D-08` L3/L4 header scope (`JA3/JA4` future work). |

---

## 4. 4-Minute Uncut Backup Video Recording Script (Mandatory Safety Net)

In case venue Wi-Fi blocks client isolation or VMware stalls during defense, keep an **uncut MP4 screen + mobile-cam PiP recording** following this script:

1. **0:00–0:45:** Double-click `LAUNCH_TRUSTFED_DEMO.bat`, show `/hub` status green, launch **Option A** (Multi-Switch PCAP Replay + 12-round 4-Pillar FL).
2. **0:45–2:15:** Open **Mobile Defense Arena (`/arena`)**, scan QR with phone on-camera, run 1 clean round + 1 insider poisoning + 1 DDoS flood, showing server screening reject and OVS block rule installation.
3. **2:15–3:20:** Open **Option C (Live Ubuntu 22.04 VM)** or show verified `results/improve/{D04,L05,D07}` output + OVS `br_t1` drop flow counter increment.
4. **3:20–4:00:** Run `.\make.cmd check` terminal capture showing `0` lint/format errors and all tests passing.

---

## 5. Top 10 Examiner Q&A (Strictly Backed by Verified Results)

1. **Q: Why did `v1.0 R4` only get `76.04%` clean F1 while `v2.0 R4` gets `98.99%`?**
   **A (`L-03`, `DEV-007`):** `v1.0 E6` artificially capped training at `12,000` samples across `10` clients (~`1,200` rows/tenant), amplifying DP-SGD subsampling noise (`q ≈ 0.43`). Removing that artificial cap for full-cohort training (`batch=1024`, `30` rounds, `FedAvgM 0.5`, `DPStandardScaler` `98.83%`) lifted `v2.0 R4` to **`98.99 ± 0.22%`** clean and **`98.92 ± 0.25%`** under `20%` scaling (`n=10` seeds).

2. **Q: Why is Holm–Bonferroni `p_holm = 0.0586` (`0/30 < 0.05`) even though `21/30` win `10/10` times?**
   **A (`L-05`, `DEV-011`):** With `n=10` paired seeds, the minimum possible two-sided exact Wilcoxon `p`-value is strictly `2 / 2^10 = 2 / 1024 = 0.001953125` even at a unanimous `10/10` win. Multiplying `0.001953125` by `m = 30` simultaneous tests mathematically yields `0.05859375 > 0.05` regardless of effect size (`Cohen's d = 7.55`, `95% CI [+71.79, +84.17]`). We publish both `p_raw` (`21/30 < 0.05`) and `p_holm` without cherry-picking fewer hypotheses.

3. **Q: In `R4`, does the central server see individual tenant updates in plaintext during Byzantine screening?**
   **A (`L-01`, `DEV-006`):** Not in `v2.0`. `TwoServerSecureScreener` splits every tenant's scaled update into additive secret shares (`ScreeningShareA` -> Helper Server A, `ScreeningShareB` -> Server B over ECDSA P-256 mTLS) and computes pairwise cosine clustering via Matrix Beaver Triples over $\mathbb{Z}_{2^{64}}$, preserving **`100.0%`** malicious rejection (`2.71%` FRR) without either server seeing individual updates.

4. **Q: Could the server or a rogue clique reuse a static key or cheat on checksums (`L-02`)?**
   **A (`DEV-005`):** Each tenant generates OS-random (`CSPRNG`) `X25519` + `Ed25519` keys locally (server stores only public keys) and binds masks via a **Two-Phase Commit-Reveal Public-Coin** checksum over $\mathbb{Z}_{2^{48}}$, catching **`1,500/1,500`** server tampers and **`300/300`** collusion attempts with `0/300` honest false alarms.

5. **Q: What happens above `20%` attackers — at `30%`, `40%`, `50%`, or `60%`?**
   **A (`D-07` & `S-02`):** In `D-07`, `R4` maintains **`100.0%` MRR** up to `40%` poisoning (`76.04% -> 74.06%` InSDN, `61.55% -> 65.32%` ASEADOS) while `R1` collapses to `16.78%`. At `>= 50%` Sybil colluders (`S-02`), majority clustering breaks down (`17%–38%`) as expected — only root-of-trust `FLTrust` holds (`98.24%–98.43%`).

6. **Q: What about stealthy attacks calibrated inside honest cosine cones (`NormBoundedReplacement`)?**
   **A (`S-01`):** We measure this boundary honestly: `NormBoundedReplacement` evades stateless per-round cosine screening (`0%` MRR when perturbation stays below directional angular thresholds), defining the explicit cryptographic-vs-stateless detection limit documented in Ch. 05 & Ch. 08.

7. **Q: Why did offline `InSDN` models block `64%–66%` of benign VM traffic zero-shot (`L-04`)?**
   **A (`L-04`, `DEV-010`):** Feature distribution shift between CICFlowMeter offline CSVs and live Linux OpenFlow socket statistics (`T=1.0, th=0.5`). Unsupervised 18-feature `OpenFlow+CORAL` immediately drops zero-shot FBR from **`65.86% -> 2.62%`** with zero target labels; adding `20%` episode-disjoint adaptation + Temperature Scaling (`TempCal`) yields **`73.91%` F1 / `0.8612` AUC / `4.69%` FBR** and **`83.89%`** volumetric `DoS+DDoS` flow ADR (`15/18` attack episodes, `0/18` benign episodes).

8. **Q: Why is live SSH `brute_force` flow ADR only `1.76%` (`D-08`)?**
   **A (`D-08`, `L-04`):** Our OpenFlow pipeline extracts **stateless L3/L4 header metadata without port numbers or DPI**. Portless single-flow statistics of low-rate SSH `brute_force` overlap benign SSH (even an offline `200`-tree `RandomForest` oracle reaches only `~3.5%` at `<=5%` FBR). Future work adds encrypted TLS ClientHello metadata (`JA3/JA4`) and packet-timing sequences into `GRU-seq (W=16)`.

9. **Q: How fast does an attack get blocked in the live OVS dataplane (`T-04`, `S-07`, `S-08`)?**
   **A (`D-04`, `T-04`, `S-07`, `S-08`):** Raw OVS `priority=300` drop installation takes `27.38 ms`, and full end-to-end wall-clock Time-to-Mitigate across `45` live Mininet episodes is **`2167.28 ± 437.12 ms`** (`1s` poll) with **`30/30`** attack blocks and **`0/30`** benign interrupts. `AntiSpoofingGuard` (`priority=350`) cuts spoofing collateral from `100% -> 0%`, and `/28` prefix compression cuts table-flood flow growth by `-94.11%`.

10. **Q: Why Linux network namespaces (`L1`) instead of 9 separate tenant VMs?**
    **A (`DEV-004`):** Running 3 isolated Linux network namespaces (`t1..t3`) bound to dedicated OVS bridges (`br_t1..br_t3`) and separate OS-Ken controllers (`c1..c3`) inside Ubuntu 22.04 enforces genuine kernel-level dataplane separation (`0.0%` intra loss, `100%` cross-tenant block, `+0.009 ms` ping overhead) while fitting reliably alongside GPU training and the live defense laptop.
