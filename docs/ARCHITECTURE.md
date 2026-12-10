# TrustFed-SDN System Architecture

> Comprehensive technical specification of the 4-pillar privacy-preserving, Byzantine-robust, cryptographically verifiable federated SDN intrusion detection system (`v1.0.0` baseline + `v2.0.0` upgrades).

---

## 1. Threat Model & Multi-Tenant Setting

Multi-tenant SDN environments isolate virtual networks while sharing central orchestration. Because tenant flow logs carry sensitive behavioral patterns, centralizing raw telemetry leaks private tenant metadata. Conversely, naive Federated Learning (FL) leaves the control plane exposed to three simultaneous adversaries:

1. **Byzantine / Poisoned Tenants (20%–33% fraction):** Compromised tenant agents inject *label-flipping* (relabeling attacks as benign), *backdoor trigger* perturbations (~99.96% unguarded Attack Success Rate), or high-magnitude *update scaling* attacks to blind global SDN intrusion detection.
2. **Honest-but-Curious Server & Passive Eavesdroppers:** Observe uploaded gradients to run Membership Inference Attacks (MIA), particularly against low-sample minority cohorts (e.g., `Finance`) where uniform DP noise under-protects sparse clients.
3. **Untrusted Wire & Tampering Adversary:** Modifies masked shares, swaps commitments, or forges aggregation receipts over the FL control channel.

---

## 2. Subsystem Map (`trustfed/`, `testbed/`, `scripts/`)

| Package | Responsibility | Key Modules |
| :--- | :--- | :--- |
| `trustfed/data/` | Ingestion, leakage-free cleaning & non-IID partitioning | InSDN, ASEADOS-SDN-IoT, CICIDS2017 cleaners; Natural & Dirichlet (`alpha=0.5, 0.1`) splits |
| `trustfed/models/` | Shared sequential IDS & centralized comparison models | Sequence `GRU` (`43,554` params InSDN), `DNN`, `LSTM`, `LogReg`, `RF` wrappers |
| `trustfed/fl/` | Multi-round federated training orchestration | Sync `FedAvg` server/client loops, seeded evaluation runners |
| `trustfed/privacy/` | Cohort-adaptive Differential Privacy & MIA auditing | Sample-aware `eps_k` calibration, DP-SGD clipping (`C`), R&eacute;nyi accountability, MIA AUC evaluator |
| `trustfed/attacks/` & `trustfed/aggregation/` | Adversarial injection & privacy-preserving Byzantine filtering | Label-flip, backdoor trigger, scaling generators; `TwoServerSecureScreener` (2PC Matrix Beaver Gram clustering, `L-01`) + standalone `CosineClusteringAggregator` / `TrimmedMeanAggregator` (`beta=0.2`) |
| `trustfed/verify/` | Verifiable 48-bit Packed Secure Aggregation (`L-02`) | `Q=20` fixed-point quantizer, tenant-owned OS-random `X25519`+`Ed25519` keys, Two-Phase Commit-Reveal public-coin linear checksums in Z_{2^48}, canonical SHA-256 Merkle proofs |
| `testbed/` | Live Ubuntu 22.04 SDN testbed, mTLS RPC (`S-05`) & OVS mitigation | `os-ken 3.0.1` OpenFlow 1.3 controller, Linux namespace topology (`t1..t3`, `br_t1..br_t3`), flow extractor, `LiveHelperHTTPServer` + `LiveAggregationHTTPServer` mTLS RPC, `priority=300` OVS drop rules with TTL expiry |
| `sim/` & `scripts/` | End-to-end E1–E10 benchmark, stats, plots & QR generator | Paired Wilcoxon stats, 8 Matplotlib figures, LaTeX table exporter, ISO/IEC 18004 QR generator (`make_qr.py`) |

---

## 3. End-to-End 7-Stage Cryptographic & SDN Round Loop

Per synchronized training and enforcement round (measured mean total **`486.714 ms`** on live testbed, `results/08_live/summary.json`):

1. **Local Adaptive DP-SGD (`384.452 ms`):** Each tenant clips per-sample GRU gradients to norm `C` and adds cohort-calibrated Gaussian noise derived from R&eacute;nyi DP accounting (`eps_k` scaled by square root of relative cohort volume so rare tenants such as InSDN `Finance` receive stronger noise protection, `eps_1 = 2.85` at `eps_bar = 4.0`).
2. **Quantize, Mask, Commit & Sign (`11.162 ms`):** Model deltas are fixed-point quantized at `Q=20` bits, packed into 48-bit words, blinded with X25519 pairwise Diffie-Hellman masks modulo `2^61 - 1`, hashed via canonical SHA-256 commitment, and signed with client Ed25519 keys.
3. **Mutual TLS Upload (`S-05`):** Masked SecAgg submissions + `ScreeningShareB` (to Server B) and PRG `ScreeningShareA` (to Helper Server A) stream over ECDSA P-256 mutual TLS (`1.265x–1.298x` pure SecAgg wire ratio; `2.265x–2.299x` when adding full `R4` 2PC screening shares on `d=43,554`, `+267.59 ms` mTLS handshake delta vs plain HTTP across two-server loopback RPC). Plaintext `model_b64` uploads are omitted in secure mode (`include_plaintext=False`).
4. **Two-Server 2PC Secret-Shared Screening, Pairwise Cancellation & Commit-Reveal Proof (`L-01`, `L-02`):** Helper Server A and Server B execute Matrix Beaver Triple Gram reconstruction over $\mathbb{Z}_{2^{64}}$ shares (`16.61 ms` at `N=3`, `69.53 ms` at `N=10`) to filter out-of-cluster Byzantine updates (`100.0%` rejection across 5-seed InSDN `scaling` and `label_flip`, `2.71%` FRR) without either server observing individual updates, check cross-stage aggregate consistency (`<= 3.0e-5`), and run Two-Phase Commit-Reveal Public-Coin proof assembly (`v1.0` localhost HTTP timing in `results/08_live/summary.json` = `13.487 ms` server agg, to be updated on VM in Step 7).
5. **Global Download (`54.840 ms`):** Server broadcasts updated global weights plus verification transcript to participating tenants.
6. **Client Cryptographic Verification (`5.554 ms`):** Every tenant verifies commitment hashes, dual-prime linear checksums, and the server Ed25519 transcript signature before accepting new weights (`1,500/1,500` tampered bundles rejected; `0/300` honest false alarms).
7. **Live SDN Controller Deploy & OVS Flow Block (`0.771 ms` deploy + `27.38 ms` OVS rule install):** `OS-Ken 3.0.1` hot-swaps the verified GRU scorer with validation-calibrated decision threshold (`theta=0.98`) and installs `priority=300` OpenFlow 1.3 drop rules with automatic TTL expiry on `br_t1..br_t3`, achieving `100.0%` (`3/3` trials) attacker blocking with `0.0%` (`0/3`) benign collateral and `2.70%` (`9/333`) live False Block Rate.

---

## 4. Testbed Topology Note (`L1` Namespace Isolation)

The physical VMware validation environment runs on **Ubuntu 22.04** using **L1 Linux network namespaces** (`t1`, `t2`, `t3` across `10.10.1.0/24`–`10.10.3.0/24`) attached to independent Open vSwitch bridges (`br_t1`, `br_t2`, `br_t3`) managed by OS-Ken OpenFlow 1.3 controllers (`DEV-004`). Baseline tenant connectivity tests confirm `0.0%` intra-tenant packet loss (`18/18` probes) and `100.0%` (`6/6` probes) cross-tenant boundary isolation with `0.009 ms` OpenFlow learning latency overhead (`0.071 -> 0.080 ms` ping RTT, `67.3 MB` controller RSS).

---

## 5. Telemetry Scope Boundary & Encrypted/Application-Layer Future Work (`D-08`)

- **Current Operational Scope (`L3/L4` Stateless Header & Flow Statistics):** Both offline (`InSDN`, `ASEADOS-SDN-IoT`, `CICIDS2017`) and live Ubuntu OpenFlow 1.3 pipelines extract stateless bidirectional L3/L4 flow-header metadata (byte/packet counts, inter-arrival timing aggregates, SYN/FIN/RST/ACK flag rates, and per-flow duration — `19` features on InSDN, `18` portless OpenFlow-aligned features in `L-04`). TrustFed-SDN does **not** decrypt TLS payloads, inspect HTTP URIs/SQL bodies, or perform Deep Packet Inspection (DPI).
- **Empirical Consequence Verified in `L-04` (`DEV-010`):** Portless L3/L4 features detect **`83.89%`** of volumetric `DoS+DDoS` live flows (`3,246` flows) and **`15/18` (`83.33%`)** attack episodes with `0/18` benign episode blocks, whereas encrypted/application-layer low-volume attacks that mimic normal connection statistics (such as portless SSH `brute_force`, `1.76%` flow ADR, and slow `web_attack`, `43.27%`) sit near the header-only Bayes ceiling (`random forest oracle ~3.5%` on SSH `brute_force`).
- **Privacy Justification & Future Work Roadmap:** Omitting raw payload inspection preserves enterprise tenant confidentiality under GDPR/data-minimization principles. Extending visibility to encrypted application threats without payload decryption is earmarked for post-`v2.0` work via **privacy-preserving TLS ClientHello fingerprinting (`JA3` / `JA4`)**, **`ALPN`/SNI entropy descriptors**, and **sub-flow packet-size & inter-arrival sequence transformers** fed directly into our existing `GRU-seq (W=16)` and Free-Energy OOD pipeline (`M-01`, `M-03`).
