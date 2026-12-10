# TrustFed-SDN — Verifiable Secure Aggregation Design (`Step 06`)

> **Code modules:** [`trustfed/verify/`](../trustfed/verify/) (`quantize.py`, `masking.py`, `merkle.py`, `commitment.py`, `protocol.py`) and [`trustfed/aggregation/secure.py`](../trustfed/aggregation/secure.py)  
> **Unit tests:** [`tests/test_verify.py`](../tests/test_verify.py)  
> **Approved Checkpoint:** `06.1` recorded in [`docs/USER_PREFERENCES.md`](USER_PREFERENCES.md) (`2026-11-13`)

---

## 1. Threat Model & Security Goals

In multi-tenant SDN federated learning, individual tenants share an aggregation server (either an external cloud coordinator or a designated control-plane orchestrator) that cannot be blindly trusted:

1. **Honest-but-Curious Confidentiality Threat (Server Inspecting Updates):**
   An untrusted aggregator may attempt to inspect a single tenant's weight vector $\mathbf{w}_i^{(r)}$ to infer private traffic distributions or execute white-box membership inference against that tenant's flows.
   - **Defense:** Pairwise additive masking hides every uploaded parameter vector $\tilde{\mathbf{x}}_i$ behind pseudorandom 48-bit masks so the server only ever observes uniformly blind residues $\mathbf{y}_i \in \mathbb{Z}_{2^{48}}^d$, while all pairwise masks cancel bit-for-bit in the sum $\sum_{i=1}^K \mathbf{y}_i \bmod 2^{48}$.

2. **Lazy or Malicious Integrity Threat (Server Tampering with Aggregation):**
   A buggy, lazy, or compromised aggregator may violate aggregation integrity in four distinct ways:
   - **Modified Aggregate:** Altering the published global model (including a $+1$ integer LSB perturbation or float drift).
   - **Dropped Tenant:** Silently omitting a participating tenant's valid update from the round sum.
   - **Replayed Update:** Re-inserting an authentic signed submission from an earlier FL round $r' < r$.
   - **Substituted / Forged Update:** Replacing a tenant's masked vector or metadata with forged values.
   - **Defense:** Option B (Dual-Prime Keyed Linear Homomorphic Checksums + RFC 6962 `SHA-256` Merkle Tree + `Ed25519` signatures + per-round 16-byte nonces).

3. **Out-of-Scope Threats Handled Elsewhere:**
   - **Byzantine / Poisoned Tenant Inputs:** Tenants that follow the cryptographic protocol while training on maliciously poisoned data (`label_flip`, `backdoor`, `scaling`) are defended in **Step 04** (`CosineClusteringAggregator`, `TrimmedMeanAggregator`). Value-level cryptographic verification guarantees that the server faithfully combined the submitted values—not that a tenant's underlying traffic labels were honest.

---

## 2. Cryptographic Construction & Protocol Steps

Every round $r \ge 1$ executes across `K` registered tenants ($d = 43{,}554$ GRU parameters on `InSDN`):

### 2.1 Fixed-Point Quantization (`quantize.py`)
Pairwise masking and modular checksums operate exactly over integers. Each tenant scales and rounds its local `float32` parameter vector $\mathbf{w}_i^{(r)}$ weighted by sample count $n_i$:
$$\tilde{\mathbf{x}}_i^{(r)} = n_i \cdot \text{round}\!\left(\mathbf{w}_i^{(r)} \cdot 2^{b}\right) \in \mathbb{Z}^d, \qquad b = 20 \;\;(S = 2^{20} = 1{,}048{,}576)$$
- Measured on initialized GRU parameters ($d = 43{,}554$):
  - `16-bit`: max abs error $= 7.63 \times 10^{-6}$, `SNR = 85.38 dB`
  - **`20-bit` (default)**: max abs error $= 4.77 \times 10^{-7}$, `mean abs error = 2.37e-7`, `RMSE = 2.74e-7`, **`SNR = 109.49 dB`**
  - `24-bit`: max abs error $= 2.98 \times 10^{-8}$, `SNR = 133.04 dB`

### 2.2 Pairwise Additive Masking (`masking.py`)
- Using standard **`X25519`** Elliptic-Curve Diffie-Hellman (`cryptography`), each ordered pair $(i, j)$ derives a symmetric 256-bit secret $k_{i,j}$ (via RFC 5869 HMAC-SHA256 HKDF) invisible to the server.
- In round $r$, **`SHAKE-256`** (NIST FIPS 202 extendable-output PRG) expands $(k_{i,j}, r)$ into $\mathbf{m}_{i,j}^{(r)} \in \mathbb{Z}_{2^{48}}^d$:
  $$\mathbf{y}_i^{(r)} = \left(\tilde{\mathbf{x}}_i^{(r)} + \sum_{j > i} \mathbf{m}_{i,j}^{(r)} - \sum_{j < i} \mathbf{m}_{j,i}^{(r)}\right) \bmod 2^{48}$$
- **Wire Packing:** Each 48-bit integer is packed into `6` bytes (`261,324` bytes vs `174,216` bytes for float32), giving a **`1.50×` upload ratio** and **`1.26×` total round-trip wire ratio** (including plain broadcast download + Merkle proof), fitting squarely inside the `1.2×–1.5×` poster target.
- **Exact Cancellation:** When summing across all $K$ tenants, each mask pair $+\mathbf{m}_{i,j}^{(r)} - \mathbf{m}_{i,j}^{(r)}$ cancels modulo $2^{48}$ with **exact `0` integer error**, provided $|\sum_i \tilde{x}_{i,k}| < 2^{47} \approx 1.4 \times 10^{14}$ (satisfied with $>100\times$ headroom for FedAvg sample counts).

### 2.3 Two-Phase Commit-Reveal Public-Coin Checksums, Merkle Tree & Ed25519 Signatures (`commitment.py`, `merkle.py`, `protocol.py`, `L-02`)
1. **Decentralized OS-Random Key Provisioning (`generate_local_tenant_key`, `build_public_registry`):** Each tenant independently samples fresh `X25519` and `Ed25519` private keys using OS randomness (`cryptography .generate()`). Neither the aggregation server nor `SecureAggregator` ever generates or stores tenant private keys in secure mode (`insecure_deterministic_keys=True` is an explicit legacy simulation opt-in only). Peers publish only `TenantPublicKeyBundle` into `TenantPublicRegistry`.
2. **Elimination of Shared `group_key` (`L-02`):** Prior versions derived challenge vectors from a single shared symmetric `group_key`, which would leak `(a_1, a_2)` if the server colluded with even one tenant. `v2.0` removes `group_key` completely and replaces it with a **Two-Phase Commit-Reveal Public-Coin Protocol**:
   - **Phase 1 (`create_signed_submission`):** Each tenant samples a fresh 32-byte OS-random `beacon_share_i` and signs `TenantCommitmentHeader` over `{client_id, round_idx, nonce_16B, num_samples, sha256(masked_wire_bytes), beacon_commit_i = SHA-256(..., beacon_share_i)}`.
   - **Phase 1.5 (`server_commit_aggregate`):** Before seeing any `beacon_share_i`, the server verifies all Phase-1 signatures and nonces, constructs the RFC 6962 `SHA-256` Merkle tree (`merkle_root`), unmasks $\mathbf{S}^{(r)}$, and locks `aggregate_sha256 = SHA-256(S^{(r)})`.
   - **Phase 2a (`create_beacon_reveal`):** After verifying its Merkle inclusion proof and receiving `(merkle_root, aggregate_sha256)`, each tenant reveals a signed `TenantBeaconReveal` binding `{round_idx, merkle_root, aggregate_sha256, beacon_share_i}`.
   - **Phase 2b (`create_checksum_attestation`):** Each tenant checks every peer's `beacon_share_i` against the Phase-1 `beacon_commit_i` and derives an unbiasable public-coin `challenge_seed` (`SHA-256(round_idx || merkle_root || aggregate_sha256 || sorted shares)`), expanding $(\mathbf{a}_1^{(r)}, \mathbf{a}_2^{(r)}) \in \mathbb{Z}_{p_1}^d \times \mathbb{Z}_{p_2}^d$ ($p_1 = 2^{31}-1$, $p_2 = 2^{31}-19$), computing $\tau_{i,m}^{(r)} = \langle \mathbf{a}_m^{(r)}, \tilde{\mathbf{x}}_i^{(r)} \rangle \bmod p_m$, and signing `TenantChecksumAttestation`.
3. **Tenant `verify()` (`verify_aggregate`):** Before applying $\hat{\mathbf{w}}^{(r+1)}$, every tenant independently checks:
   - Exact expected participant set (`no dropped tenant`), round $r$, and unseen 16-byte nonce (`no replay`),
   - Phase-1 `Ed25519` signature + commitment hash + `MerkleInclusionProof` against `merkle_root`,
   - All Phase-2 `TenantBeaconReveal` signatures + Phase-1 `beacon_commit` bindings + exact recomputed `challenge_seed`,
   - `compute_aggregate_sha256(S^{(r)}) == aggregate_sha256` and every Phase-2 `TenantChecksumAttestation` signature,
   - Dual-prime linear checksum homomorphism ($\Pr[\text{pre-reveal forgery}] \le 1/(p_1 p_2) \approx 2^{-62}$):
     $$\langle \mathbf{a}_m^{(r)}, \mathbf{S}^{(r)} \rangle \bmod p_m \stackrel{?}{=} \left(\sum_{i=1}^K \tau_{i,m}^{(r)}\right) \bmod p_m \quad (m \in \{1, 2\})$$
   - Consistency between `aggregate_float` and dequantized `unmasked_sum_int` ($\le 10^{-6}$).

> **Collusion Resistance (`Server + 1 Colluding Tenant`):** Because $\mathbf{S}^{(r)}$ is locked via `aggregate_sha256` *before* honest tenants reveal their OS-random beacon shares, and every honest `TenantBeaconReveal` / `TenantChecksumAttestation` signs that locked `aggregate_sha256`, neither pre-reveal guesswork, post-reveal CRT kernel solving (using leaked keys to find $\Delta$ in $\ker(\mathbf{a}_1) \cap \ker(\mathbf{a}_2)$), nor post-commit beacon biasing succeeds against any honest verifier (`300 / 300` collusion trials detected).

### 2.4 Privacy-Preserving Two-Server 2PC Matrix Beaver Screening (`trustfed/aggregation/secure_robust.py`, `L-01`)
To ensure individual tenant updates remain hidden even when `robust_screening=True` (`R4`), `v2.0` eliminates pre-masking plaintext inspection (`CosineClusteringAggregator`) inside `SecureAggregator` and `LiveAggregationServer`, replacing it with a **Two Non-Colluding Server 2PC Screening Protocol** over $\mathbb{Z}_{2^{64}}$:
1. **Additive Delta Sharing (`create_screening_shares`, `SCREEN_SCALE_BITS = 14`):** Each tenant quantizes $\Delta \mathbf{w}_i = \mathbf{w}_i - \mathbf{w}^{(t)}$ into fixed-point signed 64-bit integers $\tilde{\boldsymbol{\delta}}_i \in \mathbb{Z}_{2^{64}}^d$ and splits them additively:
   - **Share A (`ScreeningShareA` -> Server A):** 32-byte OS-random `seed_a` (`122 B` signed on wire) expanded locally on isolated `ScreeningServerA` via `SHAKE-256` into $\mathbf{X}_{A,i} \in \mathbb{Z}_{2^{64}}^d$.
   - **Share B (`ScreeningShareB` -> Server B):** $\mathbf{X}_{B,i} = (\tilde{\boldsymbol{\delta}}_i - \mathbf{X}_{A,i}) \bmod 2^{64}$ (`348,526 B` signed at $d=43{,}554$). Both shares carry Ed25519 signatures verified against `TenantPublicRegistry`. Individually, both views have near-zero statistical correlation with $\Delta \mathbf{w}_i$ (`|corr| < 0.06` verified across all tenants).
2. **Matrix Beaver Triple Gram Reconstruction (`ScreeningServerA` + `ScreeningServerB`):** Given a single correlated matrix triple $(\mathbf{U}, \mathbf{W} = \mathbf{U}\mathbf{U}^\top \bmod 2^{64})$, both servers exchange uniformly blinded matrices $\mathbf{E}_s = \mathbf{X}_s - \mathbf{U}_s$ ($\mathbf{E} = \mathbf{E}_A + \mathbf{E}_B$) and evaluate additive shares $\mathbf{G}_A, \mathbf{G}_B$ of the exact $K \times K$ scalar Gram matrix $\mathbf{G}_{i,j} = \langle \Delta \mathbf{w}_i, \Delta \mathbf{w}_j \rangle$ — **never reconstructing any individual vector $\Delta \mathbf{w}_i$**.
3. **Gram-Only Core-Clique Outlier Filtering (`screen_from_gram_matrix`):** Norms $r_i = \sqrt{G_{i,i}}$, pairwise cosines $S_{i,j}$, and cosine similarity to the magnitude-valid majority core unit-centroid $C_{\text{core}}$ are computed solely from $\mathbf{G}$ (`max_norm_factor=2.5`, `min_cosine_to_median=0.0`, `min_peer_cosine=-0.05`).
4. **Cohort Reconstruction & Cross-Stage Equivocation Check (`aggregate_blinded`):** Only the accepted subset $\mathcal{C}_{\text{acc}}$ is summed across $\mathbf{X}_A$ and $\mathbf{X}_B$ (`aggregate_delta_2pc`) and cross-checked against the subsequent Commit-Reveal SecAgg sum (`screen_consistency_max_diff <= 5e-3`, measured `2.2e-5–3.0e-5` at $d=43{,}554$). Any equivocation (`honest screening share + poisoned SecAgg`) triggers `screening_aggregate_mismatch` abort.
- **Measured `d=43,554` Cost (`results/improve/L01/summary.json`):** `16.61 ms` (`N=3`) to `69.53 ms` (`N=10`) 2PC screening latency; total `R4` client round-trip ratio `2.265×` (`N=3`) to `2.299×` (`N=10`) (vs `1.265×–1.298×` pure `L-02` SecAgg without screening), plus `731–813 KB`/tenant S2S Matrix Beaver exchange.
- **5-Seed `InSDN` `R4` Robustness (`N=10`, `20%` Poisoning):** **`100.0%` malicious rejection** and **`2.71%` honest false rejection** on both `scaling` (`75.95 ± 0.32%` F1) and `label_flip` (`75.95 ± 0.32%` F1), with `76.06 ± 0.26%` clean F1 (`3.0%` FRR vs `76.04%` `v1.0`).

### 2.5 Mutual TLS FL Transport (`testbed/fl/tls.py`, `scripts/generate_testbed_certs.py`, `S-05`)
Live FL RPC across tenants, primary `LiveAggregationHTTPServer` (Server B), and helper `LiveHelperHTTPServer` (Server A) runs over mutual TLS (`TLSv1.2+`, `ssl.CERT_REQUIRED`) using ephemeral/local ECDSA P-256 CA + server/helper/client certificates stored strictly under gitignored `testbed/certs/` (plain HTTP available via `--no-tls` for fast development tests). Unauthorized clients (missing cert or rogue CA) are rejected at the TLS handshake (`tls_rejected_count`), while `model_b64` plaintext updates are omitted from `/submit` in secure mode (`include_plaintext=False`).
- **Measured Loopback mTLS Delta (`results/improve/S05/mtls_latency.json`, 10 timed full `d=43,554` 3-tenant two-server rounds):** Mean RPC latency `364.51 ms` (HTTP) vs `632.10 ms` (mTLS) (`+267.59 ms` round-trip across ~22 short-lived `urllib` TLS handshakes/round, `1.734×`).

---

## 3. Value-Level Integrity vs. Identity-Level Authentication & Blockchain Designs

| Property | TrustFed-SDN (`Step 06`, Option B) | Plain Signature / TLS Only | Blockchain / BFT Committee FL |
|---|---|---|---|
| **Identity Authentication** | Ed25519 + X25519 keys | TLS / PKI signatures | On-chain public keys / DID |
| **Individual Update Confidentiality** | **Yes** (`Z_{2^48}` pairwise masks) | No (server sees raw `w_i`) | No (unless ZK/MPC added) |
| **Value-Level Aggregation Integrity** | **Yes** (dual-prime linear checksum $\le 2^{-62}$ soundness) | No (plain hashes do not commute with sum) | Depends on smart-contract gas or committee re-aggregation |
| **Measured Wire Overhead vs FedAvg** | **`1.26×–1.27×`** round-trip (`1.50×` upload) | `~1.00×` | `> 2×–10×` + block headers/votes |
| **Measured Crypto + Verify Latency** | **`23.6 ms`** ($N=3$) to **`49.9 ms`** ($N=10$) | `< 2 ms` | Seconds to minutes (consensus finality) |

By avoiding blockchain consensus or multi-party exponentiation commitments over 43,554 parameters, TrustFed-SDN achieves sub-`50 ms` end-to-end cryptographic verification suitable for real-time SDN controller update cycles.

---

## 4. Empirical Verification Summary

- **Honest Rounds (300 rounds across $N \in \{3, 5, 10\}$):** **`0` false alarms (`0.0%`)**.
- **Tamper Detection (1,500 adversarial trials across $N \in \{3, 5, 10\}$):** **`100.0%` detection (`100/100`)** on `modified_aggregate_float`, `modified_aggregate_lsb` (`+1` single quantized integer change), `dropped_tenant`, `replayed_update`, and `substituted_update`.
- **Utility Equivalence (5 seeds `0..4`, 30 rounds):**
  - `InSDN`: Plain `FedAvg` = `99.67 ± 0.19%` vs. `SecureAgg (20-bit)` = `99.53 ± 0.21%` (Wilcoxon signed-rank `p = 0.625`, non-significant).
  - `ASEADOS-SDN-IoT`: Plain `FedAvg` = `91.01 ± 0.23%` vs. `SecureAgg (20-bit)` = `90.47 ± 1.20%` (Wilcoxon signed-rank `p = 0.1875`, non-significant; learning curves overlap cleanly over Rounds 1–28, with `seed 4` Round-30 stochastic Adam variance occurring similarly at `24-bit` $< 3\times 10^{-8}$ error).

---

## 5. Honest Limitations

1. **No Mid-Round Dropout Recovery:** As approved in Checkpoint `06.1`, pairwise additive masks require every expected tenant in round $r$ to submit; if a tenant drops mid-round, `server_secure_aggregate` aborts and retries the round rather than running Shamir secret sharing / active-user mask reconstruction (unlike Bonawitz et al., 2017). This is appropriate for static multi-tenant SDN cloud controllers (`N = 3–10`) connected over dedicated control channels.
2. **Rushing / Collusion Scope After `L-02`:** Eliminating `group_key` via the Two-Phase Commit-Reveal Public-Coin protocol prevents `server + 1 colluding tenant` forgery even when the colluder leaks all private keys (`300/300` trials detected), while assuming honest tenants withhold their `beacon_share_i` until Phase 1.5 locks `aggregate_sha256` and do not all abort selectively (`>= 1` uncorrupted random beacon makes the public coin unpredictable). Cryptographic masking still assumes $X25519$ pairwise DH secrets remain confidential between honest tenant pairs; replacing linear checksums with zero-knowledge range + homomorphic Pedersen proofs in a C/Rust backend remains optional future work (`S-04`).
3. **Synchronous Same-Set Participation:** All clients in a round submit quantized weighted updates for FedAvg-style linear combination. Combining verifiable secure aggregation directly with non-linear outlier trimming (`Step 04` + `Step 06`) requires server-side or commit-before-unmask adaptation evaluated in Step 09.
4. **Secret-Shared Robust Screening in `v2.0` `R4` (`L-01`, Non-Colluding Two-Server Scope):** Resolved `v1.0` plaintext screening (`CosineClusteringAggregator` inside `SecureAggregator` / `LiveAggregationServer`). Under `v2.0`, `R4` (`robust_screening=True`) operates over additive $\mathbb{Z}_{2^{64}}$ shares (`ScreeningShareA`, `ScreeningShareB`) and Matrix Beaver Triples so neither Server A nor Server B sees any individual update vector $\Delta \mathbf{w}_i$, assuming Server A and Server B do not collude with each other (even if both servers collude with one tenant, aggregation integrity against forgery/dropping remains guaranteed by Two-Phase Commit-Reveal `verify_aggregate`, and record-level DP provides a defense-in-depth floor). Note that historical `v1.0` `results/final/` baselines await final `v2.0` consolidation in Roadmap Step 9.
