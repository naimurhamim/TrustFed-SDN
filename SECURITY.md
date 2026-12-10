# Security Policy

## Supported Versions

| Version | Supported | Notes |
|---|---|---|
| `v2.0.x` | Yes | Current frozen thesis & research release |
| `v1.0.x` | Security documentation only | Preserved baseline tag (`v1.0`) |

## Reporting a Vulnerability

If you discover a security, cryptographic, or SDN control-plane vulnerability in `TrustFed-SDN`, please **do not disclose it in a public GitHub issue** while unpatched.

- Open a **Private Security Advisory** on GitHub (`Security -> Advisories -> Report a vulnerability`), or contact the maintainers listed in [`CITATION.cff`](CITATION.cff) directly.
- Please include: affected module (`trustfed/verify/`, `trustfed/privacy/`, `trustfed/aggregation/`, `testbed/`, or `demo/`), minimal reproduction steps, and security impact.

## Explicit Threat-Model & Cryptographic Scope

Before reporting expected research boundaries as bugs, please review [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/FINAL_AUDIT.md`](docs/FINAL_AUDIT.md):

1. **Non-Colluding 2PC Screening (`L-01`):** `TwoServerSecureScreener` relies on two non-colluding servers (`Helper Server A` and `Aggregation Server B`) over ECDSA P-256 mTLS (`S-05`).
2. **Byzantine Majority Assumption (`S-02`):** Honest-majority clustering tolerates up to `40%` malicious clients (`D-07`); at `>= 50%` Sybil colluders, root-of-trust validation (`FLTrust`) is required.
3. **Stateless Norm-Bounded Replacement (`S-01`):** Updates deliberately crafted inside the honest cosine cone (`NormBoundedReplacement`) bypass stateless per-round directional filters (`0%` MRR).
4. **L3/L4 Telemetry Scope (`D-08`):** Feature extractors inspect stateless L3/L4 header/flow metadata only and do not decrypt TLS payloads or inspect DPI application bodies.
5. **Ephemeral Research Keys:** All `X25519` / `Ed25519` testbed keys and self-signed mTLS development CAs are generated per session and are not intended as hardened HSM production PKI without external key management.
