"""Two-Server Additive Secret-Shared Robust Screening (`L-01`).

Eliminates plaintext inspection of individual tenant updates in `R4` (`robust_screening=True`):
  1. Each tenant splits its fixed-point quantized delta vector `Delta w_i = w_i - w^(t)` over the
     ring `Z_{2^64}` into two additive shares:
       - Share A (`seed_a`: 32-byte PRG seed expanding via SHAKE-256 to `X_{A,i} in Z_{2^64}^d`),
         sent ONLY to non-colluding **Server A** (`ScreeningServerA`).
       - Share B (`X_{B,i} = (X_i - X_{A,i}) mod 2^64`), sent ONLY to primary **Server B**
         (`ScreeningServerB` / aggregator).
  2. Server A and Server B jointly execute a Matrix Beaver Triple protocol over blinded values
     `E = (X_A - U_A) + (X_B - U_B) mod 2^64` to reconstruct ONLY the `K x K` scalar Gram matrix
     `G_{i,j} = <Delta w_i, Delta w_j>` — NEVER reconstructing any individual vector `Delta w_i`.
  3. Norms `r_i = sqrt(G_{i,i})`, pairwise cosines `S_{i,j}`, and cosine similarity to the
     majority core unit-centroid `C_core` are computed strictly from the `K x K` Gram matrix to
     accept honest tenants and reject Byzantine outliers (`scaling`, `sign_flip`, `label_flip`).
  4. The two servers combine shares ONLY over the accepted subset `C_acc` to obtain the cohort
     aggregate delta `aggregate_delta_2pc`, enabling cross-stage equivocation checks against
     the subsequent Commit-Reveal Verifiable SecAgg round sum without ever revealing any single
     tenant's update.
"""

from __future__ import annotations

import hashlib
import math
import secrets
import struct
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ed25519

from trustfed.verify.masking import TenantPublicRegistry

SCREEN_SCALE_BITS: int = 14
_SHARE_A_DOMAIN = b"trustfed:l01:share_a:v1"
_SHARE_B_DOMAIN = b"trustfed:l01:share_b:v1"


def expand_screening_share_u64(seed: bytes, numel: int) -> np.ndarray:
    """Deterministically expand a 32-byte `seed_a` via SHAKE-256 into `uint64[numel]`."""
    if len(seed) != 32:
        raise ValueError(f"seed_a must be 32 bytes, got {len(seed)}.")
    if numel < 0:
        raise ValueError(f"numel must be non-negative, got {numel}.")
    if numel == 0:
        return np.zeros(0, dtype=np.uint64)
    digest = hashlib.shake_256(b"trustfed:l01:share_a_prg|" + seed).digest(8 * int(numel))
    return np.frombuffer(digest, dtype="<u8").astype(np.uint64, copy=True)


def quantize_screening_delta(
    flat_params: torch.Tensor,
    global_flat_params: torch.Tensor,
    *,
    scale_bits: int = SCREEN_SCALE_BITS,
) -> np.ndarray:
    """Quantize `flat_params - global_flat_params` into signed `int64` viewed as `uint64`."""
    if scale_bits < 1 or scale_bits > 20:
        raise ValueError(f"scale_bits must be in [1, 20], got {scale_bits}.")
    w_cpu = flat_params.detach().to(device="cpu", dtype=torch.float64).contiguous()
    g_cpu = global_flat_params.detach().to(device="cpu", dtype=torch.float64).contiguous()
    if w_cpu.numel() != g_cpu.numel():
        raise ValueError(
            f"Parameter length mismatch: update={w_cpu.numel()} != global={g_cpu.numel()}."
        )
    delta = w_cpu - g_cpu
    if not torch.isfinite(delta).all():
        raise ValueError("Cannot secret-share screening delta containing NaN or Inf values.")
    scale = float(1 << int(scale_bits))
    q_i64 = np.rint(delta.numpy() * scale).astype(np.int64)
    return q_i64.view(np.uint64)


def _share_a_signing_payload(
    client_id: str,
    round_idx: int,
    num_samples: int,
    numel: int,
    scale_bits: int,
    seed_a: bytes,
) -> bytes:
    cid_bytes = client_id.encode("utf-8")
    return (
        _SHARE_A_DOMAIN
        + struct.pack("!HIIIB", len(cid_bytes), round_idx, max(1, num_samples), numel, scale_bits)
        + cid_bytes
        + seed_a
    )


def _share_b_signing_payload(
    client_id: str,
    round_idx: int,
    num_samples: int,
    numel: int,
    scale_bits: int,
    share_b_bytes: bytes,
) -> bytes:
    cid_bytes = client_id.encode("utf-8")
    digest = hashlib.sha256(share_b_bytes).digest()
    return (
        _SHARE_B_DOMAIN
        + struct.pack("!HIIIB", len(cid_bytes), round_idx, max(1, num_samples), numel, scale_bits)
        + cid_bytes
        + digest
    )


@dataclass(frozen=True)
class ScreeningShareA:
    """PRG-compressed additive Share A intended strictly for Server A (`32-byte seed`)."""

    client_id: str
    round_idx: int
    num_samples: int
    numel: int
    scale_bits: int
    seed_a: bytes
    signature: bytes

    @property
    def wire_bytes(self) -> int:
        return len(self.to_bytes())

    def signing_payload(self) -> bytes:
        return _share_a_signing_payload(
            self.client_id,
            int(self.round_idx),
            int(self.num_samples),
            int(self.numel),
            int(self.scale_bits),
            self.seed_a,
        )

    def expand_u64(self) -> np.ndarray:
        return expand_screening_share_u64(self.seed_a, int(self.numel))

    def to_bytes(self) -> bytes:
        cid_b = self.client_id.encode("utf-8")
        hdr = struct.pack(
            "!HIIIBH",
            len(cid_b),
            int(self.round_idx),
            max(1, int(self.num_samples)),
            int(self.numel),
            int(self.scale_bits),
            len(self.signature),
        )
        return hdr + cid_b + self.seed_a + self.signature

    @classmethod
    def from_bytes(cls, raw: bytes) -> ScreeningShareA:
        cid_len, r_idx, n_samp, numel, s_bits, sig_len = struct.unpack("!HIIIBH", raw[:17])
        pos = 17
        cid = raw[pos : pos + cid_len].decode("utf-8")
        pos += cid_len
        seed_a = raw[pos : pos + 32]
        pos += 32
        sig = raw[pos : pos + sig_len]
        if len(seed_a) != 32 or len(sig) != sig_len:
            raise ValueError("Malformed ScreeningShareA byte framing.")
        return cls(
            client_id=cid,
            round_idx=int(r_idx),
            num_samples=int(n_samp),
            numel=int(numel),
            scale_bits=int(s_bits),
            seed_a=seed_a,
            signature=sig,
        )


@dataclass(frozen=True)
class ScreeningShareB:
    """Additive Share B (`(X - X_A) mod 2^64`) intended strictly for Server B."""

    client_id: str
    round_idx: int
    num_samples: int
    numel: int
    scale_bits: int
    share_b_bytes: bytes
    signature: bytes

    @property
    def share_b_u64(self) -> np.ndarray:
        expected_len = 8 * int(self.numel)
        if len(self.share_b_bytes) != expected_len:
            raise ValueError(
                f"ScreeningShareB byte length {len(self.share_b_bytes)} != {expected_len}."
            )
        return np.frombuffer(self.share_b_bytes, dtype="<u8").astype(np.uint64, copy=True)

    @property
    def wire_bytes(self) -> int:
        return len(self.to_bytes())

    def signing_payload(self) -> bytes:
        return _share_b_signing_payload(
            self.client_id,
            int(self.round_idx),
            int(self.num_samples),
            int(self.numel),
            int(self.scale_bits),
            self.share_b_bytes,
        )

    def to_bytes(self) -> bytes:
        cid_b = self.client_id.encode("utf-8")
        hdr = struct.pack(
            "!HIIIBHI",
            len(cid_b),
            int(self.round_idx),
            max(1, int(self.num_samples)),
            int(self.numel),
            int(self.scale_bits),
            len(self.signature),
            len(self.share_b_bytes),
        )
        return hdr + cid_b + self.share_b_bytes + self.signature

    @classmethod
    def from_bytes(cls, raw: bytes) -> ScreeningShareB:
        cid_len, r_idx, n_samp, numel, s_bits, sig_len, sb_len = struct.unpack("!HIIIBHI", raw[:21])
        pos = 21
        cid = raw[pos : pos + cid_len].decode("utf-8")
        pos += cid_len
        sb = raw[pos : pos + sb_len]
        pos += sb_len
        sig = raw[pos : pos + sig_len]
        if len(sb) != sb_len or len(sig) != sig_len:
            raise ValueError("Malformed ScreeningShareB byte framing.")
        return cls(
            client_id=cid,
            round_idx=int(r_idx),
            num_samples=int(n_samp),
            numel=int(numel),
            scale_bits=int(s_bits),
            share_b_bytes=sb,
            signature=sig,
        )


def _coerce_ed25519_pub(
    pub_ed: ed25519.Ed25519PublicKey | bytes,
) -> ed25519.Ed25519PublicKey:
    if isinstance(pub_ed, (bytes, bytearray)):
        return ed25519.Ed25519PublicKey.from_public_bytes(bytes(pub_ed))
    return pub_ed


def verify_screening_share_a(
    share: ScreeningShareA,
    pub_ed: ed25519.Ed25519PublicKey | bytes,
) -> bool:
    """Verify Ed25519 signature and lengths on `ScreeningShareA`."""
    if len(share.seed_a) != 32:
        return False
    try:
        _coerce_ed25519_pub(pub_ed).verify(share.signature, share.signing_payload())
        return True
    except (InvalidSignature, ValueError):
        return False


def verify_screening_share_b(
    share: ScreeningShareB,
    pub_ed: ed25519.Ed25519PublicKey | bytes,
) -> bool:
    """Verify Ed25519 signature and payload length on `ScreeningShareB`."""
    if len(share.share_b_bytes) != 8 * int(share.numel):
        return False
    try:
        _coerce_ed25519_pub(pub_ed).verify(share.signature, share.signing_payload())
        return True
    except (InvalidSignature, ValueError):
        return False


def create_screening_shares(
    client_id: str,
    flat_params: torch.Tensor,
    global_flat_params: torch.Tensor,
    *,
    num_samples: int,
    round_idx: int,
    ed25519_private: ed25519.Ed25519PrivateKey,
    scale_bits: int = SCREEN_SCALE_BITS,
    seed_a: bytes | None = None,
    insecure_deterministic_seed: int | None = None,
) -> tuple[ScreeningShareA, ScreeningShareB]:
    """Split a tenant's delta `flat_params - global_flat_params` into two signed shares."""
    eff_samples = max(1, int(num_samples))
    if seed_a is not None:
        eff_seed_a = bytes(seed_a)
    elif insecure_deterministic_seed is not None:
        eff_seed_a = hashlib.sha256(
            f"trustfed:l01:seed_a:{int(insecure_deterministic_seed)}:"
            f"{str(client_id)}:{int(round_idx)}".encode()
        ).digest()
    else:
        eff_seed_a = secrets.token_bytes(32)

    x_u64 = quantize_screening_delta(flat_params, global_flat_params, scale_bits=int(scale_bits))
    numel = int(x_u64.size)
    x_a = expand_screening_share_u64(eff_seed_a, numel)
    x_b = np.subtract(x_u64, x_a, dtype=np.uint64)
    share_b_bytes = x_b.astype("<u8", copy=False).tobytes()

    payload_a = _share_a_signing_payload(
        str(client_id), int(round_idx), eff_samples, numel, int(scale_bits), eff_seed_a
    )
    sig_a = ed25519_private.sign(payload_a)

    payload_b = _share_b_signing_payload(
        str(client_id), int(round_idx), eff_samples, numel, int(scale_bits), share_b_bytes
    )
    sig_b = ed25519_private.sign(payload_b)

    return (
        ScreeningShareA(
            client_id=str(client_id),
            round_idx=int(round_idx),
            num_samples=eff_samples,
            numel=numel,
            scale_bits=int(scale_bits),
            seed_a=eff_seed_a,
            signature=sig_a,
        ),
        ScreeningShareB(
            client_id=str(client_id),
            round_idx=int(round_idx),
            num_samples=eff_samples,
            numel=numel,
            scale_bits=int(scale_bits),
            share_b_bytes=share_b_bytes,
            signature=sig_b,
        ),
    )


@dataclass(frozen=True)
class MatrixBeaverShare:
    """One server's additive share `(U_s, W_s)` of a Matrix Beaver Triple `W = U @ U.T`."""

    u_share: np.ndarray
    w_share: np.ndarray


def generate_matrix_beaver_triples(
    k: int,
    d: int,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[MatrixBeaverShare, MatrixBeaverShare]:
    """Generate correlated 2PC Matrix Beaver triple shares modulo `2^64`."""
    if k < 1 or d < 0:
        raise ValueError(f"Invalid MatrixBeaverTriple dimensions k={k}, d={d}.")
    eff_rng = rng if rng is not None else np.random.default_rng(secrets.randbits(128))
    high = 1 << 64
    u_a = eff_rng.integers(0, high, size=(k, d), dtype=np.uint64)
    u_b = eff_rng.integers(0, high, size=(k, d), dtype=np.uint64)
    u_full = (u_a + u_b).astype(np.uint64)
    w_full = (u_full @ u_full.T).astype(np.uint64)
    w_a = eff_rng.integers(0, high, size=(k, k), dtype=np.uint64)
    w_b = (w_full - w_a).astype(np.uint64)
    return MatrixBeaverShare(u_share=u_a, w_share=w_a), MatrixBeaverShare(u_share=u_b, w_share=w_b)


class ScreeningServerA:
    """Isolated non-colluding Helper Server A holding ONLY PRG-compressed Share A seeds."""

    def __init__(self) -> None:
        self._shares_a: dict[int, dict[str, ScreeningShareA]] = {}
        self._cached_x_a: dict[int, dict[str, np.ndarray]] = {}
        self._cached_ordered: dict[int, tuple[str, ...]] = {}
        self._cached_triples: dict[int, MatrixBeaverShare] = {}

    def receive_share(
        self,
        share_a: ScreeningShareA,
        registry: TenantPublicRegistry | None = None,
    ) -> None:
        """Accept and optionally verify one tenant's Share A for `share_a.round_idx`."""
        if registry is not None:
            pub = registry.ed25519_public.get(share_a.client_id)
            if pub is None or not verify_screening_share_a(share_a, pub):
                raise RuntimeError(
                    f"Invalid Ed25519 signature on Share A for '{share_a.client_id}'."
                )
        self._shares_a.setdefault(int(share_a.round_idx), {})[share_a.client_id] = share_a

    def get_round_metadata(self, round_idx: int) -> dict[str, tuple[int, int, int, int]]:
        """Return `{client_id: (num_samples, numel, scale_bits, wire_bytes)}` without secrets."""
        bucket = self._shares_a.get(int(round_idx), {})
        return {
            cid: (s.num_samples, s.numel, s.scale_bits, s.wire_bytes)
            for cid, s in sorted(bucket.items())
        }

    def compute_beaver_masked_a(
        self,
        round_idx: int,
        ordered_ids: Sequence[str],
        triple_a: MatrixBeaverShare,
    ) -> np.ndarray:
        """Expand `X_A` locally from seeds and return uniformly blinded `E_A = X_A - U_A`."""
        r_idx = int(round_idx)
        bucket = self._shares_a.get(r_idx, {})
        missing = [cid for cid in ordered_ids if cid not in bucket]
        if missing:
            raise RuntimeError(f"Server A missing Share A for round {r_idx}: {missing}.")
        numels = {bucket[cid].numel for cid in ordered_ids}
        s_bits = {bucket[cid].scale_bits for cid in ordered_ids}
        if len(numels) != 1 or len(s_bits) != 1:
            raise RuntimeError(f"Inconsistent numel/scale_bits on Server A for round {r_idx}.")

        expanded = {cid: bucket[cid].expand_u64() for cid in ordered_ids}
        x_a_mat = np.stack([expanded[cid] for cid in ordered_ids], axis=0).astype(np.uint64)
        self._cached_x_a[r_idx] = expanded
        self._cached_ordered[r_idx] = tuple(ordered_ids)
        self._cached_triples[r_idx] = triple_a
        return np.subtract(x_a_mat, triple_a.u_share, dtype=np.uint64)

    def compute_gram_share_a(self, round_idx: int, e_opened: np.ndarray) -> np.ndarray:
        """Evaluate Server A's additive share `G_A` of the exact Gram matrix `X @ X.T`."""
        r_idx = int(round_idx)
        triple_a = self._cached_triples[r_idx]
        u_a = triple_a.u_share
        e_u64 = e_opened.astype(np.uint64, copy=False)
        return (triple_a.w_share + (e_u64 @ u_a.T) + (u_a @ e_u64.T) + (e_u64 @ e_u64.T)).astype(
            np.uint64
        )

    def compute_cohort_aggregate_share_a(
        self,
        round_idx: int,
        accepted_ids: Sequence[str],
    ) -> tuple[np.ndarray, int]:
        """Compute ONLY Server A's share of the accepted cohort weighted sum, then clear cache."""
        r_idx = int(round_idx)
        bucket = self._shares_a.get(r_idx, {})
        expanded = self._cached_x_a.get(r_idx) or {
            cid: bucket[cid].expand_u64() for cid in accepted_ids
        }
        first_cid = accepted_ids[0]
        numel = int(bucket[first_cid].numel)
        z_a = np.zeros(numel, dtype=np.uint64)
        total_samples = 0
        for cid in accepted_ids:
            n_i = max(1, int(bucket[cid].num_samples))
            total_samples += n_i
            z_a = (z_a + (np.uint64(n_i) * expanded[cid])).astype(np.uint64)
        self.clear_round(r_idx)
        return z_a, int(total_samples)

    def clear_round(self, round_idx: int) -> None:
        r_idx = int(round_idx)
        self._shares_a.pop(r_idx, None)
        self._cached_x_a.pop(r_idx, None)
        self._cached_ordered.pop(r_idx, None)
        self._cached_triples.pop(r_idx, None)


class ScreeningServerB:
    """Primary Aggregator Server B holding ONLY `Share B` (`(X - X_A) mod 2^64`)."""

    def __init__(self) -> None:
        self._shares_b: dict[int, dict[str, ScreeningShareB]] = {}
        self._cached_x_b: dict[int, dict[str, np.ndarray]] = {}
        self._cached_triples: dict[int, MatrixBeaverShare] = {}

    def receive_share(
        self,
        share_b: ScreeningShareB,
        registry: TenantPublicRegistry | None = None,
    ) -> None:
        """Accept and optionally verify one tenant's Share B for `share_b.round_idx`."""
        if registry is not None:
            pub = registry.ed25519_public.get(share_b.client_id)
            if pub is None or not verify_screening_share_b(share_b, pub):
                raise RuntimeError(
                    f"Invalid Ed25519 signature on Share B for '{share_b.client_id}'."
                )
        self._shares_b.setdefault(int(share_b.round_idx), {})[share_b.client_id] = share_b

    def has_round_shares(self, round_idx: int) -> bool:
        return bool(self._shares_b.get(int(round_idx)))

    def client_ids_for_round(self, round_idx: int) -> list[str]:
        return sorted(self._shares_b.get(int(round_idx), {}).keys())

    def compute_beaver_masked_b(
        self,
        round_idx: int,
        ordered_ids: Sequence[str],
        triple_b: MatrixBeaverShare,
    ) -> np.ndarray:
        """Load `X_B` shares and return uniformly blinded `E_B = X_B - U_B`."""
        r_idx = int(round_idx)
        bucket = self._shares_b.get(r_idx, {})
        missing = [cid for cid in ordered_ids if cid not in bucket]
        if missing:
            raise RuntimeError(f"Server B missing Share B for round {r_idx}: {missing}.")
        numels = {bucket[cid].numel for cid in ordered_ids}
        s_bits = {bucket[cid].scale_bits for cid in ordered_ids}
        if len(numels) != 1 or len(s_bits) != 1:
            raise RuntimeError(f"Inconsistent numel/scale_bits on Server B for round {r_idx}.")

        decoded = {cid: bucket[cid].share_b_u64 for cid in ordered_ids}
        x_b_mat = np.stack([decoded[cid] for cid in ordered_ids], axis=0).astype(np.uint64)
        self._cached_x_b[r_idx] = decoded
        self._cached_triples[r_idx] = triple_b
        return np.subtract(x_b_mat, triple_b.u_share, dtype=np.uint64)

    def compute_gram_share_b(self, round_idx: int, e_opened: np.ndarray) -> np.ndarray:
        """Evaluate Server B's additive share `G_B` of the exact Gram matrix `X @ X.T`."""
        r_idx = int(round_idx)
        triple_b = self._cached_triples[r_idx]
        u_b = triple_b.u_share
        e_u64 = e_opened.astype(np.uint64, copy=False)
        return (triple_b.w_share + (e_u64 @ u_b.T) + (u_b @ e_u64.T)).astype(np.uint64)

    def combine_cohort_aggregate_delta(
        self,
        round_idx: int,
        accepted_ids: Sequence[str],
        z_a: np.ndarray,
        total_samples_a: int,
        *,
        scale_bits: int | None = None,
    ) -> torch.Tensor:
        """Combine `z_a + z_b` over accepted cohort ONLY and return float32 mean delta."""
        r_idx = int(round_idx)
        bucket = self._shares_b.get(r_idx, {})
        decoded = self._cached_x_b.get(r_idx) or {
            cid: bucket[cid].share_b_u64 for cid in accepted_ids
        }
        first_cid = accepted_ids[0]
        numel = int(bucket[first_cid].numel)
        eff_scale_bits = int(scale_bits if scale_bits is not None else bucket[first_cid].scale_bits)

        z_b = np.zeros(numel, dtype=np.uint64)
        total_samples_b = 0
        for cid in accepted_ids:
            n_i = max(1, int(bucket[cid].num_samples))
            total_samples_b += n_i
            z_b = (z_b + (np.uint64(n_i) * decoded[cid])).astype(np.uint64)

        if int(total_samples_b) != int(total_samples_a):
            raise RuntimeError(
                f"Cohort total sample count mismatch between Server A ({total_samples_a}) "
                f"and Server B ({total_samples_b})."
            )
        z_full = (z_a.astype(np.uint64) + z_b).astype(np.uint64)
        z_signed = z_full.view(np.int64)
        denom = float(1 << eff_scale_bits) * float(max(1, total_samples_b))
        agg_delta = z_signed.astype(np.float64) / denom
        self.clear_round(r_idx)
        return torch.from_numpy(agg_delta.astype(np.float32))

    def clear_round(self, round_idx: int) -> None:
        r_idx = int(round_idx)
        self._shares_b.pop(r_idx, None)
        self._cached_x_b.pop(r_idx, None)
        self._cached_triples.pop(r_idx, None)


def screen_from_gram_matrix(
    client_ids: Sequence[str],
    gram_float: np.ndarray,
    *,
    max_norm_factor: float = 2.5,
    min_cosine_to_median: float = 0.0,
    min_peer_cosine: float = -0.05,
) -> tuple[
    list[str],
    list[str],
    dict[str, float],
    dict[str, float],
    dict[str, float],
    list[str],
]:
    """Perform magnitude-bounded cosine clique screening solely from the `K x K` Gram matrix."""
    k = len(client_ids)
    if k == 0:
        raise ValueError("screen_from_gram_matrix requires at least one client.")
    gram_sym = 0.5 * (gram_float + gram_float.T)
    diag = np.maximum(0.0, np.diag(gram_sym))
    norms = np.sqrt(diag)
    positive_norms = norms[norms > 1e-12]
    r_med = float(np.median(positive_norms)) if len(positive_norms) > 0 else 1.0
    norm_upper = float(max_norm_factor) * r_med

    norm_valid_indices = [i for i in range(k) if 1e-12 < norms[i] <= norm_upper]
    if not norm_valid_indices:
        closest = int(np.argmin(np.abs(norms - r_med)))
        norm_valid_indices = [closest]

    denom = np.outer(norms, norms)
    cos_mat = np.zeros((k, k), dtype=np.float64)
    valid_pair = denom > 1e-24
    cos_mat[valid_pair] = gram_sym[valid_pair] / denom[valid_pair]
    cos_mat = np.clip(cos_mat, -1.0, 1.0)
    for i in range(k):
        cos_mat[i, i] = 1.0 if norms[i] > 1e-12 else 0.0

    k_peers = max(1, k // 2)
    peer_scores: list[float] = []
    for i in range(k):
        row = np.delete(cos_mat[i], i)
        if len(row) > 0:
            top_p = np.sort(row)[-min(len(row), k_peers) :]
            peer_scores.append(float(np.mean(top_p)))
        else:
            peer_scores.append(1.0)

    # Identify majority core clique among magnitude-valid peers purely via pairwise cosines
    k_v = max(1, len(norm_valid_indices) // 2)
    v_peer: dict[int, float] = {}
    for idx in norm_valid_indices:
        peers = [cos_mat[idx, j] for j in norm_valid_indices if j != idx]
        if peers:
            p_arr = np.sort(np.asarray(peers, dtype=np.float64))
            v_peer[idx] = float(np.mean(p_arr[-min(len(p_arr), k_v) :]))
        else:
            v_peer[idx] = 1.0

    core_size = min(len(norm_valid_indices), (len(norm_valid_indices) // 2) + 1)
    ranked_v = sorted(norm_valid_indices, key=lambda idx: v_peer[idx], reverse=True)
    core_indices = sorted(ranked_v[:core_size])
    core_sub = cos_mat[np.ix_(core_indices, core_indices)]
    core_norm = float(math.sqrt(max(0.0, float(np.sum(core_sub)))))

    cos_to_core: list[float] = []
    for i in range(k):
        if norms[i] > 1e-12 and core_norm > 1e-12:
            c_val = float(np.sum(cos_mat[i, core_indices]) / core_norm)
            cos_to_core.append(max(-1.0, min(1.0, c_val)))
        else:
            cos_to_core.append(0.0)

    valid_set = set(norm_valid_indices)
    accepted_idx: list[int] = []
    rejected_idx: list[int] = []
    for i in range(k):
        is_norm_ok = i in valid_set
        is_dir_ok = cos_to_core[i] >= float(min_cosine_to_median) and peer_scores[i] >= float(
            min_peer_cosine
        )
        if is_norm_ok and is_dir_ok:
            accepted_idx.append(i)
        else:
            rejected_idx.append(i)

    if not accepted_idx:
        best_idx = int(np.argmax(cos_to_core))
        accepted_idx = [best_idx]
        rejected_idx = [i for i in range(k) if i != best_idx]

    return (
        [str(client_ids[i]) for i in accepted_idx],
        [str(client_ids[i]) for i in rejected_idx],
        {str(client_ids[i]): float(norms[i]) for i in range(k)},
        {str(client_ids[i]): float(cos_to_core[i]) for i in range(k)},
        {str(client_ids[i]): float(peer_scores[i]) for i in range(k)},
        [str(client_ids[i]) for i in core_indices],
    )


@dataclass
class TwoServerScreenOutcome:
    """Result returned by `TwoServerSecureScreener`."""

    round_idx: int
    accepted_clients: list[str]
    rejected_clients: list[str]
    norms: dict[str, float]
    cos_to_core: dict[str, float]
    peer_cosines: dict[str, float]
    core_clique: list[str]
    gram_matrix: np.ndarray
    aggregate_delta_2pc: torch.Tensor
    screen_time_ms: float
    share_a_bytes_per_tenant: int
    share_b_bytes_per_tenant: int
    s2s_bytes_per_tenant: int
    last_opened_e_sample: np.ndarray | None = field(default=None, repr=False)


class TwoServerSecureScreener:
    """Byzantine screening engine executing 2PC Matrix Beaver Gram evaluation across A & B."""

    def __init__(
        self,
        *,
        max_norm_factor: float = 2.5,
        min_cosine_to_median: float = 0.0,
        min_peer_cosine: float = -0.05,
        scale_bits: int = SCREEN_SCALE_BITS,
    ) -> None:
        if float(max_norm_factor) <= 1.0:
            raise ValueError(f"max_norm_factor must be > 1.0, got {max_norm_factor}.")
        self.max_norm_factor = float(max_norm_factor)
        self.min_cosine_to_median = float(min_cosine_to_median)
        self.min_peer_cosine = float(min_peer_cosine)
        self.scale_bits = int(scale_bits)

    def screen_round(
        self,
        server_a: ScreeningServerA,
        server_b: ScreeningServerB,
        round_idx: int,
        client_ids: Sequence[str],
        *,
        rng: np.random.Generator | None = None,
        record_audit_views: bool = False,
    ) -> TwoServerScreenOutcome:
        """Execute 2PC Gram reconstruction + screening + cohort aggregate recovery."""
        t0 = time.perf_counter()
        r_idx = int(round_idx)
        ordered = tuple(sorted(str(cid) for cid in client_ids))
        meta_a = server_a.get_round_metadata(r_idx)
        b_bucket = server_b._shares_b.get(r_idx, {})

        for cid in ordered:
            if cid not in meta_a or cid not in b_bucket:
                raise RuntimeError(f"Missing share for '{cid}' in round {r_idx}.")
            sa_n, sa_d, sa_bits, _ = meta_a[cid]
            sb = b_bucket[cid]
            if sa_n != sb.num_samples or sa_d != sb.numel or sa_bits != sb.scale_bits:
                raise RuntimeError(f"Share A / Share B metadata mismatch for '{cid}'.")

        first_sb = b_bucket[ordered[0]]
        k = len(ordered)
        d = int(first_sb.numel)
        eff_scale_bits = int(first_sb.scale_bits)

        triple_a, triple_b = generate_matrix_beaver_triples(k, d, rng=rng)
        e_a = server_a.compute_beaver_masked_a(r_idx, ordered, triple_a)
        e_b = server_b.compute_beaver_masked_b(r_idx, ordered, triple_b)
        e_opened = (e_a + e_b).astype(np.uint64)

        g_a = server_a.compute_gram_share_a(r_idx, e_opened)
        g_b = server_b.compute_gram_share_b(r_idx, e_opened)
        gram_u64 = (g_a + g_b).astype(np.uint64)
        gram_i64 = gram_u64.view(np.int64)
        denom = float(1 << eff_scale_bits) ** 2
        gram_float = gram_i64.astype(np.float64) / denom

        accepted, rejected, norms, cos_to_core, peer_cos, core_clique = screen_from_gram_matrix(
            ordered,
            gram_float,
            max_norm_factor=self.max_norm_factor,
            min_cosine_to_median=self.min_cosine_to_median,
            min_peer_cosine=self.min_peer_cosine,
        )

        z_a, total_samples_a = server_a.compute_cohort_aggregate_share_a(r_idx, accepted)
        agg_delta_2pc = server_b.combine_cohort_aggregate_delta(
            r_idx,
            accepted,
            z_a,
            total_samples_a,
            scale_bits=eff_scale_bits,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        share_a_bytes = int(sum(meta_a[c][3] for c in ordered) / max(1, k))
        share_b_bytes = int(sum(b_bucket[c].wire_bytes for c in ordered) / max(1, k))
        # S2S exchange per tenant: E_A (8*d) + E_B (8*d) + G_A (8*k) + Z_A (8*d/k)
        s2s_bytes = int(8 * d + 8 * d + 8 * k + (8 * d) // max(1, k))

        return TwoServerScreenOutcome(
            round_idx=r_idx,
            accepted_clients=accepted,
            rejected_clients=rejected,
            norms=norms,
            cos_to_core=cos_to_core,
            peer_cosines=peer_cos,
            core_clique=core_clique,
            gram_matrix=gram_float,
            aggregate_delta_2pc=agg_delta_2pc,
            screen_time_ms=float(elapsed_ms),
            share_a_bytes_per_tenant=share_a_bytes,
            share_b_bytes_per_tenant=share_b_bytes,
            s2s_bytes_per_tenant=s2s_bytes,
            last_opened_e_sample=e_opened.copy() if record_audit_views else None,
        )

    def screen_shares(
        self,
        shares_a: Mapping[str, ScreeningShareA],
        shares_b: Mapping[str, ScreeningShareB],
        *,
        registry: TenantPublicRegistry | None = None,
        round_idx: int,
        rng: np.random.Generator | None = None,
        record_audit_views: bool = False,
    ) -> TwoServerScreenOutcome:
        """Convenience wrapper instantiating ephemeral isolated Server A and Server B."""
        server_a = ScreeningServerA()
        server_b = ScreeningServerB()
        ordered = tuple(sorted(shares_a.keys()))
        if set(ordered) != set(shares_b.keys()):
            raise RuntimeError("Client set mismatch between Share A and Share B maps.")
        for cid in ordered:
            server_a.receive_share(shares_a[cid], registry=registry)
            server_b.receive_share(shares_b[cid], registry=registry)
        return self.screen_round(
            server_a,
            server_b,
            round_idx=int(round_idx),
            client_ids=ordered,
            rng=rng,
            record_audit_views=record_audit_views,
        )


__all__ = [
    "MatrixBeaverShare",
    "SCREEN_SCALE_BITS",
    "ScreeningServerA",
    "ScreeningServerB",
    "ScreeningShareA",
    "ScreeningShareB",
    "TwoServerScreenOutcome",
    "TwoServerSecureScreener",
    "create_screening_shares",
    "expand_screening_share_u64",
    "generate_matrix_beaver_triples",
    "quantize_screening_delta",
    "screen_from_gram_matrix",
    "verify_screening_share_a",
    "verify_screening_share_b",
]
