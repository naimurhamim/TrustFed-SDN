"""Public-coin linear homomorphic checksums, commit-reveal beacons, and Ed25519 signatures.

Provides collusion-resistant value-level aggregation integrity (`L-02` upgrade of `Step 06`):
  - Eliminates any shared static `group_key` (vulnerable to `server + 1 colluder` leakage).
  - Phase 1: Each tenant commits `beacon_commit = SHA-256(..., beacon_share)` alongside its
    masked update and Ed25519 signature.
  - Phase 1.5: The aggregator server locks `merkle_root` and `aggregate_sha256 = SHA-256(S)`.
  - Phase 2: Honest tenants verify their Merkle inclusion and the locked commitment before
    revealing their random 32-byte `beacon_share`, yielding an unbiasable public-coin
    `challenge_seed` -> `(a_1, a_2) in Z_{p1}^d x Z_{p2}^d` (`p1 = 2^31 - 1`, `p2 = 2^31 - 19`,
    combined soundness <= 2^-62). Each tenant then signs a `TenantChecksumAttestation`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ed25519

PRIME_1: int = (1 << 31) - 1  # 2,147,483,647 (Mersenne prime M31)
PRIME_2: int = (1 << 31) - 19  # 2,147,483,629


def compute_beacon_commit(client_id: str, round_idx: int, beacon_share: bytes) -> bytes:
    """Compute canonical SHA-256 Phase-1 commitment binding a tenant's round beacon share."""
    payload = (
        b"trustfed:beacon_commit:v2|"
        + str(client_id).encode("utf-8")
        + b"|"
        + str(int(round_idx)).encode("utf-8")
        + b"|"
        + bytes(beacon_share)
    )
    return hashlib.sha256(payload).digest()


def compute_aggregate_sha256(unmasked_sum_int: torch.Tensor) -> bytes:
    """Compute canonical SHA-256 digest over the centered `int64` unmasked aggregate vector."""
    arr = unmasked_sum_int.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy()
    raw = np.ascontiguousarray(arr.astype("<i8", copy=False)).tobytes()
    return hashlib.sha256(b"trustfed:agg_sum:v2|" + raw).digest()


def derive_public_coin_seed(
    *,
    round_idx: int,
    merkle_root: bytes,
    aggregate_sha256: bytes,
    beacon_shares: Sequence[tuple[str, bytes]],
) -> bytes:
    """Combine all tenant beacon shares and locked server digest into a 32-byte public coin."""
    if not beacon_shares:
        raise ValueError("derive_public_coin_seed requires at least one beacon share.")
    h = hashlib.sha256()
    h.update(b"trustfed:public-coin:v2|")
    h.update(str(int(round_idx)).encode("utf-8"))
    h.update(b"|")
    h.update(bytes(merkle_root))
    h.update(bytes(aggregate_sha256))
    for cid, share in sorted(beacon_shares, key=lambda item: str(item[0])):
        h.update(b"|")
        h.update(str(cid).encode("utf-8"))
        h.update(b":")
        h.update(bytes(share))
    return h.digest()


def derive_challenge_vectors(
    challenge_seed: bytes,
    round_idx: int,
    numel: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand 32-byte `challenge_seed` into challenge vectors `(a1, a2)` in Z_{p1}^d x Z_{p2}^d."""
    if numel <= 0:
        raise ValueError(f"numel must be > 0, got {numel}.")
    key = bytes(challenge_seed)
    seed_1 = hmac.new(key, f"chk1:round={int(round_idx)}".encode(), hashlib.sha256).digest()
    seed_2 = hmac.new(key, f"chk2:round={int(round_idx)}".encode(), hashlib.sha256).digest()

    raw_1 = hashlib.shake_256(seed_1).digest(int(numel) * 4)
    raw_2 = hashlib.shake_256(seed_2).digest(int(numel) * 4)

    arr_1 = (np.frombuffer(raw_1, dtype=np.uint32).astype(np.int64) % PRIME_1).copy()
    arr_2 = (np.frombuffer(raw_2, dtype=np.uint32).astype(np.int64) % PRIME_2).copy()
    return torch.from_numpy(arr_1), torch.from_numpy(arr_2)


def compute_linear_checksums(
    int_vec: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
) -> tuple[int, int]:
    """Compute `( <a1, int_vec> mod p1, <a2, int_vec> mod p2 )` without `int64` overflow."""
    vec_cpu = int_vec.detach().to(device="cpu", dtype=torch.int64).contiguous()
    v1 = torch.remainder(vec_cpu, PRIME_1)
    v2 = torch.remainder(vec_cpu, PRIME_2)

    prod1 = torch.remainder(v1 * a1, PRIME_1)
    prod2 = torch.remainder(v2 * a2, PRIME_2)

    c1 = int(torch.remainder(prod1.sum(), PRIME_1).item())
    c2 = int(torch.remainder(prod2.sum(), PRIME_2).item())
    return c1, c2


@dataclass(frozen=True)
class TenantCommitmentHeader:
    """Phase-1 signed commitment header binding masked update and hidden beacon commitment."""

    client_id: str
    round_idx: int
    nonce: bytes  # 16 bytes unique per (client_id, round_idx)
    num_samples: int
    masked_payload_sha256: bytes  # 32 bytes
    beacon_commit: bytes  # 32 bytes SHA-256 of tenant's round beacon share
    commitment_hash: bytes  # 32 bytes SHA-256 of canonical unsigned Phase-1 body
    signature: bytes  # 64 bytes Ed25519 signature over canonical commitment_hash

    def unsigned_body_bytes(self) -> bytes:
        """Canonical byte encoding of unsigned Phase-1 header fields."""
        payload = {
            "client_id": self.client_id,
            "round_idx": int(self.round_idx),
            "nonce_hex": self.nonce.hex(),
            "num_samples": int(self.num_samples),
            "masked_payload_sha256": self.masked_payload_sha256.hex(),
            "beacon_commit_hex": self.beacon_commit.hex(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def leaf_bytes(self) -> bytes:
        """Canonical leaf byte string committed into the server's Merkle tree."""
        return self.unsigned_body_bytes() + b"|" + self.commitment_hash + b"|" + self.signature

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "round_idx": int(self.round_idx),
            "nonce_hex": self.nonce.hex(),
            "num_samples": int(self.num_samples),
            "masked_payload_sha256": self.masked_payload_sha256.hex(),
            "beacon_commit_hex": self.beacon_commit.hex(),
            "commitment_hash_hex": self.commitment_hash.hex(),
            "signature_hex": self.signature.hex(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TenantCommitmentHeader:
        return cls(
            client_id=str(data["client_id"]),
            round_idx=int(data["round_idx"]),
            nonce=bytes.fromhex(str(data["nonce_hex"])),
            num_samples=int(data["num_samples"]),
            masked_payload_sha256=bytes.fromhex(str(data["masked_payload_sha256"])),
            beacon_commit=bytes.fromhex(str(data["beacon_commit_hex"])),
            commitment_hash=bytes.fromhex(str(data["commitment_hash_hex"])),
            signature=bytes.fromhex(str(data["signature_hex"])),
        )

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> TenantCommitmentHeader:
        return cls.from_dict(json.loads(raw.decode("utf-8")))


def sign_commitment_header(
    *,
    client_id: str,
    round_idx: int,
    nonce: bytes,
    num_samples: int,
    masked_wire_bytes: bytes,
    beacon_commit: bytes,
    ed25519_private: ed25519.Ed25519PrivateKey,
) -> TenantCommitmentHeader:
    """Create and sign a Phase-1 `TenantCommitmentHeader` using Ed25519."""
    masked_sha = hashlib.sha256(masked_wire_bytes).digest()
    draft = TenantCommitmentHeader(
        client_id=str(client_id),
        round_idx=int(round_idx),
        nonce=bytes(nonce),
        num_samples=int(num_samples),
        masked_payload_sha256=masked_sha,
        beacon_commit=bytes(beacon_commit),
        commitment_hash=b"",
        signature=b"",
    )
    body = draft.unsigned_body_bytes()
    commit_hash = hashlib.sha256(b"trustfed:commit:v2|" + body).digest()
    sig_msg = b"trustfed:ed25519:v2|" + commit_hash
    signature = ed25519_private.sign(sig_msg)
    return TenantCommitmentHeader(
        client_id=draft.client_id,
        round_idx=draft.round_idx,
        nonce=draft.nonce,
        num_samples=draft.num_samples,
        masked_payload_sha256=draft.masked_payload_sha256,
        beacon_commit=draft.beacon_commit,
        commitment_hash=commit_hash,
        signature=signature,
    )


def verify_commitment_header_signature(
    header: TenantCommitmentHeader,
    ed25519_public_bytes: bytes,
) -> bool:
    """Verify Phase-1 commitment digest integrity and Ed25519 signature."""
    body = header.unsigned_body_bytes()
    expected_commit = hashlib.sha256(b"trustfed:commit:v2|" + body).digest()
    if header.commitment_hash != expected_commit:
        return False
    sig_msg = b"trustfed:ed25519:v2|" + expected_commit
    pub_key = ed25519.Ed25519PublicKey.from_public_bytes(ed25519_public_bytes)
    try:
        pub_key.verify(header.signature, sig_msg)
    except InvalidSignature:
        return False
    return True


@dataclass(frozen=True)
class TenantBeaconReveal:
    """Phase-2 signed reveal of a tenant's beacon share after server locks aggregate digest."""

    client_id: str
    round_idx: int
    merkle_root: bytes
    aggregate_sha256: bytes
    beacon_share: bytes
    signature: bytes

    def unsigned_body_bytes(self) -> bytes:
        payload = {
            "client_id": self.client_id,
            "round_idx": int(self.round_idx),
            "merkle_root_hex": self.merkle_root.hex(),
            "aggregate_sha256_hex": self.aggregate_sha256.hex(),
            "beacon_share_hex": self.beacon_share.hex(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "round_idx": int(self.round_idx),
            "merkle_root_hex": self.merkle_root.hex(),
            "aggregate_sha256_hex": self.aggregate_sha256.hex(),
            "beacon_share_hex": self.beacon_share.hex(),
            "signature_hex": self.signature.hex(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TenantBeaconReveal:
        return cls(
            client_id=str(data["client_id"]),
            round_idx=int(data["round_idx"]),
            merkle_root=bytes.fromhex(str(data["merkle_root_hex"])),
            aggregate_sha256=bytes.fromhex(str(data["aggregate_sha256_hex"])),
            beacon_share=bytes.fromhex(str(data["beacon_share_hex"])),
            signature=bytes.fromhex(str(data["signature_hex"])),
        )

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> TenantBeaconReveal:
        return cls.from_dict(json.loads(raw.decode("utf-8")))


def sign_beacon_reveal(
    *,
    client_id: str,
    round_idx: int,
    merkle_root: bytes,
    aggregate_sha256: bytes,
    beacon_share: bytes,
    ed25519_private: ed25519.Ed25519PrivateKey,
) -> TenantBeaconReveal:
    """Sign a Phase-2 `TenantBeaconReveal` bound to `merkle_root` and `aggregate_sha256`."""
    draft = TenantBeaconReveal(
        client_id=str(client_id),
        round_idx=int(round_idx),
        merkle_root=bytes(merkle_root),
        aggregate_sha256=bytes(aggregate_sha256),
        beacon_share=bytes(beacon_share),
        signature=b"",
    )
    msg = b"trustfed:beacon_reveal:v2|" + draft.unsigned_body_bytes()
    sig = ed25519_private.sign(msg)
    return TenantBeaconReveal(
        client_id=draft.client_id,
        round_idx=draft.round_idx,
        merkle_root=draft.merkle_root,
        aggregate_sha256=draft.aggregate_sha256,
        beacon_share=draft.beacon_share,
        signature=sig,
    )


def verify_beacon_reveal_signature(
    reveal: TenantBeaconReveal,
    ed25519_public_bytes: bytes,
) -> bool:
    """Verify Ed25519 signature over `TenantBeaconReveal`."""
    msg = b"trustfed:beacon_reveal:v2|" + reveal.unsigned_body_bytes()
    pub_key = ed25519.Ed25519PublicKey.from_public_bytes(ed25519_public_bytes)
    try:
        pub_key.verify(reveal.signature, msg)
    except InvalidSignature:
        return False
    return True


@dataclass(frozen=True)
class TenantChecksumAttestation:
    """Phase-2b signed linear checksums evaluated under the unbiasable public-coin challenge."""

    client_id: str
    round_idx: int
    merkle_root: bytes
    aggregate_sha256: bytes
    challenge_seed: bytes
    checksum_1: int
    checksum_2: int
    signature: bytes

    def unsigned_body_bytes(self) -> bytes:
        payload = {
            "client_id": self.client_id,
            "round_idx": int(self.round_idx),
            "merkle_root_hex": self.merkle_root.hex(),
            "aggregate_sha256_hex": self.aggregate_sha256.hex(),
            "challenge_seed_hex": self.challenge_seed.hex(),
            "checksum_1": int(self.checksum_1),
            "checksum_2": int(self.checksum_2),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "round_idx": int(self.round_idx),
            "merkle_root_hex": self.merkle_root.hex(),
            "aggregate_sha256_hex": self.aggregate_sha256.hex(),
            "challenge_seed_hex": self.challenge_seed.hex(),
            "checksum_1": int(self.checksum_1),
            "checksum_2": int(self.checksum_2),
            "signature_hex": self.signature.hex(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TenantChecksumAttestation:
        return cls(
            client_id=str(data["client_id"]),
            round_idx=int(data["round_idx"]),
            merkle_root=bytes.fromhex(str(data["merkle_root_hex"])),
            aggregate_sha256=bytes.fromhex(str(data["aggregate_sha256_hex"])),
            challenge_seed=bytes.fromhex(str(data["challenge_seed_hex"])),
            checksum_1=int(data["checksum_1"]),
            checksum_2=int(data["checksum_2"]),
            signature=bytes.fromhex(str(data["signature_hex"])),
        )

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> TenantChecksumAttestation:
        return cls.from_dict(json.loads(raw.decode("utf-8")))


def sign_checksum_attestation(
    *,
    client_id: str,
    round_idx: int,
    merkle_root: bytes,
    aggregate_sha256: bytes,
    challenge_seed: bytes,
    checksum_1: int,
    checksum_2: int,
    ed25519_private: ed25519.Ed25519PrivateKey,
) -> TenantChecksumAttestation:
    """Sign a Phase-2b `TenantChecksumAttestation` with Ed25519."""
    draft = TenantChecksumAttestation(
        client_id=str(client_id),
        round_idx=int(round_idx),
        merkle_root=bytes(merkle_root),
        aggregate_sha256=bytes(aggregate_sha256),
        challenge_seed=bytes(challenge_seed),
        checksum_1=int(checksum_1),
        checksum_2=int(checksum_2),
        signature=b"",
    )
    msg = b"trustfed:checksum_att:v2|" + draft.unsigned_body_bytes()
    sig = ed25519_private.sign(msg)
    return TenantChecksumAttestation(
        client_id=draft.client_id,
        round_idx=draft.round_idx,
        merkle_root=draft.merkle_root,
        aggregate_sha256=draft.aggregate_sha256,
        challenge_seed=draft.challenge_seed,
        checksum_1=draft.checksum_1,
        checksum_2=draft.checksum_2,
        signature=sig,
    )


def verify_checksum_attestation_signature(
    att: TenantChecksumAttestation,
    ed25519_public_bytes: bytes,
) -> bool:
    """Verify Ed25519 signature over `TenantChecksumAttestation`."""
    msg = b"trustfed:checksum_att:v2|" + att.unsigned_body_bytes()
    pub_key = ed25519.Ed25519PublicKey.from_public_bytes(ed25519_public_bytes)
    try:
        pub_key.verify(att.signature, msg)
    except InvalidSignature:
        return False
    return True
