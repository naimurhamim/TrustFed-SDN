"""End-to-end Two-Phase Commit-Reveal Verifiable Secure Aggregation protocol (`L-02` / `Step 06`).

Eliminates any centralized deterministic keys or shared static `group_key`:
  1. Setup: Every tenant generates its own OS-random `X25519` + `Ed25519` keypairs locally and
     publishes only its `TenantPublicKeyBundle` into `TenantPublicRegistry`.
  2. Phase 1 (`create_signed_submission`): Each tenant masks its quantized update using pairwise DH
     secrets, picks a secret 32-byte random `beacon_share`, and uploads `SignedTenantSubmission`
     containing `beacon_commit = SHA-256(..., beacon_share)` and an Ed25519 signature.
  3. Phase 1.5 (`server_commit_aggregate`): Server verifies all Phase-1 signatures/nonces, builds a
     Merkle tree, unmasks `unmasked_sum_int`, and commits to `merkle_root` + `aggregate_sha256`.
  4. Phase 2a (`create_beacon_reveal`): Each tenant verifies its Merkle inclusion before revealing
     its signed `TenantBeaconReveal` bound to `(merkle_root, aggregate_sha256)`.
  5. Phase 2b (`create_checksum_attestation`): Each tenant validates peers' reveals against their
     Phase-1 `beacon_commit`s, derives unbiasable `challenge_seed` -> `(a1, a2)`, and signs
     `TenantChecksumAttestation`.
  6. Phase 2c (`server_finalize_proof`) & Verify (`verify_aggregate`): Server bundles the proof;
     every tenant independently verifies headers, reveals, public coin, checksums, and sum.
"""

from __future__ import annotations

import hashlib
import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from trustfed.aggregation.secure_robust import ScreeningShareA, ScreeningShareB

from trustfed.verify.commitment import (
    PRIME_1,
    PRIME_2,
    TenantBeaconReveal,
    TenantChecksumAttestation,
    TenantCommitmentHeader,
    compute_aggregate_sha256,
    compute_beacon_commit,
    compute_linear_checksums,
    derive_challenge_vectors,
    derive_public_coin_seed,
    sign_beacon_reveal,
    sign_checksum_attestation,
    sign_commitment_header,
    verify_beacon_reveal_signature,
    verify_checksum_attestation_signature,
    verify_commitment_header_signature,
)
from trustfed.verify.masking import (
    MODULUS_M,
    TenantKeyMaterial,
    TenantPublicKeyBundle,
    TenantPublicRegistry,
    build_public_registry,
    generate_local_tenant_key,
    mask_integer_update,
    pack_masked_48bit,
    unmask_modular_sum,
)
from trustfed.verify.merkle import MerkleInclusionProof, MerkleTree, verify_merkle_proof
from trustfed.verify.quantize import (
    DEFAULT_SCALE_BITS,
    dequantize_weighted_sum,
    quantize_weighted_update,
)


@dataclass
class SignedTenantSubmission:
    """Phase-1 message sent by one tenant to the aggregator for a single FL round."""

    header: TenantCommitmentHeader
    masked_update: torch.Tensor
    masked_wire_bytes: bytes
    header_wire_bytes: bytes
    quantize_ms: float
    mask_ms: float
    checksum_ms: float
    sign_ms: float

    @property
    def total_upload_bytes(self) -> int:
        return len(self.masked_wire_bytes) + len(self.header_wire_bytes)


@dataclass
class TenantRoundSecret:
    """Private round state retained strictly locally on the tenant (never sent to server)."""

    client_id: str
    round_idx: int
    quant_weighted: torch.Tensor
    beacon_share: bytes
    header: TenantCommitmentHeader


@dataclass
class ServerAggregateCommitment:
    """Phase-1.5 server commitment published BEFORE any tenant reveals its beacon share."""

    round_idx: int
    merkle_root: bytes
    included_client_ids: tuple[str, ...]
    total_samples: int
    aggregate_sha256: bytes
    unmasked_sum_int: torch.Tensor
    aggregate_float: torch.Tensor
    signed_headers: dict[str, TenantCommitmentHeader]
    merkle_proofs: dict[str, MerkleInclusionProof]
    server_time_ms: float


@dataclass
class VerificationProof:
    """Complete two-phase aggregate + cryptographic verification bundle published by the server."""

    round_idx: int
    merkle_root: bytes
    included_client_ids: tuple[str, ...]
    total_samples: int
    unmasked_sum_int: torch.Tensor
    aggregate_float: torch.Tensor
    signed_headers: dict[str, TenantCommitmentHeader]
    merkle_proofs: dict[str, MerkleInclusionProof]
    server_time_ms: float
    proof_wire_bytes: int
    aggregate_sha256: bytes = b""
    challenge_seed: bytes = b""
    beacon_reveals: dict[str, TenantBeaconReveal] = field(default_factory=dict)
    checksum_attestations: dict[str, TenantChecksumAttestation] = field(default_factory=dict)


@dataclass
class VerificationVerdict:
    """Result returned by tenant-side `verify_aggregate(...)`."""

    ok: bool
    reason: str
    verify_time_ms: float
    checked_clients: int
    details: dict[str, Any] = field(default_factory=dict)


def derive_round_nonce(client_id: str, round_idx: int, seed: int = 0) -> bytes:
    """Deterministically derive a 16-byte nonce (used only in explicit deterministic tests)."""
    digest = hashlib.sha256(
        f"trustfed:nonce:{int(seed)}:{str(client_id)}:{int(round_idx)}".encode()
    ).digest()
    return digest[:16]


def derive_round_beacon_share(client_id: str, round_idx: int, seed: int = 0) -> bytes:
    """Deterministically derive a 32-byte beacon share (explicit deterministic mode only)."""
    return hashlib.sha256(
        f"trustfed:beacon_share:{int(seed)}:{str(client_id)}:{int(round_idx)}".encode()
    ).digest()


def create_signed_submission(
    client_id: str,
    flat_params: torch.Tensor,
    num_samples: int,
    round_idx: int,
    key_material: TenantKeyMaterial,
    registry: TenantPublicRegistry,
    *,
    participants: Sequence[str] | None = None,
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
    nonce: bytes | None = None,
    beacon_share: bytes | None = None,
    insecure_deterministic_seed: int | None = None,
) -> tuple[SignedTenantSubmission, TenantRoundSecret]:
    """Run Phase 1: quantize, pairwise-mask, commit random beacon, and Ed25519 sign."""
    eff_samples = max(1, int(num_samples))
    if nonce is not None:
        eff_nonce = bytes(nonce)
    elif insecure_deterministic_seed is not None:
        eff_nonce = derive_round_nonce(client_id, round_idx, seed=int(insecure_deterministic_seed))
    else:
        eff_nonce = secrets.token_bytes(16)

    if beacon_share is not None:
        eff_beacon = bytes(beacon_share)
    elif insecure_deterministic_seed is not None:
        eff_beacon = derive_round_beacon_share(
            client_id, round_idx, seed=int(insecure_deterministic_seed)
        )
    else:
        eff_beacon = secrets.token_bytes(32)

    t0 = time.perf_counter()
    quant_weighted = quantize_weighted_update(flat_params, eff_samples, scale_bits=scale_bits)
    t1 = time.perf_counter()

    masked_int = mask_integer_update(
        client_id,
        quant_weighted,
        round_idx=int(round_idx),
        key_material=key_material,
        registry=registry,
        participants=participants,
        modulus=modulus,
    )
    masked_wire = pack_masked_48bit(masked_int)
    t2 = time.perf_counter()

    beacon_commit = compute_beacon_commit(client_id, int(round_idx), eff_beacon)
    header = sign_commitment_header(
        client_id=client_id,
        round_idx=int(round_idx),
        nonce=eff_nonce,
        num_samples=eff_samples,
        masked_wire_bytes=masked_wire,
        beacon_commit=beacon_commit,
        ed25519_private=key_material.ed25519_private,
    )
    header_wire = header.to_bytes()
    t3 = time.perf_counter()

    sub = SignedTenantSubmission(
        header=header,
        masked_update=masked_int,
        masked_wire_bytes=masked_wire,
        header_wire_bytes=header_wire,
        quantize_ms=(t1 - t0) * 1000.0,
        mask_ms=(t2 - t1) * 1000.0,
        checksum_ms=0.0,
        sign_ms=(t3 - t2) * 1000.0,
    )
    secret = TenantRoundSecret(
        client_id=str(client_id),
        round_idx=int(round_idx),
        quant_weighted=quant_weighted,
        beacon_share=eff_beacon,
        header=header,
    )
    return sub, secret


def server_commit_aggregate(
    submissions: Sequence[SignedTenantSubmission],
    registry: TenantPublicRegistry,
    round_idx: int,
    *,
    expected_clients: Sequence[str] | None = None,
    seen_nonces: set[tuple[str, bytes]] | None = None,
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
) -> ServerAggregateCommitment:
    """Phase 1.5: Verify Phase-1 submissions, unmask sum, and lock `aggregate_sha256`."""
    t0 = time.perf_counter()
    if not submissions:
        raise ValueError("Round aborted: no submissions received.")

    exp_ids = (
        sorted(expected_clients) if expected_clients is not None else list(registry.client_ids)
    )
    by_id = {sub.header.client_id: sub for sub in submissions}
    if len(by_id) != len(submissions):
        raise RuntimeError("Duplicate client submission detected in round.")

    missing = [cid for cid in exp_ids if cid not in by_id]
    if missing:
        raise RuntimeError(
            f"Round {round_idx} aborted: tenant dropout detected (missing {missing})."
        )

    ordered_subs = [by_id[cid] for cid in exp_ids]
    leaf_payloads: list[bytes] = []
    signed_headers: dict[str, TenantCommitmentHeader] = {}

    for sub in ordered_subs:
        hdr = sub.header
        if int(hdr.round_idx) != int(round_idx):
            raise RuntimeError(
                f"Replay/round mismatch for '{hdr.client_id}': got round {hdr.round_idx}, "
                f"expected {round_idx}."
            )
        if seen_nonces is not None and (hdr.client_id, hdr.nonce) in seen_nonces:
            raise RuntimeError(f"Replayed nonce detected for '{hdr.client_id}'.")
        if hdr.client_id not in registry.ed25519_public:
            raise RuntimeError(f"Unknown tenant '{hdr.client_id}'.")
        if not verify_commitment_header_signature(hdr, registry.ed25519_public[hdr.client_id]):
            raise RuntimeError(f"Invalid Ed25519 signature for '{hdr.client_id}'.")
        if hashlib.sha256(sub.masked_wire_bytes).digest() != hdr.masked_payload_sha256:
            raise RuntimeError(f"Masked payload hash mismatch for '{hdr.client_id}'.")

        leaf_payloads.append(hdr.leaf_bytes())
        signed_headers[hdr.client_id] = hdr

    if seen_nonces is not None:
        for hdr in signed_headers.values():
            seen_nonces.add((hdr.client_id, hdr.nonce))

    tree = MerkleTree(leaf_payloads)
    merkle_proofs = {
        ordered_subs[idx].header.client_id: tree.get_proof(idx) for idx in range(len(ordered_subs))
    }

    masked_tensors = [sub.masked_update for sub in ordered_subs]
    unmasked_sum_int = unmask_modular_sum(masked_tensors, modulus=modulus)
    total_samples = sum(max(1, int(sub.header.num_samples)) for sub in ordered_subs)
    agg_sha = compute_aggregate_sha256(unmasked_sum_int)
    agg_float = dequantize_weighted_sum(
        unmasked_sum_int,
        total_samples=total_samples,
        scale_bits=scale_bits,
        dtype=torch.float32,
    )
    server_time_ms = (time.perf_counter() - t0) * 1000.0

    return ServerAggregateCommitment(
        round_idx=int(round_idx),
        merkle_root=tree.root,
        included_client_ids=tuple(exp_ids),
        total_samples=int(total_samples),
        aggregate_sha256=agg_sha,
        unmasked_sum_int=unmasked_sum_int,
        aggregate_float=agg_float,
        signed_headers=signed_headers,
        merkle_proofs=merkle_proofs,
        server_time_ms=float(server_time_ms),
    )


def create_beacon_reveal(
    secret: TenantRoundSecret,
    commitment: ServerAggregateCommitment,
    key_material: TenantKeyMaterial,
    registry: TenantPublicRegistry,
) -> TenantBeaconReveal:
    """Phase 2a: Tenant checks its Merkle inclusion, then reveals signed beacon share."""
    _ = registry
    if int(commitment.round_idx) != int(secret.round_idx):
        raise RuntimeError(
            f"Beacon reveal round mismatch for '{secret.client_id}': "
            f"{commitment.round_idx} != {secret.round_idx}"
        )
    hdr = commitment.signed_headers.get(secret.client_id)
    mp = commitment.merkle_proofs.get(secret.client_id)
    if hdr is None or mp is None:
        raise RuntimeError(f"Tenant '{secret.client_id}' missing from server commitment.")
    if hdr.commitment_hash != secret.header.commitment_hash:
        raise RuntimeError(f"Server commitment header mismatch for '{secret.client_id}'.")
    if not verify_merkle_proof(hdr.leaf_bytes(), mp, commitment.merkle_root):
        raise RuntimeError(f"Invalid Merkle inclusion proof for '{secret.client_id}'.")

    return sign_beacon_reveal(
        client_id=secret.client_id,
        round_idx=secret.round_idx,
        merkle_root=commitment.merkle_root,
        aggregate_sha256=commitment.aggregate_sha256,
        beacon_share=secret.beacon_share,
        ed25519_private=key_material.ed25519_private,
    )


def _derive_verified_challenge_seed(
    commitment: ServerAggregateCommitment,
    beacon_reveals: Mapping[str, TenantBeaconReveal],
    registry: TenantPublicRegistry,
) -> bytes:
    """Validate every peer's beacon reveal against Phase-1 commits and compute public coin."""
    shares: list[tuple[str, bytes]] = []
    for cid in commitment.included_client_ids:
        hdr = commitment.signed_headers[cid]
        rev = beacon_reveals.get(cid)
        if rev is None:
            raise RuntimeError(f"missing_beacon_reveal:{cid}")
        if rev.client_id != cid or int(rev.round_idx) != int(commitment.round_idx):
            raise RuntimeError(f"beacon_identity_or_round_mismatch:{cid}")
        if (
            rev.merkle_root != commitment.merkle_root
            or rev.aggregate_sha256 != commitment.aggregate_sha256
        ):
            raise RuntimeError(f"beacon_root_or_aggregate_mismatch:{cid}")
        pub_ed = registry.ed25519_public.get(cid)
        if pub_ed is None or not verify_beacon_reveal_signature(rev, pub_ed):
            raise RuntimeError(f"invalid_beacon_reveal_signature:{cid}")
        expected_commit = compute_beacon_commit(cid, commitment.round_idx, rev.beacon_share)
        if expected_commit != hdr.beacon_commit:
            raise RuntimeError(f"beacon_commit_mismatch:{cid}")
        shares.append((cid, rev.beacon_share))

    return derive_public_coin_seed(
        round_idx=commitment.round_idx,
        merkle_root=commitment.merkle_root,
        aggregate_sha256=commitment.aggregate_sha256,
        beacon_shares=shares,
    )


def create_checksum_attestation(
    secret: TenantRoundSecret,
    commitment: ServerAggregateCommitment,
    beacon_reveals: Mapping[str, TenantBeaconReveal],
    registry: TenantPublicRegistry,
    key_material: TenantKeyMaterial,
) -> tuple[TenantChecksumAttestation, float]:
    """Phase 2b: Derive unbiasable challenge vectors `(a1, a2)` and sign checksums."""
    t0 = time.perf_counter()
    challenge_seed = _derive_verified_challenge_seed(commitment, beacon_reveals, registry)
    a1, a2 = derive_challenge_vectors(
        challenge_seed,
        int(commitment.round_idx),
        secret.quant_weighted.numel(),
    )
    chk1, chk2 = compute_linear_checksums(secret.quant_weighted, a1, a2)
    att = sign_checksum_attestation(
        client_id=secret.client_id,
        round_idx=commitment.round_idx,
        merkle_root=commitment.merkle_root,
        aggregate_sha256=commitment.aggregate_sha256,
        challenge_seed=challenge_seed,
        checksum_1=chk1,
        checksum_2=chk2,
        ed25519_private=key_material.ed25519_private,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return att, float(elapsed_ms)


def server_finalize_proof(
    commitment: ServerAggregateCommitment,
    beacon_reveals: Mapping[str, TenantBeaconReveal],
    checksum_attestations: Mapping[str, TenantChecksumAttestation],
    registry: TenantPublicRegistry,
) -> VerificationProof:
    """Phase 2c: Validate all beacon reveals + checksum attestations and assemble proof."""
    t0 = time.perf_counter()
    challenge_seed = _derive_verified_challenge_seed(commitment, beacon_reveals, registry)

    reveals_out: dict[str, TenantBeaconReveal] = {}
    atts_out: dict[str, TenantChecksumAttestation] = {}
    proof_wire_bytes = len(commitment.merkle_root) + len(commitment.aggregate_sha256)

    for cid in commitment.included_client_ids:
        hdr = commitment.signed_headers[cid]
        mp = commitment.merkle_proofs[cid]
        rev = beacon_reveals[cid]
        att = checksum_attestations.get(cid)
        if att is None:
            raise RuntimeError(f"missing_checksum_attestation:{cid}")
        if att.client_id != cid or int(att.round_idx) != int(commitment.round_idx):
            raise RuntimeError(f"checksum_identity_or_round_mismatch:{cid}")
        if (
            att.merkle_root != commitment.merkle_root
            or att.aggregate_sha256 != commitment.aggregate_sha256
            or att.challenge_seed != challenge_seed
        ):
            raise RuntimeError(f"checksum_binding_mismatch:{cid}")
        pub_ed = registry.ed25519_public.get(cid)
        if pub_ed is None or not verify_checksum_attestation_signature(att, pub_ed):
            raise RuntimeError(f"invalid_checksum_attestation_signature:{cid}")

        reveals_out[cid] = rev
        atts_out[cid] = att
        proof_wire_bytes += (
            len(hdr.to_bytes())
            + 32 * (len(mp.siblings) + 1)
            + len(rev.to_bytes())
            + len(att.to_bytes())
        )

    total_server_ms = commitment.server_time_ms + (time.perf_counter() - t0) * 1000.0
    return VerificationProof(
        round_idx=int(commitment.round_idx),
        merkle_root=commitment.merkle_root,
        included_client_ids=commitment.included_client_ids,
        total_samples=int(commitment.total_samples),
        unmasked_sum_int=commitment.unmasked_sum_int,
        aggregate_float=commitment.aggregate_float,
        signed_headers=dict(commitment.signed_headers),
        merkle_proofs=dict(commitment.merkle_proofs),
        server_time_ms=float(total_server_ms),
        proof_wire_bytes=int(proof_wire_bytes),
        aggregate_sha256=commitment.aggregate_sha256,
        challenge_seed=challenge_seed,
        beacon_reveals=reveals_out,
        checksum_attestations=atts_out,
    )


def server_secure_aggregate(
    submissions: Sequence[SignedTenantSubmission],
    registry: TenantPublicRegistry,
    round_idx: int,
    *,
    client_agents: Mapping[str, TenantCryptoAgent] | None = None,
    secrets_map: Mapping[str, TenantRoundSecret] | None = None,
    key_materials: Mapping[str, TenantKeyMaterial] | None = None,
    expected_clients: Sequence[str] | None = None,
    seen_nonces: set[tuple[str, bytes]] | None = None,
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
) -> VerificationProof:
    """Convenience runner executing Phase 1.5 + Phase 2 + Phase 2c in sequence."""
    commitment = server_commit_aggregate(
        submissions,
        registry,
        round_idx=int(round_idx),
        expected_clients=expected_clients,
        seen_nonces=seen_nonces,
        scale_bits=scale_bits,
        modulus=modulus,
    )
    if client_agents is not None:
        reveals = {
            cid: client_agents[cid].reveal_beacon(commitment)
            for cid in commitment.included_client_ids
        }
        attestations = {
            cid: client_agents[cid].attest_checksum(commitment, reveals)[0]
            for cid in commitment.included_client_ids
        }
    elif secrets_map is not None and key_materials is not None:
        reveals = {
            cid: create_beacon_reveal(
                secrets_map[cid],
                commitment,
                key_materials[cid],
                registry,
            )
            for cid in commitment.included_client_ids
        }
        attestations = {
            cid: create_checksum_attestation(
                secrets_map[cid],
                commitment,
                reveals,
                registry,
                key_materials[cid],
            )[0]
            for cid in commitment.included_client_ids
        }
    else:
        raise ValueError(
            "server_secure_aggregate requires `client_agents` or `(secrets_map, key_materials)` "
            "for Phase-2 commit-reveal verification; use server_commit_aggregate / "
            "server_finalize_proof directly when orchestrating over network RPC."
        )
    return server_finalize_proof(commitment, reveals, attestations, registry)


def verify_aggregate(
    proof: VerificationProof,
    registry: TenantPublicRegistry,
    *,
    expected_round_idx: int,
    expected_clients: Sequence[str] | None = None,
    seen_nonces: set[tuple[str, bytes]] | None = None,
    scale_bits: int = DEFAULT_SCALE_BITS,
) -> VerificationVerdict:
    """Tenant-side `verify()`: validates membership, signatures, beacons, coin, and checksums."""
    t0 = time.perf_counter()
    exp_clients = (
        sorted(expected_clients) if expected_clients is not None else list(registry.client_ids)
    )

    def _fail(reason: str, **details: Any) -> VerificationVerdict:
        return VerificationVerdict(
            ok=False,
            reason=reason,
            verify_time_ms=(time.perf_counter() - t0) * 1000.0,
            checked_clients=len(proof.included_client_ids),
            details=details,
        )

    if int(proof.round_idx) != int(expected_round_idx):
        return _fail(
            f"round_mismatch: proof round {proof.round_idx} != expected {expected_round_idx}"
        )

    included_sorted = sorted(proof.included_client_ids)
    if included_sorted != exp_clients:
        missing = sorted(set(exp_clients) - set(included_sorted))
        extra = sorted(set(included_sorted) - set(exp_clients))
        return _fail(
            f"dropped_or_unexpected_tenant: missing={missing}, extra={extra}",
            missing=missing,
            extra=extra,
        )

    sum_samples = 0
    beacon_shares: list[tuple[str, bytes]] = []

    for cid in exp_clients:
        hdr = proof.signed_headers.get(cid)
        mp = proof.merkle_proofs.get(cid)
        if hdr is None or mp is None:
            return _fail(f"missing_header_or_merkle_proof:{cid}")
        if hdr.client_id != cid:
            return _fail(f"identity_mismatch:{cid}!={hdr.client_id}")
        if int(hdr.round_idx) != int(expected_round_idx):
            return _fail(
                f"replayed_update_round_mismatch:{cid}:hdr_round={hdr.round_idx}"
                f"!=expected={expected_round_idx}"
            )
        if seen_nonces is not None and (cid, hdr.nonce) in seen_nonces:
            return _fail(f"replayed_nonce:{cid}")
        pub_ed = registry.ed25519_public.get(cid)
        if pub_ed is None or not verify_commitment_header_signature(hdr, pub_ed):
            return _fail(f"invalid_signature_or_commitment:{cid}")
        if not verify_merkle_proof(hdr.leaf_bytes(), mp, proof.merkle_root):
            return _fail(f"merkle_inclusion_failed:{cid}")
        sum_samples += max(1, int(hdr.num_samples))

        rev = proof.beacon_reveals.get(cid)
        if rev is None:
            return _fail(f"missing_beacon_reveal:{cid}")
        if rev.client_id != cid or int(rev.round_idx) != int(expected_round_idx):
            return _fail(f"beacon_identity_or_round_mismatch:{cid}")
        if rev.merkle_root != proof.merkle_root or rev.aggregate_sha256 != proof.aggregate_sha256:
            return _fail(f"beacon_root_or_aggregate_mismatch:{cid}")
        if not verify_beacon_reveal_signature(rev, pub_ed):
            return _fail(f"invalid_beacon_reveal_signature:{cid}")
        if compute_beacon_commit(cid, expected_round_idx, rev.beacon_share) != hdr.beacon_commit:
            return _fail(f"beacon_commit_mismatch:{cid}")
        beacon_shares.append((cid, rev.beacon_share))

    if sum_samples != int(proof.total_samples):
        return _fail(f"total_samples_mismatch:{sum_samples}!={proof.total_samples}")

    expected_seed = derive_public_coin_seed(
        round_idx=expected_round_idx,
        merkle_root=proof.merkle_root,
        aggregate_sha256=proof.aggregate_sha256,
        beacon_shares=beacon_shares,
    )
    if proof.challenge_seed != expected_seed:
        return _fail("challenge_seed_mismatch")

    expected_checksum_1 = 0
    expected_checksum_2 = 0
    for cid in exp_clients:
        pub_ed = registry.ed25519_public[cid]
        att = proof.checksum_attestations.get(cid)
        if att is None:
            return _fail(f"missing_checksum_attestation:{cid}")
        if att.client_id != cid or int(att.round_idx) != int(expected_round_idx):
            return _fail(f"checksum_identity_or_round_mismatch:{cid}")
        if (
            att.merkle_root != proof.merkle_root
            or att.aggregate_sha256 != proof.aggregate_sha256
            or att.challenge_seed != expected_seed
        ):
            return _fail(f"checksum_binding_mismatch:{cid}")
        if not verify_checksum_attestation_signature(att, pub_ed):
            return _fail(f"invalid_checksum_attestation_signature:{cid}")
        expected_checksum_1 = (expected_checksum_1 + int(att.checksum_1)) % PRIME_1
        expected_checksum_2 = (expected_checksum_2 + int(att.checksum_2)) % PRIME_2

    obs_agg_sha = compute_aggregate_sha256(proof.unmasked_sum_int)
    if obs_agg_sha != proof.aggregate_sha256:
        return _fail("aggregate_sha256_mismatch")

    a1, a2 = derive_challenge_vectors(
        expected_seed, int(expected_round_idx), proof.unmasked_sum_int.numel()
    )
    obs_c1, obs_c2 = compute_linear_checksums(proof.unmasked_sum_int, a1, a2)
    if obs_c1 != expected_checksum_1 or obs_c2 != expected_checksum_2:
        return _fail(
            "linear_checksum_mismatch",
            expected=(expected_checksum_1, expected_checksum_2),
            observed=(obs_c1, obs_c2),
        )

    reconstructed = dequantize_weighted_sum(
        proof.unmasked_sum_int,
        total_samples=sum_samples,
        scale_bits=scale_bits,
        dtype=torch.float32,
    )
    max_float_diff = float(
        (reconstructed - proof.aggregate_float.detach().cpu()).abs().max().item()
    )
    if max_float_diff > 1e-6:
        return _fail(f"float_dequantization_mismatch:max_diff={max_float_diff:.3e}")

    if seen_nonces is not None:
        for cid in exp_clients:
            seen_nonces.add((cid, proof.signed_headers[cid].nonce))

    return VerificationVerdict(
        ok=True,
        reason="verified",
        verify_time_ms=(time.perf_counter() - t0) * 1000.0,
        checked_clients=len(exp_clients),
        details={"max_float_diff": max_float_diff},
    )


class TenantCryptoAgent:
    """Tenant-local cryptographic state machine owning private keys and round secrets."""

    def __init__(
        self,
        key_material: TenantKeyMaterial,
        registry: TenantPublicRegistry | None = None,
        *,
        insecure_deterministic_seed: int | None = None,
    ) -> None:
        self.client_id = str(key_material.client_id)
        self.key_material = key_material
        self.registry = registry
        self.insecure_deterministic_seed = insecure_deterministic_seed
        self._secrets: dict[int, TenantRoundSecret] = {}
        self.seen_nonces: set[tuple[str, bytes]] = set()
        self.last_checksum_ms: float = 0.0

    @classmethod
    def create_local(
        cls,
        client_id: str,
        *,
        insecure_deterministic_seed: int | None = None,
    ) -> TenantCryptoAgent:
        """Instantiate an agent with freshly generated OS-random (or opted-in) local keys."""
        km = generate_local_tenant_key(
            client_id, insecure_deterministic_seed=insecure_deterministic_seed
        )
        return cls(km, registry=None, insecure_deterministic_seed=insecure_deterministic_seed)

    def public_bundle(self) -> TenantPublicKeyBundle:
        """Return only public keys for server/peer registry assembly."""
        return self.key_material.public_bundle()

    def set_registry(self, registry: TenantPublicRegistry) -> None:
        """Register the public key directory of federation peers."""
        self.registry = registry

    def prepare_phase1(
        self,
        flat_params: torch.Tensor,
        num_samples: int,
        round_idx: int,
        *,
        participants: Sequence[str] | None = None,
        scale_bits: int = DEFAULT_SCALE_BITS,
        modulus: int = MODULUS_M,
        nonce: bytes | None = None,
        beacon_share: bytes | None = None,
    ) -> SignedTenantSubmission:
        """Create Phase-1 masked submission and store private round state locally."""
        if self.registry is None:
            raise RuntimeError(f"TenantCryptoAgent '{self.client_id}' missing public registry.")
        sub, secret = create_signed_submission(
            self.client_id,
            flat_params,
            num_samples=int(num_samples),
            round_idx=int(round_idx),
            key_material=self.key_material,
            registry=self.registry,
            participants=participants,
            scale_bits=scale_bits,
            modulus=modulus,
            nonce=nonce,
            beacon_share=beacon_share,
            insecure_deterministic_seed=self.insecure_deterministic_seed,
        )
        self._secrets[int(round_idx)] = secret
        return sub

    def create_screening_shares(
        self,
        flat_params: torch.Tensor,
        global_flat_params: torch.Tensor,
        *,
        num_samples: int,
        round_idx: int,
        scale_bits: int = 14,
        seed_a: bytes | None = None,
    ) -> tuple[ScreeningShareA, ScreeningShareB]:
        """Split this tenant's update delta into signed two-server shares (`L-01`)."""
        from trustfed.aggregation.secure_robust import create_screening_shares

        return create_screening_shares(
            self.client_id,
            flat_params,
            global_flat_params,
            num_samples=int(num_samples),
            round_idx=int(round_idx),
            ed25519_private=self.key_material.ed25519_private,
            scale_bits=int(scale_bits),
            seed_a=seed_a,
            insecure_deterministic_seed=self.insecure_deterministic_seed,
        )

    def get_secret(self, round_idx: int) -> TenantRoundSecret:
        """Return the local-only `TenantRoundSecret` for `round_idx`."""
        return self._secrets[int(round_idx)]

    def reveal_beacon(self, commitment: ServerAggregateCommitment) -> TenantBeaconReveal:
        """Execute Phase 2a reveal against the server's locked Phase-1.5 commitment."""
        if self.registry is None:
            raise RuntimeError(f"TenantCryptoAgent '{self.client_id}' missing public registry.")
        sec = self._secrets[int(commitment.round_idx)]
        return create_beacon_reveal(sec, commitment, self.key_material, self.registry)

    def attest_checksum(
        self,
        commitment: ServerAggregateCommitment,
        beacon_reveals: Mapping[str, TenantBeaconReveal],
    ) -> tuple[TenantChecksumAttestation, float]:
        """Execute Phase 2b checksum attestation over the revealed public coin."""
        if self.registry is None:
            raise RuntimeError(f"TenantCryptoAgent '{self.client_id}' missing public registry.")
        sec = self._secrets[int(commitment.round_idx)]
        att, ms = create_checksum_attestation(
            sec, commitment, beacon_reveals, self.registry, self.key_material
        )
        self.last_checksum_ms = float(ms)
        return att, ms

    def verify(
        self,
        proof: VerificationProof,
        *,
        expected_round_idx: int,
        expected_clients: Sequence[str] | None = None,
        scale_bits: int = DEFAULT_SCALE_BITS,
    ) -> VerificationVerdict:
        """Execute final tenant-side cryptographic verification."""
        if self.registry is None:
            raise RuntimeError(f"TenantCryptoAgent '{self.client_id}' missing public registry.")
        return verify_aggregate(
            proof,
            self.registry,
            expected_round_idx=int(expected_round_idx),
            expected_clients=expected_clients,
            seen_nonces=self.seen_nonces,
            scale_bits=scale_bits,
        )


def create_local_tenant_agents(
    client_ids: Sequence[str],
    *,
    insecure_deterministic_keys: bool = False,
    seed: int = 0,
) -> tuple[dict[str, TenantCryptoAgent], TenantPublicRegistry]:
    """Create independent local tenant agents and a shared public-only key registry."""
    ordered = tuple(sorted(str(cid) for cid in client_ids))
    det_seed = int(seed) if insecure_deterministic_keys else None
    agents = {
        cid: TenantCryptoAgent.create_local(cid, insecure_deterministic_seed=det_seed)
        for cid in ordered
    }
    registry = build_public_registry([agents[cid].public_bundle() for cid in ordered])
    for agent in agents.values():
        agent.set_registry(registry)
    return agents, registry


def _unverified_commit_from_submissions(
    submissions: Sequence[SignedTenantSubmission],
    round_idx: int,
    *,
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
) -> ServerAggregateCommitment:
    """Build a `ServerAggregateCommitment` WITHOUT validation checks (tamper simulation)."""
    leaf_payloads = [sub.header.leaf_bytes() for sub in submissions]
    tree = MerkleTree(leaf_payloads)
    merkle_proofs = {
        sub.header.client_id: tree.get_proof(idx) for idx, sub in enumerate(submissions)
    }
    signed_headers = {sub.header.client_id: sub.header for sub in submissions}
    unmasked_sum = unmask_modular_sum([sub.masked_update for sub in submissions], modulus=modulus)
    total_samples = sum(max(1, int(sub.header.num_samples)) for sub in submissions)
    agg_sha = compute_aggregate_sha256(unmasked_sum)
    agg_float = dequantize_weighted_sum(
        unmasked_sum,
        total_samples=total_samples,
        scale_bits=scale_bits,
        dtype=torch.float32,
    )
    return ServerAggregateCommitment(
        round_idx=int(round_idx),
        merkle_root=tree.root,
        included_client_ids=tuple(sub.header.client_id for sub in submissions),
        total_samples=int(total_samples),
        aggregate_sha256=agg_sha,
        unmasked_sum_int=unmasked_sum,
        aggregate_float=agg_float,
        signed_headers=signed_headers,
        merkle_proofs=merkle_proofs,
        server_time_ms=0.0,
    )


def _extract_secret(
    src: TenantRoundSecret | TenantCryptoAgent,
    round_idx: int,
) -> TenantRoundSecret:
    if isinstance(src, TenantCryptoAgent):
        return src.get_secret(round_idx)
    return src


def _extract_key(
    src: TenantKeyMaterial | TenantCryptoAgent,
) -> TenantKeyMaterial:
    if isinstance(src, TenantCryptoAgent):
        return src.key_material
    return src


def _complete_phase2_for_tampered_commit(
    commitment: ServerAggregateCommitment,
    participants_state: Mapping[str, TenantRoundSecret | TenantCryptoAgent] | None,
    key_materials: Mapping[str, TenantKeyMaterial | TenantCryptoAgent] | None,
    registry: TenantPublicRegistry | None,
) -> VerificationProof:
    """Run honest Phase-2 protocols where possible, else emit unsigned empty-reveal proof."""
    if participants_state is None or registry is None:
        return VerificationProof(
            round_idx=int(commitment.round_idx),
            merkle_root=commitment.merkle_root,
            included_client_ids=commitment.included_client_ids,
            total_samples=commitment.total_samples,
            unmasked_sum_int=commitment.unmasked_sum_int,
            aggregate_float=commitment.aggregate_float,
            signed_headers=dict(commitment.signed_headers),
            merkle_proofs=dict(commitment.merkle_proofs),
            server_time_ms=0.0,
            proof_wire_bytes=len(commitment.merkle_root),
            aggregate_sha256=commitment.aggregate_sha256,
        )

    km_source = key_materials if key_materials is not None else participants_state
    reveals: dict[str, TenantBeaconReveal] = {}
    for cid in commitment.included_client_ids:
        sec = _extract_secret(participants_state[cid], commitment.round_idx)
        km = _extract_key(km_source[cid])  # type: ignore[arg-type]
        reveals[cid] = create_beacon_reveal(sec, commitment, km, registry)

    attestations: dict[str, TenantChecksumAttestation] = {}
    for cid in commitment.included_client_ids:
        sec = _extract_secret(participants_state[cid], commitment.round_idx)
        km = _extract_key(km_source[cid])  # type: ignore[arg-type]
        attestations[cid] = create_checksum_attestation(sec, commitment, reveals, registry, km)[0]

    return server_finalize_proof(commitment, reveals, attestations, registry)


def tamper_modified_aggregate(
    proof: VerificationProof,
    *,
    lsb_only: bool = False,
    delta_float: float = 0.05,
    scale_bits: int = DEFAULT_SCALE_BITS,
) -> VerificationProof:
    """Tamper #1 (Post-reveal): Malicious server modifies the published aggregate."""
    bad_sum = proof.unmasked_sum_int.clone()
    if lsb_only:
        bad_sum[0] += 1
        bad_float = dequantize_weighted_sum(
            bad_sum,
            total_samples=proof.total_samples,
            scale_bits=scale_bits,
            dtype=torch.float32,
        )
    else:
        step = int(round(delta_float * proof.total_samples * (1 << scale_bits)))
        bad_sum[0] += max(1, step)
        bad_float = proof.aggregate_float.clone()
        bad_float[0] += float(delta_float)

    return VerificationProof(
        round_idx=proof.round_idx,
        merkle_root=proof.merkle_root,
        included_client_ids=proof.included_client_ids,
        total_samples=proof.total_samples,
        unmasked_sum_int=bad_sum,
        aggregate_float=bad_float,
        signed_headers=dict(proof.signed_headers),
        merkle_proofs=dict(proof.merkle_proofs),
        server_time_ms=proof.server_time_ms,
        proof_wire_bytes=proof.proof_wire_bytes,
        aggregate_sha256=proof.aggregate_sha256,
        challenge_seed=proof.challenge_seed,
        beacon_reveals=dict(proof.beacon_reveals),
        checksum_attestations=dict(proof.checksum_attestations),
    )


def tamper_pre_reveal_modified_aggregate(
    submissions: Sequence[SignedTenantSubmission],
    secrets_map: Mapping[str, TenantRoundSecret | TenantCryptoAgent],
    registry: TenantPublicRegistry,
    round_idx: int,
    *,
    key_materials: Mapping[str, TenantKeyMaterial | TenantCryptoAgent] | None = None,
    lsb_only: bool = False,
    delta_float: float = 0.05,
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
) -> VerificationProof:
    """Tamper #1b (Pre-reveal): Server modifies `S` and `aggregate_sha256` before beacons."""
    base_commit = _unverified_commit_from_submissions(
        submissions, round_idx=round_idx, scale_bits=scale_bits, modulus=modulus
    )
    bad_sum = base_commit.unmasked_sum_int.clone()
    if lsb_only:
        bad_sum[0] += 1
        bad_float = dequantize_weighted_sum(
            bad_sum,
            total_samples=base_commit.total_samples,
            scale_bits=scale_bits,
            dtype=torch.float32,
        )
    else:
        step = int(round(delta_float * base_commit.total_samples * (1 << scale_bits)))
        bad_sum[0] += max(1, step)
        bad_float = base_commit.aggregate_float.clone()
        bad_float[0] += float(delta_float)

    forged_commit = ServerAggregateCommitment(
        round_idx=base_commit.round_idx,
        merkle_root=base_commit.merkle_root,
        included_client_ids=base_commit.included_client_ids,
        total_samples=base_commit.total_samples,
        aggregate_sha256=compute_aggregate_sha256(bad_sum),
        unmasked_sum_int=bad_sum,
        aggregate_float=bad_float,
        signed_headers=base_commit.signed_headers,
        merkle_proofs=base_commit.merkle_proofs,
        server_time_ms=0.0,
    )
    return _complete_phase2_for_tampered_commit(forged_commit, secrets_map, key_materials, registry)


def tamper_dropped_tenant(
    submissions: Sequence[SignedTenantSubmission],
    round_idx: int,
    *,
    drop_index: int = -1,
    secrets_map: Mapping[str, TenantRoundSecret | TenantCryptoAgent] | None = None,
    key_materials: Mapping[str, TenantKeyMaterial | TenantCryptoAgent] | None = None,
    registry: TenantPublicRegistry | None = None,
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
) -> VerificationProof:
    """Tamper #2: Malicious aggregator omits one tenant's submission from aggregation."""
    if len(submissions) < 2:
        raise ValueError("Need at least 2 submissions to drop one.")
    kept = [sub for idx, sub in enumerate(submissions) if idx != (drop_index % len(submissions))]
    commit = _unverified_commit_from_submissions(
        kept, round_idx=round_idx, scale_bits=scale_bits, modulus=modulus
    )
    return _complete_phase2_for_tampered_commit(commit, secrets_map, key_materials, registry)


def tamper_replayed_update(
    current_submissions: Sequence[SignedTenantSubmission],
    old_submission: SignedTenantSubmission,
    round_idx: int,
    *,
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
) -> VerificationProof:
    """Tamper #3: Malicious aggregator substitutes a tenant's earlier-round signed update."""
    target_id = old_submission.header.client_id
    mutated = [
        old_submission if sub.header.client_id == target_id else sub for sub in current_submissions
    ]
    commit = _unverified_commit_from_submissions(
        mutated, round_idx=round_idx, scale_bits=scale_bits, modulus=modulus
    )
    return VerificationProof(
        round_idx=int(round_idx),
        merkle_root=commit.merkle_root,
        included_client_ids=commit.included_client_ids,
        total_samples=commit.total_samples,
        unmasked_sum_int=commit.unmasked_sum_int,
        aggregate_float=commit.aggregate_float,
        signed_headers=commit.signed_headers,
        merkle_proofs=commit.merkle_proofs,
        server_time_ms=0.0,
        proof_wire_bytes=len(commit.merkle_root),
        aggregate_sha256=commit.aggregate_sha256,
    )


def tamper_substituted_update(
    submissions: Sequence[SignedTenantSubmission],
    round_idx: int,
    *,
    replace_index: int = 0,
    seed: int = 999,
    secrets_map: Mapping[str, TenantRoundSecret | TenantCryptoAgent] | None = None,
    key_materials: Mapping[str, TenantKeyMaterial | TenantCryptoAgent] | None = None,
    registry: TenantPublicRegistry | None = None,
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
) -> VerificationProof:
    """Tamper #4: Malicious aggregator replaces a tenant's masked vector with forged values."""
    idx_target = replace_index % len(submissions)
    target = submissions[idx_target]
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    forged_masked = torch.randint(
        0,
        modulus,
        size=target.masked_update.shape,
        generator=gen,
        dtype=torch.int64,
    )
    forged_sub = SignedTenantSubmission(
        header=target.header,
        masked_update=forged_masked,
        masked_wire_bytes=target.masked_wire_bytes,
        header_wire_bytes=target.header_wire_bytes,
        quantize_ms=target.quantize_ms,
        mask_ms=target.mask_ms,
        checksum_ms=target.checksum_ms,
        sign_ms=target.sign_ms,
    )
    mutated = [forged_sub if i == idx_target else sub for i, sub in enumerate(submissions)]
    commit = _unverified_commit_from_submissions(
        mutated, round_idx=round_idx, scale_bits=scale_bits, modulus=modulus
    )
    return _complete_phase2_for_tampered_commit(commit, secrets_map, key_materials, registry)


def _solve_crt_kernel_delta(a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
    """Build a nonzero 3-coordinate vector `delta` satisfying `<a_m, delta> = 0 mod p_m`."""
    dim = int(a1.numel())
    if dim < 3:
        raise ValueError("Need at least 3 coordinates to solve a 3-coordinate CRT kernel vector.")

    a1_list = a1.detach().cpu().tolist()
    a2_list = a2.detach().cpu().tolist()
    valid_idxs = [
        i for i in range(dim) if (a1_list[i] % PRIME_1) != 0 and (a2_list[i] % PRIME_2) != 0
    ]
    if len(valid_idxs) < 3:
        raise RuntimeError("Insufficient nonzero challenge coordinates for CRT kernel attack.")

    i0, i1, i2 = valid_idxs[0], valid_idxs[1], valid_idxs[2]
    d0 = 1
    d1 = 1
    if (a1_list[i0] * d0 + a1_list[i1] * d1) % PRIME_1 == 0 or (
        a2_list[i0] * d0 + a2_list[i1] * d1
    ) % PRIME_2 == 0:
        d1 = 2

    inv1 = pow(int(a1_list[i2]) % PRIME_1, -1, PRIME_1)
    inv2 = pow(int(a2_list[i2]) % PRIME_2, -1, PRIME_2)
    r1 = (-(int(a1_list[i0]) * d0 + int(a1_list[i1]) * d1) * inv1) % PRIME_1
    r2 = (-(int(a2_list[i0]) * d0 + int(a2_list[i1]) * d1) * inv2) % PRIME_2

    inv_p1_mod_p2 = pow(PRIME_1, -1, PRIME_2)
    k = ((r2 - r1) % PRIME_2) * inv_p1_mod_p2 % PRIME_2
    d2 = r1 + PRIME_1 * k

    delta = torch.zeros(dim, dtype=torch.int64)
    delta[i0] = d0
    delta[i1] = d1
    delta[i2] = d2
    return delta


def tamper_colluding_server_forgery(
    submissions: Sequence[SignedTenantSubmission],
    participants_state: Mapping[str, TenantRoundSecret | TenantCryptoAgent],
    colluder_id: str,
    colluder_key: TenantKeyMaterial,
    registry: TenantPublicRegistry,
    round_idx: int,
    *,
    key_materials: Mapping[str, TenantKeyMaterial | TenantCryptoAgent] | None = None,
    attack_mode: str = "post_reveal_kernel",
    scale_bits: int = DEFAULT_SCALE_BITS,
    modulus: int = MODULUS_M,
    seed: int = 0,
) -> VerificationProof:
    """Tamper #5 (`L-02`): Simulate malicious Server + 1 Colluding Tenant (`colluder_id`).

    Modes:
      - `post_reveal_kernel`: Server+colluder wait for public-coin `(a1, a2)`, solve an exact CRT
        kernel perturbation `delta` keeping `(checksum_1, checksum_2)` invariant, mutate `S' = S +
        delta` + recompute `aggregate_sha256`, and re-sign colluder's own reveal & attestation.
      - `pre_reveal_guess`: Colluder leaks `beacon_share` early; server shifts `S' = S + delta` and
        locks forged `aggregate_sha256` before honest tenants reveal unknown random shares.
      - `beacon_bias`: After seeing honest reveals, colluder forges a freshly Ed25519-signed
        `TenantBeaconReveal` with a different `beacon_share'` to bias `challenge_seed`.
    """
    km_source = key_materials if key_materials is not None else participants_state
    mode = attack_mode.strip().lower()

    if mode == "pre_reveal_guess":
        base_commit = _unverified_commit_from_submissions(
            submissions, round_idx=round_idx, scale_bits=scale_bits, modulus=modulus
        )
        bad_sum = base_commit.unmasked_sum_int.clone()
        shift = 1 + (int(seed) % 97)
        bad_sum[0] += shift
        bad_float = dequantize_weighted_sum(
            bad_sum,
            total_samples=base_commit.total_samples,
            scale_bits=scale_bits,
            dtype=torch.float32,
        )
        forged_commit = ServerAggregateCommitment(
            round_idx=base_commit.round_idx,
            merkle_root=base_commit.merkle_root,
            included_client_ids=base_commit.included_client_ids,
            total_samples=base_commit.total_samples,
            aggregate_sha256=compute_aggregate_sha256(bad_sum),
            unmasked_sum_int=bad_sum,
            aggregate_float=bad_float,
            signed_headers=base_commit.signed_headers,
            merkle_proofs=base_commit.merkle_proofs,
            server_time_ms=0.0,
        )
        return _complete_phase2_for_tampered_commit(
            forged_commit, participants_state, key_materials, registry
        )

    honest_commit = _unverified_commit_from_submissions(
        submissions, round_idx=round_idx, scale_bits=scale_bits, modulus=modulus
    )
    honest_proof = _complete_phase2_for_tampered_commit(
        honest_commit, participants_state, key_materials, registry
    )

    if mode == "post_reveal_kernel":
        a1, a2 = derive_challenge_vectors(
            honest_proof.challenge_seed,
            int(round_idx),
            honest_proof.unmasked_sum_int.numel(),
        )
        delta = _solve_crt_kernel_delta(a1, a2)
        forged_sum = honest_proof.unmasked_sum_int + delta
        forged_sha = compute_aggregate_sha256(forged_sum)
        forged_float = dequantize_weighted_sum(
            forged_sum,
            total_samples=honest_proof.total_samples,
            scale_bits=scale_bits,
            dtype=torch.float32,
        )
        reveals = dict(honest_proof.beacon_reveals)
        attestations = dict(honest_proof.checksum_attestations)

        col_sec = _extract_secret(participants_state[colluder_id], round_idx)
        reveals[colluder_id] = sign_beacon_reveal(
            client_id=colluder_id,
            round_idx=round_idx,
            merkle_root=honest_proof.merkle_root,
            aggregate_sha256=forged_sha,
            beacon_share=col_sec.beacon_share,
            ed25519_private=colluder_key.ed25519_private,
        )
        col_att = attestations[colluder_id]
        attestations[colluder_id] = sign_checksum_attestation(
            client_id=colluder_id,
            round_idx=round_idx,
            merkle_root=honest_proof.merkle_root,
            aggregate_sha256=forged_sha,
            challenge_seed=honest_proof.challenge_seed,
            checksum_1=col_att.checksum_1,
            checksum_2=col_att.checksum_2,
            ed25519_private=colluder_key.ed25519_private,
        )
        return VerificationProof(
            round_idx=honest_proof.round_idx,
            merkle_root=honest_proof.merkle_root,
            included_client_ids=honest_proof.included_client_ids,
            total_samples=honest_proof.total_samples,
            unmasked_sum_int=forged_sum,
            aggregate_float=forged_float,
            signed_headers=dict(honest_proof.signed_headers),
            merkle_proofs=dict(honest_proof.merkle_proofs),
            server_time_ms=0.0,
            proof_wire_bytes=honest_proof.proof_wire_bytes,
            aggregate_sha256=forged_sha,
            challenge_seed=honest_proof.challenge_seed,
            beacon_reveals=reveals,
            checksum_attestations=attestations,
        )

    if mode == "beacon_bias":
        reveals = dict(honest_proof.beacon_reveals)
        col_sec = _extract_secret(participants_state[colluder_id], round_idx)
        biased_share = hashlib.sha256(col_sec.beacon_share + f"|bias|{seed}".encode()).digest()
        reveals[colluder_id] = sign_beacon_reveal(
            client_id=colluder_id,
            round_idx=round_idx,
            merkle_root=honest_proof.merkle_root,
            aggregate_sha256=honest_proof.aggregate_sha256,
            beacon_share=biased_share,
            ed25519_private=colluder_key.ed25519_private,
        )
        biased_seed = derive_public_coin_seed(
            round_idx=round_idx,
            merkle_root=honest_proof.merkle_root,
            aggregate_sha256=honest_proof.aggregate_sha256,
            beacon_shares=[
                (cid, reveals[cid].beacon_share) for cid in honest_proof.included_client_ids
            ],
        )
        attestations = {}
        for cid in honest_proof.included_client_ids:
            sec = _extract_secret(participants_state[cid], round_idx)
            km = _extract_key(km_source[cid])  # type: ignore[arg-type]
            a1, a2 = derive_challenge_vectors(biased_seed, round_idx, sec.quant_weighted.numel())
            c1, c2 = compute_linear_checksums(sec.quant_weighted, a1, a2)
            attestations[cid] = sign_checksum_attestation(
                client_id=cid,
                round_idx=round_idx,
                merkle_root=honest_proof.merkle_root,
                aggregate_sha256=honest_proof.aggregate_sha256,
                challenge_seed=biased_seed,
                checksum_1=c1,
                checksum_2=c2,
                ed25519_private=km.ed25519_private,
            )
        return VerificationProof(
            round_idx=honest_proof.round_idx,
            merkle_root=honest_proof.merkle_root,
            included_client_ids=honest_proof.included_client_ids,
            total_samples=honest_proof.total_samples,
            unmasked_sum_int=honest_proof.unmasked_sum_int,
            aggregate_float=honest_proof.aggregate_float,
            signed_headers=dict(honest_proof.signed_headers),
            merkle_proofs=dict(honest_proof.merkle_proofs),
            server_time_ms=0.0,
            proof_wire_bytes=honest_proof.proof_wire_bytes,
            aggregate_sha256=honest_proof.aggregate_sha256,
            challenge_seed=biased_seed,
            beacon_reveals=reveals,
            checksum_attestations=attestations,
        )

    raise ValueError(f"Unknown collusion attack_mode '{attack_mode}'.")
