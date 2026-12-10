"""Live SDN Federated Aggregation Server (`Step 08` + `L-01` 2PC Screen + `L-02` Commit-Reveal).

Combines:
- Privacy-preserving Two-Server 2PC Matrix Beaver Byzantine screening (`TwoServerSecureScreener`)
- Public-Coin Commit-Reveal Verifiable SecAgg (`server_commit_aggregate`, `server_finalize_proof`)
- Optional server tamper & collusion-forgery injection (`tamper_*`) for live audit demos
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from trustfed.aggregation.secure_robust import (
    SCREEN_SCALE_BITS,
    ScreeningShareA,
    ScreeningShareB,
    TwoServerScreenOutcome,
    TwoServerSecureScreener,
)
from trustfed.fl.aggregator import ClientUpdate, FedAvgAggregator
from trustfed.models import BaseFlowClassifier, evaluate_pytorch_model, get_default_device
from trustfed.verify import (
    DEFAULT_SCALE_BITS,
    MODULUS_M,
    ServerAggregateCommitment,
    SignedTenantSubmission,
    TenantBeaconReveal,
    TenantChecksumAttestation,
    TenantPublicRegistry,
    VerificationProof,
    compute_aggregate_sha256,
    dequantize_weighted_sum,
    derive_challenge_vectors,
    server_commit_aggregate,
    server_finalize_proof,
    tamper_dropped_tenant,
    tamper_modified_aggregate,
    tamper_replayed_update,
    tamper_substituted_update,
)
from trustfed.verify.commitment import sign_beacon_reveal, sign_checksum_attestation
from trustfed.verify.masking import TenantKeyMaterial
from trustfed.verify.protocol import _solve_crt_kernel_delta

ResignCallback = Callable[[Sequence[str], int], list[SignedTenantSubmission]]


@dataclass
class LiveCommitOutcome:
    """Phase 1.5 result returned by `LiveAggregationServer.commit_live_round`."""

    round_idx: int
    commitment: ServerAggregateCommitment | None
    accepted_clients: list[str]
    rejected_clients: list[str]
    robust_screen_ms: float
    server_commit_ms: float
    single_survivor_flat_params: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LiveAggregationOutcome:
    """Complete result returned by `LiveAggregationServer.finalize_live_round`."""

    round_idx: int
    proof: VerificationProof | None
    new_global_flat_params: torch.Tensor
    accepted_clients: list[str]
    rejected_clients: list[str]
    robust_screen_ms: float
    server_agg_proof_ms: float
    tamper_injected: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class LiveAggregationServer:
    """Central aggregation server coordinating blinded 2PC screening + commit-reveal FL rounds."""

    def __init__(
        self,
        global_model: BaseFlowClassifier,
        registry: TenantPublicRegistry,
        *,
        robust_defense: bool = True,
        max_norm_factor: float = 2.5,
        min_cosine_to_median: float = 0.0,
        scale_bits: int = DEFAULT_SCALE_BITS,
        screen_scale_bits: int = SCREEN_SCALE_BITS,
        consistency_tol: float = 5e-3,
        modulus: int = MODULUS_M,
        device: torch.device | None = None,
    ) -> None:
        self.device = device if device is not None else get_default_device(prefer_gpu=False)
        self.global_model = global_model.to(self.device)
        self.registry = registry
        self.robust_defense = bool(robust_defense)
        self.scale_bits = int(scale_bits)
        self.screen_scale_bits = int(screen_scale_bits)
        self.consistency_tol = float(consistency_tol)
        self.modulus = int(modulus)
        self.seen_nonces: set[tuple[str, bytes]] = set()
        self.previous_submissions: list[SignedTenantSubmission] = []
        self.current_round: int = 0
        self.last_proof: VerificationProof | None = None
        self.last_screen_outcome: TwoServerScreenOutcome | None = None
        self._pending_commits: dict[int, tuple[LiveCommitOutcome, list[SignedTenantSubmission]]] = (
            {}
        )

        self._two_server_screener = TwoServerSecureScreener(
            max_norm_factor=float(max_norm_factor),
            min_cosine_to_median=float(min_cosine_to_median),
            scale_bits=self.screen_scale_bits,
        )
        self._fedavg = FedAvgAggregator()

    def get_global_flat_params(self) -> torch.Tensor:
        """Return detached copy of current global flat parameter tensor."""
        return self.global_model.get_flat_params().clone()

    def set_global_flat_params(self, flat_params: torch.Tensor) -> None:
        """Update server global model parameters."""
        self.global_model.set_flat_params(flat_params.detach().to(device=self.device))

    def screen_live_round_2pc(
        self,
        round_idx: int,
        shares_a: Mapping[str, ScreeningShareA],
        shares_b: Mapping[str, ScreeningShareB],
    ) -> TwoServerScreenOutcome:
        """Screen tenant updates via 2PC Matrix Beaver shares (never sees plaintext vectors)."""
        return self._two_server_screener.screen_shares(
            shares_a,
            shares_b,
            registry=self.registry,
            round_idx=int(round_idx),
        )

    def _apply_tamper(
        self,
        proof: VerificationProof,
        submissions: Sequence[SignedTenantSubmission],
        round_idx: int,
        tamper_mode: str,
        *,
        colluder_id: str | None = None,
        colluder_key: TenantKeyMaterial | None = None,
    ) -> VerificationProof:
        mode = tamper_mode.strip().lower()
        if mode == "modified_aggregate":
            return tamper_modified_aggregate(proof, delta_float=0.25, scale_bits=self.scale_bits)
        if mode == "dropped_tenant":
            return tamper_dropped_tenant(
                submissions,
                round_idx=int(round_idx),
                drop_index=-1,
                scale_bits=self.scale_bits,
                modulus=self.modulus,
            )
        if mode == "replayed_update":
            if not self.previous_submissions:
                raise RuntimeError("No previous round submissions available for replayed_update.")
            return tamper_replayed_update(
                submissions,
                self.previous_submissions[0],
                round_idx=int(round_idx),
                scale_bits=self.scale_bits,
                modulus=self.modulus,
            )
        if mode == "substituted_update":
            return tamper_substituted_update(
                submissions,
                round_idx=int(round_idx),
                replace_index=0,
                scale_bits=self.scale_bits,
                modulus=self.modulus,
            )
        if mode == "collusion_forgery":
            a1, a2 = derive_challenge_vectors(
                proof.challenge_seed,
                int(round_idx),
                proof.unmasked_sum_int.numel(),
            )
            delta = _solve_crt_kernel_delta(a1, a2)
            forged_sum = proof.unmasked_sum_int + delta
            forged_sha = compute_aggregate_sha256(forged_sum)
            forged_float = dequantize_weighted_sum(
                forged_sum,
                total_samples=proof.total_samples,
                scale_bits=self.scale_bits,
                dtype=torch.float32,
            )
            reveals = dict(proof.beacon_reveals)
            attestations = dict(proof.checksum_attestations)
            cid = colluder_id or proof.included_client_ids[0]
            if colluder_key is not None:
                reveals[cid] = sign_beacon_reveal(
                    client_id=cid,
                    round_idx=int(round_idx),
                    merkle_root=proof.merkle_root,
                    aggregate_sha256=forged_sha,
                    beacon_share=reveals[cid].beacon_share,
                    ed25519_private=colluder_key.ed25519_private,
                )
                c_att = attestations[cid]
                attestations[cid] = sign_checksum_attestation(
                    client_id=cid,
                    round_idx=int(round_idx),
                    merkle_root=proof.merkle_root,
                    aggregate_sha256=forged_sha,
                    challenge_seed=proof.challenge_seed,
                    checksum_1=c_att.checksum_1,
                    checksum_2=c_att.checksum_2,
                    ed25519_private=colluder_key.ed25519_private,
                )
            else:
                biased = hashlib.sha256(reveals[cid].beacon_share + b"|collude").digest()
                reveals[cid] = TenantBeaconReveal(
                    client_id=cid,
                    round_idx=int(round_idx),
                    merkle_root=proof.merkle_root,
                    aggregate_sha256=forged_sha,
                    beacon_share=biased,
                    signature=reveals[cid].signature,
                )
            return VerificationProof(
                round_idx=proof.round_idx,
                merkle_root=proof.merkle_root,
                included_client_ids=proof.included_client_ids,
                total_samples=proof.total_samples,
                unmasked_sum_int=forged_sum,
                aggregate_float=forged_float,
                signed_headers=dict(proof.signed_headers),
                merkle_proofs=dict(proof.merkle_proofs),
                server_time_ms=proof.server_time_ms,
                proof_wire_bytes=proof.proof_wire_bytes,
                aggregate_sha256=forged_sha,
                challenge_seed=proof.challenge_seed,
                beacon_reveals=reveals,
                checksum_attestations=attestations,
            )
        raise ValueError(f"Unknown tamper_mode '{tamper_mode}'.")

    def commit_live_round(
        self,
        round_idx: int,
        global_flat_params: torch.Tensor,
        client_updates: Sequence[ClientUpdate] | None = None,
        submissions: Sequence[SignedTenantSubmission] = (),
        *,
        screen_outcome: TwoServerScreenOutcome | None = None,
        shares_a: Mapping[str, ScreeningShareA] | None = None,
        shares_b: Mapping[str, ScreeningShareB] | None = None,
        resign_cohort_fn: ResignCallback | None = None,
    ) -> LiveCommitOutcome:
        """Screen via blinded 2PC shares (never plaintext updates) and run Phase-1.5 commit."""
        if self.robust_defense and len(submissions) >= 3:
            if screen_outcome is None:
                if shares_a is not None and shares_b is not None:
                    screen_outcome = self.screen_live_round_2pc(round_idx, shares_a, shares_b)
                else:
                    raise RuntimeError(
                        "LiveAggregationServer(robust_defense=True) requires "
                        "`screen_outcome` or `(shares_a, shares_b)` — plaintext screening blocked."
                    )
            self.last_screen_outcome = screen_outcome
            accepted = list(screen_outcome.accepted_clients)
            rejected = list(screen_outcome.rejected_clients)
            robust_ms = float(screen_outcome.screen_time_ms)
        else:
            self.last_screen_outcome = None
            accepted = sorted(s.header.client_id for s in submissions)
            rejected = []
            robust_ms = 0.0

        active_subs = [s for s in submissions if s.header.client_id in accepted]
        if rejected and len(accepted) >= 2 and resign_cohort_fn is not None:
            active_subs = list(resign_cohort_fn(accepted, int(round_idx)))

        if len(active_subs) < 2:
            if screen_outcome is not None:
                survivor_params = (
                    global_flat_params.detach().cpu().to(torch.float32)
                    + screen_outcome.aggregate_delta_2pc
                )
            elif client_updates:
                acc_set = set(accepted)
                filt = [u for u in client_updates if u.client_id in acc_set]
                survivor_params = self._fedavg.aggregate(
                    global_flat_params, filt
                ).new_global_flat_params
            else:
                raise RuntimeError("Single-survivor fallback without 2PC delta or client_updates.")
            outcome = LiveCommitOutcome(
                round_idx=int(round_idx),
                commitment=None,
                accepted_clients=accepted,
                rejected_clients=rejected,
                robust_screen_ms=float(robust_ms),
                server_commit_ms=float(robust_ms),
                single_survivor_flat_params=survivor_params,
                metadata={"fallback": "single_survivor_no_secagg"},
            )
            self._pending_commits[int(round_idx)] = (outcome, active_subs)
            return outcome

        commitment = server_commit_aggregate(
            active_subs,
            self.registry,
            round_idx=int(round_idx),
            expected_clients=accepted,
            seen_nonces=self.seen_nonces,
            scale_bits=self.scale_bits,
            modulus=self.modulus,
        )

        consistency_diff = 0.0
        if screen_outcome is not None:
            secagg_delta = commitment.aggregate_float.detach().cpu().to(
                torch.float32
            ) - global_flat_params.detach().cpu().to(torch.float32)
            consistency_diff = float(
                (secagg_delta - screen_outcome.aggregate_delta_2pc).abs().max().item()
            )
            if consistency_diff > self.consistency_tol:
                raise RuntimeError(
                    f"screening_aggregate_mismatch: max_diff={consistency_diff:.4e} "
                    f"> tol={self.consistency_tol:.4e}"
                )

        outcome = LiveCommitOutcome(
            round_idx=int(round_idx),
            commitment=commitment,
            accepted_clients=accepted,
            rejected_clients=rejected,
            robust_screen_ms=float(robust_ms),
            server_commit_ms=float(commitment.server_time_ms),
            metadata={"screen_consistency_max_diff": consistency_diff},
        )
        self._pending_commits[int(round_idx)] = (outcome, active_subs)
        return outcome

    def finalize_live_round(
        self,
        round_idx: int,
        beacon_reveals: Mapping[str, TenantBeaconReveal],
        checksum_attestations: Mapping[str, TenantChecksumAttestation],
        *,
        tamper_mode: str | None = None,
        colluder_id: str | None = None,
        colluder_key: TenantKeyMaterial | None = None,
    ) -> LiveAggregationOutcome:
        """Execute Phase 2c proof assembly (or tamper simulation) after Phase 2 reveals."""
        if int(round_idx) not in self._pending_commits:
            raise RuntimeError(f"No pending Phase-1.5 commit found for round {round_idx}.")
        commit_outcome, active_subs = self._pending_commits.pop(int(round_idx))
        if commit_outcome.commitment is None:
            assert commit_outcome.single_survivor_flat_params is not None
            self.set_global_flat_params(commit_outcome.single_survivor_flat_params)
            self.current_round = int(round_idx)
            return LiveAggregationOutcome(
                round_idx=int(round_idx),
                proof=None,
                new_global_flat_params=commit_outcome.single_survivor_flat_params,
                accepted_clients=commit_outcome.accepted_clients,
                rejected_clients=commit_outcome.rejected_clients,
                robust_screen_ms=commit_outcome.robust_screen_ms,
                server_agg_proof_ms=commit_outcome.server_commit_ms,
                metadata=dict(commit_outcome.metadata),
            )

        proof = server_finalize_proof(
            commit_outcome.commitment,
            beacon_reveals,
            checksum_attestations,
            self.registry,
        )
        new_flat = proof.aggregate_float.detach().to(device=self.device).clone()

        if tamper_mode is not None:
            tampered_proof = self._apply_tamper(
                proof,
                active_subs,
                int(round_idx),
                tamper_mode,
                colluder_id=colluder_id,
                colluder_key=colluder_key,
            )
            return LiveAggregationOutcome(
                round_idx=int(round_idx),
                proof=tampered_proof,
                new_global_flat_params=new_flat,
                accepted_clients=commit_outcome.accepted_clients,
                rejected_clients=commit_outcome.rejected_clients,
                robust_screen_ms=commit_outcome.robust_screen_ms,
                server_agg_proof_ms=float(proof.server_time_ms),
                tamper_injected=tamper_mode,
            )

        self.previous_submissions = list(active_subs)
        self.last_proof = proof
        self.set_global_flat_params(new_flat)
        self.current_round = int(round_idx)

        return LiveAggregationOutcome(
            round_idx=int(round_idx),
            proof=proof,
            new_global_flat_params=new_flat,
            accepted_clients=commit_outcome.accepted_clients,
            rejected_clients=commit_outcome.rejected_clients,
            robust_screen_ms=commit_outcome.robust_screen_ms,
            server_agg_proof_ms=float(proof.server_time_ms),
        )

    def aggregate_live_round(
        self,
        round_idx: int,
        global_flat_params: torch.Tensor,
        client_updates: Sequence[ClientUpdate],
        submissions: Sequence[SignedTenantSubmission],
        *,
        resign_cohort_fn: ResignCallback | None = None,
        use_verifiable_secagg: bool = False,
        tamper_mode: str | None = None,
    ) -> LiveAggregationOutcome:
        """Run unverified plaintext `FedAvg` baseline ONLY (`use_verifiable_secagg=False`)."""
        if use_verifiable_secagg:
            raise RuntimeError(
                "Verifiable SecAgg now executes Two-Server 2PC screening + Two-Phase "
                "Commit-Reveal protocol; call `commit_live_round()` -> Phase 2 -> "
                "`finalize_live_round()`."
            )
        _ = (submissions, resign_cohort_fn, tamper_mode)
        t0 = time.perf_counter()
        screen_res = self._fedavg.aggregate(global_flat_params, client_updates)
        robust_ms = (time.perf_counter() - t0) * 1000.0
        self.set_global_flat_params(screen_res.new_global_flat_params)
        self.current_round = int(round_idx)
        return LiveAggregationOutcome(
            round_idx=int(round_idx),
            proof=None,
            new_global_flat_params=screen_res.new_global_flat_params,
            accepted_clients=list(screen_res.accepted_clients),
            rejected_clients=list(screen_res.rejected_clients),
            robust_screen_ms=float(robust_ms),
            server_agg_proof_ms=float(screen_res.aggregation_time_sec * 1000.0),
        )

    def evaluate_global(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        *,
        batch_size: int = 2048,
    ) -> dict[str, Any]:
        """Evaluate the server's current global model against held-out live test flows."""
        return evaluate_pytorch_model(
            self.global_model,
            X_test,
            y_test,
            batch_size=batch_size,
            device=self.device,
        )
