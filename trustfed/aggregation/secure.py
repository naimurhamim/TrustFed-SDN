"""Verifiable Secure Aggregation wrapper implementing `Aggregator` (`Step 06` + `L-01` + `L-02`).

Combines:
  - `L-02`: Decentralized OS-random per-tenant keypairs (`TenantPublicRegistry` only on server)
    and Two-Phase Commit-Reveal Public-Coin checksum verification.
  - `L-01`: Privacy-preserving Two-Server 2PC Matrix Beaver robust screening when
    `robust_screening=True`, so neither server ever holds plaintext individual updates `w_i`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from trustfed.aggregation.secure_robust import (
    SCREEN_SCALE_BITS,
    ScreeningShareA,
    ScreeningShareB,
    TwoServerScreenOutcome,
    TwoServerSecureScreener,
)
from trustfed.fl.aggregator import AggregationResult, Aggregator, ClientUpdate
from trustfed.verify.masking import MODULUS_M, TenantPublicRegistry, build_public_registry
from trustfed.verify.protocol import (
    ServerAggregateCommitment,
    SignedTenantSubmission,
    TenantBeaconReveal,
    TenantChecksumAttestation,
    TenantCryptoAgent,
    VerificationProof,
    VerificationVerdict,
    create_local_tenant_agents,
    server_commit_aggregate,
    server_finalize_proof,
    verify_aggregate,
)
from trustfed.verify.quantize import DEFAULT_SCALE_BITS


class SecureAggregator(Aggregator):
    """Privacy-preserving & value-verifiable aggregator (`Step 06` + `L-01` + `L-02`).

    Enforces strict key and update isolation:
      - Key isolation (`L-02`): Never generates or stores tenant private keys in default secure
        mode (`insecure_deterministic_keys=False`).
      - Update confidentiality during robust screening (`L-01`): When `robust_screening=True`,
        uses `TwoServerSecureScreener` over signed additive shares `(ScreeningShareA,
        ScreeningShareB)` so the aggregator never inspects plaintext individual updates in `R4`.
    """

    name: str = "secure_fedavg"

    def __init__(
        self,
        *,
        scale_bits: int = DEFAULT_SCALE_BITS,
        seed: int = 0,
        modulus: int = MODULUS_M,
        expected_clients: Sequence[str] | None = None,
        registry: TenantPublicRegistry | None = None,
        verify_on_aggregate: bool = True,
        raise_on_tamper: bool = True,
        robust_screening: bool = False,
        max_norm_factor: float = 2.5,
        min_cosine_to_median: float = 0.0,
        screen_scale_bits: int = SCREEN_SCALE_BITS,
        consistency_tol: float = 5e-3,
        insecure_deterministic_keys: bool = False,
    ) -> None:
        self.scale_bits = int(scale_bits)
        self.seed = int(seed)
        self.modulus = int(modulus)
        self.expected_clients = (
            tuple(sorted(str(c) for c in expected_clients))
            if expected_clients is not None
            else None
        )
        self.verify_on_aggregate = bool(verify_on_aggregate)
        self.raise_on_tamper = bool(raise_on_tamper)
        self.robust_screening = bool(robust_screening)
        self.max_norm_factor = float(max_norm_factor)
        self.min_cosine_to_median = float(min_cosine_to_median)
        self.screen_scale_bits = int(screen_scale_bits)
        self.consistency_tol = float(consistency_tol)
        self.insecure_deterministic_keys = bool(insecure_deterministic_keys)
        if self.robust_screening:
            self.name = "secure_robust"

        self._two_server_screener = (
            TwoServerSecureScreener(
                max_norm_factor=self.max_norm_factor,
                min_cosine_to_median=self.min_cosine_to_median,
                scale_bits=self.screen_scale_bits,
            )
            if self.robust_screening
            else None
        )
        self._registry: TenantPublicRegistry | None = registry
        self._insecure_agents: dict[str, TenantCryptoAgent] | None = None
        self._server_seen_nonces: set[tuple[str, bytes]] = set()
        self._client_seen_nonces: set[tuple[str, bytes]] = set()
        self.last_proof: VerificationProof | None = None
        self.last_verdict: VerificationVerdict | None = None
        self.last_screen_outcome: TwoServerScreenOutcome | None = None

    @property
    def has_private_keys(self) -> bool:
        """Whether this aggregator instance holds tenant private keys (insecure mode only)."""
        return self._insecure_agents is not None

    def set_registry(self, registry: TenantPublicRegistry) -> None:
        """Register public keys only (`TenantPublicRegistry`); never stores private keys."""
        self._registry = registry

    def _validate_round_participants(self, ordered: tuple[str, ...]) -> None:
        if self._registry is not None:
            registered = set(self._registry.client_ids)
            if set(ordered) == registered:
                return
            if self.robust_screening and set(ordered).issubset(registered):
                return
            missing = sorted(registered - set(ordered))
            raise RuntimeError(
                f"Round aborted: tenant set changed or dropout occurred (missing={missing})."
            )

    def _resolve_agents(
        self,
        ordered: tuple[str, ...],
        client_agents: Mapping[str, TenantCryptoAgent] | None,
    ) -> Mapping[str, TenantCryptoAgent]:
        if client_agents is not None:
            if self._registry is None:
                target_ids = self.expected_clients if self.expected_clients is not None else ordered
                bundles = [client_agents[cid].public_bundle() for cid in target_ids]
                self._registry = build_public_registry(bundles)
            self._validate_round_participants(ordered)
            for agent in client_agents.values():
                if agent.registry is None:
                    agent.set_registry(self._registry)
            return client_agents

        if not self.insecure_deterministic_keys:
            raise RuntimeError(
                "SecureAggregator in secure mode never generates or stores tenant private keys. "
                "Pass external `client_agents` (or run via FLServer / LiveAggregationServer), "
                "or explicitly opt into `insecure_deterministic_keys=True` for legacy sims."
            )

        if self._insecure_agents is None:
            target_ids = self.expected_clients if self.expected_clients is not None else ordered
            agents, registry = create_local_tenant_agents(
                target_ids,
                insecure_deterministic_keys=True,
                seed=self.seed,
            )
            self._insecure_agents = agents
            if self._registry is None:
                self._registry = registry
        else:
            self._validate_round_participants(ordered)
        return self._insecure_agents

    def aggregate_blinded(
        self,
        global_flat_params: torch.Tensor,
        *,
        round_idx: int,
        participant_ids: Sequence[str],
        num_samples_map: Mapping[str, int],
        shares_a: Mapping[str, ScreeningShareA] | None,
        shares_b: Mapping[str, ScreeningShareB] | None,
        prepare_phase1_fn: Callable[[tuple[str, ...]], Sequence[SignedTenantSubmission]],
        reveal_beacon_fn: Callable[[ServerAggregateCommitment], Mapping[str, TenantBeaconReveal]],
        attest_checksum_fn: Callable[
            [ServerAggregateCommitment, Mapping[str, TenantBeaconReveal]],
            tuple[Mapping[str, TenantChecksumAttestation], Sequence[float]],
        ],
    ) -> AggregationResult:
        """Execute strictly blinded screening + Commit-Reveal SecAgg with ZERO plaintext updates."""
        assert self._registry is not None
        ordered = tuple(sorted(str(c) for c in participant_ids))
        device = global_flat_params.device
        dtype = global_flat_params.dtype
        numel = global_flat_params.numel()

        t_total_start = time.perf_counter()

        # 0. Two-Server 2PC Secret-Shared Byzantine Screening (`L-01`)
        screen_outcome: TwoServerScreenOutcome | None = None
        robust_screen_ms = 0.0
        rejected_clients: list[str] = []
        active_participants = ordered
        share_a_bytes = 0
        share_b_bytes = 0
        s2s_bytes = 0
        consistency_max_diff = 0.0

        if self._two_server_screener is not None and len(ordered) >= 3:
            if shares_a is None or shares_b is None:
                raise RuntimeError(
                    "SecureAggregator(robust_screening=True) requires secret screening shares "
                    "(shares_a, shares_b) — plaintext screening is forbidden."
                )
            screen_outcome = self._two_server_screener.screen_shares(
                shares_a,
                shares_b,
                registry=self._registry,
                round_idx=int(round_idx),
            )
            self.last_screen_outcome = screen_outcome
            robust_screen_ms = float(screen_outcome.screen_time_ms)
            rejected_clients = list(screen_outcome.rejected_clients)
            active_participants = tuple(sorted(screen_outcome.accepted_clients))
            share_a_bytes = int(screen_outcome.share_a_bytes_per_tenant)
            share_b_bytes = int(screen_outcome.share_b_bytes_per_tenant)
            s2s_bytes = int(screen_outcome.s2s_bytes_per_tenant)
        else:
            self.last_screen_outcome = None

        weights_map: dict[str, float] = {cid: 0.0 for cid in ordered}
        total_samples = sum(max(1, int(num_samples_map[cid])) for cid in active_participants)
        for cid in active_participants:
            weights_map[cid] = float(max(1, int(num_samples_map[cid]))) / float(total_samples)

        plain_bytes_per_tenant = 24 + 4 * int(numel)

        # Single-survivor edge case after outlier filtering (cannot form SecAgg pair with < 2)
        if len(active_participants) < 2 and screen_outcome is not None:
            new_global = (
                global_flat_params.detach().to(device="cpu", dtype=torch.float32)
                + screen_outcome.aggregate_delta_2pc
            ).to(device=device, dtype=dtype)
            self.last_proof = None
            self.last_verdict = None
            total_elapsed = time.perf_counter() - t_total_start
            meta: dict[str, Any] = {
                "total_samples": int(total_samples),
                "num_clients": len(active_participants),
                "num_submitted": len(ordered),
                "screening_mode": "two_server_2pc_beaver",
                "robust_screen_ms": float(robust_screen_ms),
                "screen_share_a_bytes_per_tenant": share_a_bytes,
                "screen_share_b_bytes_per_tenant": share_b_bytes,
                "screen_s2s_bytes_per_tenant": s2s_bytes,
                "screen_consistency_max_diff": 0.0,
                "scale_bits": self.scale_bits,
                "merkle_root_hex": "",
                "proof_wire_bytes": 0,
                "secure_upload_bytes_per_tenant": 0,
                "plain_upload_bytes_per_tenant": plain_bytes_per_tenant,
                "total_upload_bytes_per_tenant": share_a_bytes + share_b_bytes,
                "upload_overhead_ratio": 1.0,
                "total_round_trip_overhead_ratio": float(
                    share_a_bytes + share_b_bytes + plain_bytes_per_tenant
                )
                / float(2 * plain_bytes_per_tenant),
                "quantize_ms_per_tenant": 0.0,
                "mask_ms_per_tenant": 0.0,
                "checksum_ms_per_tenant": 0.0,
                "sign_ms_per_tenant": 0.0,
                "server_agg_ms": float(robust_screen_ms),
                "verify_ms_per_tenant": 0.0,
                "verified": None,
                "fallback": "single_survivor_no_secagg",
            }
            return AggregationResult(
                new_global_flat_params=new_global,
                aggregation_time_sec=float(total_elapsed),
                accepted_clients=list(active_participants),
                rejected_clients=rejected_clients,
                weights=weights_map,
                metadata=meta,
            )

        # 1. Phase 1 (Tenant-side): quantize -> pairwise mask -> beacon commit -> Ed25519 sign
        submissions = list(prepare_phase1_fn(active_participants))

        # 2. Phase 1.5 (Server-side): verify Phase-1 signatures/nonces, unmask, lock agg digest
        commitment = server_commit_aggregate(
            submissions,
            self._registry,
            round_idx=int(round_idx),
            expected_clients=active_participants,
            seen_nonces=self._server_seen_nonces,
            scale_bits=self.scale_bits,
            modulus=self.modulus,
        )

        # Cross-stage equivocation check: SecAgg cohort aggregate must match 2PC screening delta
        if screen_outcome is not None:
            secagg_delta = commitment.aggregate_float.detach().cpu().to(
                torch.float32
            ) - global_flat_params.detach().cpu().to(torch.float32)
            consistency_max_diff = float(
                (secagg_delta - screen_outcome.aggregate_delta_2pc).abs().max().item()
            )
            if consistency_max_diff > self.consistency_tol:
                raise RuntimeError(
                    f"screening_aggregate_mismatch: max_diff={consistency_max_diff:.4e} "
                    f"> tol={self.consistency_tol:.4e}"
                )

        # 3. Phase 2a & 2b (Tenant-side): reveal beacons -> compute public coin -> sign checksums
        beacon_reveals = reveal_beacon_fn(commitment)
        attestations, checksum_times_ms = attest_checksum_fn(commitment, beacon_reveals)

        # 4. Phase 2c (Server-side): finalize proof transcript
        proof = server_finalize_proof(
            commitment,
            beacon_reveals,
            attestations,
            self._registry,
        )
        self.last_proof = proof

        # 5. Tenant-side verification before applying global update
        verdict: VerificationVerdict | None = None
        if self.verify_on_aggregate:
            verdict = verify_aggregate(
                proof,
                self._registry,
                expected_round_idx=int(round_idx),
                expected_clients=active_participants,
                seen_nonces=self._client_seen_nonces,
                scale_bits=self.scale_bits,
            )
            self.last_verdict = verdict
            if self.raise_on_tamper and not verdict.ok:
                raise RuntimeError(f"SecureAggregator verification failed: {verdict.reason}")

        total_elapsed = time.perf_counter() - t_total_start
        new_global = proof.aggregate_float.to(device=device, dtype=dtype)

        n_clients = len(submissions)
        mean_q_ms = sum(s.quantize_ms for s in submissions) / n_clients
        mean_m_ms = sum(s.mask_ms for s in submissions) / n_clients
        mean_c_ms = sum(checksum_times_ms) / max(1, len(checksum_times_ms))
        mean_s_ms = sum(s.sign_ms for s in submissions) / n_clients
        upload_bytes_per_tenant = int(
            round(sum(s.total_upload_bytes for s in submissions) / n_clients)
        )
        total_upload_per_tenant = upload_bytes_per_tenant + share_a_bytes + share_b_bytes
        proof_per_tenant = float(proof.proof_wire_bytes) / float(max(1, n_clients))
        total_rt_ratio = float(
            total_upload_per_tenant + plain_bytes_per_tenant + proof_per_tenant
        ) / float(2 * plain_bytes_per_tenant)

        meta = {
            "total_samples": int(total_samples),
            "num_clients": n_clients,
            "num_submitted": len(ordered),
            "screening_mode": "two_server_2pc_beaver" if screen_outcome is not None else "none",
            "robust_screen_ms": float(robust_screen_ms),
            "screen_share_a_bytes_per_tenant": share_a_bytes,
            "screen_share_b_bytes_per_tenant": share_b_bytes,
            "screen_s2s_bytes_per_tenant": s2s_bytes,
            "screen_consistency_max_diff": float(consistency_max_diff),
            "scale_bits": self.scale_bits,
            "merkle_root_hex": proof.merkle_root.hex(),
            "proof_wire_bytes": int(proof.proof_wire_bytes),
            "secure_upload_bytes_per_tenant": upload_bytes_per_tenant,
            "plain_upload_bytes_per_tenant": plain_bytes_per_tenant,
            "total_upload_bytes_per_tenant": total_upload_per_tenant,
            "upload_overhead_ratio": float(upload_bytes_per_tenant) / float(plain_bytes_per_tenant),
            "total_round_trip_overhead_ratio": total_rt_ratio,
            "quantize_ms_per_tenant": float(mean_q_ms),
            "mask_ms_per_tenant": float(mean_m_ms),
            "checksum_ms_per_tenant": float(mean_c_ms),
            "sign_ms_per_tenant": float(mean_s_ms),
            "server_agg_ms": float(proof.server_time_ms),
            "verify_ms_per_tenant": float(verdict.verify_time_ms) if verdict is not None else 0.0,
            "verified": bool(verdict.ok) if verdict is not None else None,
        }

        return AggregationResult(
            new_global_flat_params=new_global,
            aggregation_time_sec=float(total_elapsed),
            accepted_clients=list(proof.included_client_ids),
            rejected_clients=rejected_clients,
            weights=weights_map,
            metadata=meta,
        )

    def aggregate(
        self,
        global_flat_params: torch.Tensor,
        updates: Sequence[ClientUpdate],
        *,
        client_agents: Mapping[str, TenantCryptoAgent] | None = None,
    ) -> AggregationResult:
        """Orchestrate tenant-local share generation -> strictly blinded two-server R4 round."""
        if not updates:
            raise ValueError("SecureAggregator received an empty updates sequence.")

        round_idx = int(updates[0].round_idx)
        for upd in updates[1:]:
            if int(upd.round_idx) != round_idx:
                raise RuntimeError(
                    f"Inconsistent round_idx in updates for SecureAggregator: "
                    f"{upd.round_idx} != {round_idx}."
                )

        numel = global_flat_params.numel()
        for upd in updates:
            if upd.flat_params.numel() != numel:
                raise ValueError(
                    f"Client '{upd.client_id}' flat_params length ({upd.flat_params.numel()}) "
                    f"!= global_flat_params length ({numel})."
                )

        ordered = tuple(sorted(str(u.client_id) for u in updates))
        agents = self._resolve_agents(ordered, client_agents)
        assert self._registry is not None

        update_by_id = {str(u.client_id): u for u in updates}
        num_samples_map = {cid: max(1, int(update_by_id[cid].num_samples)) for cid in ordered}

        # Client-side secret-share generation (`L-01`): plaintext stays strictly on tenants
        shares_a: dict[str, ScreeningShareA] | None = None
        shares_b: dict[str, ScreeningShareB] | None = None
        if self._two_server_screener is not None and len(ordered) >= 3:
            shares_a = {}
            shares_b = {}
            for cid in ordered:
                upd = update_by_id[cid]
                sa, sb = agents[cid].create_screening_shares(
                    upd.flat_params,
                    global_flat_params,
                    num_samples=upd.num_samples,
                    round_idx=round_idx,
                    scale_bits=self.screen_scale_bits,
                )
                shares_a[cid] = sa
                shares_b[cid] = sb

        def _prepare_phase1(cohort: tuple[str, ...]) -> list[SignedTenantSubmission]:
            subs: list[SignedTenantSubmission] = []
            for cid in cohort:
                upd = update_by_id[cid]
                subs.append(
                    agents[cid].prepare_phase1(
                        upd.flat_params,
                        num_samples=upd.num_samples,
                        round_idx=round_idx,
                        participants=cohort,
                        scale_bits=self.scale_bits,
                        modulus=self.modulus,
                    )
                )
            return subs

        def _reveal_beacon(commit: ServerAggregateCommitment) -> dict[str, TenantBeaconReveal]:
            return {cid: agents[cid].reveal_beacon(commit) for cid in commit.included_client_ids}

        def _attest_checksum(
            commit: ServerAggregateCommitment,
            reveals: Mapping[str, TenantBeaconReveal],
        ) -> tuple[dict[str, TenantChecksumAttestation], list[float]]:
            atts: dict[str, TenantChecksumAttestation] = {}
            times: list[float] = []
            for cid in commit.included_client_ids:
                att, chk_ms = agents[cid].attest_checksum(commit, reveals)
                atts[cid] = att
                times.append(chk_ms)
            return atts, times

        return self.aggregate_blinded(
            global_flat_params,
            round_idx=round_idx,
            participant_ids=ordered,
            num_samples_map=num_samples_map,
            shares_a=shares_a,
            shares_b=shares_b,
            prepare_phase1_fn=_prepare_phase1,
            reveal_beacon_fn=_reveal_beacon,
            attest_checksum_fn=_attest_checksum,
        )
