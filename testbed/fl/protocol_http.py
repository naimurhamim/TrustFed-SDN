"""HTTP/mTLS + binary wire RPC transport for live SDN FL rounds (`Step 08`, `L-01`, `L-02`, `S-05`).

Supports:
  - Mutual TLS (`TLSConfig`) using `ssl.SSLContext` (`CERT_REQUIRED`) over `ThreadingHTTPServer`.
  - Independent **Helper Server A** (`LiveHelperHTTPServer` / `LiveHelperHTTPClient`) and
    **Primary Server B** (`LiveAggregationHTTPServer` / `LiveTenantHTTPClient`) executing 2PC
    Matrix Beaver screening (`L-01`) with zero plaintext updates transmitted on `/submit`.
  - Two-Phase Commit-Reveal Public-Coin Verifiable SecAgg (`L-02`).
"""

from __future__ import annotations

import base64
import json
import socket
import ssl
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch
from cryptography.hazmat.primitives.asymmetric import ed25519

from testbed.fl.aggregation_server import LiveAggregationServer
from testbed.fl.tls import (
    TLSConfig,
    build_client_ssl_context,
    build_server_ssl_context,
)
from trustfed.aggregation.secure_robust import (
    MatrixBeaverShare,
    ScreeningServerA,
    ScreeningServerB,
    ScreeningShareA,
    ScreeningShareB,
    TwoServerScreenOutcome,
    generate_matrix_beaver_triples,
    screen_from_gram_matrix,
)
from trustfed.fl.aggregator import (
    ClientUpdate,
    deserialize_tensor_payload,
    serialize_tensor_payload,
)
from trustfed.verify import (
    MerkleInclusionProof,
    ServerAggregateCommitment,
    SignedTenantSubmission,
    TenantBeaconReveal,
    TenantChecksumAttestation,
    TenantCommitmentHeader,
    TenantPublicRegistry,
    VerificationProof,
    pack_masked_48bit,
    unpack_masked_48bit,
)
from trustfed.verify.masking import TenantKeyMaterial


def _b64_encode(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _b64_decode(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"))


class _MTLSThreadingHTTPServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` wrapping client sockets cleanly in `ssl.SSLContext`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.ssl_context = ssl_context
        self._tls_lock = threading.Lock()
        self.tls_rejected_count: int = 0
        super().__init__(server_address, handler_cls)

    def finish_request(self, request: socket.socket, client_address: Any) -> None:
        if self.ssl_context is None:
            super().finish_request(request, client_address)
            return
        try:
            wrapped = self.ssl_context.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
            with self._tls_lock:
                self.tls_rejected_count += 1
            try:
                request.close()
            except OSError:
                pass
            return

        try:
            self.RequestHandlerClass(wrapped, client_address, self)
        finally:
            try:
                wrapped.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                wrapped.close()
            except OSError:
                pass


class _BaseJSONClient:
    """Shared HTTP/HTTPS JSON RPC client supporting optional mutual TLS."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 15.0,
        tls_config: TLSConfig | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.tls_config = tls_config
        self._ssl_context = build_client_ssl_context(tls_config) if tls_config is not None else None

    def _get_json(self, path: str) -> tuple[dict[str, Any], float, int]:
        t0 = time.perf_counter()
        with urllib.request.urlopen(
            f"{self.base_url}{path}",
            timeout=self.timeout,
            context=self._ssl_context,
        ) as resp:
            raw = resp.read()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return dict(json.loads(raw.decode("utf-8"))), float(elapsed_ms), len(raw)

    def _post_json(
        self, path: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], float, int, int]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(
            req,
            timeout=self.timeout,
            context=self._ssl_context,
        ) as resp:
            raw = resp.read()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return dict(json.loads(raw.decode("utf-8"))), float(elapsed_ms), len(body), len(raw)


def submission_to_wire_dict(
    sub: SignedTenantSubmission,
    update: ClientUpdate,
    *,
    include_plaintext: bool = False,
) -> dict[str, Any]:
    """Serialize a `SignedTenantSubmission` (omitting plaintext `model_b64` by default)."""
    payload: dict[str, Any] = {
        "client_id": sub.header.client_id,
        "round_idx": int(sub.header.round_idx),
        "numel": int(sub.masked_update.numel()),
        "header_b64": _b64_encode(sub.header_wire_bytes),
        "masked_b64": _b64_encode(sub.masked_wire_bytes),
        "num_samples": int(update.num_samples),
        "train_loss": float(update.train_loss),
        "local_train_time_sec": float(update.local_train_time_sec),
        "timings_ms": {
            "quantize_ms": float(sub.quantize_ms),
            "mask_ms": float(sub.mask_ms),
            "checksum_ms": float(sub.checksum_ms),
            "sign_ms": float(sub.sign_ms),
        },
        "metadata": dict(update.metadata),
    }
    if include_plaintext:
        model_wire = serialize_tensor_payload(
            update.flat_params,
            num_samples=update.num_samples,
            round_idx=update.round_idx,
        )
        payload["model_b64"] = _b64_encode(model_wire)
    return payload


def wire_dict_to_submission(
    data: dict[str, Any],
    global_flat_ref: torch.Tensor,
) -> tuple[SignedTenantSubmission, ClientUpdate | None]:
    """Reconstruct `SignedTenantSubmission` (and `ClientUpdate` ONLY if `model_b64` sent)."""
    header_wire = _b64_decode(data["header_b64"])
    masked_wire = _b64_decode(data["masked_b64"])

    header = TenantCommitmentHeader.from_bytes(header_wire)
    masked_tensor = unpack_masked_48bit(masked_wire, int(data["numel"]))

    t = data.get("timings_ms", {})
    sub = SignedTenantSubmission(
        header=header,
        masked_update=masked_tensor,
        masked_wire_bytes=masked_wire,
        header_wire_bytes=header_wire,
        quantize_ms=float(t.get("quantize_ms", 0.0)),
        mask_ms=float(t.get("mask_ms", 0.0)),
        checksum_ms=float(t.get("checksum_ms", 0.0)),
        sign_ms=float(t.get("sign_ms", 0.0)),
    )

    upd: ClientUpdate | None = None
    if "model_b64" in data and data["model_b64"]:
        model_wire = _b64_decode(data["model_b64"])
        flat_params, num_samples, round_idx = deserialize_tensor_payload(model_wire)
        flat_delta = flat_params - global_flat_ref.detach().to(device="cpu", dtype=torch.float32)
        upd = ClientUpdate(
            client_id=str(data["client_id"]),
            flat_params=flat_params,
            flat_delta=flat_delta,
            num_samples=int(num_samples),
            train_loss=float(data.get("train_loss", 0.0)),
            local_train_time_sec=float(data.get("local_train_time_sec", 0.0)),
            upload_bytes=len(masked_wire) + len(header_wire),
            round_idx=int(round_idx),
            metadata=dict(data.get("metadata", {})),
        )
    return sub, upd


def _merkle_to_wire(merkle_proofs: Mapping[str, MerkleInclusionProof]) -> dict[str, Any]:
    return {
        cid: {
            "leaf_index": int(mp.leaf_index),
            "leaf_hash_b64": _b64_encode(mp.leaf_hash),
            "siblings": [[_b64_encode(sib), side] for sib, side in mp.siblings],
            "root_hash_b64": _b64_encode(mp.root_hash),
        }
        for cid, mp in merkle_proofs.items()
    }


def _wire_to_merkle(raw_map: Mapping[str, Any]) -> dict[str, MerkleInclusionProof]:
    return {
        cid: MerkleInclusionProof(
            leaf_index=int(mp["leaf_index"]),
            leaf_hash=_b64_decode(mp["leaf_hash_b64"]),
            siblings=tuple((_b64_decode(s_b64), str(side)) for s_b64, side in mp["siblings"]),
            root_hash=_b64_decode(mp["root_hash_b64"]),
        )
        for cid, mp in raw_map.items()
    }


def commit_to_wire_dict(commit: ServerAggregateCommitment) -> dict[str, Any]:
    """Serialize Phase-1.5 `ServerAggregateCommitment` for HTTP download."""
    sum_bytes = commit.unmasked_sum_int.detach().cpu().to(dtype=torch.int64).numpy().tobytes()
    agg_wire = serialize_tensor_payload(
        commit.aggregate_float,
        num_samples=commit.total_samples,
        round_idx=commit.round_idx,
    )
    headers_dict = {cid: _b64_encode(hdr.to_bytes()) for cid, hdr in commit.signed_headers.items()}
    return {
        "round_idx": int(commit.round_idx),
        "merkle_root_b64": _b64_encode(commit.merkle_root),
        "included_client_ids": list(commit.included_client_ids),
        "total_samples": int(commit.total_samples),
        "aggregate_sha256_b64": _b64_encode(commit.aggregate_sha256),
        "unmasked_sum_int_b64": _b64_encode(sum_bytes),
        "aggregate_b64": _b64_encode(agg_wire),
        "signed_headers": headers_dict,
        "merkle_proofs": _merkle_to_wire(commit.merkle_proofs),
        "server_time_ms": float(commit.server_time_ms),
    }


def wire_dict_to_commit(data: dict[str, Any]) -> ServerAggregateCommitment:
    """Reconstruct `ServerAggregateCommitment` from wire JSON."""
    sum_arr = np.frombuffer(_b64_decode(data["unmasked_sum_int_b64"]), dtype=np.int64).copy()
    agg_float, _, _ = deserialize_tensor_payload(_b64_decode(data["aggregate_b64"]))
    signed_headers = {
        cid: TenantCommitmentHeader.from_bytes(_b64_decode(b64_str))
        for cid, b64_str in data["signed_headers"].items()
    }
    return ServerAggregateCommitment(
        round_idx=int(data["round_idx"]),
        merkle_root=_b64_decode(data["merkle_root_b64"]),
        included_client_ids=tuple(data["included_client_ids"]),
        total_samples=int(data["total_samples"]),
        aggregate_sha256=_b64_decode(data["aggregate_sha256_b64"]),
        unmasked_sum_int=torch.from_numpy(sum_arr),
        aggregate_float=agg_float,
        signed_headers=signed_headers,
        merkle_proofs=_wire_to_merkle(data["merkle_proofs"]),
        server_time_ms=float(data["server_time_ms"]),
    )


def proof_to_wire_dict(proof: VerificationProof) -> dict[str, Any]:
    """Serialize `VerificationProof` cleanly for HTTP download."""
    sum_bytes = proof.unmasked_sum_int.detach().cpu().to(dtype=torch.int64).numpy().tobytes()
    agg_wire = serialize_tensor_payload(
        proof.aggregate_float,
        num_samples=proof.total_samples,
        round_idx=proof.round_idx,
    )
    headers_dict = {cid: _b64_encode(hdr.to_bytes()) for cid, hdr in proof.signed_headers.items()}
    reveals_dict = {cid: _b64_encode(rev.to_bytes()) for cid, rev in proof.beacon_reveals.items()}
    atts_dict = {
        cid: _b64_encode(att.to_bytes()) for cid, att in proof.checksum_attestations.items()
    }
    return {
        "round_idx": int(proof.round_idx),
        "merkle_root_b64": _b64_encode(proof.merkle_root),
        "included_client_ids": list(proof.included_client_ids),
        "total_samples": int(proof.total_samples),
        "unmasked_sum_int_b64": _b64_encode(sum_bytes),
        "aggregate_b64": _b64_encode(agg_wire),
        "signed_headers": headers_dict,
        "merkle_proofs": _merkle_to_wire(proof.merkle_proofs),
        "server_time_ms": float(proof.server_time_ms),
        "proof_wire_bytes": int(proof.proof_wire_bytes),
        "aggregate_sha256_b64": _b64_encode(proof.aggregate_sha256),
        "challenge_seed_b64": _b64_encode(proof.challenge_seed),
        "beacon_reveals": reveals_dict,
        "checksum_attestations": atts_dict,
    }


def wire_dict_to_proof(data: dict[str, Any]) -> VerificationProof:
    """Reconstruct `VerificationProof` from wire JSON."""
    sum_raw = _b64_decode(data["unmasked_sum_int_b64"])
    sum_arr = np.frombuffer(sum_raw, dtype=np.int64).copy()
    unmasked_sum = torch.from_numpy(sum_arr)

    agg_float, _, _ = deserialize_tensor_payload(_b64_decode(data["aggregate_b64"]))
    signed_headers = {
        cid: TenantCommitmentHeader.from_bytes(_b64_decode(b64_str))
        for cid, b64_str in data["signed_headers"].items()
    }
    beacon_reveals = {
        cid: TenantBeaconReveal.from_bytes(_b64_decode(b64_str))
        for cid, b64_str in data.get("beacon_reveals", {}).items()
    }
    checksum_atts = {
        cid: TenantChecksumAttestation.from_bytes(_b64_decode(b64_str))
        for cid, b64_str in data.get("checksum_attestations", {}).items()
    }
    return VerificationProof(
        round_idx=int(data["round_idx"]),
        merkle_root=_b64_decode(data["merkle_root_b64"]),
        included_client_ids=tuple(data["included_client_ids"]),
        total_samples=int(data["total_samples"]),
        unmasked_sum_int=unmasked_sum,
        aggregate_float=agg_float,
        signed_headers=signed_headers,
        merkle_proofs=_wire_to_merkle(data["merkle_proofs"]),
        server_time_ms=float(data["server_time_ms"]),
        proof_wire_bytes=int(data["proof_wire_bytes"]),
        aggregate_sha256=_b64_decode(data.get("aggregate_sha256_b64", "")),
        challenge_seed=_b64_decode(data.get("challenge_seed_b64", "")),
        beacon_reveals=beacon_reveals,
        checksum_attestations=checksum_atts,
    )


def repack_submission_header_b64(sub: SignedTenantSubmission) -> dict[str, str]:
    """Serialize only the updated header and masked vector after cohort re-masking."""
    packed = pack_masked_48bit(sub.masked_update)
    return {
        "client_id": sub.header.client_id,
        "round_idx": str(sub.header.round_idx),
        "numel": str(sub.masked_update.numel()),
        "header_b64": _b64_encode(sub.header_wire_bytes),
        "masked_b64": _b64_encode(packed),
    }


def _np_to_b64(arr: np.ndarray) -> str:
    return _b64_encode(arr.astype("<u8", copy=False).tobytes())


def _b64_to_u64(raw_b64: str, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.frombuffer(_b64_decode(raw_b64), dtype="<u8").astype(np.uint64, copy=True)
    return arr.reshape(shape)


class LiveHelperHTTPServer:
    """Non-colluding Helper Server A HTTP/mTLS endpoint holding ONLY `Share A` PRG seeds."""

    def __init__(
        self,
        *,
        registry: TenantPublicRegistry | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        tls_config: TLSConfig | None = None,
    ) -> None:
        self.registry = registry
        self.tls_config = tls_config
        self.server_a = ScreeningServerA()
        self._lock = threading.Lock()

        parent = self

        class _HelperHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                _ = (format, args)

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                return dict(json.loads(raw.decode("utf-8")))

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(
                        200,
                        {"ok": True, "role": "helper_server_a", "tls": parent.tls_enabled},
                    )
                    return
                self._send_json(404, {"error": f"Unknown helper GET path: {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    data = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return

                if self.path == "/screen_share_a":
                    with parent._lock:
                        sa = ScreeningShareA.from_bytes(_b64_decode(data["share_a_b64"]))
                        parent.server_a.receive_share(sa, registry=parent.registry)
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "client_id": sa.client_id,
                                "round_idx": int(sa.round_idx),
                                "wire_bytes": int(sa.wire_bytes),
                            },
                        )
                    return

                if self.path == "/beaver_meta":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        meta = parent.server_a.get_round_metadata(r_idx)
                        self._send_json(
                            200,
                            {
                                "round_idx": r_idx,
                                "meta": {cid: list(vals) for cid, vals in meta.items()},
                            },
                        )
                    return

                if self.path == "/beaver_mask":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        ordered = list(data["ordered_ids"])
                        k = int(data["k"])
                        d = int(data["d"])
                        u_a = _b64_to_u64(data["u_share_a_b64"], (k, d))
                        w_a = _b64_to_u64(data["w_share_a_b64"], (k, k))
                        e_a = parent.server_a.compute_beaver_masked_a(
                            r_idx, ordered, MatrixBeaverShare(u_share=u_a, w_share=w_a)
                        )
                        self._send_json(200, {"ok": True, "e_a_b64": _np_to_b64(e_a)})
                    return

                if self.path == "/beaver_gram":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        k = int(data["k"])
                        d = int(data["d"])
                        e_opened = _b64_to_u64(data["e_opened_b64"], (k, d))
                        g_a = parent.server_a.compute_gram_share_a(r_idx, e_opened)
                        self._send_json(200, {"ok": True, "g_a_b64": _np_to_b64(g_a)})
                    return

                if self.path == "/cohort_sum":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        accepted = list(data["accepted_ids"])
                        z_a, total_samples = parent.server_a.compute_cohort_aggregate_share_a(
                            r_idx, accepted
                        )
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "z_a_b64": _np_to_b64(z_a),
                                "total_samples": int(total_samples),
                            },
                        )
                    return

                if self.path == "/clear_round":
                    with parent._lock:
                        parent.server_a.clear_round(int(data["round_idx"]))
                        self._send_json(200, {"ok": True})
                    return

                self._send_json(404, {"error": f"Unknown helper POST path: {self.path}"})

        ssl_ctx = build_server_ssl_context(tls_config) if tls_config is not None else None
        self._httpd = _MTLSThreadingHTTPServer(
            (host, int(port)), _HelperHandler, ssl_context=ssl_ctx
        )
        self.host, self.port = self._httpd.server_address
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def tls_enabled(self) -> bool:
        return self.tls_config is not None

    @property
    def tls_rejected_count(self) -> int:
        return int(self._httpd.tls_rejected_count)

    @property
    def base_url(self) -> str:
        scheme = "https" if self.tls_enabled else "http"
        return f"{scheme}://{self.host}:{self.port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> LiveHelperHTTPServer:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


class LiveHelperHTTPClient(_BaseJSONClient):
    """HTTP/mTLS client used to communicate with non-colluding `LiveHelperHTTPServer`."""

    def submit_share_a(self, share_a: ScreeningShareA) -> tuple[float, int]:
        _, ms, up_bytes, _ = self._post_json(
            "/screen_share_a",
            {"share_a_b64": _b64_encode(share_a.to_bytes())},
        )
        return float(ms), int(up_bytes)

    def get_beaver_meta(self, round_idx: int) -> dict[str, tuple[int, int, int, int]]:
        resp, _, _, _ = self._post_json("/beaver_meta", {"round_idx": int(round_idx)})
        return {cid: tuple(int(v) for v in vals) for cid, vals in resp["meta"].items()}  # type: ignore[misc]

    def compute_beaver_masked_a(
        self,
        round_idx: int,
        ordered_ids: Sequence[str],
        triple_a: MatrixBeaverShare,
    ) -> tuple[np.ndarray, int]:
        k, d = triple_a.u_share.shape
        resp, _, up_b, dl_b = self._post_json(
            "/beaver_mask",
            {
                "round_idx": int(round_idx),
                "ordered_ids": list(ordered_ids),
                "k": int(k),
                "d": int(d),
                "u_share_a_b64": _np_to_b64(triple_a.u_share),
                "w_share_a_b64": _np_to_b64(triple_a.w_share),
            },
        )
        return _b64_to_u64(resp["e_a_b64"], (k, d)), int(up_b + dl_b)

    def compute_gram_share_a(
        self,
        round_idx: int,
        e_opened: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        k, d = e_opened.shape
        resp, _, up_b, dl_b = self._post_json(
            "/beaver_gram",
            {
                "round_idx": int(round_idx),
                "k": int(k),
                "d": int(d),
                "e_opened_b64": _np_to_b64(e_opened),
            },
        )
        return _b64_to_u64(resp["g_a_b64"], (k, k)), int(up_b + dl_b)

    def compute_cohort_aggregate_share_a(
        self,
        round_idx: int,
        accepted_ids: Sequence[str],
        numel: int,
    ) -> tuple[np.ndarray, int, int]:
        resp, _, up_b, dl_b = self._post_json(
            "/cohort_sum",
            {"round_idx": int(round_idx), "accepted_ids": list(accepted_ids)},
        )
        z_a = _b64_to_u64(resp["z_a_b64"], (int(numel),))
        return z_a, int(resp["total_samples"]), int(up_b + dl_b)

    def clear_round(self, round_idx: int) -> None:
        self._post_json("/clear_round", {"round_idx": int(round_idx)})


class LiveAggregationHTTPServer:
    """Multi-threaded HTTP/mTLS server wrapping `LiveAggregationServer` + 2PC screening."""

    def __init__(
        self,
        agg_server: LiveAggregationServer,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        tls_config: TLSConfig | None = None,
        helper_client: LiveHelperHTTPClient | None = None,
    ) -> None:
        self.agg_server = agg_server
        self.tls_config = tls_config
        self.helper_client = helper_client
        self._server_b = ScreeningServerB()
        self._local_helper_a: ScreeningServerA | None = (
            None if helper_client is not None else ScreeningServerA()
        )
        self._lock = threading.Lock()
        self._round_submissions: dict[int, dict[str, SignedTenantSubmission]] = {}
        self._round_plaintext_updates: dict[int, dict[str, ClientUpdate]] = {}
        self._last_resign_cohort: dict[int, dict[str, SignedTenantSubmission]] = {}
        self._round_beacons: dict[int, dict[str, TenantBeaconReveal]] = {}
        self._round_attestations: dict[int, dict[str, TenantChecksumAttestation]] = {}
        self._round_screen_outcomes: dict[int, TwoServerScreenOutcome] = {}

        parent = self

        def _execute_remote_2pc_screen(
            r_idx: int, ordered_ids: list[str]
        ) -> TwoServerScreenOutcome:
            assert parent.helper_client is not None
            t0 = time.perf_counter()
            meta_a = parent.helper_client.get_beaver_meta(r_idx)
            b_bucket = parent._server_b._shares_b.get(r_idx, {})
            for cid in ordered_ids:
                if cid not in meta_a or cid not in b_bucket:
                    raise RuntimeError(f"Missing 2PC share for '{cid}' in round {r_idx}.")
                sa_n, sa_d, sa_bits, _ = meta_a[cid]
                sb = b_bucket[cid]
                if sa_n != sb.num_samples or sa_d != sb.numel or sa_bits != sb.scale_bits:
                    raise RuntimeError(f"Share A/B metadata mismatch for '{cid}'.")

            k = len(ordered_ids)
            d = int(b_bucket[ordered_ids[0]].numel)
            eff_bits = int(b_bucket[ordered_ids[0]].scale_bits)
            triple_a, triple_b = generate_matrix_beaver_triples(k, d)
            e_a, b1 = parent.helper_client.compute_beaver_masked_a(r_idx, ordered_ids, triple_a)
            e_b = parent._server_b.compute_beaver_masked_b(r_idx, ordered_ids, triple_b)
            e_opened = (e_a + e_b).astype(np.uint64)

            g_a, b2 = parent.helper_client.compute_gram_share_a(r_idx, e_opened)
            g_b = parent._server_b.compute_gram_share_b(r_idx, e_opened)
            gram_float = ((g_a + g_b).astype(np.uint64)).view(np.int64).astype(np.float64) / (
                float(1 << eff_bits) ** 2
            )

            screener = parent.agg_server._two_server_screener
            accepted, rejected, norms, cos_to_core, peer_cos, core_clique = screen_from_gram_matrix(
                ordered_ids,
                gram_float,
                max_norm_factor=screener.max_norm_factor,
                min_cosine_to_median=screener.min_cosine_to_median,
                min_peer_cosine=screener.min_peer_cosine,
            )
            z_a, total_samp_a, b3 = parent.helper_client.compute_cohort_aggregate_share_a(
                r_idx, accepted, d
            )
            agg_delta_2pc = parent._server_b.combine_cohort_aggregate_delta(
                r_idx, accepted, z_a, total_samp_a, scale_bits=eff_bits
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            share_a_bytes = int(sum(meta_a[c][3] for c in ordered_ids) / max(1, k))
            share_b_bytes = int(sum(b_bucket[c].wire_bytes for c in ordered_ids) / max(1, k))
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
                s2s_bytes_per_tenant=int((b1 + b2 + b3) // max(1, k)),
            )

        def _run_2pc_screen(r_idx: int, ordered_ids: list[str]) -> TwoServerScreenOutcome:
            if parent.helper_client is not None:
                return _execute_remote_2pc_screen(r_idx, ordered_ids)
            assert parent._local_helper_a is not None
            return parent.agg_server._two_server_screener.screen_round(
                parent._local_helper_a,
                parent._server_b,
                round_idx=r_idx,
                client_ids=ordered_ids,
            )

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                _ = (format, args)

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                return dict(json.loads(raw.decode("utf-8")))

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/health":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "round_idx": parent.agg_server.current_round,
                            "tls": parent.tls_enabled,
                        },
                    )
                    return
                if parsed.path == "/model":
                    with parent._lock:
                        g_flat = parent.agg_server.get_global_flat_params()
                        wire = serialize_tensor_payload(
                            g_flat, num_samples=0, round_idx=parent.agg_server.current_round
                        )
                        self._send_json(
                            200,
                            {
                                "round_idx": int(parent.agg_server.current_round),
                                "model_b64": _b64_encode(wire),
                                "model_bytes": len(wire),
                            },
                        )
                    return
                if parsed.path == "/beacons":
                    qs = urllib.parse.parse_qs(parsed.query)
                    r_str = (qs.get("round_idx") or [None])[0]
                    if r_str is None:
                        self._send_json(400, {"error": "round_idx query parameter required."})
                        return
                    r_idx = int(r_str)
                    with parent._lock:
                        revs = parent._round_beacons.get(r_idx, {})
                        self._send_json(
                            200,
                            {
                                "round_idx": r_idx,
                                "beacon_reveals": {
                                    cid: _b64_encode(rev.to_bytes()) for cid, rev in revs.items()
                                },
                            },
                        )
                    return
                self._send_json(404, {"error": f"Unknown GET path: {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    data = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                    return

                if self.path == "/submit":
                    with parent._lock:
                        g_flat = parent.agg_server.get_global_flat_params()
                        sub, upd = wire_dict_to_submission(data, g_flat)
                        r_idx = int(sub.header.round_idx)
                        cid = sub.header.client_id
                        parent._round_submissions.setdefault(r_idx, {})[cid] = sub
                        if upd is not None:
                            parent._round_plaintext_updates.setdefault(r_idx, {})[cid] = upd
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "client_id": cid,
                                "round_idx": r_idx,
                                "upload_bytes": int(sub.total_upload_bytes),
                                "plaintext_omitted": upd is None,
                            },
                        )
                    return

                if self.path == "/screen_share_a":
                    with parent._lock:
                        if parent._local_helper_a is None:
                            self._send_json(
                                400,
                                {"error": "Remote Helper Server A configured; send Share A there."},
                            )
                            return
                        sa = ScreeningShareA.from_bytes(_b64_decode(data["share_a_b64"]))
                        parent._local_helper_a.receive_share(
                            sa, registry=parent.agg_server.registry
                        )
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "client_id": sa.client_id,
                                "round_idx": int(sa.round_idx),
                                "wire_bytes": int(sa.wire_bytes),
                            },
                        )
                    return

                if self.path == "/screen_share_b":
                    with parent._lock:
                        sb = ScreeningShareB.from_bytes(_b64_decode(data["share_b_b64"]))
                        parent._server_b.receive_share(sb, registry=parent.agg_server.registry)
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "client_id": sb.client_id,
                                "round_idx": int(sb.round_idx),
                                "wire_bytes": int(sb.wire_bytes),
                            },
                        )
                    return

                if self.path == "/resign":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        header = TenantCommitmentHeader.from_bytes(_b64_decode(data["header_b64"]))
                        masked_wire = _b64_decode(data["masked_b64"])
                        masked_tensor = unpack_masked_48bit(masked_wire, int(data["numel"]))
                        sub = SignedTenantSubmission(
                            header=header,
                            masked_update=masked_tensor,
                            masked_wire_bytes=masked_wire,
                            header_wire_bytes=_b64_decode(data["header_b64"]),
                            quantize_ms=0.0,
                            mask_ms=0.0,
                            checksum_ms=0.0,
                            sign_ms=0.0,
                        )
                        parent._last_resign_cohort.setdefault(r_idx, {})[header.client_id] = sub
                        self._send_json(200, {"ok": True, "client_id": header.client_id})
                    return

                if self.path == "/abort":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        parent._round_submissions.pop(r_idx, None)
                        parent._round_plaintext_updates.pop(r_idx, None)
                        parent._last_resign_cohort.pop(r_idx, None)
                        parent._round_beacons.pop(r_idx, None)
                        parent._round_attestations.pop(r_idx, None)
                        parent._round_screen_outcomes.pop(r_idx, None)
                        parent.agg_server._pending_commits.pop(r_idx, None)
                        parent._server_b.clear_round(r_idx)
                        if parent._local_helper_a is not None:
                            parent._local_helper_a.clear_round(r_idx)
                        elif parent.helper_client is not None:
                            parent.helper_client.clear_round(r_idx)
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "aborted": True,
                                "round_idx": r_idx,
                                "preserved_round": int(parent.agg_server.current_round),
                            },
                        )
                    return

                if self.path == "/screen":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        bucket = parent._round_submissions.get(r_idx, {})
                        ordered_ids = sorted(bucket.keys())
                        if parent.agg_server.robust_defense and len(ordered_ids) >= 3:
                            outcome = _run_2pc_screen(r_idx, ordered_ids)
                            parent._round_screen_outcomes[r_idx] = outcome
                            self._send_json(
                                200,
                                {
                                    "accepted_clients": outcome.accepted_clients,
                                    "rejected_clients": outcome.rejected_clients,
                                    "robust_screen_ms": float(outcome.screen_time_ms),
                                    "screening_mode": "two_server_2pc_beaver",
                                    "s2s_bytes_per_tenant": int(outcome.s2s_bytes_per_tenant),
                                },
                            )
                        else:
                            self._send_json(
                                200,
                                {
                                    "accepted_clients": ordered_ids,
                                    "rejected_clients": [],
                                    "robust_screen_ms": 0.0,
                                    "screening_mode": "none",
                                },
                            )
                    return

                if self.path == "/commit":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        expected_clients = data.get("expected_clients")
                        bucket = parent._round_submissions.get(r_idx, {})
                        if not bucket:
                            self._send_json(400, {"error": f"No submissions for round {r_idx}."})
                            return
                        ordered_ids = sorted(bucket.keys())
                        if expected_clients is not None:
                            missing = sorted(set(expected_clients) - set(ordered_ids))
                            if missing:
                                parent._round_submissions.pop(r_idx, None)
                                parent._round_plaintext_updates.pop(r_idx, None)
                                parent._last_resign_cohort.pop(r_idx, None)
                                parent._round_beacons.pop(r_idx, None)
                                parent._round_attestations.pop(r_idx, None)
                                parent._round_screen_outcomes.pop(r_idx, None)
                                parent._server_b.clear_round(r_idx)
                                self._send_json(
                                    409,
                                    {
                                        "ok": False,
                                        "aborted": True,
                                        "error": "incomplete_round_missing_clients",
                                        "round_idx": r_idx,
                                        "missing_clients": missing,
                                    },
                                )
                                return

                        subs = [bucket[cid] for cid in ordered_ids]
                        g_flat = parent.agg_server.get_global_flat_params()
                        resigned_map = parent._last_resign_cohort.get(r_idx, {})

                        screen_outcome = parent._round_screen_outcomes.get(r_idx)
                        if (
                            screen_outcome is None
                            and parent.agg_server.robust_defense
                            and len(ordered_ids) >= 3
                        ):
                            screen_outcome = _run_2pc_screen(r_idx, ordered_ids)
                            parent._round_screen_outcomes[r_idx] = screen_outcome

                        def _cohort_cb(
                            accepted: Any, round_no: int
                        ) -> list[SignedTenantSubmission]:
                            _ = round_no
                            return [
                                resigned_map[cid] for cid in sorted(accepted) if cid in resigned_map
                            ]

                        cb = _cohort_cb if resigned_map else None
                        c_out = parent.agg_server.commit_live_round(
                            round_idx=r_idx,
                            global_flat_params=g_flat,
                            client_updates=None,
                            submissions=subs,
                            screen_outcome=screen_outcome,
                            resign_cohort_fn=cb,
                        )
                        parent._round_beacons[r_idx] = {}
                        parent._round_attestations[r_idx] = {}
                        resp: dict[str, Any] = {
                            "ok": True,
                            "round_idx": int(r_idx),
                            "accepted_clients": c_out.accepted_clients,
                            "rejected_clients": c_out.rejected_clients,
                            "robust_screen_ms": c_out.robust_screen_ms,
                            "server_commit_ms": c_out.server_commit_ms,
                        }
                        if c_out.commitment is not None:
                            resp["commitment"] = commit_to_wire_dict(c_out.commitment)
                        self._send_json(200, resp)
                    return

                if self.path == "/reveal_beacon":
                    with parent._lock:
                        rev = TenantBeaconReveal.from_bytes(_b64_decode(data["reveal_b64"]))
                        parent._round_beacons.setdefault(int(rev.round_idx), {})[
                            rev.client_id
                        ] = rev
                        self._send_json(200, {"ok": True, "client_id": rev.client_id})
                    return

                if self.path == "/attest_checksum":
                    with parent._lock:
                        att = TenantChecksumAttestation.from_bytes(
                            _b64_decode(data["attestation_b64"])
                        )
                        parent._round_attestations.setdefault(int(att.round_idx), {})[
                            att.client_id
                        ] = att
                        self._send_json(200, {"ok": True, "client_id": att.client_id})
                    return

                if self.path == "/finalize":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        tamper_mode = data.get("tamper_mode")
                        colluder_id = data.get("colluder_id")
                        col_key: TenantKeyMaterial | None = None
                        if data.get("colluder_ed25519_seed_b64") and colluder_id:
                            ed_priv = ed25519.Ed25519PrivateKey.from_private_bytes(
                                _b64_decode(data["colluder_ed25519_seed_b64"])
                            )
                            col_key = TenantKeyMaterial(
                                client_id=str(colluder_id),
                                x25519_private=None,  # type: ignore[arg-type]
                                x25519_public_bytes=parent.agg_server.registry.x25519_public[
                                    str(colluder_id)
                                ],
                                ed25519_private=ed_priv,
                                ed25519_public_bytes=parent.agg_server.registry.ed25519_public[
                                    str(colluder_id)
                                ],
                            )
                        revs = parent._round_beacons.get(r_idx, {})
                        atts = parent._round_attestations.get(r_idx, {})
                        outcome = parent.agg_server.finalize_live_round(
                            round_idx=r_idx,
                            beacon_reveals=revs,
                            checksum_attestations=atts,
                            tamper_mode=tamper_mode,
                            colluder_id=colluder_id,
                            colluder_key=col_key,
                        )
                        resp = {
                            "ok": True,
                            "round_idx": int(r_idx),
                            "accepted_clients": outcome.accepted_clients,
                            "rejected_clients": outcome.rejected_clients,
                            "robust_screen_ms": outcome.robust_screen_ms,
                            "server_agg_proof_ms": outcome.server_agg_proof_ms,
                            "tamper_injected": outcome.tamper_injected,
                            "model_b64": _b64_encode(
                                serialize_tensor_payload(
                                    outcome.new_global_flat_params, num_samples=0, round_idx=r_idx
                                )
                            ),
                        }
                        if outcome.proof is not None:
                            resp["proof"] = proof_to_wire_dict(outcome.proof)
                        self._send_json(200, resp)
                    return

                if self.path == "/aggregate":
                    with parent._lock:
                        r_idx = int(data["round_idx"])
                        use_secagg = bool(data.get("use_verifiable_secagg", False))
                        tamper_mode = data.get("tamper_mode")
                        expected_clients = data.get("expected_clients")
                        sub_bucket = parent._round_submissions.get(r_idx, {})
                        plain_bucket = parent._round_plaintext_updates.get(r_idx, {})
                        if not sub_bucket:
                            self._send_json(400, {"error": f"No submissions for round {r_idx}."})
                            return

                        ordered_ids = sorted(sub_bucket.keys())
                        if expected_clients is not None:
                            missing = sorted(set(expected_clients) - set(ordered_ids))
                            if missing:
                                parent._round_submissions.pop(r_idx, None)
                                parent._round_plaintext_updates.pop(r_idx, None)
                                parent._last_resign_cohort.pop(r_idx, None)
                                self._send_json(
                                    409,
                                    {
                                        "ok": False,
                                        "aborted": True,
                                        "error": "incomplete_round_missing_clients",
                                        "round_idx": r_idx,
                                        "missing_clients": missing,
                                    },
                                )
                                return
                        if len(plain_bucket) != len(ordered_ids):
                            self._send_json(
                                400,
                                {
                                    "error": (
                                        "Unguarded /aggregate requires include_plaintext=True "
                                        "in baseline mode."
                                    )
                                },
                            )
                            return
                        subs = [sub_bucket[cid] for cid in ordered_ids]
                        updates = [plain_bucket[cid] for cid in ordered_ids]
                        g_flat = parent.agg_server.get_global_flat_params()
                        outcome = parent.agg_server.aggregate_live_round(
                            round_idx=r_idx,
                            global_flat_params=g_flat,
                            client_updates=updates,
                            submissions=subs,
                            use_verifiable_secagg=use_secagg,
                            tamper_mode=tamper_mode,
                        )
                        resp = {
                            "ok": True,
                            "round_idx": int(r_idx),
                            "accepted_clients": outcome.accepted_clients,
                            "rejected_clients": outcome.rejected_clients,
                            "robust_screen_ms": outcome.robust_screen_ms,
                            "server_agg_proof_ms": outcome.server_agg_proof_ms,
                            "tamper_injected": outcome.tamper_injected,
                            "model_b64": _b64_encode(
                                serialize_tensor_payload(
                                    outcome.new_global_flat_params, num_samples=0, round_idx=r_idx
                                )
                            ),
                        }
                        if outcome.proof is not None:
                            resp["proof"] = proof_to_wire_dict(outcome.proof)
                        self._send_json(200, resp)
                    return

                self._send_json(404, {"error": f"Unknown POST path: {self.path}"})

        ssl_ctx = build_server_ssl_context(tls_config) if tls_config is not None else None
        self._httpd = _MTLSThreadingHTTPServer((host, int(port)), _Handler, ssl_context=ssl_ctx)
        self.host, self.port = self._httpd.server_address
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def tls_enabled(self) -> bool:
        return self.tls_config is not None

    @property
    def tls_rejected_count(self) -> int:
        return int(self._httpd.tls_rejected_count)

    @property
    def has_any_plaintext_update(self) -> bool:
        """Return whether Server B ever stored a plaintext `ClientUpdate`."""
        return any(bool(v) for v in self._round_plaintext_updates.values())

    @property
    def base_url(self) -> str:
        scheme = "https" if self.tls_enabled else "http"
        return f"{scheme}://{self.host}:{self.port}"

    def start(self) -> None:
        """Start serving requests in a background daemon thread."""
        self._thread.start()

    def stop(self) -> None:
        """Cleanly shut down the HTTP/mTLS server socket."""
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> LiveAggregationHTTPServer:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


class LiveTenantHTTPClient(_BaseJSONClient):
    """HTTP/mTLS RPC client used by tenant orchestrators to talk to `LiveAggregationHTTPServer`."""

    def fetch_global_model(self) -> tuple[torch.Tensor, int, float, int]:
        """Download global flat model parameters from server."""
        data, dl_ms, raw_bytes = self._get_json("/model")
        tensor, _, _ = deserialize_tensor_payload(_b64_decode(data["model_b64"]))
        return tensor, int(data["round_idx"]), dl_ms, raw_bytes

    def submit_screening_shares(
        self,
        share_a: ScreeningShareA,
        share_b: ScreeningShareB,
        *,
        helper_client: LiveHelperHTTPClient | None = None,
    ) -> tuple[float, int]:
        """Upload Share A to Helper Server A and Share B to Primary Server B (`L-01`)."""
        if helper_client is not None:
            ms_a, b_a = helper_client.submit_share_a(share_a)
        else:
            _, ms_a, b_a, _ = self._post_json(
                "/screen_share_a",
                {"share_a_b64": _b64_encode(share_a.to_bytes())},
            )
        _, ms_b, b_b, _ = self._post_json(
            "/screen_share_b",
            {"share_b_b64": _b64_encode(share_b.to_bytes())},
        )
        return float(ms_a + ms_b), int(b_a + b_b)

    def submit_update(
        self,
        sub: SignedTenantSubmission,
        update: ClientUpdate,
        *,
        include_plaintext: bool = False,
        share_a: ScreeningShareA | None = None,
        share_b: ScreeningShareB | None = None,
        helper_client: LiveHelperHTTPClient | None = None,
    ) -> tuple[float, int]:
        """Upload one tenant's signed Phase-1 update (and secret screening shares)."""
        wire_payload = submission_to_wire_dict(sub, update, include_plaintext=include_plaintext)
        _, up_ms, up_bytes, _ = self._post_json("/submit", wire_payload)
        total_ms = float(up_ms)
        total_bytes = int(up_bytes)
        if share_a is not None and share_b is not None:
            s_ms, s_bytes = self.submit_screening_shares(
                share_a, share_b, helper_client=helper_client
            )
            total_ms += s_ms
            total_bytes += s_bytes
        return total_ms, total_bytes

    def screen_round(self, round_idx: int) -> dict[str, Any]:
        """Run two-server 2PC robust screening to identify accepted/rejected cohort."""
        resp, _, _, _ = self._post_json("/screen", {"round_idx": int(round_idx)})
        return resp

    def submit_resigned_cohort(self, sub: SignedTenantSubmission) -> None:
        """Upload re-masked cohort submission after excluding malicious tenants."""
        self._post_json("/resign", repack_submission_header_b64(sub))

    def abort_round(self, round_idx: int) -> dict[str, Any]:
        """Abort and discard an incomplete/failed round without changing global weights."""
        resp, _, _, _ = self._post_json("/abort", {"round_idx": int(round_idx)})
        return resp

    def commit_round(
        self,
        round_idx: int,
        *,
        expected_clients: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Phase 1.5: Lock `merkle_root` and `aggregate_sha256` before revealing beacons."""
        payload: dict[str, Any] = {"round_idx": int(round_idx)}
        if expected_clients is not None:
            payload["expected_clients"] = list(expected_clients)
        resp, rpc_ms, _, dl_bytes = self._post_json("/commit", payload)
        resp["rpc_ms"] = float(rpc_ms)
        resp["download_bytes"] = int(dl_bytes)
        if "commitment" in resp:
            resp["commitment_obj"] = wire_dict_to_commit(resp["commitment"])
        return resp

    def submit_beacon_reveal(self, reveal: TenantBeaconReveal) -> tuple[float, int]:
        """Phase 2a: Upload signed `TenantBeaconReveal` over HTTP/mTLS."""
        _, rpc_ms, up_bytes, _ = self._post_json(
            "/reveal_beacon", {"reveal_b64": _b64_encode(reveal.to_bytes())}
        )
        return float(rpc_ms), int(up_bytes)

    def fetch_beacon_reveals(self, round_idx: int) -> tuple[dict[str, TenantBeaconReveal], float]:
        """Fetch all peers' beacon reveals for `round_idx`."""
        data, dl_ms, _ = self._get_json(f"/beacons?round_idx={int(round_idx)}")
        revs = {
            cid: TenantBeaconReveal.from_bytes(_b64_decode(b64_str))
            for cid, b64_str in data.get("beacon_reveals", {}).items()
        }
        return revs, float(dl_ms)

    def submit_checksum_attestation(self, att: TenantChecksumAttestation) -> tuple[float, int]:
        """Phase 2b: Upload signed `TenantChecksumAttestation` over HTTP/mTLS."""
        _, rpc_ms, up_bytes, _ = self._post_json(
            "/attest_checksum", {"attestation_b64": _b64_encode(att.to_bytes())}
        )
        return float(rpc_ms), int(up_bytes)

    def finalize_round(
        self,
        round_idx: int,
        *,
        tamper_mode: str | None = None,
        colluder_id: str | None = None,
        colluder_ed25519_private: ed25519.Ed25519PrivateKey | None = None,
    ) -> dict[str, Any]:
        """Phase 2c: Finalize proof transcript and download updated global model."""
        payload: dict[str, Any] = {
            "round_idx": int(round_idx),
            "tamper_mode": tamper_mode,
        }
        if colluder_id is not None:
            payload["colluder_id"] = str(colluder_id)
        if colluder_ed25519_private is not None:
            from cryptography.hazmat.primitives import serialization

            raw_seed = colluder_ed25519_private.private_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PrivateFormat.Raw,
                encryption_algorithm=serialization.NoEncryption(),
            )
            payload["colluder_ed25519_seed_b64"] = _b64_encode(raw_seed)
        resp, rpc_ms, _, dl_bytes = self._post_json("/finalize", payload)
        resp["download_ms"] = float(rpc_ms)
        resp["download_bytes"] = int(dl_bytes)
        if "proof" in resp:
            resp["proof_obj"] = wire_dict_to_proof(resp["proof"])
        resp["global_tensor"], _, _ = deserialize_tensor_payload(_b64_decode(resp["model_b64"]))
        return resp

    def trigger_aggregate(
        self,
        round_idx: int,
        *,
        use_verifiable_secagg: bool = False,
        tamper_mode: str | None = None,
        expected_clients: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Trigger unverified plaintext aggregation (`use_verifiable_secagg=False`)."""
        payload: dict[str, Any] = {
            "round_idx": int(round_idx),
            "use_verifiable_secagg": bool(use_verifiable_secagg),
            "tamper_mode": tamper_mode,
        }
        if expected_clients is not None:
            payload["expected_clients"] = list(expected_clients)
        resp, rpc_ms, _, dl_bytes = self._post_json("/aggregate", payload)
        resp["download_ms"] = float(rpc_ms)
        resp["download_bytes"] = int(dl_bytes)
        if "proof" in resp:
            resp["proof_obj"] = wire_dict_to_proof(resp["proof"])
        resp["global_tensor"], _, _ = deserialize_tensor_payload(_b64_decode(resp["model_b64"]))
        return resp


def complete_verifiable_round(
    rpc: LiveTenantHTTPClient,
    clients: Mapping[str, Any],
    round_idx: int,
    *,
    expected_clients: Sequence[str] | None = None,
    tamper_mode: str | None = None,
    colluder_id: str | None = None,
    colluder_ed25519_private: ed25519.Ed25519PrivateKey | None = None,
) -> dict[str, Any]:
    """Execute Phase 1.5 -> Phase 2a reveal -> Phase 2b attest -> Phase 2c finalize over HTTP."""
    commit_resp = rpc.commit_round(round_idx, expected_clients=expected_clients)
    commitment = commit_resp.get("commitment_obj")
    accepted = list(commit_resp["accepted_clients"])
    phase2_checksum_ms = 0.0
    if commitment is not None:
        for cid in accepted:
            rev = clients[cid].reveal_beacon(commitment)
            rpc.submit_beacon_reveal(rev)
        reveals, _ = rpc.fetch_beacon_reveals(round_idx)
        chk_times: list[float] = []
        for cid in accepted:
            att, chk_ms = clients[cid].attest_checksum(commitment, reveals)
            rpc.submit_checksum_attestation(att)
            chk_times.append(chk_ms)
        if chk_times:
            phase2_checksum_ms = float(sum(chk_times) / len(chk_times))

    fin_resp = rpc.finalize_round(
        round_idx,
        tamper_mode=tamper_mode,
        colluder_id=colluder_id,
        colluder_ed25519_private=colluder_ed25519_private,
    )
    fin_resp["phase2_checksum_ms"] = phase2_checksum_ms
    return fin_resp
