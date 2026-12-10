"""3-Laptop LAN mTLS Live Federated Learning Runner (`Step 8` — `DEMO-3L`).

Executes genuine multi-machine mutual-TLS Federated Learning with:
- Two-server privacy-preserving 2PC Matrix Beaver robust screening (`L-01`)
- Local OS-CSPRNG tenant keypairs & Commit-Reveal Verifiable SecAgg (`L-02`)
- Mutual TLS (`S-05`) over `0.0.0.0` LAN IPv4 SAN certificates (`ensure_default_certs`)

Usage (3-Laptop Live Defense):
  # Laptop 1 (Aggregator + Tenant 1 Finance):
  python scripts/run_lan_fl_demo.py --role aggregator --host 0.0.0.0 --rounds 3

  # Laptop 2 (Honest Tenant 2 Healthcare):
  python scripts/run_lan_fl_demo.py --role tenant \\
    --tenant-id tenant_2_healthcare --server-host <LAPTOP1_IP>

  # Laptop 3 (Poisoning / Attack Tenant 3 Education):
  python scripts/run_lan_fl_demo.py --role tenant \\
    --tenant-id tenant_3_education --server-host <LAPTOP1_IP> --poison scaling

  # Single-Laptop LAN mTLS End-to-End Smoke Verification:
  python scripts/run_lan_fl_demo.py --role local-smoke
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.studio_server import detect_lan_ipv4  # noqa: E402
from testbed.fl.aggregation_server import LiveAggregationServer  # noqa: E402
from testbed.fl.protocol_http import (  # noqa: E402
    LiveAggregationHTTPServer,
    LiveHelperHTTPClient,
    LiveHelperHTTPServer,
    LiveTenantHTTPClient,
    complete_verifiable_round,
    proof_to_wire_dict,
    wire_dict_to_commit,
    wire_dict_to_proof,
)
from testbed.fl.tenant_client import (  # noqa: E402
    DEFAULT_FEATURE_YAML,
    DEFAULT_LIVE_CSV,
    LiveTenantFLClient,
    build_live_gru,
    load_live_tenant_splits,
)
from testbed.fl.tls import (  # noqa: E402
    TLSConfig,
    build_client_ssl_context,
    build_server_ssl_context,
    ensure_default_certs,
)
from trustfed.verify import (  # noqa: E402
    TenantPublicKeyBundle,
    TenantPublicRegistry,
    build_public_registry,
    generate_local_tenant_key,
)

DEFAULT_TENANTS: tuple[str, ...] = (
    "tenant_1_finance",
    "tenant_2_healthcare",
    "tenant_3_education",
)
DEFAULT_CERTS_DIR = REPO_ROOT / "testbed" / "certs"


def _bundle_to_wire(b: TenantPublicKeyBundle) -> dict[str, str]:
    return {
        "client_id": b.client_id,
        "x25519_b64": base64.b64encode(b.x25519_public_bytes).decode("ascii"),
        "ed25519_b64": base64.b64encode(b.ed25519_public_bytes).decode("ascii"),
    }


def _wire_to_bundle(d: dict[str, Any]) -> TenantPublicKeyBundle:
    return TenantPublicKeyBundle(
        client_id=str(d["client_id"]),
        x25519_public_bytes=base64.b64decode(d["x25519_b64"]),
        ed25519_public_bytes=base64.b64decode(d["ed25519_b64"]),
    )


def _registry_to_wire(reg: TenantPublicRegistry) -> dict[str, Any]:
    return {
        "client_ids": list(reg.client_ids),
        "x25519_b64": {
            cid: base64.b64encode(raw).decode("ascii") for cid, raw in reg.x25519_public.items()
        },
        "ed25519_b64": {
            cid: base64.b64encode(raw).decode("ascii") for cid, raw in reg.ed25519_public.items()
        },
    }


def _wire_to_registry(d: dict[str, Any]) -> TenantPublicRegistry:
    return TenantPublicRegistry(
        client_ids=tuple(str(c) for c in d["client_ids"]),
        x25519_public={str(k): base64.b64decode(v) for k, v in dict(d["x25519_b64"]).items()},
        ed25519_public={str(k): base64.b64decode(v) for k, v in dict(d["ed25519_b64"]).items()},
    )


class _MTLSJSONClient:
    def __init__(self, base_url: str, tls: TLSConfig) -> None:
        self.base_url = base_url.rstrip("/")
        self.ssl_ctx = build_client_ssl_context(tls)

    def get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=15.0, context=self.ssl_ctx) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0, context=self.ssl_ctx) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))


class _LANCoordinatorState:
    """Lightweight mTLS coordination state so remote Laptop processes synchronize FL phases."""

    def __init__(self, expected_tenants: tuple[str, ...]) -> None:
        self.expected = tuple(expected_tenants)
        self.lock = threading.Lock()
        self.pub_bundles: dict[str, TenantPublicKeyBundle] = {}
        self.registry: TenantPublicRegistry | None = None
        self.round_idx: int = 0
        self.phase: str = "registering"  # registering | submit | resign | phase2 | complete | done
        self.submitted_phase1: set[str] = set()
        self.accepted_clients: list[str] = []
        self.rejected_clients: list[str] = []
        self.resigned_clients: set[str] = set()
        self.phase2_ready: set[str] = set()
        self.commitment_wire: dict[str, Any] | None = None
        self.latest_proof_wire: dict[str, Any] | None = None


def _start_coord_server(
    state: _LANCoordinatorState,
    *,
    host: str,
    port: int,
    tls: TLSConfig,
) -> ThreadingHTTPServer:
    class _CoordHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            with state.lock:
                if self.path == "/registry":
                    if state.registry is None:
                        self._send(
                            200,
                            {
                                "ready": False,
                                "registered": sorted(state.pub_bundles.keys()),
                                "expected": list(state.expected),
                            },
                        )
                    else:
                        self._send(
                            200,
                            {
                                "ready": True,
                                "registry": _registry_to_wire(state.registry),
                            },
                        )
                    return
                if self.path == "/round_state":
                    self._send(
                        200,
                        {
                            "round_idx": state.round_idx,
                            "phase": state.phase,
                            "accepted_clients": list(state.accepted_clients),
                            "rejected_clients": list(state.rejected_clients),
                            "commitment": state.commitment_wire,
                            "proof": state.latest_proof_wire,
                        },
                    )
                    return
            self._send(404, {"error": "Unknown route"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            with state.lock:
                if self.path == "/register_key":
                    bundle = _wire_to_bundle(body)
                    state.pub_bundles[bundle.client_id] = bundle
                    if (
                        all(t in state.pub_bundles for t in state.expected)
                        and state.registry is None
                    ):
                        state.registry = build_public_registry(
                            [state.pub_bundles[t] for t in state.expected]
                        )
                    self._send(200, {"ok": True, "ready": state.registry is not None})
                    return
                if self.path == "/signal":
                    cid = str(body.get("client_id", ""))
                    kind = str(body.get("kind", ""))
                    r_idx = int(body.get("round_idx", 0))
                    if r_idx == state.round_idx:
                        if kind == "phase1":
                            state.submitted_phase1.add(cid)
                        elif kind == "resign":
                            state.resigned_clients.add(cid)
                        elif kind == "phase2":
                            state.phase2_ready.add(cid)
                    self._send(200, {"ok": True})
                    return
            self._send(404, {"error": "Unknown route"})

    class _SSLCoordServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = _SSLCoordServer((host, int(port)), _CoordHandler)
    srv.socket = build_server_ssl_context(tls).wrap_socket(srv.socket, server_side=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


def _make_live_or_synthetic_tenant_client(
    tenant_id: str,
    *,
    registry: TenantPublicRegistry,
    key_material: Any,
    poison_type: str = "none",
    seed: int = 0,
) -> tuple[LiveTenantFLClient, np.ndarray, np.ndarray]:
    if DEFAULT_LIVE_CSV.is_file() and DEFAULT_FEATURE_YAML.is_file():
        bundle = load_live_tenant_splits(
            csv_path=DEFAULT_LIVE_CSV,
            feature_yaml=DEFAULT_FEATURE_YAML,
            seed=seed,
        )
        t_ds = bundle.tenants[tenant_id]
        idx = sorted(bundle.tenants.keys()).index(tenant_id)
        X_tr, y_tr = t_ds.X_train, t_ds.y_train
        X_te, y_te = t_ds.X_test, t_ds.y_test
    else:
        rng = np.random.default_rng(seed + DEFAULT_TENANTS.index(tenant_id))
        idx = DEFAULT_TENANTS.index(tenant_id)
        n_tr, n_te = 96, 24
        y_tr = np.array([0] * (n_tr // 2) + [1] * (n_tr // 2), dtype=np.int64)
        y_te = np.array([0] * (n_te // 2) + [1] * (n_te // 2), dtype=np.int64)
        X_tr = rng.normal(0.0, 0.4, size=(n_tr, 19)).astype(np.float32)
        X_te = rng.normal(0.0, 0.4, size=(n_te, 19)).astype(np.float32)
        X_tr[y_tr == 1] += 2.2
        X_te[y_te == 1] += 2.2

    atk_name = None if poison_type in ("none", "", "None") else poison_type
    client = LiveTenantFLClient(
        tenant_id=tenant_id,
        client_index=idx,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        key_material=key_material,
        registry=registry,
        rounds=3,
        local_epochs=1,
        dp_epsilon=None,
        attack_name=atk_name,
        attack_kwargs={"scale_factor": 10.0, "sign_flip": True} if atk_name else None,
        device=torch.device("cpu"),
    )
    return client, X_te, y_te


def run_remote_tenant_loop(
    *,
    tenant_id: str,
    server_host: str,
    port: int,
    helper_port: int,
    coord_port: int,
    certs_dir: Path,
    poison_type: str = "none",
    seed: int = 0,
) -> dict[str, Any]:
    """Execute a real LAN mTLS tenant process connecting to Laptop 1's servers."""
    cli_tls = TLSConfig(
        ca_cert_path=certs_dir / "ca.crt",
        cert_path=certs_dir / "client.crt",
        key_path=certs_dir / "client.key",
    )
    coord = _MTLSJSONClient(f"https://{server_host}:{coord_port}", cli_tls)
    agg_rpc = LiveTenantHTTPClient(f"https://{server_host}:{port}", tls_config=cli_tls)
    hlp_rpc = LiveHelperHTTPClient(f"https://{server_host}:{helper_port}", tls_config=cli_tls)

    key_mat = generate_local_tenant_key(tenant_id)
    coord.post_json("/register_key", _bundle_to_wire(key_mat.public_bundle()))
    print(f"[{tenant_id}] Public key registered over mTLS; waiting for peers...", flush=True)

    registry: TenantPublicRegistry | None = None
    while registry is None:
        reg_resp = coord.get_json("/registry")
        if reg_resp.get("ready"):
            registry = _wire_to_registry(reg_resp["registry"])
            break
        time.sleep(0.3)

    client, _, _ = _make_live_or_synthetic_tenant_client(
        tenant_id, registry=registry, key_material=key_mat, poison_type=poison_type, seed=seed
    )
    completed_rounds = 0
    last_handled_round = 0

    while True:
        st = coord.get_json("/round_state")
        phase = st["phase"]
        r_idx = int(st["round_idx"])
        if phase == "done":
            break

        if phase == "submit" and r_idx > last_handled_round:
            g_flat, _, _, _ = agg_rpc.fetch_global_model()
            res = client.train_and_prepare_submission(
                g_flat,
                round_idx=r_idx,
                participants=list(registry.client_ids),
                seed=seed + r_idx,
            )
            agg_rpc.submit_update(
                res.submission,
                res.update,
                share_a=res.share_a,
                share_b=res.share_b,
                helper_client=hlp_rpc,
            )
            coord.post_json(
                "/signal", {"client_id": tenant_id, "kind": "phase1", "round_idx": r_idx}
            )
            print(
                f"[{tenant_id}] Round {r_idx}: Phase-1 masked share uploaded "
                f"(poison={poison_type}).",
                flush=True,
            )

            while True:
                st2 = coord.get_json("/round_state")
                if st2["round_idx"] != r_idx:
                    break
                p2 = st2["phase"]
                if p2 == "resign":
                    acc = list(st2["accepted_clients"])
                    if tenant_id in acc:
                        resigned = client.resign_for_cohort(
                            res.update.flat_params,
                            num_samples=res.update.num_samples,
                            round_idx=r_idx,
                            participants=acc,
                            seed=seed + r_idx,
                        )
                        agg_rpc.submit_resigned_cohort(resigned)
                        coord.post_json(
                            "/signal",
                            {"client_id": tenant_id, "kind": "resign", "round_idx": r_idx},
                        )
                    while coord.get_json("/round_state")["phase"] == "resign":
                        time.sleep(0.15)
                    st2 = coord.get_json("/round_state")
                    p2 = st2["phase"]

                if p2 == "phase2":
                    acc = list(st2["accepted_clients"])
                    if tenant_id in acc and st2.get("commitment") is not None:
                        commitment = wire_dict_to_commit(st2["commitment"])
                        rev = client.reveal_beacon(commitment)
                        agg_rpc.submit_beacon_reveal(rev)
                        while True:
                            revs, _ = agg_rpc.fetch_beacon_reveals(r_idx)
                            if len(revs) >= len(acc):
                                break
                            time.sleep(0.15)
                        att, _ = client.attest_checksum(commitment, revs)
                        agg_rpc.submit_checksum_attestation(att)
                        coord.post_json(
                            "/signal",
                            {"client_id": tenant_id, "kind": "phase2", "round_idx": r_idx},
                        )
                    while coord.get_json("/round_state")["phase"] == "phase2":
                        time.sleep(0.15)
                    st2 = coord.get_json("/round_state")
                    p2 = st2["phase"]

                if p2 in ("complete", "done"):
                    acc = list(st2["accepted_clients"])
                    if st2.get("proof") and tenant_id in acc:
                        proof = wire_dict_to_proof(st2["proof"])
                        verdict = client.verify_and_deploy(
                            proof, expected_round_idx=r_idx, expected_clients=acc
                        )
                        print(
                            f"[{tenant_id}] Round {r_idx}: SecAgg verified={verdict.ok} "
                            f"({verdict.reason}).",
                            flush=True,
                        )
                    completed_rounds += 1
                    last_handled_round = r_idx
                    break
                time.sleep(0.15)
        else:
            time.sleep(0.2)

    return {"tenant_id": tenant_id, "completed_rounds": completed_rounds}


def run_aggregator_node(
    *,
    host: str = "0.0.0.0",
    lan_ip: str | None = None,
    port: int = 8443,
    helper_port: int = 8444,
    coord_port: int = 8445,
    rounds: int = 3,
    certs_dir: Path = DEFAULT_CERTS_DIR,
    local_tenant: str | None = "tenant_1_finance",
    arena_url: str | None = None,
    arena_pin: str | None = None,
) -> list[dict[str, Any]]:
    """Run Laptop 1 LAN Aggregator (+ optional local Tenant 1) over mTLS."""
    resolved_ip = lan_ip or detect_lan_ipv4()
    certs = ensure_default_certs(certs_dir, extra_ips=[resolved_ip])

    srv_tls = TLSConfig(
        ca_cert_path=certs["ca_cert"],
        cert_path=certs["server_cert"],
        key_path=certs["server_key"],
    )
    hlp_tls = TLSConfig(
        ca_cert_path=certs["ca_cert"],
        cert_path=certs["helper_cert"],
        key_path=certs["helper_key"],
    )
    cli_tls = TLSConfig(
        ca_cert_path=certs["ca_cert"],
        cert_path=certs["client_cert"],
        key_path=certs["client_key"],
    )

    print(f"[DEMO-3L] LAN IP: {resolved_ip} | Certs Dir: {certs_dir}", flush=True)
    print(
        f"[DEMO-3L] Copy ca.crt, client.crt, client.key from {certs_dir} to Laptop 2 & Laptop 3.",
        flush=True,
    )
    print(
        f"[DEMO-3L] Laptop 2 cmd: python scripts/run_lan_fl_demo.py --role tenant "
        f"--tenant-id tenant_2_healthcare --server-host {resolved_ip}",
        flush=True,
    )
    print(
        f"[DEMO-3L] Laptop 3 cmd: python scripts/run_lan_fl_demo.py --role tenant "
        f"--tenant-id tenant_3_education --server-host {resolved_ip} --poison scaling",
        flush=True,
    )

    state = _LANCoordinatorState(DEFAULT_TENANTS)
    coord_srv = _start_coord_server(state, host=host, port=coord_port, tls=srv_tls)
    local_thread: threading.Thread | None = None
    round_summaries: list[dict[str, Any]] = []

    try:
        if local_tenant:
            local_thread = threading.Thread(
                target=run_remote_tenant_loop,
                kwargs={
                    "tenant_id": local_tenant,
                    "server_host": resolved_ip,
                    "port": port,
                    "helper_port": helper_port,
                    "coord_port": coord_port,
                    "certs_dir": certs_dir,
                    "poison_type": "none",
                },
                daemon=True,
            )
            local_thread.start()

        print("[DEMO-3L] Waiting for all 3 tenants to register mTLS public keys...", flush=True)
        while True:
            with state.lock:
                if state.registry is not None:
                    registry = state.registry
                    break
            time.sleep(0.25)

        agg_server = LiveAggregationServer(
            build_live_gru(19),
            registry=registry,
            robust_defense=True,
            device=torch.device("cpu"),
        )
        with LiveHelperHTTPServer(
            registry=registry, host=host, port=helper_port, tls_config=hlp_tls
        ) as hlp_srv:
            hlp_port_actual = int(hlp_srv._httpd.server_address[1])
            hlp_rpc = LiveHelperHTTPClient(
                f"https://{resolved_ip}:{hlp_port_actual}", tls_config=cli_tls
            )
            with LiveAggregationHTTPServer(
                agg_server,
                host=host,
                port=port,
                tls_config=srv_tls,
                helper_client=hlp_rpc,
            ) as http_srv:
                agg_port_actual = int(http_srv._httpd.server_address[1])
                agg_rpc = LiveTenantHTTPClient(
                    f"https://{resolved_ip}:{agg_port_actual}", tls_config=cli_tls
                )

                for r_idx in range(1, int(rounds) + 1):
                    with state.lock:
                        state.round_idx = r_idx
                        state.submitted_phase1.clear()
                        state.resigned_clients.clear()
                        state.phase2_ready.clear()
                        state.accepted_clients = []
                        state.rejected_clients = []
                        state.commitment_wire = None
                        state.latest_proof_wire = None
                        state.phase = "submit"

                    while True:
                        with state.lock:
                            if len(state.submitted_phase1) >= len(DEFAULT_TENANTS):
                                break
                        time.sleep(0.15)

                    screen = agg_rpc.screen_round(r_idx)
                    acc = list(screen["accepted_clients"])
                    rej = list(screen["rejected_clients"])
                    with state.lock:
                        state.accepted_clients = acc
                        state.rejected_clients = rej
                        if rej:
                            state.phase = "resign"

                    if rej:
                        while True:
                            with state.lock:
                                if len(state.resigned_clients) >= len(acc):
                                    break
                            time.sleep(0.15)

                    commit_resp = agg_rpc.commit_round(r_idx, expected_clients=acc)
                    with state.lock:
                        state.commitment_wire = commit_resp.get("commitment")
                        state.phase = "phase2"

                    while True:
                        with state.lock:
                            if len(state.phase2_ready) >= len(acc):
                                break
                        time.sleep(0.15)

                    fin = agg_rpc.finalize_round(r_idx)
                    proof = fin.get("proof_obj")
                    with state.lock:
                        if proof is not None:
                            state.latest_proof_wire = proof_to_wire_dict(proof)
                        state.phase = "complete"

                    summary = {
                        "round": r_idx,
                        "accepted_clients": acc,
                        "rejected_clients": rej,
                        "secagg_verified": proof is not None,
                        "screening_mode": screen.get("screening_mode"),
                        "plaintext_leaked": http_srv.has_any_plaintext_update,
                    }
                    round_summaries.append(summary)
                    print(
                        f"[DEMO-3L] Round {r_idx} COMPLETE | Accepted={acc} | Rejected={rej}",
                        flush=True,
                    )
                    if arena_url and arena_pin:
                        try:
                            req = urllib.request.Request(
                                f"{arena_url.rstrip('/')}/api/arena/lan-sync",
                                data=json.dumps({**summary, "pin": arena_pin}).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                                method="POST",
                            )
                            urllib.request.urlopen(req, timeout=3.0).read()
                        except Exception:
                            pass
                    time.sleep(0.4)

                with state.lock:
                    state.phase = "done"
                if local_thread is not None:
                    local_thread.join(timeout=5.0)
    finally:
        coord_srv.shutdown()
        coord_srv.server_close()

    return round_summaries


def run_lan_mtls_smoke_round(
    certs_dir: Path,
    *,
    poison_tenant: str | None = "tenant_3_education",
    poison_type: str = "scaling",
    seed: int = 7,
) -> dict[str, Any]:
    """Run an end-to-end 3-tenant mTLS 2PC+SecAgg round bound on `0.0.0.0` with LAN SANs."""
    lan_ip = detect_lan_ipv4()
    certs = ensure_default_certs(certs_dir, extra_ips=[lan_ip])
    srv_tls = TLSConfig(
        ca_cert_path=certs["ca_cert"],
        cert_path=certs["server_cert"],
        key_path=certs["server_key"],
    )
    hlp_tls = TLSConfig(
        ca_cert_path=certs["ca_cert"],
        cert_path=certs["helper_cert"],
        key_path=certs["helper_key"],
    )
    cli_tls = TLSConfig(
        ca_cert_path=certs["ca_cert"],
        cert_path=certs["client_cert"],
        key_path=certs["client_key"],
    )

    materials = {tid: generate_local_tenant_key(tid) for tid in DEFAULT_TENANTS}
    registry = build_public_registry([materials[tid].public_bundle() for tid in DEFAULT_TENANTS])
    clients: dict[str, LiveTenantFLClient] = {}
    for tid in DEFAULT_TENANTS:
        c_obj, _, _ = _make_live_or_synthetic_tenant_client(
            tid,
            registry=registry,
            key_material=materials[tid],
            poison_type=poison_type if tid == poison_tenant else "none",
            seed=seed,
        )
        clients[tid] = c_obj

    agg_server = LiveAggregationServer(
        build_live_gru(19),
        registry=registry,
        robust_defense=True,
        device=torch.device("cpu"),
    )
    with LiveHelperHTTPServer(
        registry=registry, host="0.0.0.0", port=0, tls_config=hlp_tls
    ) as helper_srv:
        hlp_port = int(helper_srv._httpd.server_address[1])
        connect_host = lan_ip
        try:
            with socket.create_connection((lan_ip, hlp_port), timeout=1.5):
                pass
        except OSError:
            connect_host = "127.0.0.1"
        hlp_rpc = LiveHelperHTTPClient(f"https://{connect_host}:{hlp_port}", tls_config=cli_tls)
        with LiveAggregationHTTPServer(
            agg_server,
            host="0.0.0.0",
            port=0,
            tls_config=srv_tls,
            helper_client=hlp_rpc,
        ) as http_srv:
            agg_port = int(http_srv._httpd.server_address[1])
            agg_rpc = LiveTenantHTTPClient(f"https://{connect_host}:{agg_port}", tls_config=cli_tls)

            global_flat, _, _, _ = agg_rpc.fetch_global_model()
            round_idx = 1
            subs_by_tid = {}
            for tid in DEFAULT_TENANTS:
                res = clients[tid].train_and_prepare_submission(
                    global_flat, round_idx=round_idx, participants=list(DEFAULT_TENANTS), seed=seed
                )
                subs_by_tid[tid] = res
                agg_rpc.submit_update(
                    res.submission,
                    res.update,
                    share_a=res.share_a,
                    share_b=res.share_b,
                    helper_client=hlp_rpc,
                )

            assert http_srv.has_any_plaintext_update is False
            screen = agg_rpc.screen_round(round_idx)
            acc = list(screen["accepted_clients"])
            rej = list(screen["rejected_clients"])
            if rej:
                for tid in acc:
                    resigned = clients[tid].resign_for_cohort(
                        subs_by_tid[tid].update.flat_params,
                        num_samples=subs_by_tid[tid].update.num_samples,
                        round_idx=round_idx,
                        participants=acc,
                        seed=seed,
                    )
                    agg_rpc.submit_resigned_cohort(resigned)

            fin = complete_verifiable_round(agg_rpc, clients, round_idx, expected_clients=acc)
            proof = fin["proof_obj"]
            verdicts = {}
            for tid in acc:
                v = clients[tid].verify_and_deploy(
                    proof, expected_round_idx=round_idx, expected_clients=acc
                )
                verdicts[tid] = {"ok": bool(v.ok), "reason": str(v.reason)}

            return {
                "ok": all(v["ok"] for v in verdicts.values()),
                "lan_ip": lan_ip,
                "screening_mode": screen["screening_mode"],
                "accepted_clients": acc,
                "rejected_clients": rej,
                "plaintext_leaked": bool(http_srv.has_any_plaintext_update),
                "verdicts": verdicts,
            }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TrustFed-SDN 3-Laptop LAN mTLS FL Runner (DEMO-3L)"
    )
    parser.add_argument(
        "--role",
        required=True,
        choices=["aggregator", "tenant", "local-smoke"],
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--lan-ip", default=None)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--helper-port", type=int, default=8444)
    parser.add_argument("--coord-port", type=int, default=8445)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--certs-dir", type=Path, default=DEFAULT_CERTS_DIR)
    parser.add_argument("--tenant-id", default="tenant_2_healthcare", choices=list(DEFAULT_TENANTS))
    parser.add_argument("--poison", default="none", choices=["none", "scaling", "label_flip"])
    parser.add_argument("--local-tenant", default="tenant_1_finance")
    parser.add_argument("--no-local-tenant", action="store_true")
    parser.add_argument("--arena-url", default=None)
    parser.add_argument("--arena-pin", default=None)
    args = parser.parse_args()

    if args.role == "local-smoke":
        res = run_lan_mtls_smoke_round(args.certs_dir)
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["ok"] else 1

    if args.role == "aggregator":
        run_aggregator_node(
            host=args.host,
            lan_ip=args.lan_ip,
            port=args.port,
            helper_port=args.helper_port,
            coord_port=args.coord_port,
            rounds=args.rounds,
            certs_dir=args.certs_dir,
            local_tenant=None if args.no_local_tenant else args.local_tenant,
            arena_url=args.arena_url,
            arena_pin=args.arena_pin,
        )
        return 0

    run_remote_tenant_loop(
        tenant_id=args.tenant_id,
        server_host=args.server_host,
        port=args.port,
        helper_port=args.helper_port,
        coord_port=args.coord_port,
        certs_dir=args.certs_dir,
        poison_type=args.poison,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
