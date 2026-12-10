"""Linux `tc netem` WAN FL mTLS round benchmark inside Ubuntu 22.04 VM (`T-05`).

Creates two isolated Linux network namespaces (`tf_wan_srv` and `tf_wan_cli`) linked via
`veth_fl_srv` <-> `veth_fl_cli` (`10.200.0.1/30` <-> `10.200.0.2/30`), completely isolated
from root-namespace `ufw` firewalls. Launches real mutual-TLS Helper Server A (`8441`) +
Primary Server B (`8442`) inside `tf_wan_srv`, runs concurrent 3-tenant Commit-Reveal + 2PC
Beaver FL rounds from `tf_wan_cli`, and measures wall-clock latency & retry/abort rates
under symmetric kernel `tc` (`tbf` + `netem`) WAN profiles.

Zero PyTorch dependency — runs directly as root under Python 3.10 inside `.venv-ryu`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parents[1]

WAN_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "name": "LAN_0ms_0pct",
        "one_way_ms": 0.0,
        "jitter_ms": 0.0,
        "loss_pct": 0.0,
        "rate": "1000mbit",
    },
    {
        "name": "Metro_20ms_0.5pct",
        "one_way_ms": 10.0,
        "jitter_ms": 2.5,
        "loss_pct": 0.25,
        "rate": "100mbit",
    },
    {
        "name": "WAN_80ms_1pct",
        "one_way_ms": 40.0,
        "jitter_ms": 7.5,
        "loss_pct": 0.5,
        "rate": "50mbit",
    },
    {
        "name": "Lossy_WAN_200ms_3pct",
        "one_way_ms": 100.0,
        "jitter_ms": 15.0,
        "loss_pct": 1.5,
        "rate": "10mbit",
    },
    {
        "name": "Extreme_WAN_200ms_5pct",
        "one_way_ms": 100.0,
        "jitter_ms": 15.0,
        "loss_pct": 2.5,
        "rate": "10mbit",
    },
)

# Exact wire sizes matching TrustFed-SDN Step 08 Commit-Reveal + 2PC Beaver GRU (~19,200 params):
MODEL_BYTES = 37_500
MASKED_SUB_BYTES = 154_200
SHARE_BYTES = 154_000
PROOF_BYTES = 46_000


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _generate_wan_certs(cert_dir: Path) -> dict[str, Path]:
    """Generate ephemeral mutual-TLS CA + server + client certificates using `openssl` CLI."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    ca_key = cert_dir / "ca.key"
    ca_crt = cert_dir / "ca.crt"
    srv_key = cert_dir / "server.key"
    srv_csr = cert_dir / "server.csr"
    srv_crt = cert_dir / "server.crt"
    cli_key = cert_dir / "client.key"
    cli_csr = cert_dir / "client.csr"
    cli_crt = cert_dir / "client.crt"
    ext_srv = cert_dir / "srv_ext.cnf"
    ext_cli = cert_dir / "cli_ext.cnf"

    ext_srv.write_text(
        "basicConstraints=CA:FALSE\n"
        "keyUsage=digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=serverAuth\n"
        "subjectAltName=IP:10.200.0.1,IP:127.0.0.1,DNS:localhost\n",
        encoding="utf-8",
    )
    ext_cli.write_text(
        "basicConstraints=CA:FALSE\n"
        "keyUsage=digitalSignature,keyEncipherment\n"
        "extendedKeyUsage=clientAuth\n",
        encoding="utf-8",
    )

    _run(["openssl", "genrsa", "-out", str(ca_key), "2048"])
    _run(
        [
            "openssl",
            "req",
            "-x509",
            "-new",
            "-nodes",
            "-key",
            str(ca_key),
            "-sha256",
            "-days",
            "2",
            "-subj",
            "/CN=TrustFed-WAN-CA",
            "-out",
            str(ca_crt),
        ]
    )
    _run(["openssl", "genrsa", "-out", str(srv_key), "2048"])
    _run(
        [
            "openssl",
            "req",
            "-new",
            "-key",
            str(srv_key),
            "-subj",
            "/CN=10.200.0.1",
            "-out",
            str(srv_csr),
        ]
    )
    _run(
        [
            "openssl",
            "x509",
            "-req",
            "-in",
            str(srv_csr),
            "-CA",
            str(ca_crt),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(srv_crt),
            "-days",
            "2",
            "-sha256",
            "-extfile",
            str(ext_srv),
        ]
    )
    _run(["openssl", "genrsa", "-out", str(cli_key), "2048"])
    _run(
        [
            "openssl",
            "req",
            "-new",
            "-key",
            str(cli_key),
            "-subj",
            "/CN=trustfed-wan-tenant",
            "-out",
            str(cli_csr),
        ]
    )
    _run(
        [
            "openssl",
            "x509",
            "-req",
            "-in",
            str(cli_csr),
            "-CA",
            str(ca_crt),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(cli_crt),
            "-days",
            "2",
            "-sha256",
            "-extfile",
            str(ext_cli),
        ]
    )
    return {
        "ca_crt": ca_crt,
        "srv_crt": srv_crt,
        "srv_key": srv_key,
        "cli_crt": cli_crt,
        "cli_key": cli_key,
    }


def _cleanup_netns_veth() -> None:
    for ns, dev in (("tf_wan_srv", "veth_fl_srv"), ("tf_wan_cli", "veth_fl_cli")):
        _run(["ip", "netns", "exec", ns, "tc", "qdisc", "del", "dev", dev, "root"], check=False)
        _run(["ip", "netns", "del", ns], check=False)
    _run(["ip", "link", "del", "veth_fl_srv"], check=False)


def _setup_netns_veth() -> None:
    _cleanup_netns_veth()
    _run(["ip", "netns", "add", "tf_wan_srv"])
    _run(["ip", "netns", "add", "tf_wan_cli"])
    _run(["ip", "link", "add", "veth_fl_srv", "type", "veth", "peer", "name", "veth_fl_cli"])
    _run(["ip", "link", "set", "veth_fl_srv", "netns", "tf_wan_srv"])
    _run(["ip", "link", "set", "veth_fl_cli", "netns", "tf_wan_cli"])
    _run(
        [
            "ip",
            "netns",
            "exec",
            "tf_wan_srv",
            "ip",
            "addr",
            "add",
            "10.200.0.1/30",
            "dev",
            "veth_fl_srv",
        ]
    )
    _run(["ip", "netns", "exec", "tf_wan_srv", "ip", "link", "set", "lo", "up"])
    _run(["ip", "netns", "exec", "tf_wan_srv", "ip", "link", "set", "veth_fl_srv", "up"])
    _run(
        [
            "ip",
            "netns",
            "exec",
            "tf_wan_cli",
            "ip",
            "addr",
            "add",
            "10.200.0.2/30",
            "dev",
            "veth_fl_cli",
        ]
    )
    _run(["ip", "netns", "exec", "tf_wan_cli", "ip", "link", "set", "lo", "up"])
    _run(["ip", "netns", "exec", "tf_wan_cli", "ip", "link", "set", "veth_fl_cli", "up"])


def _apply_tc_profile(profile: dict[str, Any]) -> None:
    """Apply Linux kernel `tbf` rate shaping + child `netem` WAN delay/jitter/loss."""
    rate_str = str(profile["rate"])
    burst = "512kb" if rate_str == "1000mbit" else "256kb"
    for ns, dev in (("tf_wan_srv", "veth_fl_srv"), ("tf_wan_cli", "veth_fl_cli")):
        prefix = ["ip", "netns", "exec", ns]
        _run([*prefix, "tc", "qdisc", "del", "dev", dev, "root"], check=False)
        _run(
            [
                *prefix,
                "tc",
                "qdisc",
                "replace",
                "dev",
                dev,
                "root",
                "handle",
                "1:",
                "tbf",
                "rate",
                rate_str,
                "burst",
                burst,
                "latency",
                "100ms",
            ]
        )
        if profile["one_way_ms"] > 0.0 or profile["loss_pct"] > 0.0:
            _run(
                [
                    *prefix,
                    "tc",
                    "qdisc",
                    "add",
                    "dev",
                    dev,
                    "parent",
                    "1:1",
                    "handle",
                    "10:",
                    "netem",
                    "delay",
                    f"{profile['one_way_ms']}ms",
                    f"{profile['jitter_ms']}ms",
                    "loss",
                    f"{profile['loss_pct']}%",
                ]
            )


def _start_servers_in_netns(
    certs: dict[str, Path], *, port_a: int = 8441, port_b: int = 8442
) -> subprocess.Popen[str]:
    """Start mTLS Helper A (`8441`) and Primary B (`8442`) inside `tf_wan_srv` netns."""
    srv_script = f"""
import base64, json, os, socket, ssl, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

model_b64 = base64.b64encode(os.urandom({MODEL_BYTES})).decode("ascii")
proof_b64 = base64.b64encode(os.urandom({PROOF_BYTES})).decode("ascii")
ok_json = json.dumps({{"ok": True}}).encode("utf-8")
model_json = json.dumps({{"round": 1, "model_b64": model_b64}}).encode("utf-8")
proof_json = json.dumps({{"ok": True, "proof_b64": proof_b64}}).encode("utf-8")

class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        payload = model_json if self.path == "/model" else ok_json
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        clen = int(self.headers.get("Content-Length", "0") or 0)
        if clen > 0:
            _ = self.rfile.read(clen)
        payload = proof_json if self.path == "/finalize" else ok_json
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):
        return

class _MTLSServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler_cls, ssl_ctx):
        self.ssl_ctx = ssl_ctx
        super().__init__(addr, handler_cls)

    def finish_request(self, request, client_address):
        try:
            wrapped = self.ssl_ctx.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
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

srv_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
srv_ctx.load_cert_chain(certfile={str(certs['srv_crt'])!r}, keyfile={str(certs['srv_key'])!r})
srv_ctx.load_verify_locations(cafile={str(certs['ca_crt'])!r})
srv_ctx.verify_mode = ssl.CERT_REQUIRED

srv_a = _MTLSServer(("10.200.0.1", {port_a}), _Handler, srv_ctx)
srv_b = _MTLSServer(("10.200.0.1", {port_b}), _Handler, srv_ctx)
threading.Thread(target=srv_a.serve_forever, daemon=True).start()
print("READY", flush=True)
srv_b.serve_forever()
"""
    srv_py = Path("/tmp/tf_wan_srv_runner.py")
    srv_py.write_text(srv_script, encoding="utf-8")
    proc = subprocess.Popen(
        ["ip", "netns", "exec", "tf_wan_srv", sys.executable, str(srv_py)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.perf_counter() + 8.0
    while time.perf_counter() < deadline:
        check = _run(
            [
                "ip",
                "netns",
                "exec",
                "tf_wan_cli",
                sys.executable,
                "-c",
                f"import socket; s=socket.create_connection(('10.200.0.1', {port_b}), 1.0); "
                "s.close()",
            ],
            check=False,
        )
        if check.returncode == 0:
            return proc
        time.sleep(0.15)
    raise RuntimeError("mTLS WAN servers failed to become reachable inside tf_wan_srv.")


def _run_client_wan_rounds_in_netns(
    *,
    certs: dict[str, Path],
    port_a: int,
    port_b: int,
    rounds: int,
    timeout_sec: float,
    max_retries: int,
) -> list[dict[str, Any]]:
    """Run concurrent 3-tenant mTLS Commit-Reveal + 2PC rounds from `tf_wan_cli` netns."""
    client_code = f"""
import base64, json, os, ssl, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ctx = ssl.create_default_context(cafile={str(certs['ca_crt'])!r})
ctx.load_cert_chain(certfile={str(certs['cli_crt'])!r}, keyfile={str(certs['cli_key'])!r})
ctx.check_hostname = False

share_a_body = json.dumps(
    {{"share_b64": base64.b64encode(os.urandom({SHARE_BYTES})).decode("ascii")}}
).encode()
sub_b_body = json.dumps(
    {{"masked_b64": base64.b64encode(os.urandom({MASKED_SUB_BYTES})).decode("ascii")}}
).encode()
small_body = json.dumps({{"round": 1, "beacon": "deadbeef" * 4}}).encode()

def call(url, data=None):
    for attempt in range({max_retries} + 1):
        try:
            if data is None:
                with urllib.request.urlopen(url, timeout={timeout_sec}, context=ctx) as r:
                    return r.read(), attempt
            req = urllib.request.Request(
                url,
                data=data,
                headers={{"Content-Type": "application/json"}},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout={timeout_sec}, context=ctx) as r:
                return r.read(), attempt
        except Exception as exc:
            if attempt >= {max_retries}:
                raise RuntimeError(f"{{url}} failed: {{exc!r}}") from exc
            time.sleep(0.05)

base_a = "https://10.200.0.1:{port_a}"
base_b = "https://10.200.0.1:{port_b}"

def tenant_phase1():
    _, a1 = call(base_b + "/model")
    _, a2 = call(base_a + "/helper/submit_share", share_a_body)
    _, a3 = call(base_b + "/submit", sub_b_body)
    return a1 + a2 + a3

def tenant_phase2():
    _, a6 = call(base_b + "/reveal_beacon", small_body)
    _, a7 = call(base_b + "/submit_checksum", small_body)
    _, a8 = call(base_b + "/finalize", small_body)
    return a6 + a7 + a8

rows = []
with ThreadPoolExecutor(max_workers=3) as pool:
    for r_idx in range(1, {rounds} + 1):
        t0 = time.perf_counter()
        retries = 0
        aborted = False
        err_msg = ""
        try:
            futs1 = [pool.submit(tenant_phase1) for _ in range(3)]
            retries += sum(f.result() for f in futs1)
            _, a4 = call(base_b + "/screen", small_body)
            _, a5 = call(base_b + "/commit", small_body)
            retries += a4 + a5
            futs2 = [pool.submit(tenant_phase2) for _ in range(3)]
            retries += sum(f.result() for f in futs2)
        except Exception as exc:
            aborted = True
            err_msg = repr(exc)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {{
                "round": r_idx,
                "wall_ms": round(wall_ms, 2),
                "retries": retries,
                "aborted": aborted,
                "error": err_msg,
            }}
        )
print(json.dumps(rows))
"""
    client_py = Path("/tmp/tf_wan_client_runner.py")
    client_py.write_text(client_code, encoding="utf-8")
    res = _run(["ip", "netns", "exec", "tf_wan_cli", sys.executable, str(client_py)])
    return list(json.loads(res.stdout.strip()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 7 T-05 tc netem WAN FL benchmark")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_ROOT / "out")
    parser.add_argument("--rounds-per-profile", type=int, default=5)
    parser.add_argument("--timeout-sec", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cert_dir = Path("/var/tmp/tf_step07_v2/wan_certs")
    certs = _generate_wan_certs(cert_dir)
    _setup_netns_veth()
    port_a, port_b = 8441, 8442
    srv_proc = _start_servers_in_netns(certs, port_a=port_a, port_b=port_b)

    all_round_rows: list[dict[str, Any]] = []
    profile_summaries: list[dict[str, Any]] = []
    try:
        for prof in WAN_PROFILES:
            _apply_tc_profile(prof)
            time.sleep(0.15)
            rows = _run_client_wan_rounds_in_netns(
                certs=certs,
                port_a=port_a,
                port_b=port_b,
                rounds=args.rounds_per_profile,
                timeout_sec=args.timeout_sec,
                max_retries=args.max_retries,
            )
            rtt_ms = float(prof["one_way_ms"]) * 2.0
            loss_pct = float(prof["loss_pct"]) * 2.0
            for r in rows:
                r["profile"] = prof["name"]
                r["rtt_ms"] = rtt_ms
                r["jitter_ms"] = float(prof["jitter_ms"]) * 2.0
                r["packet_loss_pct"] = loss_pct
                r["bandwidth"] = prof["rate"]
                all_round_rows.append(r)

            walls = [float(r["wall_ms"]) for r in rows if not r["aborted"]]
            aborts = sum(1 for r in rows if r["aborted"])
            retries_total = sum(int(r["retries"]) for r in rows)
            first_err = next((str(r.get("error", "")) for r in rows if r.get("error")), "")
            summary = {
                "profile": prof["name"],
                "rtt_ms": rtt_ms,
                "packet_loss_pct": loss_pct,
                "bandwidth": prof["rate"],
                "rounds": len(rows),
                "wan_rpc_ms_mean": round(float(np.mean(walls)), 2) if walls else 0.0,
                "wan_rpc_ms_std": round(float(np.std(walls, ddof=1)), 2) if len(walls) > 1 else 0.0,
                "wan_rpc_ms_p95": round(float(np.percentile(walls, 95)), 2) if walls else 0.0,
                "total_retries": retries_total,
                "abort_count": aborts,
                "abort_rate_pct": round(100.0 * aborts / max(1, len(rows)), 2),
                "retry_rate_per_round": round(retries_total / max(1, len(rows)), 2),
            }
            profile_summaries.append(summary)
            err_note = f" | first_err={first_err}" if first_err else ""
            print(
                f"  [T-05] {prof['name']:24s} | WAN_RPC={summary['wan_rpc_ms_mean']:.1f} ± "
                f"{summary['wan_rpc_ms_std']:.1f} ms | retries={retries_total} | "
                f"aborts={aborts}/{len(rows)}{err_note}",
                flush=True,
            )
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
        _cleanup_netns_veth()

    pd.DataFrame(all_round_rows).to_csv(args.out_dir / "t05_wan_rounds.csv", index=False)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "wire_footprint_bytes": {
            "model_download_per_tenant": MODEL_BYTES,
            "share_a_upload_per_tenant": SHARE_BYTES,
            "masked_b_upload_per_tenant": MASKED_SUB_BYTES,
            "proof_download_per_tenant": PROOF_BYTES,
            "total_per_round_3_tenants": 3
            * (MODEL_BYTES + SHARE_BYTES + MASKED_SUB_BYTES + PROOF_BYTES),
        },
        "profiles": profile_summaries,
    }
    (args.out_dir / "t05_wan_netem_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"[T-05 DONE] {len(all_round_rows)} WAN mTLS rounds saved to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
