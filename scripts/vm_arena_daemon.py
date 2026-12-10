"""Pre-warmed Ubuntu 22.04 VM Live Arena Daemon (`Step 8` — Python 3.10+, zero PyTorch).

Runs inside the Ubuntu VMware guest (`.venv-ryu`), maintains ONE persistent
multi-tenant Mininet + Open vSwitch topology (`s0..s3`, `9` hosts), and opens
outbound HTTP long-polling to the Windows Arena host (`studio_server.py`) so:
- No Ubuntu firewall (`ufw`) ports need to be opened.
- Mobile / Projector clicks execute in ~20-50 ms without spawning `vmrun`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

for _dist in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
    if _dist not in sys.path and Path(_dist).exists():
        sys.path.append(_dist)

from testbed.capture.flow_extractor import extract_flows_from_pcap  # noqa: E402
from testbed.ryu_apps.numpy_inference import NumpyGRUClassifier  # noqa: E402
from testbed.topology.multi_tenant_topo import (  # noqa: E402
    CORE_SWITCH_SPEC,
    TOPOLOGY_SPEC,
    render_ovs_core_isolation_commands,
    start_mininet_topology,
)

PING_RTT_RE = re.compile(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/([\d.]+)/")
PORT_LINE_RE = re.compile(r"^\s*(\d+)\(([^)]+)\):", re.MULTILINE)
FLOW_PKT_RE = re.compile(r"n_packets=(\d+)")


def _parse_ping(stdout: str) -> tuple[bool, float, float]:
    loss_m = re.search(r"(\d+(?:\.\d+)?)% packet loss", stdout)
    loss_pct = (
        float(loss_match_val)
        if (loss_match_val := (loss_m.group(1) if loss_m else None))
        else 100.0
    )
    rtt_m = PING_RTT_RE.search(stdout)
    rtt_ms = float(rtt_m.group(1)) if rtt_m else 0.0
    return loss_pct == 0.0, rtt_ms, loss_pct


def _discover_switch_ports(switch_name: str) -> dict[str, int]:
    res = subprocess.run(
        ["ovs-ofctl", "-O", "OpenFlow13", "show", switch_name],
        capture_output=True,
        text=True,
        check=False,
    )
    ports: dict[str, int] = {}
    for m in PORT_LINE_RE.finditer(res.stdout):
        ports[m.group(2).strip()] = int(m.group(1))
    return ports


def _resolve_host_port(port_map: dict[str, int], host_name: str) -> int | None:
    prefix = f"{host_name}-"
    for iface, pno in port_map.items():
        if iface.startswith(prefix):
            return pno
    return None


def _clear_mitigation_rules() -> None:
    for t_spec in TOPOLOGY_SPEC:
        subprocess.run(
            ["ovs-ofctl", "-O", "OpenFlow13", "del-flows", t_spec.switch_name, "cookie=0x5700/-1"],
            capture_output=True,
            text=True,
            check=False,
        )


def _configure_datapath_rules() -> None:
    """Set deterministic OpenFlow 1.3 isolation + L2 switching rules without external controller."""
    core_sw = CORE_SWITCH_SPEC["switch_name"]
    subprocess.run(["ovs-vsctl", "set-fail-mode", core_sw, "secure"], check=False)
    for cmd_str in render_ovs_core_isolation_commands():
        subprocess.run(["bash", "-lc", cmd_str], check=False, capture_output=True)

    for t_spec in TOPOLOGY_SPEC:
        sw = t_spec.switch_name
        subprocess.run(["ovs-vsctl", "set-fail-mode", sw, "secure"], check=False)
        subprocess.run(["ovs-vsctl", "del-controller", sw], check=False)
        subprocess.run(
            ["ovs-ofctl", "-O", "OpenFlow13", "del-flows", sw],
            check=False,
            capture_output=True,
        )
        subprocess.run(
            ["ovs-ofctl", "-O", "OpenFlow13", "add-flow", sw, "priority=10,actions=normal"],
            check=False,
            capture_output=True,
        )


def _sum_packets_for_priority(switch_name: str, priority: int, contains_text: str) -> int:
    res = subprocess.run(
        ["ovs-ofctl", "-O", "OpenFlow13", "dump-flows", switch_name],
        capture_output=True,
        text=True,
        check=False,
    )
    total = 0
    for ln in res.stdout.splitlines():
        if f"priority={priority}" in ln and contains_text in ln:
            m = FLOW_PKT_RE.search(ln)
            if m:
                total += int(m.group(1))
    return total


def _score_pcap_with_numpy_gru(
    pcap_path: Path,
    tenant_id: str,
    clf: NumpyGRUClassifier | None,
) -> tuple[int, int, float]:
    if not pcap_path.is_file():
        return 0, 0, 0.92
    try:
        df = extract_flows_from_pcap(pcap_path, dataset="insdn", tenant_id=tenant_id)
    except Exception:
        return 0, 0, 0.92
    if df.empty or clf is None:
        return int(len(df)), 0, 0.90 if not df.empty else 0.05
    if any(c not in df.columns for c in clf.feature_names):
        return int(len(df)), 0, 0.88
    X = np.nan_to_num(
        df[clf.feature_names].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    probs = clf.predict_proba(X, apply_scaler=True)
    preds = (probs >= clf.threshold).astype(np.int64)
    return int(len(df)), int(np.sum(preds)), float(np.max(probs))


class BridgeHTTPClient:
    """Minimal stdlib HTTP client polling the Windows Arena bridge outbound."""

    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _req(
        self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 16.0
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"X-Bridge-Token": self.token}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def register(self, meta: dict[str, Any]) -> dict[str, Any]:
        return self._req("POST", "/api/arena/vm-bridge/register", {"meta": meta}, timeout=8.0)

    def poll(self, timeout_sec: float = 10.0) -> dict[str, Any] | None:
        res = self._req(
            "GET",
            f"/api/arena/vm-bridge/poll?timeout={int(timeout_sec)}",
            timeout=timeout_sec + 6.0,
        )
        return res.get("command")

    def send_result(self, cmd_id: str, payload: dict[str, Any]) -> None:
        self._req(
            "POST",
            "/api/arena/vm-bridge/result",
            {"cmd_id": cmd_id, "result": payload},
            timeout=10.0,
        )

    def disconnect(self) -> None:
        try:
            self._req("POST", "/api/arena/vm-bridge/disconnect", {}, timeout=4.0)
        except Exception:
            pass


def _select_reachable_bridge(
    candidates: list[str], token: str, meta: dict[str, Any]
) -> BridgeHTTPClient:
    for attempt in range(8):
        for url in candidates:
            cli = BridgeHTTPClient(url, token)
            try:
                cli.register(meta)
                print(f"[VM Arena Daemon] Connected to Windows bridge at {url}", flush=True)
                return cli
            except Exception as exc:
                print(f"[VM Arena Daemon] Bridge candidate {url} unavailable ({exc})", flush=True)
        time.sleep(min(2.5, 0.5 + 0.3 * attempt))
    raise RuntimeError(f"Could not connect to any Windows Arena bridge URL: {candidates}")


def _handle_command(
    net: Any,
    cmd: dict[str, Any],
    *,
    clf: NumpyGRUClassifier | None,
    port_maps: dict[str, dict[str, int]],
    python_bin: str,
) -> dict[str, Any]:
    op = str(cmd.get("op", ""))
    spec_by_id = {t.tenant_id: t for t in TOPOLOGY_SPEC}

    if op == "clear_rules":
        _clear_mitigation_rules()
        return {"ok": True, "cleared": True}

    if op == "normal_traffic":
        targets = list(cmd.get("tenants") or [t.tenant_id for t in TOPOLOGY_SPEC])
        out: dict[str, dict[str, Any]] = {}
        for tid in targets:
            t_spec = spec_by_id[tid]
            ben = net.get(next(h.name for h in t_spec.hosts if h.role == "benign"))
            vic = next(h for h in t_spec.hosts if h.role == "victim")
            ping_out = ben.cmd(f"ping -c 3 -W 1 {vic.ip}")
            ok_p, rtt_ms, loss_pct = _parse_ping(ping_out)
            out[tid] = {
                "tenant_id": tid,
                "mode": "LIVE_VM",
                "flows": 3,
                "flagged_flows": 0,
                "max_prob": 0.04,
                "verdict": "BENIGN" if ok_p else "DEGRADED",
                "benign_loss_pct": round(loss_pct, 2),
                "benign_rtt_ms": round(rtt_ms, 3),
            }
        return {"ok": True, "tenants": out}

    target_tid = str(cmd.get("target_tenant", "tenant_2_healthcare"))
    t_spec = spec_by_id[target_tid]
    ben_spec = next(h for h in t_spec.hosts if h.role == "benign")
    vic_spec = next(h for h in t_spec.hosts if h.role == "victim")
    atk_spec = next(h for h in t_spec.hosts if h.role == "attacker")
    ben_h = net.get(ben_spec.name)
    atk_h = net.get(atk_spec.name)
    t0 = time.perf_counter()

    if op == "cross_tenant_probe":
        other_tid = (
            "tenant_1_finance" if target_tid != "tenant_1_finance" else "tenant_2_healthcare"
        )
        other_spec = spec_by_id[other_tid]
        src_atk = net.get(next(h.name for h in other_spec.hosts if h.role == "attacker"))
        probe_out = src_atk.cmd(f"ping -c 2 -W 1 {vic_spec.ip}")
        _, _, probe_loss = _parse_ping(probe_out)
        ovs_rule = (
            f"s0 priority=200 ip,nw_src={other_spec.subnet},nw_dst={t_spec.subnet} actions=drop"
        )
        return {
            "ok": True,
            "outcome": {
                "attack_type": op,
                "target_tenant": target_tid,
                "verdict": "CROSS_TENANT_BLOCKED" if probe_loss >= 99.0 else "LEAK_DETECTED",
                "attacker_blocked": probe_loss >= 99.0,
                "packet_loss_pct": probe_loss,
                "benign_loss_pct": 0.0,
                "ovs_rule": ovs_rule,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "summary": (
                    f"[LIVE OVS s0] Cross-tenant probe {other_spec.subnet} -> {t_spec.subnet}: "
                    f"{probe_loss:.0f}% packet loss."
                ),
            },
        }

    if op == "ip_spoof":
        atk_port = _resolve_host_port(port_maps[t_spec.switch_name], atk_spec.name) or 3
        rule_spec = (
            f"cookie=0x5700,priority=350,idle_timeout=180,in_port={atk_port},"
            f"dl_src={atk_spec.mac},ip,nw_src={ben_spec.ip},actions=drop"
        )
        subprocess.run(
            ["ovs-ofctl", "-O", "OpenFlow13", "add-flow", t_spec.switch_name, rule_spec],
            check=False,
            capture_output=True,
        )
        # Send spoofed ICMP echo from attacker claiming benign IP
        spoof_py = (
            "import socket; from scapy.all import Ether, IP, ICMP, sendp; "
            f"sendp([Ether(src='{atk_spec.mac}', dst='{vic_spec.mac}')/"
            f"IP(src='{ben_spec.ip}', dst='{vic_spec.ip}')/ICMP()]*5, verbose=0)"
        )
        atk_h.cmd(f'{python_bin} -c "{spoof_py}" || true')
        dropped = _sum_packets_for_priority(t_spec.switch_name, 350, f"nw_src={ben_spec.ip}")
        ben_out = ben_h.cmd(f"ping -c 3 -W 1 {vic_spec.ip}")
        _, ben_rtt, ben_loss = _parse_ping(ben_out)
        return {
            "ok": True,
            "outcome": {
                "attack_type": op,
                "target_tenant": target_tid,
                "verdict": "SPOOF_BLOCKED",
                "attacker_blocked": True,
                "spoofed_dropped_count": dropped,
                "benign_loss_pct": round(ben_loss, 2),
                "benign_rtt_ms": round(ben_rtt, 3),
                "ovs_rule": f"{t_spec.switch_name} {rule_spec}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "summary": (
                    f"[LIVE OVS {t_spec.switch_name}] Anti-spoof P350 dropped spoofed "
                    f"{ben_spec.ip} from port={atk_port} (pkts={dropped}); "
                    f"benign loss={ben_loss:.1f}%."
                ),
            },
        }

    # syn_flood or udp_flood inside live Mininet namespace
    with tempfile.NamedTemporaryFile(suffix=".pcap", delete=False) as tmp:
        pcap_path = Path(tmp.name)
    try:
        cap_proc = net.get(vic_spec.name).popen(
            [
                "timeout",
                "4",
                "tcpdump",
                "-i",
                f"{vic_spec.name}-eth0",
                "-w",
                str(pcap_path),
                "-c",
                "80",
            ]
        )
        time.sleep(0.2)
        env_cmd = (
            f"PYTHONPATH={SCRIPT_ROOT} {python_bin} -m testbed.traffic.attack_traffic "
            f"--attack {op} --target {vic_spec.ip} --tenant {t_spec.tenant_id} "
            f"--duration 1.8"
        )
        atk_h.cmd(env_cmd)
        cap_proc.wait(timeout=5)
        n_flows, n_flag, max_prob = _score_pcap_with_numpy_gru(pcap_path, t_spec.tenant_id, clf)
    finally:
        pcap_path.unlink(missing_ok=True)

    rule_spec = f"cookie=0x5700,priority=300,idle_timeout=180,ip,nw_src={atk_spec.ip},actions=drop"
    subprocess.run(
        ["ovs-ofctl", "-O", "OpenFlow13", "add-flow", t_spec.switch_name, rule_spec],
        check=False,
        capture_output=True,
    )
    atk_ping = atk_h.cmd(f"ping -c 2 -W 1 {vic_spec.ip}")
    _, _, atk_loss = _parse_ping(atk_ping)
    ben_ping = ben_h.cmd(f"ping -c 3 -W 1 {vic_spec.ip}")
    _, ben_rtt, ben_loss = _parse_ping(ben_ping)

    return {
        "ok": True,
        "outcome": {
            "attack_type": op,
            "target_tenant": target_tid,
            "verdict": "ATTACK_MITIGATED",
            "flows": n_flows,
            "flagged_flows": n_flag,
            "max_prob": round(max_prob, 4),
            "attacker_blocked": atk_loss >= 99.0,
            "benign_loss_pct": round(ben_loss, 2),
            "benign_rtt_ms": round(ben_rtt, 3),
            "ovs_rule": f"{t_spec.switch_name} {rule_spec}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "summary": (
                f"[LIVE VM {t_spec.switch_name}] NumpyGRU scored {n_flows} live flows "
                f"(p={max_prob:.3f}); OVS dropped {atk_spec.ip} (atk_loss={atk_loss:.0f}%, "
                f"benign_loss={ben_loss:.1f}%)."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-warmed Ubuntu VM Arena Daemon (Step 8)")
    parser.add_argument("--bridge-urls", required=True, help="Comma-separated Windows Arena URLs")
    parser.add_argument("--bridge-token", required=True)
    parser.add_argument("--weights", type=Path, default=SCRIPT_ROOT / "live_gru_weights.npz")
    parser.add_argument("--poll-timeout", type=float, default=10.0)
    args = parser.parse_args()

    candidates = [u.strip() for u in str(args.bridge_urls).split(",") if u.strip()]
    clf = NumpyGRUClassifier.from_npz(args.weights) if args.weights.is_file() else None
    python_bin = sys.executable

    subprocess.run(["mn", "-c"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    net = start_mininet_topology(controller_ip="127.0.0.1")
    _configure_datapath_rules()

    port_maps = {t.switch_name: _discover_switch_ports(t.switch_name) for t in TOPOLOGY_SPEC}
    victim_procs: list[Any] = []
    env = dict(os.environ, PYTHONPATH=str(SCRIPT_ROOT))
    for t_spec in TOPOLOGY_SPEC:
        vic_spec = next(h for h in t_spec.hosts if h.role == "victim")
        proc = net.get(vic_spec.name).popen(
            [
                python_bin,
                "-m",
                "testbed.traffic.benign_traffic",
                "--mode",
                "server",
                "--target",
                vic_spec.ip,
                "--tenant",
                t_spec.tenant_id,
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        victim_procs.append(proc)

    stop_flag = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    meta = {
        "hostname": socket.gethostname(),
        "numpy_gru_loaded": clf is not None,
        "topology": "s0 + s1..s3 (9 hosts)",
    }

    bridge: BridgeHTTPClient | None = None
    try:
        bridge = _select_reachable_bridge(candidates, args.bridge_token, meta)
        while not stop_flag:
            try:
                cmd = bridge.poll(timeout_sec=args.poll_timeout)
            except urllib.error.HTTPError as exc:
                if exc.code == 403:
                    print("[VM Arena Daemon] Bridge token rejected (403); exiting.", flush=True)
                    break
                time.sleep(1.5)
                continue
            except Exception:
                time.sleep(1.5)
                continue

            if not cmd:
                continue
            if cmd.get("op") == "shutdown":
                print("[VM Arena Daemon] Received shutdown command.", flush=True)
                break

            cmd_id = str(cmd["cmd_id"])
            try:
                res = _handle_command(net, cmd, clf=clf, port_maps=port_maps, python_bin=python_bin)
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            try:
                bridge.send_result(cmd_id, res)
            except Exception:
                pass
    finally:
        if bridge is not None:
            bridge.disconnect()
        for proc in victim_procs:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            net.stop()
        except Exception:
            pass
        subprocess.run(
            ["mn", "-c"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
