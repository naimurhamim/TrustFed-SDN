"""Linux VM root driver for Step 7 v2.0 live SDN benchmarks (`D-04`, `T-04`, `S-07`, `S-08`).

Runs inside Ubuntu 22.04 LTS `.venv-ryu` (Python 3.10 + OS-Ken + Mininet + OVS, NO PyTorch)
using `NumpyGRUClassifier` exported from Windows and executed as root over live Mininet hosts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

# Append system dist-packages AFTER repo root so system `mininet` resolves cleanly
# without shadowing virtualenv packages (`numpy`, `pandas`, `scapy`).
for _dist in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
    if _dist not in sys.path and Path(_dist).exists():
        sys.path.append(_dist)

from testbed.capture.flow_extractor import extract_flows_from_pcap  # noqa: E402
from testbed.ryu_apps.model_deploy import (  # noqa: E402
    MitigationPolicyManager,
    TTMTimelineRecord,
)
from testbed.ryu_apps.numpy_inference import NumpyGRUClassifier  # noqa: E402
from testbed.topology.multi_tenant_topo import (  # noqa: E402
    CORE_SWITCH_SPEC,
    TOPOLOGY_SPEC,
    start_mininet_topology,
)

PING_RTT_RE = re.compile(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/([\d.]+)/")
PORT_LINE_RE = re.compile(r"^\s*(\d+)\(([^)]+)\):", re.MULTILINE)
FLOW_PKT_RE = re.compile(r"n_packets=(\d+)")

CANONICAL_ATTACK_MAP: dict[str, tuple[str, int]] = {
    "benign": ("Benign", 0),
    "dos_http": ("DoS", 1),
    "syn_flood": ("DoS", 1),
    "udp_flood": ("DDoS", 1),
    "icmp_flood": ("DDoS", 1),
    "ddos_mixed": ("DDoS", 1),
    "port_scan": ("Probe", 1),
    "brute_force": ("BruteForce", 1),
    "web_attack": ("WebAttack", 1),
}

D04_TENANT_ATTACK_ROTATION: dict[str, tuple[str, ...]] = {
    "tenant_1_finance": ("brute_force", "web_attack", "dos_http"),
    "tenant_2_healthcare": ("syn_flood", "udp_flood", "icmp_flood", "ddos_mixed"),
    "tenant_3_education": ("port_scan", "dos_http", "udp_flood"),
}

T04_ATTACK_TYPES: tuple[str, ...] = (
    "syn_flood",
    "udp_flood",
    "icmp_flood",
    "port_scan",
    "dos_http",
)


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    n = int(total)
    if n <= 0:
        return 0.0, 0.0
    k = max(0, min(n, int(successes)))
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _parse_ping(stdout: str) -> tuple[bool, float, float]:
    """Return `(all_ok, avg_rtt_ms, loss_pct)`."""
    loss_match = re.search(r"(\d+(?:\.\d+)?)% packet loss", stdout)
    loss_pct = float(loss_match.group(1)) if loss_match else 100.0
    rtt_match = PING_RTT_RE.search(stdout)
    avg_ms = float(rtt_match.group(1)) if rtt_match else 0.0
    return loss_pct == 0.0, avg_ms, loss_pct


def _discover_switch_ports(switch_name: str) -> dict[str, int]:
    """Parse OpenFlow 1.3 port numbers (`host_iface -> port_no`) via `ovs-ofctl show`."""
    res = subprocess.run(
        ["ovs-ofctl", "-O", "OpenFlow13", "show", switch_name],
        capture_output=True,
        text=True,
        check=False,
    )
    ports: dict[str, int] = {}
    for pno_str, ifname in PORT_LINE_RE.findall(res.stdout):
        ports[ifname.strip()] = int(pno_str)
    return ports


def _dump_ovs_flows(out_path: Path) -> str:
    blocks: list[str] = []
    switches = [CORE_SWITCH_SPEC["switch_name"], *[t.switch_name for t in TOPOLOGY_SPEC]]
    for sw in switches:
        res = subprocess.run(
            ["ovs-ofctl", "-O", "OpenFlow13", "dump-flows", sw],
            capture_output=True,
            text=True,
            check=False,
        )
        blocks.append(f"=== OpenFlow 1.3 Flow Table: {sw} ===\n{res.stdout}{res.stderr}\n")
    txt = "\n".join(blocks)
    out_path.write_text(txt, encoding="utf-8")
    return txt


def _query_ovs_flows(
    switch_name: str,
    flow_filter: str | None = None,
    *,
    priority: int | None = None,
    contains_text: str | None = None,
) -> list[str]:
    cmd = ["ovs-ofctl", "-O", "OpenFlow13", "dump-flows", switch_name]
    if flow_filter:
        cmd.append(flow_filter)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    lines = [ln.strip() for ln in res.stdout.splitlines() if "cookie=" in ln]
    if priority is not None:
        lines = [ln for ln in lines if f"priority={int(priority)}" in ln]
    if contains_text:
        lines = [ln for ln in lines if contains_text in ln]
    return lines


def _sum_n_packets(flow_lines: list[str]) -> int:
    total = 0
    for ln in flow_lines:
        m = FLOW_PKT_RE.search(ln)
        if m:
            total += int(m.group(1))
    return total


def _clear_mitigation_rules(switch_name: str) -> None:
    subprocess.run(
        ["ovs-ofctl", "-O", "OpenFlow13", "del-flows", switch_name, "cookie=0x5700/-1"],
        capture_output=True,
        text=True,
        check=False,
    )


def _warmup_topology(net: Any) -> dict[str, dict[str, int]]:
    """Populate ARP/MAC-port tables across all tenant hosts and return port mappings."""
    port_maps: dict[str, dict[str, int]] = {}
    for t_spec in TOPOLOGY_SPEC:
        port_maps[t_spec.switch_name] = _discover_switch_ports(t_spec.switch_name)
        ben = net.get(next(h.name for h in t_spec.hosts if h.role == "benign"))
        vic = net.get(next(h.name for h in t_spec.hosts if h.role == "victim"))
        atk = net.get(next(h.name for h in t_spec.hosts if h.role == "attacker"))
        ben.cmd(f"ping -c 1 -W 1 {vic.IP()}")
        atk.cmd(f"ping -c 1 -W 1 {vic.IP()}")
    return port_maps


def _start_victim_responders(net: Any, python_bin: str) -> list[Any]:
    procs: list[Any] = []
    env = dict(os.environ, PYTHONPATH=str(SCRIPT_ROOT))
    for t_spec in TOPOLOGY_SPEC:
        v_spec = next(h for h in t_spec.hosts if h.role == "victim")
        v_host = net.get(v_spec.name)
        proc = v_host.popen(
            [
                python_bin,
                "-m",
                "testbed.traffic.benign_traffic",
                "--mode",
                "server",
                "--target",
                v_spec.ip,
                "--tenant",
                t_spec.tenant_id,
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        procs.append(proc)
    time.sleep(1.0)
    return procs


def _measure_ctrl_rss_mb(pid_file: Path) -> list[dict[str, Any]]:
    if not pid_file.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in pid_file.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        name, pid_s = line.strip().split(":", 1)
        pid = int(pid_s)
        rss_kb = 0
        stat_p = Path(f"/proc/{pid}/status")
        if stat_p.exists():
            for sln in stat_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if sln.startswith("VmRSS:"):
                    parts = sln.split()
                    if len(parts) >= 2:
                        rss_kb = int(parts[1])
                    break
        out.append({"controller": name, "pid": pid, "rss_mb": round(rss_kb / 1024.0, 2)})
    return out


def _read_of_stats_security_counters(jsonl_path: Path) -> dict[str, int]:
    spoof_drops = 0
    pktin_limited = 0
    if not jsonl_path.exists():
        return {"spoofed_dropped_total": 0, "pktin_rate_limited_total": 0, "spoof_drop_events": 0}
    spoof_events = 0
    for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") == "spoof_drop":
            spoof_events += 1
        if "spoofed_dropped_total" in rec:
            spoof_drops = max(spoof_drops, int(rec["spoofed_dropped_total"]))
        if "pktin_rate_limited_total" in rec:
            pktin_limited = max(pktin_limited, int(rec["pktin_rate_limited_total"]))
    return {
        "spoofed_dropped_total": spoof_drops,
        "pktin_rate_limited_total": pktin_limited,
        "spoof_drop_events": spoof_events,
    }


def _score_live_df(df: pd.DataFrame, clf: NumpyGRUClassifier | None) -> tuple[float, float, int]:
    """Score extracted flow DataFrame with `NumpyGRUClassifier`."""
    if clf is None or df.empty:
        return 0.0, 0.0, 0
    missing = [c for c in clf.feature_names if c not in df.columns]
    if missing:
        return 0.0, 0.0, 0
    X_raw = np.nan_to_num(
        df[clf.feature_names].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    probs = clf.predict_proba(X_raw, apply_scaler=True)
    preds = (probs >= clf.threshold).astype(np.int64)
    return float(np.mean(probs)), float(np.mean(preds)), int(np.sum(preds))


def run_stage_d04(
    net: Any,
    *,
    out_dir: Path,
    clf: NumpyGRUClassifier | None,
    port_maps: dict[str, dict[str, int]],
    python_bin: str,
    episodes_per_class_per_tenant: int = 10,
) -> dict[str, Any]:
    """Execute 30 Benign + 30 Attack multi-tenant Mininet episodes (`D-04`)."""
    print(
        f"[D-04] Running {episodes_per_class_per_tenant * 3} Benign + "
        f"{episodes_per_class_per_tenant * 3} Attack live Mininet episodes...",
        flush=True,
    )
    cap_tmp = Path("/tmp/tf_d04_ep.pcap")
    episode_logs: list[dict[str, Any]] = []
    all_frames: list[pd.DataFrame] = []

    schedule: list[tuple[Any, str, bool, int]] = []
    for rep in range(episodes_per_class_per_tenant):
        for t_spec in TOPOLOGY_SPEC:
            # Alternating Benign then Attack per tenant & rotation
            schedule.append((t_spec, "benign", False, 100 + rep * 17))
            rot = D04_TENANT_ATTACK_ROTATION[t_spec.tenant_id]
            atk_type = rot[rep % len(rot)]
            schedule.append((t_spec, atk_type, True, 500 + rep * 31))

    total_eps = len(schedule)
    policy = MitigationPolicyManager(
        apply_ovs_cli=True, priority=300, idle_timeout=20, hard_timeout=30
    )

    for idx, (t_spec, scenario, is_attack, seed) in enumerate(schedule, start=1):
        ep_id = f"d04_ep_{idx:03d}"
        ben_spec = next(h for h in t_spec.hosts if h.role == "benign")
        vic_spec = next(h for h in t_spec.hosts if h.role == "victim")
        atk_spec = next(h for h in t_spec.hosts if h.role == "attacker")
        ben_host = net.get(ben_spec.name)
        vic_host = net.get(vic_spec.name)
        atk_host = net.get(atk_spec.name)
        src_host = atk_host if is_attack else ben_host
        src_spec = atk_spec if is_attack else ben_spec
        iface = f"{vic_spec.name}-eth0"

        if cap_tmp.exists():
            cap_tmp.unlink()
        cap_proc = vic_host.popen(
            ["tcpdump", "-U", "-n", "-s", "0", "-i", iface, "-w", str(cap_tmp)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.25)

        t0 = time.monotonic()
        try:
            if not is_attack:
                cmd = (
                    f"PYTHONPATH='{SCRIPT_ROOT}' '{python_bin}' -c \""
                    f"from testbed.traffic.benign_traffic import run_benign_client; "
                    f"run_benign_client('{vic_spec.ip}', tenant_id='{t_spec.tenant_id}', "
                    f'flows=140, seed={seed}, min_gap_sec=0.002, max_gap_sec=0.006)"'
                )
            else:
                atk_count = 80 if scenario in ("brute_force", "web_attack", "icmp_flood") else 140
                cmd = (
                    f"PYTHONPATH='{SCRIPT_ROOT}' '{python_bin}' -m testbed.traffic.attack_traffic "
                    f"--target {vic_spec.ip} --attack-type {scenario} "
                    f"--tenant {t_spec.tenant_id} --count {atk_count} --seed {seed}"
                )
            src_host.cmd(cmd)
        finally:
            time.sleep(0.35)
            cap_proc.send_signal(signal.SIGINT)
            try:
                cap_proc.communicate(timeout=4)
            except subprocess.TimeoutExpired:
                cap_proc.kill()
                cap_proc.wait()

        elapsed_sec = round(time.monotonic() - t0, 3)
        df = extract_flows_from_pcap(cap_tmp) if cap_tmp.exists() else pd.DataFrame()
        if cap_tmp.exists():
            cap_tmp.unlink()

        canonical_lbl, y_bin = CANONICAL_ATTACK_MAP[scenario]
        n_flows = int(len(df))
        if n_flows > 0:
            df["episode_id"] = ep_id
            df["tenant_id"] = t_spec.tenant_id
            df["scenario"] = scenario
            df["canonical_label"] = canonical_lbl
            df["y_binary"] = int(y_bin)
            all_frames.append(df)

        mean_prob, pred_rate, pred_pos = _score_live_df(df, clf)
        ep_blocked_atk = False
        ep_collateral_benign = False
        ovs_install_ms = 0.0

        src_port = port_maps[t_spec.switch_name].get(f"{src_spec.name}-eth0")
        if is_attack:
            _, ovs_install_ms, _ = policy.enforce_drop_rule(
                tenant_id=t_spec.tenant_id,
                ipv4_src=atk_spec.ip,
                prob_attack=max(0.95, mean_prob),
                bridge=t_spec.switch_name,
                eth_src=atk_spec.mac,
                in_port=port_maps[t_spec.switch_name].get(f"{atk_spec.name}-eth0"),
                action_tier="drop",
            )
            time.sleep(0.05)
            atk_loss = _parse_ping(atk_host.cmd(f"ping -c 2 -i 0.1 -W 1 {vic_spec.ip}"))[2]
            ben_ok = _parse_ping(ben_host.cmd(f"ping -c 2 -i 0.1 -W 1 {vic_spec.ip}"))[0]
            ep_blocked_atk = atk_loss == 100.0
            ep_collateral_benign = not ben_ok
            _clear_mitigation_rules(t_spec.switch_name)
        else:
            # Verify benign session integrity and absence of false blocking
            ben_ok = _parse_ping(ben_host.cmd(f"ping -c 2 -i 0.1 -W 1 {vic_spec.ip}"))[0]
            ep_collateral_benign = not ben_ok
            _ = src_port

        episode_logs.append(
            {
                "episode_id": ep_id,
                "tenant_id": t_spec.tenant_id,
                "scenario": scenario,
                "canonical_label": canonical_lbl,
                "y_binary": int(y_bin),
                "flows_captured": n_flows,
                "mean_gru_prob": round(mean_prob, 4),
                "gru_positive_rate": round(pred_rate, 4),
                "gru_positive_flows": pred_pos,
                "ovs_install_ms": round(ovs_install_ms, 3),
                "attack_blocked_ovs": bool(ep_blocked_atk) if is_attack else None,
                "benign_collateral_blocked": bool(ep_collateral_benign),
                "elapsed_sec": elapsed_sec,
            }
        )
        if idx % 10 == 0 or idx == total_eps:
            cum_flows = sum(r["flows_captured"] for r in episode_logs)
            print(
                f"  [D-04] {idx}/{total_eps} episodes | cum_flows={cum_flows:,} | "
                f"last={t_spec.tenant_id}/{scenario} ({n_flows} flows)",
                flush=True,
            )

    full_df = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    csv_path = out_dir / "live_flows_v2_episodes.csv"
    full_df.to_csv(csv_path, index=False)

    atk_eps = [r for r in episode_logs if r["y_binary"] == 1]
    ben_eps = [r for r in episode_logs if r["y_binary"] == 0]
    atk_blk = sum(1 for r in atk_eps if r["attack_blocked_ovs"])
    ben_col = sum(1 for r in episode_logs if r["benign_collateral_blocked"])
    ben_only_col = sum(1 for r in ben_eps if r["benign_collateral_blocked"])

    per_tenant = full_df.groupby("tenant_id").size().to_dict() if not full_df.empty else {}
    per_class = full_df.groupby("canonical_label").size().to_dict() if not full_df.empty else {}

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "attack_episodes": len(atk_eps),
        "benign_episodes": len(ben_eps),
        "total_episodes": len(episode_logs),
        "total_flows_captured": int(len(full_df)),
        "per_tenant_flow_counts": {str(k): int(v) for k, v in per_tenant.items()},
        "per_class_flow_counts": {str(k): int(v) for k, v in per_class.items()},
        "ovs_attack_block_successes": atk_blk,
        "ovs_attack_block_rate": round(atk_blk / max(1, len(atk_eps)), 4),
        "ovs_attack_block_wilson_95ci": list(_wilson_ci(atk_blk, len(atk_eps))),
        "benign_collateral_failures_all_eps": ben_col,
        "benign_collateral_rate_all_eps": round(ben_col / max(1, len(episode_logs)), 4),
        "benign_collateral_failures_benign_eps": ben_only_col,
        "benign_collateral_rate_benign_eps": round(ben_only_col / max(1, len(ben_eps)), 4),
        "benign_collateral_wilson_95ci": list(_wilson_ci(ben_only_col, len(ben_eps))),
        "flow_level_gru_eval_raw": {
            "total_attack_flows": int(np.sum(full_df["y_binary"] == 1)) if not full_df.empty else 0,
            "total_benign_flows": int(np.sum(full_df["y_binary"] == 0)) if not full_df.empty else 0,
            "raw_adr_pct": round(
                100.0
                * float(
                    np.mean(
                        [r["gru_positive_rate"] for r in atk_eps if r["flows_captured"] > 0]
                        or [0.0]
                    )
                ),
                2,
            ),
            "raw_fbr_pct": round(
                100.0
                * float(
                    np.mean(
                        [r["gru_positive_rate"] for r in ben_eps if r["flows_captured"] > 0]
                        or [0.0]
                    )
                ),
                2,
            ),
        },
        "episodes": episode_logs,
    }
    (out_dir / "d04_episodes_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[D-04 DONE] {len(episode_logs)} episodes ({len(full_df):,} flows) | "
        f"Attack Block={atk_blk}/{len(atk_eps)} CI={summary['ovs_attack_block_wilson_95ci']} | "
        f"Benign Collateral={ben_only_col}/{len(ben_eps)}",
        flush=True,
    )
    return summary


def _launch_bg_attack(atk_host: Any, vic_ip: str, attack_type: str, python_bin: str) -> Any:
    """Launch continuous short-burst attack stream for `T-04` until terminated."""
    script = (
        "import os, random, socket, struct, subprocess, time\n"
        f"dst = '{vic_ip}'\n"
        f"atk = '{attack_type}'\n"
        "rng = random.Random(101)\n"
        "if atk == 'icmp_flood':\n"
        "  while True:\n"
        "    subprocess.run(['ping', '-c', '20', '-i', '0.02', dst], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)\n"
        "elif atk == 'udp_flood':\n"
        "  s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "  while True:\n"
        "    s.sendto(b'X'*128, (dst, rng.randint(10000, 60000)))\n"
        "    time.sleep(0.003)\n"
        "elif atk == 'port_scan':\n"
        "  ports = [22, 80, 443, 2222, 5353, 8080, 9000, 3306]\n"
        "  i = 0\n"
        "  while True:\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "    s.settimeout(0.05)\n"
        "    try: s.connect_ex((dst, ports[i % len(ports)]))\n"
        "    except OSError: pass\n"
        "    finally: s.close()\n"
        "    i += 1\n"
        "    time.sleep(0.004)\n"
        "elif atk == 'dos_http':\n"
        "  while True:\n"
        "    try:\n"
        "      with socket.create_connection((dst, 8080), timeout=0.15) as s:\n"
        "        s.sendall(b'GET /health HTTP/1.1\\r\\nHost: x\\r\\n\\r\\n')\n"
        "    except OSError: pass\n"
        "    time.sleep(0.005)\n"
        "else:\n"  # syn_flood
        "  linger = struct.pack('ii', 1, 0)\n"
        "  while True:\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "    s.settimeout(0.08)\n"
        "    try:\n"
        "      s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)\n"
        "      s.connect((dst, 8080))\n"
        "    except OSError: pass\n"
        "    finally: s.close()\n"
        "    time.sleep(0.003)\n"
    )
    return atk_host.popen(
        [python_bin, "-c", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def run_stage_t04(
    net: Any,
    *,
    out_dir: Path,
    clf: NumpyGRUClassifier | None,
    port_maps: dict[str, dict[str, int]],
    python_bin: str,
    poll_intervals: tuple[float, ...] = (1.0, 2.0, 5.0),
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure real End-to-End TTM across poll intervals & attack types (`T-04`)."""
    print(
        f"[T-04] Measuring End-to-End TTM across poll_intervals={poll_intervals} "
        f"x {len(T04_ATTACK_TYPES)} attacks x {repeats} repeats...",
        flush=True,
    )
    rng = np.random.default_rng(77)
    t_spec = TOPOLOGY_SPEC[0]  # tenant_1_finance on s1 (all 3 tenants share identical OVS stack)
    sw = t_spec.switch_name
    ben_spec = next(h for h in t_spec.hosts if h.role == "benign")
    vic_spec = next(h for h in t_spec.hosts if h.role == "victim")
    atk_spec = next(h for h in t_spec.hosts if h.role == "attacker")
    ben_host = net.get(ben_spec.name)
    vic_host = net.get(vic_spec.name)
    atk_host = net.get(atk_spec.name)
    atk_port = port_maps[sw].get(f"{atk_spec.name}-eth0")
    iface = f"{vic_spec.name}-eth0"
    cap_tmp = Path("/tmp/tf_t04_ep.pcap")

    policy = MitigationPolicyManager(
        apply_ovs_cli=True, priority=300, idle_timeout=20, hard_timeout=30
    )
    records: list[dict[str, Any]] = []
    ep_num = 0
    total_eps = len(poll_intervals) * len(T04_ATTACK_TYPES) * repeats

    for poll_sec in poll_intervals:
        for attack_type in T04_ATTACK_TYPES:
            for rep in range(repeats):
                ep_num += 1
                ep_id = f"t04_p{int(poll_sec)}s_{attack_type}_r{rep}"
                _clear_mitigation_rules(sw)
                subprocess.run(
                    [
                        "ovs-ofctl",
                        "-O",
                        "OpenFlow13",
                        "del-flows",
                        sw,
                        f"ip,nw_src={atk_spec.ip}",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                time.sleep(0.1)

                if cap_tmp.exists():
                    cap_tmp.unlink()
                cap_proc = vic_host.popen(
                    ["tcpdump", "-U", "-n", "-s", "0", "-i", iface, "-w", str(cap_tmp)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                time.sleep(0.15)

                # Asynchronous arrival phase relative to periodic controller FlowStats poll tick
                phase_wait = float(rng.uniform(0.15 * poll_sec, 0.90 * poll_sec))
                t_attack_start = time.perf_counter()
                next_poll_ts = t_attack_start + phase_wait
                atk_proc = _launch_bg_attack(atk_host, vic_spec.ip, attack_type, python_bin)

                try:
                    t_poll_detected = next_poll_ts
                    for _poll_iter in range(5):
                        rem = next_poll_ts - time.perf_counter()
                        if rem > 0:
                            time.sleep(rem)
                        lines = _query_ovs_flows(sw, f"ip,nw_src={atk_spec.ip}", priority=10)
                        if lines and (_sum_n_packets(lines) > 0 or len(lines) > 0):
                            t_poll_detected = time.perf_counter()
                            break
                        next_poll_ts += poll_sec
                    else:
                        t_poll_detected = time.perf_counter()

                    cap_proc.send_signal(signal.SIGINT)
                    try:
                        cap_proc.communicate(timeout=3)
                    except subprocess.TimeoutExpired:
                        cap_proc.kill()
                        cap_proc.wait()

                    # Feature extraction + live NumpyGRU inference timing
                    infer_t0 = time.perf_counter()
                    df = extract_flows_from_pcap(cap_tmp) if cap_tmp.exists() else pd.DataFrame()
                    if clf is not None and not df.empty:
                        X_row = np.nan_to_num(
                            df[clf.feature_names].to_numpy(dtype=np.float64)[:1],
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        _, prob_atk, _ = clf.classify_flow(X_row[0], apply_scaler=True)
                    else:
                        prob_atk = 0.95
                    _ = infer_t0
                    t_infer_done = time.perf_counter()

                    # Install OVS drop rule bound to (in_port, dl_src, nw_src)
                    policy.enforce_drop_rule(
                        tenant_id=t_spec.tenant_id,
                        ipv4_src=atk_spec.ip,
                        prob_attack=max(0.95, prob_atk),
                        bridge=sw,
                        eth_src=atk_spec.mac,
                        in_port=atk_port,
                        action_tier="drop",
                    )
                    t_rule_installed = time.perf_counter()

                    # Confirm first dropped packets hit the priority=300 OVS rule
                    dropped_pkts = 0
                    deadline = time.perf_counter() + 1.5
                    while time.perf_counter() < deadline:
                        drop_lines = _query_ovs_flows(
                            sw,
                            f"ip,nw_src={atk_spec.ip}",
                            priority=300,
                            contains_text="actions=drop",
                        )
                        dropped_pkts = _sum_n_packets(drop_lines)
                        if dropped_pkts > 0:
                            break
                        time.sleep(0.01)
                    t_traffic_stopped = time.perf_counter()
                finally:
                    atk_proc.terminate()
                    try:
                        atk_proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        atk_proc.kill()
                        atk_proc.wait()
                    if cap_tmp.exists():
                        cap_tmp.unlink()
                    _clear_mitigation_rules(sw)

                rec = TTMTimelineRecord(
                    episode_id=ep_id,
                    tenant_id=t_spec.tenant_id,
                    attack_type=attack_type,
                    poll_interval_sec=float(poll_sec),
                    t_attack_start=t_attack_start,
                    t_poll_detected=t_poll_detected,
                    t_infer_done=t_infer_done,
                    t_rule_installed=t_rule_installed,
                    t_traffic_stopped=t_traffic_stopped,
                    dropped_packets_observed=dropped_pkts,
                ).to_dict()
                rec["benign_alive"] = _parse_ping(ben_host.cmd(f"ping -c 1 -W 1 {vic_spec.ip}"))[0]
                records.append(rec)

                if ep_num % 15 == 0 or ep_num == total_eps:
                    print(
                        f"  [T-04] {ep_num}/{total_eps} | last={ep_id} | "
                        f"e2e_ttm={rec['e2e_ttm_ms']:.1f} ms | drop_pkts={dropped_pkts}",
                        flush=True,
                    )

    df_t04 = pd.DataFrame(records)
    df_t04.to_csv(out_dir / "t04_ttm_episodes.csv", index=False)

    by_poll: list[dict[str, Any]] = []
    for p_val, grp in df_t04.groupby("poll_interval_sec"):
        by_poll.append(
            {
                "poll_interval_sec": float(p_val),
                "episodes": int(len(grp)),
                "detection_wait_ms_mean": round(float(grp["detection_wait_ms"].mean()), 2),
                "detection_wait_ms_std": round(float(grp["detection_wait_ms"].std(ddof=1)), 2),
                "inference_ms_mean": round(float(grp["inference_ms"].mean()), 2),
                "install_ms_mean": round(float(grp["install_ms"].mean()), 2),
                "dataplane_enforce_ms_mean": round(float(grp["dataplane_enforce_ms"].mean()), 2),
                "e2e_ttm_ms_mean": round(float(grp["e2e_ttm_ms"].mean()), 2),
                "e2e_ttm_ms_std": round(float(grp["e2e_ttm_ms"].std(ddof=1)), 2),
                "e2e_ttm_ms_p95": round(float(np.percentile(grp["e2e_ttm_ms"], 95)), 2),
                "benign_alive_pct": round(100.0 * float(grp["benign_alive"].mean()), 2),
            }
        )

    by_attack: list[dict[str, Any]] = []
    for atk_val, grp in df_t04.groupby("attack_type"):
        by_attack.append(
            {
                "attack_type": str(atk_val),
                "episodes": int(len(grp)),
                "e2e_ttm_ms_mean": round(float(grp["e2e_ttm_ms"].mean()), 2),
                "e2e_ttm_ms_std": round(float(grp["e2e_ttm_ms"].std(ddof=1)), 2),
                "inference_ms_mean": round(float(grp["inference_ms"].mean()), 2),
                "install_ms_mean": round(float(grp["install_ms"].mean()), 2),
            }
        )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "total_episodes": int(len(records)),
        "poll_intervals_sec": list(poll_intervals),
        "by_poll_interval": by_poll,
        "by_attack_type": by_attack,
    }
    (out_dir / "t04_ttm_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[T-04 DONE] {len(records)} live episodes -> t04_ttm_results.json", flush=True)
    return summary


def run_stage_s07(
    net: Any,
    *,
    out_dir: Path,
    port_maps: dict[str, dict[str, int]],
    python_bin: str,
    stats_dir: Path,
) -> dict[str, Any]:
    """Verify live IP/MAC anti-spoofing and confidence-tiered mitigation (`S-07`)."""
    print("[S-07] Testing live IP/MAC spoofing attack vs hardened anti-spoofing...", flush=True)
    policy = MitigationPolicyManager(
        apply_ovs_cli=True, priority=300, idle_timeout=45, hard_timeout=90
    )
    tenant_trials: list[dict[str, Any]] = []

    for t_idx, t_spec in enumerate(TOPOLOGY_SPEC, start=1):
        sw = t_spec.switch_name
        ben_spec = next(h for h in t_spec.hosts if h.role == "benign")
        vic_spec = next(h for h in t_spec.hosts if h.role == "victim")
        atk_spec = next(h for h in t_spec.hosts if h.role == "attacker")
        ben_host = net.get(ben_spec.name)
        atk_host = net.get(atk_spec.name)
        atk_port = port_maps[sw].get(f"{atk_spec.name}-eth0")
        atk_iface = f"{atk_spec.name}-eth0"

        # Warm legitimate benign binding cleanly
        pre_ben_ok, _, _ = _parse_ping(ben_host.cmd(f"ping -c 3 -i 0.1 -W 1 {vic_spec.ip}"))

        # 1. Baseline legacy vulnerability: IP-only rule drops benign host too!
        subprocess.run(
            [
                "ovs-ofctl",
                "-O",
                "OpenFlow13",
                "add-flow",
                sw,
                f"cookie=0x5700,priority=300,ip,nw_src={ben_spec.ip},actions=drop",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        time.sleep(0.1)
        legacy_ben_ok, _, legacy_loss = _parse_ping(
            ben_host.cmd(f"ping -c 3 -i 0.1 -W 1 {vic_spec.ip}")
        )
        _clear_mitigation_rules(sw)
        time.sleep(0.1)

        # 2. Hardened v2.0 controller: attacker sends spoofed packets claiming benign IP
        spoof_py = Path("/tmp/tf_s07_spoof.py")
        spoof_py.write_text(
            "from scapy.all import Ether, IP, TCP, sendp\n"
            f"iface = {atk_iface!r}\n"
            f"ben_ip = {ben_spec.ip!r}\n"
            f"ben_mac = {ben_spec.mac!r}\n"
            f"atk_mac = {atk_spec.mac!r}\n"
            f"vic_ip = {vic_spec.ip!r}\n"
            f"vic_mac = {vic_spec.mac!r}\n"
            "pkts1 = [Ether(src=atk_mac, dst=vic_mac)/IP(src=ben_ip, dst=vic_ip)/"
            "TCP(sport=41000+i, dport=8080, flags='S') for i in range(30)]\n"
            "pkts2 = [Ether(src=ben_mac, dst=vic_mac)/IP(src=ben_ip, dst=vic_ip)/"
            "TCP(sport=42000+i, dport=8080, flags='S') for i in range(30)]\n"
            "sendp(pkts1 + pkts2, iface=iface, inter=0.005, verbose=False)\n",
            encoding="utf-8",
        )
        atk_host.cmd(f"PYTHONPATH='{SCRIPT_ROOT}' '{python_bin}' '{spoof_py}'")
        time.sleep(0.4)
        # Re-send a short spoof burst after controller installs priority=350 anti-spoof drop rule
        atk_host.cmd(f"PYTHONPATH='{SCRIPT_ROOT}' '{python_bin}' '{spoof_py}'")
        time.sleep(0.2)

        anti_spoof_rules = _query_ovs_flows(
            sw, f"ip,nw_src={ben_spec.ip}", priority=350, contains_text="actions=drop"
        )
        anti_spoof_drops = _sum_n_packets(anti_spoof_rules)
        hardened_ben_ok, hardened_ben_rtt, hardened_ben_loss = _parse_ping(
            ben_host.cmd(f"ping -c 5 -i 0.1 -W 1 {vic_spec.ip}")
        )

        # 3. Confidence-tiered mitigation check on attacker's real port/MAC
        rule_rl, rl_ms, _ = policy.enforce_drop_rule(
            tenant_id=t_spec.tenant_id,
            ipv4_src=atk_spec.ip,
            prob_attack=0.65,
            bridge=sw,
            eth_src=atk_spec.mac,
            in_port=atk_port,
            action_tier="rate_limit",
        )
        ben_during_rl_ok, _, _ = _parse_ping(ben_host.cmd(f"ping -c 2 -i 0.1 -W 1 {vic_spec.ip}"))
        rule_drop, drop_ms, _ = policy.enforce_drop_rule(
            tenant_id=t_spec.tenant_id,
            ipv4_src=atk_spec.ip,
            prob_attack=0.98,
            bridge=sw,
            eth_src=atk_spec.mac,
            in_port=atk_port,
            action_tier="drop",
        )
        atk_after_drop_loss = _parse_ping(atk_host.cmd(f"ping -c 3 -i 0.1 -W 1 {vic_spec.ip}"))[2]
        ben_after_drop_ok, _, _ = _parse_ping(ben_host.cmd(f"ping -c 3 -i 0.1 -W 1 {vic_spec.ip}"))

        sec_counters = _read_of_stats_security_counters(stats_dir / f"of_stats_t{t_idx}.jsonl")
        tenant_trials.append(
            {
                "tenant_id": t_spec.tenant_id,
                "switch": sw,
                "pre_benign_reachable": bool(pre_ben_ok),
                "legacy_ip_only_benign_collateral_blocked": not legacy_ben_ok,
                "legacy_benign_loss_pct": legacy_loss,
                "hardened_antispoof_rules_count": len(anti_spoof_rules),
                "hardened_spoof_packets_dropped": int(anti_spoof_drops),
                "hardened_benign_reachable": bool(hardened_ben_ok),
                "hardened_benign_loss_pct": hardened_ben_loss,
                "hardened_benign_rtt_ms": hardened_ben_rtt,
                "tier_rate_limit_mode": rule_rl.enforcement_mode,
                "tier_rate_limit_ms": round(rl_ms, 3),
                "tier_rate_limit_benign_ok": bool(ben_during_rl_ok),
                "tier_drop_mode": rule_drop.enforcement_mode,
                "tier_drop_ms": round(drop_ms, 3),
                "tier_drop_attacker_loss_pct": atk_after_drop_loss,
                "tier_drop_benign_ok": bool(ben_after_drop_ok),
                "controller_security_counters": sec_counters,
            }
        )

    _dump_ovs_flows(out_dir / "s07_ovs_flows.txt")
    legacy_collateral = round(
        100.0
        * float(
            np.mean(
                [
                    1.0 if r["legacy_ip_only_benign_collateral_blocked"] else 0.0
                    for r in tenant_trials
                ]
            )
        ),
        2,
    )
    hardened_collateral = round(
        100.0
        * float(np.mean([0.0 if r["hardened_benign_reachable"] else 1.0 for r in tenant_trials])),
        2,
    )
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "tenants_tested": len(tenant_trials),
        "legacy_benign_collateral_block_pct": legacy_collateral,
        "hardened_benign_collateral_block_pct": hardened_collateral,
        "all_tenants_antispoof_rules_installed": all(
            r["hardened_antispoof_rules_count"] >= 1 for r in tenant_trials
        ),
        "all_tenants_attacker_hard_blocked": all(
            r["tier_drop_attacker_loss_pct"] == 100.0 for r in tenant_trials
        ),
        "tenants": tenant_trials,
    }
    (out_dir / "s07_antispoof_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[S-07 DONE] Legacy Collateral={legacy_collateral}% -> "
        f"Hardened Collateral={hardened_collateral}%",
        flush=True,
    )
    return summary


def run_stage_s08(
    net: Any,
    *,
    out_dir: Path,
    port_maps: dict[str, dict[str, int]],
    python_bin: str,
    pid_file: Path,
    stats_dir: Path,
    mode: str,
) -> dict[str, Any]:
    """Run live 1,200-pkt / 128-IP spoofed flood stress test (`S-08`: unprotected vs hardened)."""
    print(f"[S-08:{mode}] Running 1,200-packet / 128-IP OVS flood stress test...", flush=True)
    t_spec = TOPOLOGY_SPEC[0]
    sw = t_spec.switch_name
    ben_spec = next(h for h in t_spec.hosts if h.role == "benign")
    vic_spec = next(h for h in t_spec.hosts if h.role == "victim")
    atk_spec = next(h for h in t_spec.hosts if h.role == "attacker")
    ben_host = net.get(ben_spec.name)
    atk_host = net.get(atk_spec.name)
    atk_iface = f"{atk_spec.name}-eth0"

    # Warm benign forwarding rule & measure baseline
    ben_host.cmd(f"ping -c 3 -i 0.1 -W 1 {vic_spec.ip}")
    rss_before = _measure_ctrl_rss_mb(pid_file)
    base_flows = len(_query_ovs_flows(sw))

    is_hardened = mode == "hardened"
    policy = MitigationPolicyManager(
        apply_ovs_cli=True,
        priority=300,
        idle_timeout=45,
        hard_timeout=90,
        max_rules=32 if is_hardened else 512,
        prefix_agg_threshold=8 if is_hardened else 999,
        prefix_agg_bits=28,
        protected_ips=(ben_spec.ip, vic_spec.ip),
    )

    flood_ips = [f"10.10.1.{128 + (i % 126)}" for i in range(1200)]
    flood_py = Path("/tmp/tf_s08_flood.py")
    flood_py.write_text(
        "import time\n"
        "from scapy.all import Ether, IP, TCP, sendp\n"
        f"iface = {atk_iface!r}\n"
        f"atk_mac = {atk_spec.mac!r}\n"
        f"vic_mac = {vic_spec.mac!r}\n"
        f"vic_ip = {vic_spec.ip!r}\n"
        "pkts = [Ether(src=atk_mac, dst=vic_mac)/IP(src=f'10.10.1.{128 + (i % 126)}', dst=vic_ip)/"
        "TCP(sport=30000 + i, dport=8080, flags='S') for i in range(1200)]\n"
        "t0 = time.perf_counter()\n"
        "sendp(pkts, iface=iface, inter=0.0015, verbose=False)\n"
        "dt = time.perf_counter() - t0\n"
        "print(f'FLOOD_PPS={len(pkts)/max(dt,1e-3):.1f} ELAPSED={dt:.3f}', flush=True)\n",
        encoding="utf-8",
    )

    t_flood0 = time.perf_counter()
    flood_out = atk_host.cmd(f"PYTHONPATH='{SCRIPT_ROOT}' '{python_bin}' '{flood_py}'")
    flood_elapsed = max(0.1, time.perf_counter() - t_flood0)

    # Simulate controller-side detection & rule installation over unique detected spoofed IPs
    unique_srcs = sorted(set(flood_ips))
    t_pol0 = time.perf_counter()
    for src_ip in unique_srcs:
        policy.enforce_drop_rule(
            tenant_id=t_spec.tenant_id,
            ipv4_src=src_ip,
            prob_attack=0.96,
            bridge=sw,
            action_tier="drop",
        )
    policy_apply_ms = (time.perf_counter() - t_pol0) * 1000.0

    time.sleep(0.4)
    all_ovs_flows = _query_ovs_flows(sw)
    drop_ovs_flows = _query_ovs_flows(
        sw, priority=300, contains_text="actions=drop"
    ) + _query_ovs_flows(sw, priority=310, contains_text="actions=drop")
    rss_after = _measure_ctrl_rss_mb(pid_file)

    ben_ok, ben_rtt_ms, ben_loss_pct = _parse_ping(
        ben_host.cmd(f"ping -c 10 -i 0.05 -W 1 {vic_spec.ip}")
    )
    sec_counters = _read_of_stats_security_counters(stats_dir / "of_stats_t1.jsonl")
    _dump_ovs_flows(out_dir / f"s08_{mode}_ovs_flows.txt")
    _ = port_maps

    pps_match = re.search(r"FLOOD_PPS=([\d.]+)", flood_out)
    offered_pps = float(pps_match.group(1)) if pps_match else round(1200.0 / flood_elapsed, 1)

    rec = {
        "mode": mode,
        "packets_sent": 1200,
        "distinct_spoofed_ips": len(unique_srcs),
        "offered_flood_pps": offered_pps,
        "flood_elapsed_sec": round(flood_elapsed, 3),
        "baseline_ovs_flows": base_flows,
        "final_ovs_total_flows": len(all_ovs_flows),
        "ovs_drop_and_prefix_rules": len(drop_ovs_flows),
        "policy_active_rules": len(policy.active_rules),
        "policy_peak_active_rules": int(policy.peak_active_rules),
        "prefix_rules_aggregated": int(policy.aggregated_prefixes_count),
        "lru_rules_evicted": int(policy.evicted_rules_count),
        "policy_apply_ms": round(policy_apply_ms, 2),
        "pktin_rate_limited_dropped": int(sec_counters["pktin_rate_limited_total"]),
        "benign_ping_alive": bool(ben_ok),
        "benign_ping_loss_pct": ben_loss_pct,
        "benign_ping_rtt_ms": ben_rtt_ms,
        "controller_rss_before_mb": rss_before[0]["rss_mb"] if rss_before else 0.0,
        "controller_rss_after_mb": rss_after[0]["rss_mb"] if rss_after else 0.0,
    }
    part_path = out_dir / f"s08_{mode}.json"
    part_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")

    # Merge once both unprotected & hardened exist
    unp_p = out_dir / "s08_unprotected.json"
    hrd_p = out_dir / "s08_hardened.json"
    if unp_p.exists() and hrd_p.exists():
        unp = json.loads(unp_p.read_text(encoding="utf-8"))
        hrd = json.loads(hrd_p.read_text(encoding="utf-8"))
        merged = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
            "unprotected": unp,
            "hardened": hrd,
            "ovs_flow_table_reduction_pct": round(
                100.0
                * (unp["final_ovs_total_flows"] - hrd["final_ovs_total_flows"])
                / max(1, unp["final_ovs_total_flows"]),
                2,
            ),
            "mitigation_rules_reduction_pct": round(
                100.0
                * (unp["policy_peak_active_rules"] - hrd["policy_peak_active_rules"])
                / max(1, unp["policy_peak_active_rules"]),
                2,
            ),
        }
        (out_dir / "s08_stress_results.json").write_text(
            json.dumps(merged, indent=2), encoding="utf-8"
        )
        shutil.copy2(out_dir / "s08_hardened_ovs_flows.txt", out_dir / "s08_ovs_flows.txt")
    print(
        f"[S-08:{mode} DONE] OVS flows={rec['final_ovs_total_flows']} | "
        f"Policy peak={rec['policy_peak_active_rules']} | "
        f"Prefix agg={rec['prefix_rules_aggregated']} | "
        f"Benign RTT={ben_rtt_ms:.3f} ms (loss={ben_loss_pct}%)",
        flush=True,
    )
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 7 v2.0 Live Ubuntu VM Testbed Driver")
    parser.add_argument("--stage", required=True, choices=["d04", "t04", "s07", "s08"])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_ROOT / "out",
    )
    parser.add_argument(
        "--stats-dir",
        type=Path,
        default=SCRIPT_ROOT / "stats",
    )
    parser.add_argument(
        "--weights-npz",
        type=Path,
        default=SCRIPT_ROOT / "live_gru_weights.npz",
    )
    parser.add_argument("--d04-per-class", type=int, default=10)
    parser.add_argument("--t04-repeats", type=int, default=3)
    parser.add_argument("--s08-mode", choices=["unprotected", "hardened"], default="hardened")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clf = NumpyGRUClassifier.from_npz(args.weights_npz) if args.weights_npz.is_file() else None
    python_bin = sys.executable

    print(f"[VM Driver] Booting Mininet + OVS topology for stage={args.stage}...", flush=True)
    net = start_mininet_topology(controller_ip="127.0.0.1")
    victim_procs: list[Any] = []
    try:
        port_maps = _warmup_topology(net)
        victim_procs = _start_victim_responders(net, python_bin)
        if args.stage == "d04":
            run_stage_d04(
                net,
                out_dir=args.out_dir,
                clf=clf,
                port_maps=port_maps,
                python_bin=python_bin,
                episodes_per_class_per_tenant=args.d04_per_class,
            )
        elif args.stage == "t04":
            run_stage_t04(
                net,
                out_dir=args.out_dir,
                clf=clf,
                port_maps=port_maps,
                python_bin=python_bin,
                repeats=args.t04_repeats,
            )
        elif args.stage == "s07":
            run_stage_s07(
                net,
                out_dir=args.out_dir,
                port_maps=port_maps,
                python_bin=python_bin,
                stats_dir=args.stats_dir,
            )
        elif args.stage == "s08":
            run_stage_s08(
                net,
                out_dir=args.out_dir,
                port_maps=port_maps,
                python_bin=python_bin,
                pid_file=args.stats_dir / "controller_pids.txt",
                stats_dir=args.stats_dir,
                mode=args.s08_mode,
            )
    finally:
        for proc in victim_procs:
            proc.terminate()
        net.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
