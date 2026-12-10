"""Off-event-loop real-time flow classifier & hardened OVS mitigation (`Step 08` + `v2.0`).

Provides:
- `calibrate_attack_threshold` (`L-04`): extended `[0.05, 0.999]` search + optional post-hoc
  Temperature Scaling and ROC/ADR-vs-FBR curve reporting.
- `AntiSpoofingGuard` (`S-07`): static IP<->MAC + dynamic (dpid, MAC)<->in_port validation.
- `PortPacketInRateLimiter` (`S-08`): per-port token-bucket throttling for packet-in floods.
- `TTMTimelineRecord` (`T-04`): end-to-end Time-to-Mitigate stage decomposition.
- `MitigationPolicyManager` (`S-07`, `S-08`): safety-guarded temporary OpenFlow 1.3 rules
  with source `(eth_src, in_port)` binding, confidence-tiered `rate_limit`/`drop`, protected
  benign-safe prefix aggregation, and bounded LRU rule capacity.
- `AsyncFlowInferenceWorker` + `ModelDeployController13`.
"""

from __future__ import annotations

import ipaddress
import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # Light SDN controller runtime without PyTorch
    torch = None  # type: ignore[assignment]

from testbed.topology.multi_tenant_topo import TOPOLOGY_SPEC
from testbed.traffic.safety_guard import SafetyGuardError, validate_testbed_target

EXTENDED_THRESHOLD_GRID: np.ndarray = np.concatenate(
    [
        np.linspace(0.05, 0.99, 95, dtype=np.float64),
        np.linspace(0.991, 0.999, 9, dtype=np.float64),
    ]
)

__all__ = [
    "AntiSpoofingGuard",
    "AsyncFlowInferenceWorker",
    "FlowClassificationJob",
    "MitigationEvent",
    "MitigationPolicyManager",
    "MitigationRule",
    "ModelDeployController13",
    "PortPacketInRateLimiter",
    "TTMTimelineRecord",
    "calibrate_attack_threshold",
]


def _default_authorized_ip_mac() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for tenant in TOPOLOGY_SPEC:
        for host in tenant.hosts:
            mapping[host.ip] = host.mac.lower()
    return mapping


def _default_protected_ips() -> set[str]:
    return {
        host.ip
        for tenant in TOPOLOGY_SPEC
        for host in tenant.hosts
        if host.role in ("benign", "victim")
    }


class AntiSpoofingGuard:
    """Binds IPv4 sources to expected Ethernet MACs and ingress OpenFlow ports (`S-07`)."""

    def __init__(
        self,
        authorized_ip_mac: Mapping[str, str] | None = None,
        *,
        max_events: int = 200,
    ) -> None:
        base_map = _default_authorized_ip_mac() if authorized_ip_mac is None else authorized_ip_mac
        self.authorized_ip_mac: dict[str, str] = {
            str(ip): str(mac).lower() for ip, mac in base_map.items()
        }
        self.mac_port_bindings: dict[tuple[int, str], int] = {}
        self.total_checked: int = 0
        self.spoofed_dropped: int = 0
        self.spoof_events: deque[dict[str, Any]] = deque(maxlen=int(max_events))

    def bind_port(self, dpid: int, eth_src: str, in_port: int) -> None:
        """Explicitly pre-bind `(dpid, eth_src) -> in_port`."""
        self.mac_port_bindings[(int(dpid), str(eth_src).lower())] = int(in_port)

    def validate_packet(
        self,
        dpid: int,
        ipv4_src: str | None,
        eth_src: str,
        in_port: int,
    ) -> tuple[bool, str]:
        """Return `(allowed, reason)` rejecting IP-MAC or MAC-port spoofing."""
        self.total_checked += 1
        mac_l = str(eth_src).lower()
        key = (int(dpid), mac_l)

        expected_port = self.mac_port_bindings.get(key)
        if expected_port is not None and expected_port != int(in_port):
            self.spoofed_dropped += 1
            self.spoof_events.append(
                {
                    "timestamp": time.time(),
                    "dpid": int(dpid),
                    "ipv4_src": ipv4_src,
                    "eth_src": mac_l,
                    "in_port": int(in_port),
                    "expected_port": int(expected_port),
                    "reason": "mac_spoof_port_mismatch",
                }
            )
            return False, "mac_spoof_port_mismatch"

        if ipv4_src:
            expected_mac = self.authorized_ip_mac.get(str(ipv4_src))
            if expected_mac is not None and expected_mac != mac_l:
                self.spoofed_dropped += 1
                self.spoof_events.append(
                    {
                        "timestamp": time.time(),
                        "dpid": int(dpid),
                        "ipv4_src": str(ipv4_src),
                        "eth_src": mac_l,
                        "expected_mac": expected_mac,
                        "in_port": int(in_port),
                        "reason": "ip_spoof_mac_mismatch",
                    }
                )
                return False, "ip_spoof_mac_mismatch"

        if expected_port is None:
            self.mac_port_bindings[key] = int(in_port)
        return True, "ok"


class PortPacketInRateLimiter:
    """Per-`(dpid, in_port)` token-bucket rate limiter protecting controller CPU (`S-08`)."""

    def __init__(self, *, rate_pps: float = 200.0, burst: float = 100.0) -> None:
        self.rate_pps = max(1.0, float(rate_pps))
        self.burst = max(1.0, float(burst))
        self._buckets: dict[tuple[int, int], tuple[float, float]] = {}
        self.total_allowed: int = 0
        self.total_dropped: int = 0
        self.per_port_dropped: dict[str, int] = {}

    def allow(self, dpid: int, in_port: int, *, now_ts: float | None = None) -> bool:
        """Consume 1 packet-in token or return False when burst budget is exhausted."""
        now = time.monotonic() if now_ts is None else float(now_ts)
        key = (int(dpid), int(in_port))
        tokens, last_ts = self._buckets.get(key, (self.burst, now))
        elapsed = max(0.0, now - last_ts)
        tokens = min(self.burst, tokens + elapsed * self.rate_pps)

        if tokens >= 1.0:
            self._buckets[key] = (tokens - 1.0, now)
            self.total_allowed += 1
            return True

        self._buckets[key] = (tokens, now)
        self.total_dropped += 1
        p_key = f"{dpid}:{in_port}"
        self.per_port_dropped[p_key] = self.per_port_dropped.get(p_key, 0) + 1
        return False


@dataclass
class TTMTimelineRecord:
    """End-to-End Time-to-Mitigate (`T-04`) stage decomposition for one live episode."""

    episode_id: str
    tenant_id: str
    attack_type: str
    poll_interval_sec: float
    t_attack_start: float
    t_poll_detected: float
    t_infer_done: float
    t_rule_installed: float
    t_traffic_stopped: float
    dropped_packets_observed: int = 0

    @property
    def detection_wait_ms(self) -> float:
        return max(0.0, (self.t_poll_detected - self.t_attack_start) * 1000.0)

    @property
    def inference_ms(self) -> float:
        return max(0.0, (self.t_infer_done - self.t_poll_detected) * 1000.0)

    @property
    def install_ms(self) -> float:
        return max(0.0, (self.t_rule_installed - self.t_infer_done) * 1000.0)

    @property
    def dataplane_enforce_ms(self) -> float:
        return max(0.0, (self.t_traffic_stopped - self.t_rule_installed) * 1000.0)

    @property
    def e2e_ttm_ms(self) -> float:
        return max(0.0, (self.t_traffic_stopped - self.t_attack_start) * 1000.0)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["detection_wait_ms"] = round(self.detection_wait_ms, 3)
        payload["inference_ms"] = round(self.inference_ms, 3)
        payload["install_ms"] = round(self.install_ms, 3)
        payload["dataplane_enforce_ms"] = round(self.dataplane_enforce_ms, 3)
        payload["e2e_ttm_ms"] = round(self.e2e_ttm_ms, 3)
        return payload


# Import TenantController13 AFTER pure-Python hardening helpers are defined so importing
# model_deploy from tenant_controller_13 never causes circular ImportError on Linux.
try:
    from os_ken.controller import ofp_event
    from os_ken.controller.handler import CONFIG_DISPATCHER, set_ev_cls

    from testbed.ryu_apps.tenant_controller_13 import TenantController13
except ImportError:  # Windows/ML env without os_ken
    ofp_event = None  # type: ignore[assignment]
    CONFIG_DISPATCHER = None  # type: ignore[assignment]
    set_ev_cls = None  # type: ignore[assignment]
    TenantController13 = None  # type: ignore[assignment,misc]


def _binary_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s: list[float] = []
    for cls in (0, 1):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return 0.5 * (f1s[0] + f1s[1])


def calibrate_attack_threshold(
    model: torch.nn.Module,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    max_fpr: float = 0.12,
    device: torch.device | None = None,
    fit_temperature: bool = False,
    return_roc: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Select an attack probability threshold on validation data capping benign FPR."""
    if torch is None:
        raise RuntimeError("PyTorch is required for calibrate_attack_threshold.")
    dev = device if device is not None else torch.device("cpu")

    if fit_temperature or return_roc:
        from trustfed.models.calibration import (
            compute_live_roc_curve,
            extract_model_logits,
            fit_temperature_and_threshold,
        )

        cal_res = fit_temperature_and_threshold(
            model,
            X_val,
            y_val,
            max_fpr=max_fpr,
            device=dev,
            fit_temperature=fit_temperature,
        )
        stats: dict[str, Any] = {
            "val_f1_macro": cal_res.cal_f1_macro,
            "val_fpr": cal_res.cal_fpr,
            "val_adr": cal_res.cal_adr,
            "temperature": cal_res.temperature,
            "ece_before": cal_res.ece_before,
            "ece_after": cal_res.ece_after,
            "roc_auc": cal_res.cal_roc_auc,
            "threshold_interior": cal_res.threshold_interior,
            "operating_points": cal_res.operating_points,
        }
        if return_roc:
            logits = extract_model_logits(model, X_val, device=dev) / max(1e-3, cal_res.temperature)
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
            stats["roc"] = compute_live_roc_curve(y_val, probs[:, 1])
        return float(cal_res.threshold), stats

    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(np.asarray(X_val, dtype=np.float32)).to(dev)
        probs = torch.softmax(model(x_t), dim=-1)[:, 1].cpu().numpy()

    y_true = np.asarray(y_val, dtype=np.int64)
    benign_mask = y_true == 0
    attack_mask = y_true == 1

    best_th = 0.5
    best_key = (False, -1.0, -1.0)
    best_stats: dict[str, Any] = {"val_f1_macro": 0.0, "val_fpr": 1.0, "val_adr": 0.0}
    for th in EXTENDED_THRESHOLD_GRID:
        preds = (probs >= float(th)).astype(np.int64)
        fpr = float((preds[benign_mask] == 1).mean()) if benign_mask.any() else 0.0
        adr = float((preds[attack_mask] == 1).mean()) if attack_mask.any() else 0.0
        f1 = _binary_macro_f1(y_true, preds)
        key = (fpr <= float(max_fpr), f1, -fpr, -abs(float(th) - 0.5))
        if key > best_key:
            best_key = key
            best_th = float(th)
            best_stats = {
                "val_f1_macro": f1,
                "val_fpr": fpr,
                "val_adr": adr,
                "threshold_interior": bool(0.05 < float(th) < 0.999),
            }
    return best_th, best_stats


@dataclass
class MitigationRule:
    """Active or expired OpenFlow 1.3 temporary drop or rate-limit rule."""

    tenant_id: str
    bridge: str
    ipv4_src: str
    priority: int
    idle_timeout: int
    hard_timeout: int
    installed_at: float
    expires_at: float
    prob_attack: float
    active: bool = True
    eth_src: str | None = None
    in_port: int | None = None
    action_tier: str = "drop"
    prefix_cidr: str | None = None
    enforcement_mode: str = "openflow_drop"
    last_hit_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "bridge": self.bridge,
            "ipv4_src": self.ipv4_src,
            "priority": int(self.priority),
            "idle_timeout": int(self.idle_timeout),
            "hard_timeout": int(self.hard_timeout),
            "installed_at": float(self.installed_at),
            "expires_at": float(self.expires_at),
            "prob_attack": float(self.prob_attack),
            "active": bool(self.active),
            "eth_src": self.eth_src,
            "in_port": self.in_port,
            "action_tier": self.action_tier,
            "prefix_cidr": self.prefix_cidr,
            "enforcement_mode": self.enforcement_mode,
        }


@dataclass
class MitigationEvent:
    """Timeline audit event for flow detection, rule installation, or expiry."""

    flow_id: str
    tenant_id: str
    ipv4_src: str
    ground_truth_label: int | None
    predicted_label: int
    prob_attack: float
    inference_latency_ms: float
    mitigation_latency_ms: float
    action: str
    timestamp: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class FlowClassificationJob:
    """Flow record item queued by the controller/capture pipeline for worker inference."""

    flow_id: str
    tenant_id: str
    src_ip: str
    dst_ip: str
    feature_vector: np.ndarray
    submitted_ts: float = field(default_factory=time.perf_counter)
    bridge: str = "s1"
    ground_truth_label: int | None = None
    attack_start_ts: float | None = None
    eth_src: str | None = None
    in_port: int | None = None


class MitigationPolicyManager:
    """Manages safety-guarded, bounded OpenFlow 1.3 rules with binding & prefix aggregation."""

    def __init__(
        self,
        *,
        blocklist_path: str | Path | None = None,
        ovs_bridge: str | None = None,
        apply_ovs_cli: bool = False,
        priority: int = 300,
        idle_timeout: int = 60,
        hard_timeout: int = 120,
        max_rules: int = 256,
        prefix_agg_threshold: int = 8,
        prefix_agg_bits: int = 28,
        protected_ips: Sequence[str] | set[str] | None = None,
        rate_limit_kbps: int = 256,
    ) -> None:
        self.blocklist_path = Path(blocklist_path) if blocklist_path else None
        self.ovs_bridge = ovs_bridge
        self.apply_ovs_cli = bool(apply_ovs_cli)
        self.priority = int(priority)
        self.idle_timeout = int(idle_timeout)
        self.hard_timeout = int(hard_timeout)
        self.max_rules = max(1, int(max_rules))
        self.prefix_agg_threshold = max(2, int(prefix_agg_threshold))
        self.prefix_agg_bits = max(16, min(31, int(prefix_agg_bits)))
        self.protected_ips: set[str] = (
            _default_protected_ips() if protected_ips is None else {str(ip) for ip in protected_ips}
        )
        self.rate_limit_kbps = max(32, int(rate_limit_kbps))

        self._lock = threading.Lock()
        self.active_rules: dict[tuple[str, str, str, int, str], MitigationRule] = {}
        self.rule_history: list[MitigationRule] = []
        self._datapath_hook: Any | None = None
        self.evicted_rules_count: int = 0
        self.aggregated_prefixes_count: int = 0
        self.peak_active_rules: int = 0
        self._meter_initialized_bridges: set[str] = set()

    def attach_datapath(self, datapath: Any) -> None:
        """Attach a live OS-Ken OpenFlow datapath for instant `OFPFlowMod` push."""
        self._datapath_hook = datapath

    def _sync_blocklist_file(self) -> None:
        if self.blocklist_path is None:
            return
        self.blocklist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [rule.to_dict() for rule in self.active_rules.values() if rule.active]
        tmp_path = self.blocklist_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.blocklist_path)

    def _build_ovs_match_str(self, rule: MitigationRule) -> str:
        parts: list[str] = []
        if rule.in_port is not None:
            parts.append(f"in_port={int(rule.in_port)}")
        if rule.eth_src:
            parts.append(f"dl_src={rule.eth_src.lower()}")
        parts.extend(["ip", f"nw_src={rule.ipv4_src}"])
        return ",".join(parts)

    def _delete_openflow_rule(self, bridge: str, rule: MitigationRule) -> None:
        if not self.apply_ovs_cli:
            return
        match_spec = self._build_ovs_match_str(rule)
        subprocess.run(
            ["ovs-ofctl", "-O", "OpenFlow13", "del-flows", bridge, match_spec],
            check=False,
            capture_output=True,
            text=True,
        )

    def _install_openflow_rule(self, bridge: str, rule: MitigationRule) -> str:
        if self._datapath_hook is not None and rule.action_tier == "drop":
            parser = self._datapath_hook.ofproto_parser
            kwargs: dict[str, Any] = {"eth_type": 0x0800}
            if "/" in rule.ipv4_src:
                net = ipaddress.ip_network(rule.ipv4_src, strict=False)
                kwargs["ipv4_src"] = (str(net.network_address), str(net.netmask))
            else:
                kwargs["ipv4_src"] = rule.ipv4_src
            if rule.in_port is not None:
                kwargs["in_port"] = int(rule.in_port)
            if rule.eth_src:
                kwargs["eth_src"] = rule.eth_src.lower()
            mod = parser.OFPFlowMod(
                datapath=self._datapath_hook,
                cookie=0x5700,
                priority=rule.priority,
                idle_timeout=rule.idle_timeout,
                hard_timeout=rule.hard_timeout,
                match=parser.OFPMatch(**kwargs),
                instructions=[],
            )
            self._datapath_hook.send_msg(mod)
            return "ofp_datapath_drop"

        if not self.apply_ovs_cli:
            return "simulated_rate_limit" if rule.action_tier == "rate_limit" else "simulated_drop"

        match_spec = self._build_ovs_match_str(rule)
        if rule.action_tier == "rate_limit":
            meter_id = 101
            if bridge not in self._meter_initialized_bridges:
                meter_spec = (
                    f"meter={meter_id},kbps,burst,stats,"
                    f"band=type=drop,rate={self.rate_limit_kbps},"
                    f"burst_size={max(32, self.rate_limit_kbps // 2)}"
                )
                meter_res = subprocess.run(
                    ["ovs-ofctl", "-O", "OpenFlow13", "add-meter", bridge, meter_spec],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if meter_res.returncode == 0:
                    self._meter_initialized_bridges.add(bridge)
            if bridge in self._meter_initialized_bridges:
                rule_spec = (
                    f"cookie=0x5700,"
                    f"priority={rule.priority},"
                    f"idle_timeout={rule.idle_timeout},"
                    f"hard_timeout={rule.hard_timeout},"
                    f"{match_spec},actions=meter:{meter_id},normal"
                )
                flow_res = subprocess.run(
                    ["ovs-ofctl", "-O", "OpenFlow13", "add-flow", bridge, rule_spec],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if flow_res.returncode == 0:
                    return "ovs_meter_rate_limit"

            # Graceful OpenFlow quarantine fallback when OVS kernel datapath lacks meters
            fallback_spec = (
                f"cookie=0x5700,"
                f"priority={rule.priority},"
                f"idle_timeout={rule.idle_timeout},"
                f"hard_timeout={rule.hard_timeout},"
                f"{match_spec},actions=mod_nw_tos:4,normal"
            )
            subprocess.run(
                ["ovs-ofctl", "-O", "OpenFlow13", "add-flow", bridge, fallback_spec],
                check=True,
                capture_output=True,
                text=True,
            )
            return "ovs_quarantine_rate_limit_fallback"

        rule_spec = (
            f"cookie=0x5700,"
            f"priority={rule.priority},"
            f"idle_timeout={rule.idle_timeout},"
            f"hard_timeout={rule.hard_timeout},"
            f"{match_spec},actions=drop"
        )
        subprocess.run(
            ["ovs-ofctl", "-O", "OpenFlow13", "add-flow", bridge, rule_spec],
            check=True,
            capture_output=True,
            text=True,
        )
        return "ovs_cli_drop"

    def _validate_target_spec(self, ipv4_src: str, tenant_id: str) -> None:
        if "/" in ipv4_src:
            net = ipaddress.ip_network(ipv4_src, strict=False)
            probe_ip = str(net.network_address + (1 if net.num_addresses > 2 else 0))
            validate_testbed_target(probe_ip, tenant_id=tenant_id, verbose=False)
        else:
            validate_testbed_target(ipv4_src, tenant_id=tenant_id, verbose=False)

    def _covered_by_active_prefix(
        self, bridge: str, ipv4_src: str, action_tier: str
    ) -> MitigationRule | None:
        if "/" in ipv4_src or action_tier != "drop":
            return None
        addr = ipaddress.ip_address(ipv4_src)
        for rule in self.active_rules.values():
            if not rule.active or rule.bridge != bridge or not rule.prefix_cidr:
                continue
            net = ipaddress.ip_network(rule.prefix_cidr, strict=False)
            if addr in net:
                return rule
        return None

    def _maybe_aggregate_prefix(
        self,
        *,
        tenant_id: str,
        bridge: str,
        ipv4_src: str,
        now: float,
    ) -> MitigationRule | None:
        if "/" in ipv4_src:
            return None
        prefix_net = ipaddress.ip_network(f"{ipv4_src}/{self.prefix_agg_bits}", strict=False)
        for prot_ip in self.protected_ips:
            try:
                if ipaddress.ip_address(prot_ip) in prefix_net:
                    return None
            except ValueError:
                continue

        candidates = [
            (key, rule)
            for key, rule in self.active_rules.items()
            if rule.active
            and rule.bridge == bridge
            and rule.action_tier == "drop"
            and rule.prefix_cidr is None
            and ipaddress.ip_address(rule.ipv4_src) in prefix_net
        ]
        if len(candidates) < self.prefix_agg_threshold:
            return None

        cidr_str = str(prefix_net)
        agg_rule = MitigationRule(
            tenant_id=tenant_id,
            bridge=bridge,
            ipv4_src=cidr_str,
            priority=self.priority + 10,
            idle_timeout=self.idle_timeout,
            hard_timeout=self.hard_timeout,
            installed_at=now,
            expires_at=now + float(self.hard_timeout),
            prob_attack=max(r.prob_attack for _, r in candidates),
            active=True,
            action_tier="drop",
            prefix_cidr=cidr_str,
            last_hit_at=now,
        )
        agg_rule.enforcement_mode = self._install_openflow_rule(bridge, agg_rule)
        for key, old_rule in candidates:
            old_rule.active = False
            self._delete_openflow_rule(bridge, old_rule)
            del self.active_rules[key]

        agg_key = (bridge, cidr_str, "", -1, "drop")
        self.active_rules[agg_key] = agg_rule
        self.rule_history.append(agg_rule)
        self.aggregated_prefixes_count += 1
        self.peak_active_rules = max(self.peak_active_rules, len(self.active_rules))
        self._sync_blocklist_file()
        return agg_rule

    def _evict_lru_if_full(self) -> None:
        while len(self.active_rules) >= self.max_rules:
            oldest_key, oldest_rule = min(
                self.active_rules.items(),
                key=lambda kv: (kv[1].last_hit_at, kv[1].installed_at),
            )
            oldest_rule.active = False
            self._delete_openflow_rule(oldest_rule.bridge, oldest_rule)
            del self.active_rules[oldest_key]
            self.evicted_rules_count += 1

    def enforce_drop_rule(
        self,
        *,
        tenant_id: str,
        ipv4_src: str,
        prob_attack: float,
        bridge: str | None = None,
        now_ts: float | None = None,
        eth_src: str | None = None,
        in_port: int | None = None,
        action_tier: str = "drop",
    ) -> tuple[MitigationRule, float, bool]:
        """Validate safety bounds and install a bounded OpenFlow 1.3 rule."""
        self._validate_target_spec(ipv4_src, tenant_id=tenant_id)
        if action_tier not in ("drop", "rate_limit"):
            raise ValueError(f"Unsupported action_tier {action_tier!r}")

        target_bridge = bridge or self.ovs_bridge or "s1"
        t0 = time.perf_counter()
        now = time.time() if now_ts is None else float(now_ts)
        eth_key = eth_src.lower() if eth_src else ""
        port_key = int(in_port) if in_port is not None else -1

        with self._lock:
            self.purge_expired(now_ts=now)

            covering_prefix = self._covered_by_active_prefix(target_bridge, ipv4_src, action_tier)
            if covering_prefix is not None:
                covering_prefix.last_hit_at = now
                return covering_prefix, (time.perf_counter() - t0) * 1000.0, False

            key = (target_bridge, ipv4_src, eth_key, port_key, action_tier)
            if key in self.active_rules and self.active_rules[key].active:
                existing = self.active_rules[key]
                existing.last_hit_at = now
                return existing, (time.perf_counter() - t0) * 1000.0, False

            self._evict_lru_if_full()
            rule_priority = self.priority if action_tier == "drop" else max(150, self.priority - 50)
            rule = MitigationRule(
                tenant_id=tenant_id,
                bridge=target_bridge,
                ipv4_src=ipv4_src,
                priority=rule_priority,
                idle_timeout=self.idle_timeout,
                hard_timeout=self.hard_timeout,
                installed_at=now,
                expires_at=now + float(self.hard_timeout),
                prob_attack=float(prob_attack),
                active=True,
                eth_src=eth_src.lower() if eth_src else None,
                in_port=int(in_port) if in_port is not None else None,
                action_tier=action_tier,
                prefix_cidr=ipv4_src if "/" in ipv4_src else None,
                last_hit_at=now,
            )
            rule.enforcement_mode = self._install_openflow_rule(target_bridge, rule)
            self.active_rules[key] = rule
            self.rule_history.append(rule)
            self.peak_active_rules = max(self.peak_active_rules, len(self.active_rules))
            self._sync_blocklist_file()

            if action_tier == "drop" and "/" not in ipv4_src:
                agg = self._maybe_aggregate_prefix(
                    tenant_id=tenant_id, bridge=target_bridge, ipv4_src=ipv4_src, now=now
                )
                if agg is not None:
                    rule = agg

        install_ms = (time.perf_counter() - t0) * 1000.0
        return rule, float(install_ms), True

    def purge_expired(self, *, now_ts: float | None = None) -> list[MitigationRule]:
        """Mark and remove any rules whose `hard_timeout` expiry window has elapsed."""
        now = time.time() if now_ts is None else float(now_ts)
        expired: list[MitigationRule] = []
        changed = False
        for key, rule in list(self.active_rules.items()):
            if now >= rule.expires_at:
                rule.active = False
                self._delete_openflow_rule(rule.bridge, rule)
                expired.append(rule)
                del self.active_rules[key]
                changed = True
        if changed:
            self._sync_blocklist_file()
        return expired


class AsyncFlowInferenceWorker:
    """Background worker executing GRU threat detection off the OpenFlow event loop."""

    def __init__(
        self,
        model: torch.nn.Module,
        policy_manager: MitigationPolicyManager,
        *,
        attack_threshold: float = 0.5,
        rate_limit_threshold: float | None = None,
        temperature: float = 1.0,
        device: torch.device | None = None,
        max_queue_size: int = 2048,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for AsyncFlowInferenceWorker.")
        self.device = device if device is not None else torch.device("cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.policy_manager = policy_manager
        self.attack_threshold = float(attack_threshold)
        self.rate_limit_threshold = (
            float(rate_limit_threshold) if rate_limit_threshold is not None else None
        )
        self.temperature = max(1e-3, float(temperature))
        self._model_lock = threading.RLock()
        self._queue: queue.Queue[FlowClassificationJob | None] = queue.Queue(maxsize=max_queue_size)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.deployed_round: int = 0
        self.events: list[MitigationEvent] = []
        self.processed_count: int = 0

    def start(self) -> None:
        """Start background inference consumer thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="trustfed-infer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Drain remaining queued flows and stop the background thread cleanly."""
        if self._thread is None:
            return
        self._stop_event.set()
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        self._thread = None

    def update_model_weights(self, flat_params: torch.Tensor, *, round_idx: int) -> float:
        """Atomically deploy newly verified global model weights; return `deploy_ms`."""
        t0 = time.perf_counter()
        with self._model_lock:
            self.model.set_flat_params(flat_params.detach().to(device=self.device).clone())
            self.model.eval()
            self.deployed_round = int(round_idx)
        return float((time.perf_counter() - t0) * 1000.0)

    def submit_flow(self, job: FlowClassificationJob) -> None:
        """Enqueue a flow record without blocking the SDN OpenFlow packet/stats thread."""
        self._queue.put_nowait(job)

    def wait_until_empty(self, timeout: float = 10.0) -> bool:
        """Block caller (e.g., harness/test) until all queued flows have been classified."""
        deadline = time.perf_counter() + float(timeout)
        while not self._queue.empty() and time.perf_counter() < deadline:
            time.sleep(0.005)
        self._queue.join()
        return True

    def classify_single_sync(self, feature_vec: np.ndarray) -> tuple[int, float, float]:
        """Run single-flow forward pass and return `(pred_label, prob_attack, infer_ms)`."""
        t0 = time.perf_counter()
        arr = np.asarray(feature_vec, dtype=np.float32).reshape(1, -1)
        x_t = torch.from_numpy(arr).to(self.device)
        with self._model_lock, torch.no_grad():
            logits = self.model(x_t) / self.temperature
            probs = torch.softmax(logits, dim=-1)
            prob_atk = float(probs[0, 1].item())
        pred = 1 if prob_atk >= self.attack_threshold else 0
        return pred, prob_atk, float((time.perf_counter() - t0) * 1000.0)

    def _process_job(self, job: FlowClassificationJob) -> None:
        pred, prob_atk, infer_ms = self.classify_single_sync(job.feature_vector)
        action = "allow"
        mitigation_ms = 0.0

        tier: str | None = None
        if pred == 1:
            tier = "drop"
        elif self.rate_limit_threshold is not None and prob_atk >= self.rate_limit_threshold:
            tier = "rate_limit"

        if tier is not None:
            try:
                _, install_ms, newly_installed = self.policy_manager.enforce_drop_rule(
                    tenant_id=job.tenant_id,
                    ipv4_src=job.src_ip,
                    prob_attack=prob_atk,
                    bridge=job.bridge,
                    eth_src=job.eth_src,
                    in_port=job.in_port,
                    action_tier=tier,
                )
                suffix = "installed" if newly_installed else "cached"
                action = f"{tier}_{suffix}"
                ref_ts = (
                    job.attack_start_ts if job.attack_start_ts is not None else job.submitted_ts
                )
                mitigation_ms = max(install_ms, (time.perf_counter() - ref_ts) * 1000.0)
            except SafetyGuardError as exc:
                action = f"safety_blocked:{exc}"

        self.events.append(
            MitigationEvent(
                flow_id=job.flow_id,
                tenant_id=job.tenant_id,
                ipv4_src=job.src_ip,
                ground_truth_label=job.ground_truth_label,
                predicted_label=pred,
                prob_attack=float(prob_atk),
                inference_latency_ms=float(infer_ms),
                mitigation_latency_ms=float(mitigation_ms),
                action=action,
                timestamp=time.time(),
            )
        )
        self.processed_count += 1

    def _run_loop(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
            try:
                if item is None:
                    break
                self._process_job(item)
            finally:
                self._queue.task_done()

    def summarize_mitigation(self) -> dict[str, Any]:
        """Compute quantitative detection, mitigation latency, and false-block metrics."""
        if not self.events:
            return {
                "total_flows": 0,
                "true_positive_blocks": 0,
                "false_positive_blocks": 0,
                "false_block_rate": 0.0,
                "mean_inference_ms": 0.0,
                "p95_inference_ms": 0.0,
                "mean_mitigation_ms": 0.0,
            }
        infer_lat = [e.inference_latency_ms for e in self.events]
        mit_lat = [e.mitigation_latency_ms for e in self.events if e.predicted_label == 1]

        tp_atk = sum(1 for e in self.events if e.ground_truth_label == 1 and e.predicted_label == 1)
        total_atk = sum(1 for e in self.events if e.ground_truth_label == 1)
        fp_ben = sum(1 for e in self.events if e.ground_truth_label == 0 and e.predicted_label == 1)
        total_ben = sum(1 for e in self.events if e.ground_truth_label == 0)

        return {
            "total_flows": len(self.events),
            "total_attack_flows": total_atk,
            "total_benign_flows": total_ben,
            "true_positive_blocks": tp_atk,
            "attack_block_rate": float(tp_atk / max(1, total_atk)) if total_atk else 0.0,
            "false_positive_blocks": fp_ben,
            "false_block_rate": float(fp_ben / max(1, total_ben)) if total_ben else 0.0,
            "mean_inference_ms": float(np.mean(infer_lat)),
            "p95_inference_ms": float(np.percentile(infer_lat, 95)),
            "mean_mitigation_ms": float(np.mean(mit_lat)) if mit_lat else 0.0,
            "active_rules_count": len(self.policy_manager.active_rules),
        }


if TenantController13 is not None and set_ev_cls is not None and ofp_event is not None:

    class ModelDeployController13(TenantController13):  # type: ignore[valid-type,misc]
        """OS-Ken OpenFlow 1.3 controller wiring off-loop GRU weights & drop-rule policy."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.deploy_checkpoint_path = os.environ.get("TRUSTFED_DEPLOY_WEIGHTS", "")
            self.model_round_loaded = -1
            self.policy_manager = MitigationPolicyManager(
                blocklist_path=self.blocklist_path or None,
                priority=300,
                idle_timeout=60,
                hard_timeout=120,
            )

        @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)  # type: ignore[misc]
        def switch_features_handler(self, ev: Any) -> None:
            super().switch_features_handler(ev)
            self.policy_manager.attach_datapath(ev.msg.datapath)

else:

    class ModelDeployController13:  # type: ignore[no-redef]
        """Placeholder when `os_ken` is not installed (Windows analysis environment)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)
            raise RuntimeError("ModelDeployController13 requires Linux `os_ken` runtime.")
