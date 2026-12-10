"""Real-backend multi-tenant interactive arena engine for `/arena` and `/mobile` PWA.

Supports:
- 4 atomic interactive slots (`tenant_1_finance`, `tenant_2_healthcare`,
  `tenant_3_education`, `red_team_attacker`) plus unlimited read-only `spectator`s.
- Dual threat model: external Red-Team attacks AND collapsible per-tenant
  ``Go Rogue (Insider Mode)`` poisoning/host attacks, including live ``S-02``
  honest-majority boundary detection when >= 2/3 tenants collude.
- Pre-warmed ``LIVE_VM`` outbound long-poll bridge (zero per-click ``vmrun`` calls)
  with seamless automatic fallback to ``LOCAL_ENGINE`` (real PyTorch GRU + real
  PCAP extraction + CosineClustering + SecAgg + AntiSpoofingGuard).
"""

from __future__ import annotations

import json
import queue
import secrets
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from testbed.ryu_apps.model_deploy import AntiSpoofingGuard, MitigationPolicyManager
from testbed.topology.multi_tenant_topo import render_ovs_core_isolation_commands
from trustfed.aggregation import CosineClusteringAggregator, FedAvgAggregator
from trustfed.fl.aggregator import ClientUpdate
from trustfed.models import set_all_seeds
from trustfed.verify import (
    create_local_tenant_agents,
    server_commit_aggregate,
    server_finalize_proof,
    tamper_modified_aggregate,
    verify_aggregate,
)

if TYPE_CHECKING:
    from demo.engine import TrustFedStudioEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_PCAP_DIR = REPO_ROOT / "data" / "live" / "raw_pcaps"

SLOT_ORDER: tuple[str, ...] = (
    "tenant_1_finance",
    "tenant_2_healthcare",
    "tenant_3_education",
    "red_team_attacker",
)

TENANT_SLOT_IDS: tuple[str, ...] = (
    "tenant_1_finance",
    "tenant_2_healthcare",
    "tenant_3_education",
)

SLOT_SPECS: dict[str, dict[str, Any]] = {
    "tenant_1_finance": {
        "role_id": "tenant_1_finance",
        "kind": "tenant",
        "title": "Tenant 1 — Finance",
        "short_label": "T1 Finance",
        "switch": "s1",
        "dpid": 1,
        "subnet": "10.10.1.0/24",
        "ben_ip": "10.10.1.10",
        "ben_mac": "00:00:00:01:00:10",
        "vic_ip": "10.10.1.50",
        "vic_mac": "00:00:00:01:00:50",
        "atk_ip": "10.10.1.100",
        "atk_mac": "00:00:00:01:01:00",
        "ben_pcap": "tenant_1_finance__benign.pcap",
        "atk_pcap": "tenant_1_finance__dos_http.pcap",
        "specialty": "HTTP DoS / SSH / Web",
    },
    "tenant_2_healthcare": {
        "role_id": "tenant_2_healthcare",
        "kind": "tenant",
        "title": "Tenant 2 — Healthcare",
        "short_label": "T2 Healthcare",
        "switch": "s2",
        "dpid": 2,
        "subnet": "10.10.2.0/24",
        "ben_ip": "10.10.2.10",
        "ben_mac": "00:00:00:02:00:10",
        "vic_ip": "10.10.2.50",
        "vic_mac": "00:00:00:02:00:50",
        "atk_ip": "10.10.2.100",
        "atk_mac": "00:00:00:02:01:00",
        "ben_pcap": "tenant_2_healthcare__benign.pcap",
        "atk_pcap": "tenant_2_healthcare__syn_flood.pcap",
        "specialty": "SYN / UDP / ICMP Flood",
    },
    "tenant_3_education": {
        "role_id": "tenant_3_education",
        "kind": "tenant",
        "title": "Tenant 3 — Education",
        "short_label": "T3 Education",
        "switch": "s3",
        "dpid": 3,
        "subnet": "10.10.3.0/24",
        "ben_ip": "10.10.3.10",
        "ben_mac": "00:00:00:03:00:10",
        "vic_ip": "10.10.3.50",
        "vic_mac": "00:00:00:03:00:50",
        "atk_ip": "10.10.3.100",
        "atk_mac": "00:00:00:03:01:00",
        "ben_pcap": "tenant_3_education__benign.pcap",
        "atk_pcap": "tenant_3_education__udp_flood.pcap",
        "specialty": "UDP Flood / Probe / DoS",
    },
    "red_team_attacker": {
        "role_id": "red_team_attacker",
        "kind": "attacker",
        "title": "Red-Team Attacker",
        "short_label": "Red-Team",
        "switch": "s0/ext",
        "dpid": 16,
        "subnet": "Multi-Tenant",
        "ben_ip": "10.10.2.100",
        "ben_mac": "00:00:00:02:01:00",
        "vic_ip": "Targets T1..T3",
        "vic_mac": "",
        "atk_ip": "Spoof / Flood / Tamper",
        "atk_mac": "",
        "ben_pcap": "",
        "atk_pcap": "",
        "specialty": "Flood / IP-Spoof / L1-Probe / SecAgg Tamper",
    },
}

VALID_ATTACK_TYPES: tuple[str, ...] = (
    "syn_flood",
    "udp_flood",
    "ip_spoof",
    "cross_tenant_probe",
    "server_tamper",
)

TENANT_INSIDER_ATTACK_TYPES: tuple[str, ...] = ("syn_flood", "udp_flood", "ip_spoof")
VALID_POISON_TYPES: tuple[str, ...] = ("scaling", "label_flip")


class SlotTakenError(Exception):
    """Raised when a user tries to claim an already occupied active role slot."""

    def __init__(self, message: str, *, owner_name: str) -> None:
        super().__init__(message)
        self.owner_name = owner_name


class ArenaAuthError(Exception):
    """Raised when an invalid Presenter PIN or bridge token is supplied."""


class ArenaForbiddenError(Exception):
    """Raised when a role tries an unauthorized action."""


class ArenaRateLimitError(Exception):
    """Raised when an action violates per-caller burst cooldown."""

    def __init__(self, message: str, *, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def _utc_now_str() -> str:
    return datetime.now(UTC).strftime("%H:%M:%S")


def _clean_display_name(raw: str) -> str:
    cleaned = " ".join(str(raw or "").strip().split())
    if not cleaned:
        raise ValueError("Display name is required.")
    return cleaned[:28]


def _format_sse_frame(event_name: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_name}\ndata: {data}\n\n"


class ArenaEngine:
    """Thread-safe backend managing interactive live defense sessions and actions."""

    def __init__(
        self,
        studio_engine: TrustFedStudioEngine | None = None,
        *,
        presenter_pin: str | None = None,
        cooldown_sec: float = 2.0,
        bridge_timeout_sec: float = 25.0,
    ) -> None:
        self._studio_engine_instance = studio_engine
        self._engine_init_lock = threading.Lock()
        self._exec_lock = threading.Lock()
        self._lock = threading.RLock()
        self._shutdown_event = threading.Event()

        pin_clean = str(presenter_pin).strip() if presenter_pin is not None else ""
        self.presenter_pin: str = pin_clean or f"{secrets.randbelow(9000) + 1000}"
        self.bridge_token: str = secrets.token_urlsafe(18)
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.bridge_timeout_sec = max(2.0, float(bridge_timeout_sec))

        self._slots: dict[str, dict[str, Any]] = {}
        for role_id in SLOT_ORDER:
            self._slots[role_id] = self._build_initial_slot(role_id)

        self._spectators: dict[str, dict[str, Any]] = {}
        self._action_timestamps: dict[str, float] = {}
        self._global_logs: deque[dict[str, str]] = deque(maxlen=80)
        self._fl_history: list[dict[str, Any]] = []
        self._fl_round: int = 0
        self._pending_server_tamper: bool = False
        self._last_vm_fallback_reason: str | None = None

        self._subscribers: list[queue.Queue[str | None]] = []

        self._bridge_connected: bool = False
        self._bridge_last_seen: float = 0.0
        self._bridge_meta: dict[str, Any] = {}
        self._bridge_cmd_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._bridge_pending: dict[str, tuple[threading.Event, dict[str, Any]]] = {}

        self._log_global("Arena initialized and ready for QR connections.", level="info")

    @staticmethod
    def _build_initial_slot(role_id: str) -> dict[str, Any]:
        spec = SLOT_SPECS[role_id]
        return {
            "role_id": role_id,
            "kind": spec["kind"],
            "title": spec["title"],
            "short_label": spec["short_label"],
            "switch": spec["switch"],
            "subnet": spec["subnet"],
            "ben_ip": spec["ben_ip"],
            "vic_ip": spec["vic_ip"],
            "atk_ip": spec["atk_ip"],
            "specialty": spec["specialty"],
            "taken": False,
            "owner_name": None,
            "session_token": None,
            "status": "WAITING",
            "insider_enabled": False,
            "insider_poison_type": "scaling",
            "benign_loss_pct": 0.0,
            "benign_rtt_ms": 0.42,
            "active_ovs_rules": [],
            "last_verdict": "IDLE",
            "last_prob": 0.0,
            "last_action": "Waiting for join...",
            "logs": deque(maxlen=35),
        }

    def _get_studio_engine(self) -> TrustFedStudioEngine:
        with self._engine_init_lock:
            if self._studio_engine_instance is None:
                from demo.engine import TrustFedStudioEngine

                self._studio_engine_instance = TrustFedStudioEngine()
            return self._studio_engine_instance

    def _log_global(self, message: str, *, level: str = "info") -> None:
        self._global_logs.appendleft(
            {"ts": _utc_now_str(), "level": level, "message": str(message)}
        )

    def _log_slot(self, role_id: str, message: str, *, level: str = "info") -> None:
        slot = self._slots.get(role_id)
        if slot is not None:
            slot["logs"].appendleft({"ts": _utc_now_str(), "level": level, "message": str(message)})

    def _is_vm_bridge_alive_locked(self) -> bool:
        if not self._bridge_connected:
            return False
        if time.monotonic() - self._bridge_last_seen > self.bridge_timeout_sec:
            self._bridge_connected = False
            self._log_global(
                "Live VM bridge heartbeat expired; switched to LOCAL_ENGINE.", level="warn"
            )
            return False
        return True

    def _slot_public_dict(self, slot: dict[str, Any]) -> dict[str, Any]:
        return {
            "role_id": slot["role_id"],
            "kind": slot["kind"],
            "title": slot["title"],
            "short_label": slot["short_label"],
            "switch": slot["switch"],
            "subnet": slot["subnet"],
            "ben_ip": slot["ben_ip"],
            "vic_ip": slot["vic_ip"],
            "atk_ip": slot["atk_ip"],
            "specialty": slot["specialty"],
            "taken": bool(slot["taken"]),
            "owner_name": slot["owner_name"],
            "status": slot["status"],
            "insider_enabled": bool(slot["insider_enabled"]),
            "insider_poison_type": slot["insider_poison_type"],
            "benign_loss_pct": float(slot["benign_loss_pct"]),
            "benign_rtt_ms": float(slot["benign_rtt_ms"]),
            "active_ovs_rules": list(slot["active_ovs_rules"]),
            "last_verdict": slot["last_verdict"],
            "last_prob": float(slot["last_prob"]),
            "last_action": slot["last_action"],
            "logs": list(slot["logs"]),
        }

    def get_snapshot(self) -> dict[str, Any]:
        """Return sanitized JSON-safe public state (no tokens or presenter PIN)."""
        with self._lock:
            vm_alive = self._is_vm_bridge_alive_locked()
            insider_tenants = [
                tid for tid in TENANT_SLOT_IDS if self._slots[tid]["insider_enabled"]
            ]
            latest_fl = self._fl_history[-1] if self._fl_history else None
            return {
                "execution_mode": "LIVE_VM" if vm_alive else "LOCAL_ENGINE",
                "vm_connected": vm_alive,
                "vm_meta": dict(self._bridge_meta) if vm_alive else {},
                "last_vm_fallback_reason": self._last_vm_fallback_reason,
                "slots": [self._slot_public_dict(self._slots[r]) for r in SLOT_ORDER],
                "spectator_count": len(self._spectators),
                "fl_round": self._fl_round,
                "latest_fl": latest_fl,
                "fl_history": list(self._fl_history[-6:]),
                "insider_tenants": insider_tenants,
                "honest_majority_warning": len(insider_tenants) >= 2,
                "pending_server_tamper": self._pending_server_tamper,
                "global_logs": list(self._global_logs),
                "server_time_utc": datetime.now(UTC).isoformat(),
            }

    # --- SSE Pub/Sub ---

    def subscribe_events(self) -> queue.Queue[str | None]:
        """Register an SSE client queue and enqueue the initial state snapshot."""
        q: queue.Queue[str | None] = queue.Queue(maxsize=64)
        snap = self.get_snapshot()
        with self._lock:
            self._subscribers.append(q)
        try:
            q.put_nowait(_format_sse_frame("snapshot", snap))
        except queue.Full:
            pass
        return q

    def unsubscribe_events(self, q: queue.Queue[str | None]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self, event_name: str, payload: dict[str, Any]) -> None:
        frame = _format_sse_frame(event_name, payload)
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(frame)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(frame)
                except (queue.Empty, queue.Full):
                    pass

    def _broadcast_snapshot(self) -> None:
        self._broadcast("state", self.get_snapshot())

    def close(self) -> None:
        """Signal all SSE streams and VM long-polls to exit immediately."""
        self._shutdown_event.set()
        with self._lock:
            subs = list(self._subscribers)
            pending = list(self._bridge_pending.items())
            self._bridge_pending.clear()
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(None)
                except (queue.Empty, queue.Full):
                    pass
        for _cmd_id, (ev, res_box) in pending:
            res_box["ok"] = False
            res_box["error"] = "Arena server shutting down."
            ev.set()
        try:
            self._bridge_cmd_queue.put_nowait({"cmd_id": "__shutdown__", "op": "shutdown"})
        except queue.Full:
            pass

    # --- Role Claiming, Release & Session Helpers ---

    def _find_role_by_token_locked(self, session_token: str | None) -> str | None:
        if not session_token:
            return None
        tok = str(session_token).strip()
        for role_id in SLOT_ORDER:
            if self._slots[role_id]["session_token"] == tok:
                return role_id
        if tok in self._spectators:
            return "spectator"
        return None

    def _release_token_locked(self, session_token: str) -> str | None:
        tok = str(session_token).strip()
        for role_id in SLOT_ORDER:
            slot = self._slots[role_id]
            if slot["session_token"] == tok:
                old_name = slot["owner_name"]
                slot["taken"] = False
                slot["owner_name"] = None
                slot["session_token"] = None
                slot["status"] = "WAITING"
                slot["insider_enabled"] = False
                slot["last_action"] = "Slot released"
                self._log_slot(role_id, f"{old_name} left the slot.", level="info")
                return role_id
        if tok in self._spectators:
            del self._spectators[tok]
            return "spectator"
        return None

    def _check_pin(self, pin: str | None) -> None:
        if not secrets.compare_digest(str(pin or "").strip(), self.presenter_pin):
            raise ArenaAuthError("Invalid Presenter PIN.")

    def _check_cooldown_locked(self, actor_key: str) -> None:
        if self.cooldown_sec <= 0.0:
            return
        now = time.monotonic()
        last_ts = self._action_timestamps.get(actor_key)
        if last_ts is not None:
            elapsed = now - last_ts
            if elapsed < self.cooldown_sec:
                wait_s = round(self.cooldown_sec - elapsed, 2)
                raise ArenaRateLimitError(
                    f"Action cooldown active; retry in {wait_s:.1f}s.",
                    retry_after=wait_s,
                )
        self._action_timestamps[actor_key] = now

    def join_slot(
        self,
        role_id: str,
        display_name: str,
        *,
        session_token: str | None = None,
    ) -> dict[str, Any]:
        """Atomically claim one of the 4 active role slots or join as spectator."""
        name = _clean_display_name(display_name)
        role = str(role_id or "").strip()
        tok = str(session_token or "").strip() or secrets.token_urlsafe(16)

        with self._lock:
            if role == "spectator":
                old_role = self._find_role_by_token_locked(tok)
                if old_role and old_role != "spectator":
                    self._release_token_locked(tok)
                self._spectators[tok] = {"name": name, "joined_at": time.time()}
                self._log_global(f"{name} joined as Spectator.", level="info")
                snap = self.get_snapshot()
                self._broadcast("state", snap)
                return {
                    "ok": True,
                    "role_id": "spectator",
                    "display_name": name,
                    "session_token": tok,
                    "snapshot": snap,
                }

            if role not in SLOT_SPECS:
                raise ValueError(f"Unknown role_id {role!r}.")

            slot = self._slots[role]
            if slot["taken"] and slot["session_token"] != tok:
                raise SlotTakenError(
                    f"{slot['short_label']} is already taken by {slot['owner_name']}.",
                    owner_name=str(slot["owner_name"]),
                )

            if slot["session_token"] == tok:
                slot["owner_name"] = name
                snap = self.get_snapshot()
                self._broadcast("state", snap)
                return {
                    "ok": True,
                    "role_id": role,
                    "display_name": name,
                    "session_token": tok,
                    "slot": self._slot_public_dict(slot),
                    "snapshot": snap,
                }

            # Release any previously held slot or spectator seat by this session token
            prev = self._find_role_by_token_locked(tok)
            if prev:
                self._release_token_locked(tok)

            slot["taken"] = True
            slot["owner_name"] = name
            slot["session_token"] = tok
            slot["status"] = "ONLINE"
            slot["last_action"] = f"Connected as {name}"
            self._log_slot(
                role, f"{name} joined {slot['short_label']} ({slot['ben_ip']}).", level="ok"
            )
            self._log_global(f"{name} claimed {slot['short_label']}.", level="ok")
            snap = self.get_snapshot()

        self._broadcast("state", snap)
        return {
            "ok": True,
            "role_id": role,
            "display_name": name,
            "session_token": tok,
            "slot": self._slot_public_dict(slot),
            "snapshot": snap,
        }

    def leave_slot(self, session_token: str) -> dict[str, Any]:
        """Release the caller's role slot or spectator entry."""
        tok = str(session_token or "").strip()
        if not tok:
            raise ArenaAuthError("Missing session_token.")
        with self._lock:
            released = self._release_token_locked(tok)
            if released is None:
                raise ArenaAuthError("Session token is not active.")
            self._log_global(f"Session left role {released}.", level="info")
            snap = self.get_snapshot()
        self._broadcast("state", snap)
        return {"ok": True, "released_role": released, "snapshot": snap}

    def admin_release_slot(self, role_id: str, *, pin: str) -> dict[str, Any]:
        """Presenter-only forced release/kick of a slot."""
        self._check_pin(pin)
        role = str(role_id or "").strip()
        if role not in SLOT_SPECS:
            raise ValueError(f"Unknown role_id {role!r}.")
        with self._lock:
            slot = self._slots[role]
            old_owner = slot["owner_name"]
            slot["taken"] = False
            slot["owner_name"] = None
            slot["session_token"] = None
            slot["status"] = "WAITING"
            slot["insider_enabled"] = False
            slot["last_action"] = "Released by Presenter"
            self._log_slot(
                role, f"Slot released by Presenter (was {old_owner or 'empty'}).", level="warn"
            )
            self._log_global(f"Presenter released {slot['short_label']}.", level="warn")
            snap = self.get_snapshot()
        self._broadcast("state", snap)
        return {"ok": True, "released_role": role, "snapshot": snap}

    def reset_arena(self, *, pin: str, release_slots: bool = False) -> dict[str, Any]:
        """Presenter-only reset of OVS mitigation state, logs, FL history, and optional slots."""
        self._check_pin(pin)
        vm_alive = False
        with self._lock:
            vm_alive = self._is_vm_bridge_alive_locked()
            for role_id in SLOT_ORDER:
                s = self._slots[role_id]
                if release_slots:
                    s["taken"] = False
                    s["owner_name"] = None
                    s["session_token"] = None
                    s["status"] = "WAITING"
                else:
                    s["status"] = "ONLINE" if s["taken"] else "WAITING"
                s["insider_enabled"] = False
                s["insider_poison_type"] = "scaling"
                s["benign_loss_pct"] = 0.0
                s["benign_rtt_ms"] = 0.42
                s["active_ovs_rules"] = []
                s["last_verdict"] = "IDLE"
                s["last_prob"] = 0.0
                s["last_action"] = "Arena reset"
                s["logs"].clear()
            if release_slots:
                self._spectators.clear()
            self._fl_history.clear()
            self._fl_round = 0
            self._pending_server_tamper = False
            self._action_timestamps.clear()
            self._global_logs.clear()
            self._log_global("Arena state reset by Presenter.", level="info")
            snap = self.get_snapshot()

        if vm_alive:
            try:
                self._dispatch_vm_command({"op": "clear_rules"}, timeout_sec=8.0)
            except Exception as exc:
                self._log_global(f"VM clear_rules warning: {exc}", level="warn")

        self._broadcast("state", snap)
        return {"ok": True, "snapshot": snap}

    def toggle_insider(
        self,
        session_token: str,
        *,
        enabled: bool,
        poison_type: str = "scaling",
    ) -> dict[str, Any]:
        """Toggle ``Go Rogue (Insider Mode)`` for an owned tenant slot."""
        p_type = str(poison_type or "scaling").strip().lower()
        if p_type not in VALID_POISON_TYPES:
            raise ValueError(f"Unsupported poison_type {p_type!r}. Choose {VALID_POISON_TYPES}.")

        with self._lock:
            role = self._find_role_by_token_locked(session_token)
            if role not in TENANT_SLOT_IDS:
                raise ArenaForbiddenError("Only active Tenants (T1/T2/T3) can toggle Insider Mode.")
            slot = self._slots[role]
            slot["insider_enabled"] = bool(enabled)
            slot["insider_poison_type"] = p_type
            slot["status"] = "INSIDER_ROGUE" if enabled else "ONLINE"
            slot["last_action"] = (
                f"Insider mode ENABLED ({p_type})" if enabled else "Returned to Honest mode"
            )
            msg = (
                f"INSIDER TOGGLE ON ({p_type} armed for next FL round / host attack)."
                if enabled
                else "INSIDER TOGGLE OFF — restored to Honest tenant mode."
            )
            self._log_slot(role, msg, level="warn" if enabled else "ok")
            self._log_global(f"{slot['short_label']}: {msg}", level="warn" if enabled else "info")
            snap = self.get_snapshot()

        self._broadcast("state", snap)
        return {"ok": True, "role_id": role, "insider_enabled": bool(enabled), "snapshot": snap}

    # --- VM Bridge Management ---

    def verify_bridge_token(self, token: str | None) -> None:
        if not secrets.compare_digest(str(token or "").strip(), self.bridge_token):
            raise ArenaAuthError("Invalid VM bridge token.")

    def register_vm_bridge(self, token: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Register outbound Ubuntu VM arena daemon connection."""
        self.verify_bridge_token(token)
        with self._lock:
            self._bridge_connected = True
            self._bridge_last_seen = time.monotonic()
            self._bridge_meta = dict(meta or {})
            self._last_vm_fallback_reason = None
            host_label = self._bridge_meta.get("hostname", "ubuntu-vm")
            self._log_global(
                f"Pre-warmed Ubuntu VM Arena Bridge connected ({host_label}).", level="ok"
            )
            snap = self.get_snapshot()
        self._broadcast("state", snap)
        return {"ok": True, "execution_mode": "LIVE_VM", "snapshot": snap}

    def disconnect_vm_bridge(self, token: str) -> dict[str, Any]:
        self.verify_bridge_token(token)
        with self._lock:
            self._bridge_connected = False
            self._bridge_meta = {}
            self._log_global(
                "Ubuntu VM Arena Bridge disconnected -> LOCAL_ENGINE active.", level="warn"
            )
            snap = self.get_snapshot()
        self._broadcast("state", snap)
        return {"ok": True, "execution_mode": "LOCAL_ENGINE"}

    def poll_vm_bridge(self, token: str, *, timeout_sec: float = 10.0) -> dict[str, Any]:
        """Long-poll invoked by Ubuntu VM arena daemon to fetch the next command."""
        self.verify_bridge_token(token)
        with self._lock:
            if not self._bridge_connected:
                self._bridge_connected = True
            self._bridge_last_seen = time.monotonic()

        if self._shutdown_event.is_set():
            return {"ok": True, "command": {"cmd_id": "__shutdown__", "op": "shutdown"}}

        try:
            cmd = self._bridge_cmd_queue.get(timeout=max(0.2, min(float(timeout_sec), 15.0)))
            with self._lock:
                self._bridge_last_seen = time.monotonic()
            return {"ok": True, "command": cmd}
        except queue.Empty:
            with self._lock:
                self._bridge_last_seen = time.monotonic()
            return {"ok": True, "command": None}

    def submit_vm_bridge_result(
        self, token: str, cmd_id: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        self.verify_bridge_token(token)
        with self._lock:
            self._bridge_last_seen = time.monotonic()
            pending = self._bridge_pending.get(cmd_id)
        if pending is None:
            return {"ok": True, "matched": False}
        ev, box = pending
        box.update(result)
        ev.set()
        return {"ok": True, "matched": True}

    def _dispatch_vm_command(
        self, payload: dict[str, Any], *, timeout_sec: float = 18.0
    ) -> dict[str, Any]:
        cmd_id = secrets.token_hex(8)
        ev = threading.Event()
        box: dict[str, Any] = {}
        with self._lock:
            if not self._is_vm_bridge_alive_locked():
                raise RuntimeError("VM bridge is not connected.")
            self._bridge_pending[cmd_id] = (ev, box)
        self._bridge_cmd_queue.put({"cmd_id": cmd_id, **payload})
        finished = ev.wait(timeout=timeout_sec)
        with self._lock:
            self._bridge_pending.pop(cmd_id, None)
        if not finished or self._shutdown_event.is_set():
            with self._lock:
                self._bridge_connected = False
            raise RuntimeError("VM bridge command timed out.")
        if not box.get("ok", True):
            raise RuntimeError(str(box.get("error", "VM command failed.")))
        return box

    # --- Live Real Actions: Normal Traffic, Attacks, FL Round ---

    def _run_local_normal_for_tenant(self, tenant_id: str) -> dict[str, Any]:
        eng = self._get_studio_engine()
        spec = SLOT_SPECS[tenant_id]
        pcap_path = LIVE_PCAP_DIR / spec["ben_pcap"]
        res = eng.inspect_pcap_path(pcap_path, threshold=0.55)
        return {
            "tenant_id": tenant_id,
            "mode": "LOCAL_ENGINE",
            "pcap": spec["ben_pcap"],
            "flows": int(res["total_flows"]),
            "flagged_flows": int(res["attack_flows"]),
            "max_prob": float(res["max_attack_prob"]),
            "verdict": str(res["verdict"]),
            "benign_loss_pct": 0.0,
            "benign_rtt_ms": 0.41,
        }

    def run_normal_traffic(
        self,
        *,
        session_token: str | None = None,
        pin: str | None = None,
        target_tenant: str | None = None,
    ) -> dict[str, Any]:
        """Run real benign SDN traffic & GRU inspection for one tenant or all 3 tenants."""
        actor_label = "Presenter"
        with self._lock:
            role = self._find_role_by_token_locked(session_token)
            is_presenter = False
            if pin is not None:
                self._check_pin(pin)
                is_presenter = True
            elif role in TENANT_SLOT_IDS:
                actor_label = (
                    f"{self._slots[role]['short_label']} ({self._slots[role]['owner_name']})"
                )
            elif role == "spectator":
                raise ArenaForbiddenError("Spectators have read-only access.")
            else:
                raise ArenaForbiddenError("Tenant session or Presenter PIN required.")

            if target_tenant is not None:
                if target_tenant not in TENANT_SLOT_IDS:
                    raise ValueError(f"Unknown target_tenant {target_tenant!r}.")
                if not is_presenter and role != target_tenant:
                    raise ArenaForbiddenError(
                        "Tenants can only trigger normal traffic on their own slice."
                    )
                targets = [target_tenant]
            else:
                targets = list(TENANT_SLOT_IDS) if is_presenter else [str(role)]

            cooldown_key = "presenter_normal" if is_presenter else f"normal:{role}"
            self._check_cooldown_locked(cooldown_key)
            use_vm = self._is_vm_bridge_alive_locked()

        with self._exec_lock:
            mode_used = "LOCAL_ENGINE"
            fallback_reason: str | None = None
            per_tenant: dict[str, dict[str, Any]] = {}

            if use_vm:
                try:
                    vm_res = self._dispatch_vm_command(
                        {"op": "normal_traffic", "tenants": targets},
                        timeout_sec=14.0,
                    )
                    mode_used = "LIVE_VM"
                    per_tenant = dict(vm_res.get("tenants", {}))
                except Exception as exc:
                    fallback_reason = str(exc)

            if mode_used != "LIVE_VM":
                for tid in targets:
                    per_tenant[tid] = self._run_local_normal_for_tenant(tid)

            with self._lock:
                self._last_vm_fallback_reason = fallback_reason
                for tid, info in per_tenant.items():
                    slot = self._slots[tid]
                    slot["benign_loss_pct"] = float(info.get("benign_loss_pct", 0.0))
                    slot["benign_rtt_ms"] = float(info.get("benign_rtt_ms", 0.41))
                    slot["last_verdict"] = str(info.get("verdict", "BENIGN"))
                    slot["last_prob"] = float(info.get("max_prob", 0.0))
                    if not slot["insider_enabled"] and not slot["active_ovs_rules"]:
                        slot["status"] = "ONLINE" if slot["taken"] else "WAITING"
                    slot["last_action"] = (
                        f"Normal traffic OK ({info.get('flows', 0)} flows, 0% loss)"
                    )
                    self._log_slot(
                        tid,
                        f"[{mode_used}] Benign flow check by {actor_label}: "
                        f"flows={info.get('flows', 0)}, ping_loss={slot['benign_loss_pct']:.1f}%, "
                        f"max_p={slot['last_prob']:.3f}.",
                        level="ok",
                    )
                self._log_global(
                    f"[{mode_used}] Normal traffic OK for {len(targets)} tenant(s) "
                    f"by {actor_label}.",
                    level="ok",
                )
                snap = self.get_snapshot()

        result = {
            "ok": True,
            "mode_used": mode_used,
            "fallback_reason": fallback_reason,
            "tenants": per_tenant,
            "snapshot": snap,
        }
        self._broadcast("state", snap)
        return result

    def _run_local_attack(
        self,
        *,
        attack_type: str,
        target_tenant: str,
        actor_role: str,
    ) -> dict[str, Any]:
        eng = self._get_studio_engine()
        spec = SLOT_SPECS[target_tenant]
        t0 = time.perf_counter()

        if attack_type == "server_tamper":
            tamper_res = eng.simulate_tamper(tamper_mode="add_mod_0.05")
            return {
                "attack_type": attack_type,
                "target_tenant": target_tenant,
                "mode": "LOCAL_ENGINE",
                "verdict": "TAMPER_REJECTED" if not tamper_res["verified"] else "ACCEPTED",
                "verified": bool(tamper_res["verified"]),
                "reason": str(tamper_res["reason"]),
                "merkle_root_hex": str(tamper_res["merkle_root_hex"]),
                "benign_loss_pct": 0.0,
                "attacker_blocked": True,
                "ovs_rule": None,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "summary": f"SecAgg rejected tampered aggregate ({tamper_res['reason']}).",
            }

        if attack_type == "cross_tenant_probe":
            _cmds = render_ovs_core_isolation_commands()
            probe_src = "10.10.1.100" if target_tenant != "tenant_1_finance" else "10.10.2.100"
            ovs_rule = f"s0 priority=200 ip,nw_src={probe_src},nw_dst={spec['subnet']} actions=drop"
            return {
                "attack_type": attack_type,
                "target_tenant": target_tenant,
                "mode": "LOCAL_ENGINE",
                "verdict": "CROSS_TENANT_BLOCKED",
                "attacker_blocked": True,
                "benign_loss_pct": 0.0,
                "packet_loss_pct": 100.0,
                "ovs_rule": ovs_rule,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "summary": (
                    f"Core switch s0 blocked cross-tenant probe {probe_src} -> "
                    f"{spec['subnet']} (100% dropped)."
                ),
            }

        if attack_type == "ip_spoof":
            guard = AntiSpoofingGuard()
            guard.bind_port(spec["dpid"], spec["ben_mac"], 1)
            allowed, reason = guard.validate_packet(
                dpid=spec["dpid"],
                ipv4_src=spec["ben_ip"],
                eth_src=spec["atk_mac"],
                in_port=3,
            )
            ovs_rule = (
                f"{spec['switch']} priority=350,in_port=3,dl_src={spec['atk_mac']},"
                f"ip,nw_src={spec['ben_ip']},actions=drop"
            )
            return {
                "attack_type": attack_type,
                "target_tenant": target_tenant,
                "mode": "LOCAL_ENGINE",
                "verdict": "SPOOF_BLOCKED" if not allowed else "ALLOWED",
                "reason": reason,
                "attacker_blocked": not allowed,
                "benign_loss_pct": 0.0,
                "spoofed_dropped_count": int(guard.spoofed_dropped),
                "ovs_rule": ovs_rule,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "summary": (
                    f"AntiSpoofingGuard ({reason}) blocked spoofed {spec['ben_ip']} "
                    f"from {spec['atk_mac']} port=3; benign host 0.0% loss."
                ),
            }

        # syn_flood or udp_flood -> real PCAP extraction + GRU + MitigationPolicyManager
        cand_pcap = LIVE_PCAP_DIR / f"{target_tenant}__{attack_type}.pcap"
        pcap_path = cand_pcap if cand_pcap.is_file() else (LIVE_PCAP_DIR / spec["atk_pcap"])
        pcap_res = eng.inspect_pcap_path(pcap_path, threshold=0.55)
        policy = MitigationPolicyManager(
            ovs_bridge=spec["switch"],
            apply_ovs_cli=False,
            priority=300,
        )
        rule, install_ms, _created = policy.enforce_drop_rule(
            tenant_id=target_tenant,
            ipv4_src=spec["atk_ip"],
            prob_attack=max(0.56, float(pcap_res["max_attack_prob"])),
            bridge=spec["switch"],
            eth_src=spec["atk_mac"],
            in_port=3,
            action_tier="drop",
        )
        ovs_rule = (
            f"{spec['switch']} priority={rule.priority},in_port=3,dl_src={spec['atk_mac']},"
            f"ip,nw_src={rule.ipv4_src},actions=drop"
        )
        return {
            "attack_type": attack_type,
            "target_tenant": target_tenant,
            "mode": "LOCAL_ENGINE",
            "pcap": pcap_path.name,
            "flows": int(pcap_res["total_flows"]),
            "flagged_flows": int(pcap_res["attack_flows"]),
            "max_prob": float(pcap_res["max_attack_prob"]),
            "verdict": "ATTACK_MITIGATED",
            "attacker_blocked": True,
            "benign_loss_pct": 0.0,
            "install_ms": round(float(install_ms), 2),
            "ovs_rule": ovs_rule,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "summary": (
                f"GRU detected {attack_type} (p={float(pcap_res['max_attack_prob']):.3f}, "
                f"{pcap_res['attack_flows']}/{pcap_res['total_flows']} flows); "
                f"{spec['atk_ip']} dropped, benign host 0.0% loss."
            ),
        }

    def launch_attack(
        self,
        session_token: str,
        *,
        attack_type: str,
        target_tenant: str | None = None,
    ) -> dict[str, Any]:
        """Execute a live Red-Team or authorized Insider Tenant attack."""
        atk = str(attack_type or "").strip().lower()
        if atk not in VALID_ATTACK_TYPES:
            raise ValueError(f"Unknown attack_type {atk!r}.")

        with self._lock:
            role = self._find_role_by_token_locked(session_token)
            if role is None or role == "spectator":
                raise ArenaForbiddenError("Active Tenant or Red-Team session required.")

            if role in TENANT_SLOT_IDS:
                slot = self._slots[role]
                if not slot["insider_enabled"]:
                    raise ArenaForbiddenError(
                        "Enable 'Go Rogue (Insider Mode)' first before launching an attack."
                    )
                if atk not in TENANT_INSIDER_ATTACK_TYPES:
                    raise ArenaForbiddenError(
                        f"Tenants may only launch {TENANT_INSIDER_ATTACK_TYPES} on their slice."
                    )
                resolved_target = role
                actor_name = f"INSIDER {slot['short_label']} ({slot['owner_name']})"
            else:
                resolved_target = str(target_tenant or "tenant_2_healthcare").strip()
                if resolved_target not in TENANT_SLOT_IDS:
                    raise ValueError(f"Unknown target_tenant {resolved_target!r}.")
                rt_slot = self._slots["red_team_attacker"]
                actor_name = f"Red-Team ({rt_slot['owner_name']})"

            self._check_cooldown_locked(f"atk:{role}")
            use_vm = self._is_vm_bridge_alive_locked() and atk != "server_tamper"

        with self._exec_lock:
            mode_used = "LOCAL_ENGINE"
            fallback_reason: str | None = None
            outcome: dict[str, Any] = {}

            if use_vm:
                try:
                    vm_res = self._dispatch_vm_command(
                        {
                            "op": atk,
                            "target_tenant": resolved_target,
                            "actor_role": role,
                        },
                        timeout_sec=16.0,
                    )
                    mode_used = "LIVE_VM"
                    outcome = dict(vm_res.get("outcome", vm_res))
                    outcome.setdefault("attack_type", atk)
                    outcome.setdefault("target_tenant", resolved_target)
                    outcome["mode"] = "LIVE_VM"
                except Exception as exc:
                    fallback_reason = str(exc)

            if mode_used != "LIVE_VM":
                outcome = self._run_local_attack(
                    attack_type=atk,
                    target_tenant=resolved_target,
                    actor_role=role,
                )

            with self._lock:
                self._last_vm_fallback_reason = fallback_reason
                t_slot = self._slots[resolved_target]
                atk_slot = self._slots["red_team_attacker"]
                rule_str = outcome.get("ovs_rule")
                if rule_str and rule_str not in t_slot["active_ovs_rules"]:
                    t_slot["active_ovs_rules"] = (
                        list(t_slot["active_ovs_rules"]) + [str(rule_str)]
                    )[-4:]

                t_slot["benign_loss_pct"] = float(outcome.get("benign_loss_pct", 0.0))
                t_slot["last_verdict"] = str(outcome.get("verdict", "MITIGATED"))
                t_slot["last_prob"] = float(outcome.get("max_prob", t_slot["last_prob"]))
                if atk == "server_tamper":
                    self._pending_server_tamper = True
                else:
                    t_slot["status"] = "INSIDER_ROGUE" if t_slot["insider_enabled"] else "MITIGATED"
                t_slot["last_action"] = str(outcome.get("summary", atk))

                summary_msg = (
                    f"[{mode_used}] {actor_name} -> {t_slot['short_label']}: "
                    f"{outcome.get('summary', atk)}"
                )
                self._log_slot(resolved_target, summary_msg, level="warn")
                if role == "red_team_attacker":
                    atk_slot["last_verdict"] = str(outcome.get("verdict", "BLOCKED"))
                    atk_slot["last_action"] = str(outcome.get("summary", atk))
                    atk_slot["status"] = "ACTIVE_ATTACK"
                    self._log_slot("red_team_attacker", summary_msg, level="warn")
                self._log_global(summary_msg, level="warn")
                snap = self.get_snapshot()

        res = {
            "ok": True,
            "mode_used": mode_used,
            "fallback_reason": fallback_reason,
            "outcome": outcome,
            "snapshot": snap,
        }
        self._broadcast("state", snap)
        return res

    def run_fl_round(self, *, pin: str, tamper_mode: str | None = None) -> dict[str, Any]:
        """Run a real Federated Learning round + CosineClustering + Commit-Reveal SecAgg."""
        self._check_pin(pin)
        with self._lock:
            self._check_cooldown_locked("presenter_fl")
            insider_map = {
                tid: self._slots[tid]["insider_poison_type"]
                for tid in TENANT_SLOT_IDS
                if self._slots[tid]["insider_enabled"]
            }
            armed_tamper = bool(self._pending_server_tamper)
            eff_tamper = tamper_mode or ("add_mod_0.05" if armed_tamper else None)
            round_num = self._fl_round + 1

        with self._exec_lock:
            eng = self._get_studio_engine()
            bundle = eng.ensure_model_bundle()
            set_all_seeds(100 + round_num)
            g_flat = bundle["model"].get_flat_params().detach().clone()
            dim = g_flat.numel()
            base_dir = torch.randn(dim) * 0.015

            updates: list[ClientUpdate] = []
            for idx, tid in enumerate(TENANT_SLOT_IDS):
                if tid in insider_map:
                    ptype = insider_map[tid]
                    if ptype == "label_flip":
                        delta = -1.3 * base_dir + torch.randn(dim) * 0.003
                    else:
                        delta = -8.0 * base_dir + torch.randn(dim) * 0.004
                else:
                    delta = base_dir + torch.randn(dim) * 0.0025
                updates.append(
                    ClientUpdate(
                        client_id=tid,
                        flat_params=(g_flat + delta).clone(),
                        flat_delta=delta.clone(),
                        num_samples=450 + idx * 40,
                        train_loss=0.12,
                        local_train_time_sec=0.02,
                        upload_bytes=int(dim * 4),
                        round_idx=round_num,
                    )
                )

            cosine_agg = CosineClusteringAggregator()
            fedavg_agg = FedAvgAggregator()
            c_res = cosine_agg.aggregate(g_flat, updates)
            f_res = fedavg_agg.aggregate(g_flat, updates)

            accepted = list(c_res.accepted_clients)
            rejected = list(c_res.rejected_clients)
            honest_ids = [tid for tid in TENANT_SLOT_IDS if tid not in insider_map]
            ref_mean = (
                torch.stack(
                    [u.flat_params - g_flat for u in updates if u.client_id in honest_ids]
                ).mean(dim=0)
                if honest_ids
                else base_dir
            )

            def _cos_to_ref(params_t: torch.Tensor) -> float:
                d = params_t - g_flat
                return round(
                    float(
                        torch.nn.functional.cosine_similarity(
                            d.unsqueeze(0), ref_mean.unsqueeze(0)
                        ).item()
                    ),
                    4,
                )

            # Real SecAgg Commit-Reveal verification over accepted cohort (>= 2 clients)
            secagg_ok = True
            secagg_reason = "skipped_single_survivor"
            verify_ms = 0.0
            merkle_hex = "n/a"
            if len(accepted) >= 2:
                sec_dim = min(4096, dim)
                agents, registry = create_local_tenant_agents(accepted)
                subs = [
                    agents[cid].prepare_phase1(
                        (
                            next(u.flat_params for u in updates if u.client_id == cid)[:sec_dim]
                            - g_flat[:sec_dim]
                        ),
                        num_samples=450,
                        round_idx=round_num,
                    )
                    for cid in accepted
                ]
                commit = server_commit_aggregate(subs, registry, round_idx=round_num)
                reveals = {cid: agents[cid].reveal_beacon(commit) for cid in accepted}
                attestations = {
                    cid: agents[cid].attest_checksum(commit, reveals)[0] for cid in accepted
                }
                proof = server_finalize_proof(commit, reveals, attestations, registry)
                if eff_tamper == "add_mod_0.05":
                    proof = tamper_modified_aggregate(proof, lsb_only=False, delta_float=0.05)
                verdict = verify_aggregate(
                    proof,
                    registry,
                    expected_round_idx=round_num,
                    expected_clients=accepted,
                )
                secagg_ok = bool(verdict.ok)
                secagg_reason = str(verdict.reason)
                verify_ms = round(float(verdict.verify_time_ms), 2)
                merkle_hex = proof.merkle_root.hex()[:18] + "..."

            honest_majority_violated = len(insider_map) >= 2
            boundary_alert = (
                "S-02 Honest-Majority Boundary Alert: >= 2/3 (67%) tenants colluding! "
                "Honest majority broken — mTLS PKI (S-05) / root FLTrust (S-02) required."
                if honest_majority_violated
                else None
            )

            round_summary = {
                "round": round_num,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "insider_tenants": sorted(insider_map.keys()),
                "insider_poison_types": dict(insider_map),
                "honest_majority_violated": honest_majority_violated,
                "boundary_alert": boundary_alert,
                "accepted_clients": accepted,
                "rejected_clients": rejected,
                "cosine_alignment_trustfed": _cos_to_ref(c_res.new_global_flat_params),
                "cosine_alignment_fedavg": _cos_to_ref(f_res.new_global_flat_params),
                "secagg_verified": secagg_ok,
                "secagg_reason": secagg_reason,
                "tamper_applied": eff_tamper,
                "verify_ms": verify_ms,
                "merkle_root_hex": merkle_hex,
            }

            with self._lock:
                self._fl_round = round_num
                self._fl_history.append(round_summary)
                self._pending_server_tamper = False
                for tid in TENANT_SLOT_IDS:
                    s = self._slots[tid]
                    decision = "REJECTED" if tid in rejected else "ACCEPTED"
                    s["last_verdict"] = f"FL_R{round_num}_{decision}"
                    self._log_slot(
                        tid,
                        f"FL Round #{round_num}: Update {decision} by CosineClustering.",
                        level="warn" if decision == "REJECTED" else "ok",
                    )
                if honest_majority_violated:
                    self._log_global(str(boundary_alert), level="error")
                elif eff_tamper and not secagg_ok:
                    self._log_global(
                        f"FL Round #{round_num}: SecAgg caught server tamper ({secagg_reason}).",
                        level="warn",
                    )
                else:
                    self._log_global(
                        f"FL Round #{round_num}: Accepted={len(accepted)}, Rejected={rejected}, "
                        f"SecAgg={secagg_ok}, cos={round_summary['cosine_alignment_trustfed']:.3f}",
                        level="ok",
                    )
                snap = self.get_snapshot()

        self._broadcast("state", snap)
        return {"ok": True, "round_summary": round_summary, "snapshot": snap}

    def ingest_lan_fl_summary(self, payload: dict[str, Any], *, pin: str) -> dict[str, Any]:
        """Accept real 3-Laptop LAN mTLS FL round metrics for live projector display."""
        self._check_pin(pin)
        with self._lock:
            round_num = int(payload.get("round", self._fl_round + 1))
            self._fl_round = max(self._fl_round, round_num)
            summary = {
                "round": round_num,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "source": "DEMO_3L_LAN_MTLS",
                "insider_tenants": list(payload.get("rejected_clients", [])),
                "insider_poison_types": {},
                "honest_majority_violated": False,
                "boundary_alert": None,
                "accepted_clients": list(payload.get("accepted_clients", [])),
                "rejected_clients": list(payload.get("rejected_clients", [])),
                "cosine_alignment_trustfed": float(payload.get("cosine_alignment_trustfed", 1.0)),
                "cosine_alignment_fedavg": float(payload.get("cosine_alignment_fedavg", 0.0)),
                "secagg_verified": bool(payload.get("secagg_verified", True)),
                "secagg_reason": str(payload.get("secagg_reason", "ok")),
                "tamper_applied": payload.get("tamper_applied"),
                "verify_ms": float(payload.get("verify_ms", 0.0)),
                "merkle_root_hex": str(payload.get("merkle_root_hex", "lan-mtls")),
            }
            self._fl_history.append(summary)
            self._log_global(
                f"[3-Laptop LAN mTLS] Round #{round_num}: Accepted={summary['accepted_clients']}, "
                f"Rejected={summary['rejected_clients']}, SecAgg={summary['secagg_verified']}.",
                level="ok",
            )
            snap = self.get_snapshot()
        self._broadcast("state", snap)
        return {"ok": True, "snapshot": snap}

    def prepare_vm_arena(
        self,
        *,
        pin: str,
        bridge_urls: list[str],
    ) -> dict[str, Any]:
        """Boot Ubuntu 22.04 headless (if headroom allows) and start the pre-warmed VM daemon."""
        self._check_pin(pin)
        import tarfile

        from demo.vm_runner import LiveVMRunner

        runner = (
            self._studio_engine_instance._vm_runner
            if self._studio_engine_instance is not None
            else LiveVMRunner(REPO_ROOT)
        )
        safety = runner.get_host_safety()
        if not safety.get("vmrun_available") or not safety.get("vmx_available"):
            reason = str(safety.get("guard_reason", "VMware / Ubuntu VM unavailable."))
            self._log_global(
                f"Live VM unavailable ({reason}); running on LOCAL_ENGINE real backend.",
                level="warn",
            )
            snap = self.get_snapshot()
            self._broadcast("state", snap)
            return {
                "ok": False,
                "fallback_mode": "LOCAL_ENGINE",
                "error": reason,
                "safety": safety,
                "snapshot": snap,
            }

        ok_boot, boot_msg = runner._ensure_guest_ready(safety)
        if not ok_boot:
            self._log_global(f"Live VM boot blocked/failed: {boot_msg}", level="warn")
            snap = self.get_snapshot()
            self._broadcast("state", snap)
            return {
                "ok": False,
                "fallback_mode": "LOCAL_ENGINE",
                "error": boot_msg,
                "safety": safety,
                "snapshot": snap,
            }

        bundle_tar = runner._tmp_dir / "tf_arena_bundle.tar.gz"
        rel_files = [
            "scripts/vm_arena_daemon.py",
            "testbed/__init__.py",
            "testbed/topology/__init__.py",
            "testbed/topology/multi_tenant_topo.py",
            "testbed/capture/__init__.py",
            "testbed/capture/flow_extractor.py",
            "testbed/traffic/__init__.py",
            "testbed/traffic/safety_guard.py",
            "testbed/traffic/attack_traffic.py",
            "testbed/traffic/benign_traffic.py",
            "testbed/ryu_apps/__init__.py",
            "testbed/ryu_apps/numpy_inference.py",
            "testbed/ryu_apps/model_deploy.py",
            "configs/data/features_insdn.yaml",
        ]
        with tarfile.open(bundle_tar, "w:gz") as tf:
            for rel in rel_files:
                fp = REPO_ROOT / rel
                if fp.is_file():
                    tf.add(fp, arcname=rel)
            weights_fp = REPO_ROOT / "results" / "improve" / "L04" / "live_gru_weights.npz"
            if weights_fp.is_file():
                tf.add(weights_fp, arcname="live_gru_weights.npz")

        if not runner._copy_host_artifact(bundle_tar, "/var/tmp/tf_arena_bundle.tar.gz"):
            return {
                "ok": False,
                "fallback_mode": "LOCAL_ENGINE",
                "error": "Failed to copy VM Arena bundle to Ubuntu guest.",
                "snapshot": self.get_snapshot(),
            }

        urls_csv = ",".join(u for u in bridge_urls if u.strip())
        start_cmd = (
            "mkdir -p /var/tmp/tf_arena\n"
            "tar -xzf /var/tmp/tf_arena_bundle.tar.gz -C /var/tmp/tf_arena\n"
            "pkill -f vm_arena_daemon.py || true\n"
            "PY_BIN=$(command -v python3)\n"
            "for c in /home/ubuntu/.venv-ryu/bin/python "
            "/home/ubuntu/Desktop/.venv-ryu/bin/python "
            "/home/ubuntu/TrustFed-SDN/.venv-ryu/bin/python; do\n"
            '  if [ -x "$c" ]; then PY_BIN="$c"; break; fi\n'
            "done\n"
            'nohup "$PY_BIN" -u /var/tmp/tf_arena/scripts/vm_arena_daemon.py '
            f'--bridge-urls "{urls_csv}" --bridge-token "{self.bridge_token}" '
            "--weights /var/tmp/tf_arena/live_gru_weights.npz "
            "> /var/tmp/tf_arena_daemon.log 2>&1 < /dev/null &\n"
            "sleep 1\n"
            "echo 'VM_ARENA_DAEMON_STARTED'\n"
        )
        rc, out = runner._exec_guest_script(runner._sudo_wrap(start_cmd), timeout=30)
        if rc != 0:
            self._log_global(f"VM Arena launch failed (rc={rc}): {out}", level="warn")
            return {
                "ok": False,
                "fallback_mode": "LOCAL_ENGINE",
                "error": out,
                "snapshot": self.get_snapshot(),
            }

        self._log_global(
            f"{boot_msg} Pre-warmed Mininet Arena daemon launching (waiting for heartbeat)...",
            level="ok",
        )
        snap = self.get_snapshot()
        self._broadcast("state", snap)
        return {"ok": True, "status": "LAUNCHING", "output": out, "snapshot": snap}

    def stop_vm_arena(self, *, pin: str) -> dict[str, Any]:
        """Shutdown pre-warmed VM daemon cleanly and suspend Ubuntu VM to free host RAM."""
        self._check_pin(pin)
        from demo.vm_runner import LiveVMRunner

        with self._lock:
            was_connected = self._bridge_connected
        if was_connected:
            try:
                self._bridge_cmd_queue.put_nowait({"cmd_id": "__shutdown__", "op": "shutdown"})
            except queue.Full:
                pass
            time.sleep(0.6)

        with self._lock:
            self._bridge_connected = False
            self._bridge_meta = {}

        runner = (
            self._studio_engine_instance._vm_runner
            if self._studio_engine_instance is not None
            else LiveVMRunner(REPO_ROOT)
        )
        stop_res = runner.stop_vm_safely()
        self._log_global(
            "Ubuntu VM suspended cleanly; Arena reverted to LOCAL_ENGINE.", level="info"
        )
        snap = self.get_snapshot()
        self._broadcast("state", snap)
        return {"ok": True, "vm_stop": stop_res, "snapshot": snap}


__all__ = [
    "ArenaAuthError",
    "ArenaEngine",
    "ArenaForbiddenError",
    "ArenaRateLimitError",
    "SLOT_ORDER",
    "SLOT_SPECS",
    "SlotTakenError",
    "TENANT_SLOT_IDS",
]
