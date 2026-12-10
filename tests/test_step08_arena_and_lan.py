"""Step 8 comprehensive unit & integration tests (`/arena`, `/mobile` PWA, VM Bridge, `DEMO-3L`)."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from demo.arena_engine import SLOT_ORDER, ArenaEngine
from demo.studio_server import StudioRequestHandler, make_studio_server
from scripts.make_qr import _render_png, decode_and_verify_qr, encode_qr
from scripts.run_lan_fl_demo import run_lan_mtls_smoke_round


def _req_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {})
    if body is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), dict(json.loads(resp.read().decode("utf-8")))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return int(exc.code), dict(json.loads(raw)) if raw else {}


@contextmanager
def _arena_server(
    *,
    cooldown_sec: float = 0.0,
    presenter_pin: str = "4321",
    public_host: str = "192.168.137.1",
) -> Iterator[tuple[Any, str, ArenaEngine]]:
    arena = ArenaEngine(presenter_pin=presenter_pin, cooldown_sec=cooldown_sec)
    srv = make_studio_server(
        host="127.0.0.1",
        port=0,
        arena=arena,
        lazy_engine=True,
        public_host=public_host,
    )
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        yield srv, base, arena
    finally:
        arena.close()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_qr_svg_endpoint_and_iso18004_decode(tmp_path: Path) -> None:
    """Verify Classic Studio link, `/api/arena/qr.svg`, `/arena`, `/mobile`, and QR decode."""
    with _arena_server(public_host="192.168.137.1") as (srv, base, _arena):
        with urllib.request.urlopen(f"{base}/", timeout=5) as r_index:
            assert r_index.status == 200
            assert b'href="/arena"' in r_index.read()

        with urllib.request.urlopen(f"{base}/arena", timeout=5) as r_arena:
            assert r_arena.status == 200
            assert b"TrustFed-SDN Live Defense Arena" in r_arena.read()

        with urllib.request.urlopen(f"{base}/mobile", timeout=5) as r_mob:
            assert r_mob.status == 200
            assert b"TrustFed-SDN Mobile Controller" in r_mob.read()

        with urllib.request.urlopen(f"{base}/api/arena/qr.svg", timeout=5) as r_qr:
            assert r_qr.status == 200
            ctype = r_qr.headers.get("Content-Type", "")
            assert "image/svg+xml" in ctype
            svg_txt = r_qr.read().decode("utf-8")
            assert "<svg" in svg_txt and "<rect" in svg_txt

        _, st_data = _req_json("GET", f"{base}/api/arena/state")
        expected_url = f"http://192.168.137.1:{srv.server_address[1]}/mobile"
        assert st_data["join_url"] == expected_url

        enc = encode_qr(expected_url, ecc_level="M")
        png_path = tmp_path / "arena_mobile_qr.png"
        _render_png(enc.matrix, png_path, quiet=4, scale=20)
        decoded = decode_and_verify_qr(png_path, expected_url=expected_url)
        assert decoded["decoded_url"] == expected_url
        assert decoded["rs_syndromes_zero"] is True


def test_arena_concurrent_slot_locking_spectator_and_admin_release() -> None:
    """Verify atomic 4-slot locking under race, spectator view, PIN gating, and release."""
    with _arena_server(cooldown_sec=0.0, presenter_pin="2468") as (_srv, base, _arena):
        # Loopback include_pin=1 returns presenter_pin; omitting hides it
        _, st_no_pin = _req_json("GET", f"{base}/api/arena/state")
        assert "presenter_pin" not in st_no_pin
        _, st_with_pin = _req_json("GET", f"{base}/api/arena/state?include_pin=1")
        assert st_with_pin["presenter_pin"] == "2468"

        # 8 concurrent threads race to claim the 4 active role slots (2 per slot)
        targets = list(SLOT_ORDER) * 2
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(
                    _req_json,
                    "POST",
                    f"{base}/api/arena/join",
                    {"role_id": role, "display_name": f"User_{idx}"},
                )
                for idx, role in enumerate(targets)
            ]
            results = [f.result() for f in futs]

        wins = [r for r in results if r[0] == 200]
        losses = [r for r in results if r[0] == 409]
        assert len(wins) == 4
        assert len(losses) == 4
        assert {w[1]["role_id"] for w in wins} == set(SLOT_ORDER)

        # Idempotent rejoin with same session_token must succeed (200)
        t1_win = next(w[1] for w in wins if w[1]["role_id"] == "tenant_1_finance")
        code_rejoin, rejoin_data = _req_json(
            "POST",
            f"{base}/api/arena/join",
            {
                "role_id": "tenant_1_finance",
                "display_name": t1_win["display_name"],
                "session_token": t1_win["session_token"],
            },
        )
        assert code_rejoin == 200
        assert rejoin_data["session_token"] == t1_win["session_token"]

        # 5th person joins cleanly as spectator and is blocked from attacks (403)
        code_sp, sp_data = _req_json(
            "POST",
            f"{base}/api/arena/join",
            {"role_id": "spectator", "display_name": "Observer_5"},
        )
        assert code_sp == 200 and sp_data["role_id"] == "spectator"
        code_sp_atk, _ = _req_json(
            "POST",
            f"{base}/api/arena/action/attack",
            {
                "session_token": sp_data["session_token"],
                "attack_type": "syn_flood",
                "target_tenant": "tenant_1_finance",
            },
        )
        assert code_sp_atk == 403

        # Wrong PIN on admin release returns 403; valid PIN frees slot
        code_bad_pin, _ = _req_json(
            "POST",
            f"{base}/api/arena/release",
            {"role_id": "tenant_1_finance", "pin": "0000"},
        )
        assert code_bad_pin == 403
        code_rel, _ = _req_json(
            "POST",
            f"{base}/api/arena/release",
            {"role_id": "tenant_1_finance", "pin": "2468"},
        )
        assert code_rel == 200

        code_reclaim, _ = _req_json(
            "POST",
            f"{base}/api/arena/join",
            {"role_id": "tenant_1_finance", "display_name": "Replacement_Dr"},
        )
        assert code_reclaim == 200


def test_arena_normal_and_red_team_attacks_local_engine() -> None:
    """Verify real LOCAL_ENGINE execution of normal traffic and all 5 Red-Team attacks."""
    with _arena_server(cooldown_sec=0.0, presenter_pin="1357") as (_srv, base, _arena):
        _, t1 = _req_json(
            "POST",
            f"{base}/api/arena/join",
            {"role_id": "tenant_1_finance", "display_name": "Finance_Lead"},
        )
        _, rt = _req_json(
            "POST",
            f"{base}/api/arena/join",
            {"role_id": "red_team_attacker", "display_name": "Red_Ops"},
        )

        # Presenter Normal All & Tenant Single-Slice Normal
        code_n1, res_n1 = _req_json("POST", f"{base}/api/arena/action/normal", {"pin": "1357"})
        assert code_n1 == 200 and res_n1["mode_used"] == "LOCAL_ENGINE"
        assert len(res_n1["tenants"]) == 3

        code_n2, res_n2 = _req_json(
            "POST",
            f"{base}/api/arena/action/normal",
            {"session_token": t1["session_token"]},
        )
        assert code_n2 == 200 and list(res_n2["tenants"].keys()) == ["tenant_1_finance"]

        # Test Red-Team attacks against tenant_2_healthcare
        for atk, expected_verdict in (
            ("syn_flood", "ATTACK_MITIGATED"),
            ("udp_flood", "ATTACK_MITIGATED"),
            ("ip_spoof", "SPOOF_BLOCKED"),
            ("cross_tenant_probe", "CROSS_TENANT_BLOCKED"),
            ("server_tamper", "TAMPER_REJECTED"),
        ):
            code_a, res_a = _req_json(
                "POST",
                f"{base}/api/arena/action/attack",
                {
                    "session_token": rt["session_token"],
                    "attack_type": atk,
                    "target_tenant": "tenant_2_healthcare",
                },
            )
            assert code_a == 200, res_a
            out = res_a["outcome"]
            assert out["verdict"] == expected_verdict
            assert float(out["benign_loss_pct"]) == 0.0
            if atk == "ip_spoof":
                assert "priority=350" in str(out["ovs_rule"])
            if atk == "server_tamper":
                assert out["verified"] is False


def test_arena_insider_toggle_fl_poisoning_and_s02_boundary() -> None:
    """Verify Insider toggle safety gate, 33% rejection, and 67% S-02 boundary alert."""
    with _arena_server(cooldown_sec=0.0, presenter_pin="9999") as (_srv, base, _arena):
        _, t2 = _req_json(
            "POST",
            f"{base}/api/arena/join",
            {"role_id": "tenant_2_healthcare", "display_name": "Med_Alice"},
        )
        _, t3 = _req_json(
            "POST",
            f"{base}/api/arena/join",
            {"role_id": "tenant_3_education", "display_name": "Edu_Bob"},
        )

        # Tenant cannot attack while Insider Mode is OFF
        code_blocked, _ = _req_json(
            "POST",
            f"{base}/api/arena/action/attack",
            {"session_token": t3["session_token"], "attack_type": "syn_flood"},
        )
        assert code_blocked == 403

        # Turn ON Insider Mode (scaling) on T3 only (33%)
        code_ins3, _ = _req_json(
            "POST",
            f"{base}/api/arena/insider",
            {"session_token": t3["session_token"], "enabled": True, "poison_type": "scaling"},
        )
        assert code_ins3 == 200

        # Trying to target T1 from T3 gets locked strictly to caller's own T3 slice
        code_atk3, res_atk3 = _req_json(
            "POST",
            f"{base}/api/arena/action/attack",
            {
                "session_token": t3["session_token"],
                "attack_type": "syn_flood",
                "target_tenant": "tenant_1_finance",
            },
        )
        assert code_atk3 == 200
        assert res_atk3["outcome"]["target_tenant"] == "tenant_3_education"

        # FL Round with 1/3 Insider -> CosineClustering rejects T3 cleanly, SecAgg verified
        code_fl1, res_fl1 = _req_json("POST", f"{base}/api/arena/action/fl-round", {"pin": "9999"})
        assert code_fl1 == 200
        rs1 = res_fl1["round_summary"]
        assert rs1["honest_majority_violated"] is False
        assert "tenant_3_education" in rs1["rejected_clients"]
        assert rs1["secagg_verified"] is True

        # Turn ON Insider Mode on T2 as well (2/3 = 67% colluding) -> triggers S-02 Boundary Alert
        _req_json(
            "POST",
            f"{base}/api/arena/insider",
            {"session_token": t2["session_token"], "enabled": True, "poison_type": "scaling"},
        )
        code_fl2, res_fl2 = _req_json("POST", f"{base}/api/arena/action/fl-round", {"pin": "9999"})
        assert code_fl2 == 200
        rs2 = res_fl2["round_summary"]
        assert rs2["honest_majority_violated"] is True
        assert "S-02" in str(rs2["boundary_alert"])


def test_arena_rate_limit_cooldown_and_sse_stream() -> None:
    """Verify HTTP 429 burst cooldown and real-time SSE `snapshot` + `state` delivery."""
    with _arena_server(cooldown_sec=2.0, presenter_pin="5555") as (_srv, base, arena):
        _, rt = _req_json(
            "POST",
            f"{base}/api/arena/join",
            {"role_id": "red_team_attacker", "display_name": "Spammer"},
        )

        # Rapid repeat attack triggers 429 cooldown
        code_ok, _ = _req_json(
            "POST",
            f"{base}/api/arena/action/attack",
            {
                "session_token": rt["session_token"],
                "attack_type": "ip_spoof",
                "target_tenant": "tenant_1_finance",
            },
        )
        assert code_ok == 200
        code_429, err_429 = _req_json(
            "POST",
            f"{base}/api/arena/action/attack",
            {
                "session_token": rt["session_token"],
                "attack_type": "ip_spoof",
                "target_tenant": "tenant_1_finance",
            },
        )
        assert code_429 == 429
        assert float(err_429["retry_after"]) > 0.0

        # Connect SSE reader and verify live snapshot + state event on role join
        events_seen: list[str] = []

        def _read_sse() -> None:
            with urllib.request.urlopen(f"{base}/api/arena/events", timeout=8.0) as resp:
                while len(events_seen) < 2:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line.startswith("event:"):
                        events_seen.append(line.split(":", 1)[1].strip())

        sse_th = threading.Thread(target=_read_sse, daemon=True)
        sse_th.start()
        deadline = time.monotonic() + 3.0
        while "snapshot" not in events_seen and time.monotonic() < deadline:
            time.sleep(0.05)
        assert "snapshot" in events_seen

        _req_json(
            "POST",
            f"{base}/api/arena/join",
            {"role_id": "tenant_1_finance", "display_name": "SSE_Watcher"},
        )
        sse_th.join(timeout=3.0)
        arena.close()
        assert "state" in events_seen


def test_arena_vm_bridge_longpoll_and_fallback() -> None:
    """Verify outbound VM Bridge token check, long-poll execution, and disconnect fallback."""
    with _arena_server(cooldown_sec=0.0, presenter_pin="7777") as (_srv, base, arena):
        # Bad bridge token must be rejected with 403
        code_bad, _ = _req_json(
            "POST",
            f"{base}/api/arena/vm-bridge/register",
            {"meta": {"hostname": "fake"}},
            headers={"X-Bridge-Token": "wrong-token"},
        )
        assert code_bad == 403

        hdrs = {"X-Bridge-Token": arena.bridge_token}
        code_reg, reg_res = _req_json(
            "POST",
            f"{base}/api/arena/vm-bridge/register",
            {"meta": {"hostname": "ubuntu-2204-test"}},
            headers=hdrs,
        )
        assert code_reg == 200 and reg_res["execution_mode"] == "LIVE_VM"

        stop_worker = threading.Event()

        def _mock_vm_worker() -> None:
            while not stop_worker.is_set():
                _, poll_res = _req_json(
                    "GET",
                    f"{base}/api/arena/vm-bridge/poll?timeout=1",
                    headers=hdrs,
                    timeout=5.0,
                )
                cmd = poll_res.get("command")
                if not cmd:
                    continue
                if cmd.get("op") == "shutdown":
                    break
                _req_json(
                    "POST",
                    f"{base}/api/arena/vm-bridge/result",
                    {
                        "cmd_id": cmd["cmd_id"],
                        "result": {
                            "ok": True,
                            "outcome": {
                                "verdict": "ATTACK_MITIGATED",
                                "max_prob": 0.96,
                                "benign_loss_pct": 0.0,
                                "ovs_rule": "s2 cookie=0x5700,priority=300,ip,nw_src=10.10.2.100",
                                "summary": "Mock Ubuntu VM Mininet OVS dropped 10.10.2.100",
                            },
                        },
                    },
                    headers=hdrs,
                )
                break

        worker_th = threading.Thread(target=_mock_vm_worker, daemon=True)
        worker_th.start()
        try:
            _, rt = _req_json(
                "POST",
                f"{base}/api/arena/join",
                {"role_id": "red_team_attacker", "display_name": "VM_Tester"},
            )
            code_atk, res_atk = _req_json(
                "POST",
                f"{base}/api/arena/action/attack",
                {
                    "session_token": rt["session_token"],
                    "attack_type": "syn_flood",
                    "target_tenant": "tenant_2_healthcare",
                },
            )
            assert code_atk == 200
            assert res_atk["mode_used"] == "LIVE_VM"
            assert res_atk["snapshot"]["execution_mode"] == "LIVE_VM"
        finally:
            stop_worker.set()
            worker_th.join(timeout=3.0)

        # Disconnect bridge -> cleanly reverts to LOCAL_ENGINE
        code_disc, disc_res = _req_json(
            "POST", f"{base}/api/arena/vm-bridge/disconnect", {}, headers=hdrs
        )
        assert code_disc == 200 and disc_res["execution_mode"] == "LOCAL_ENGINE"
        _, st_after = _req_json("GET", f"{base}/api/arena/state")
        assert st_after["execution_mode"] == "LOCAL_ENGINE"


def test_demo_3l_lan_mtls_fl_round(tmp_path: Path) -> None:
    """Verify DEMO-3L LAN mTLS 2PC+SecAgg round over 0.0.0.0 with poisoned tenant rejection."""
    res = run_lan_mtls_smoke_round(
        tmp_path / "lan_certs",
        poison_tenant="tenant_3_education",
        poison_type="scaling",
        seed=7,
    )
    assert res["ok"] is True
    assert res["screening_mode"] == "two_server_2pc_beaver"
    assert "tenant_3_education" in res["rejected_clients"]
    assert sorted(res["accepted_clients"]) == ["tenant_1_finance", "tenant_2_healthcare"]
    assert res["plaintext_leaked"] is False


def test_hub_gui_status_task_whitelist_and_site_toggle() -> None:
    """Verify `/hub` GUI, loopback status API, whitelisted validation, and back-links."""
    with _arena_server(cooldown_sec=0.0, presenter_pin="6420") as (_srv, base, _arena):
        with urllib.request.urlopen(f"{base}/hub", timeout=5) as r_hub:
            assert r_hub.status == 200
            assert b"TrustFed-SDN" in r_hub.read()

        with urllib.request.urlopen(f"{base}/", timeout=5) as r_root:
            assert r_root.status == 200
            assert b'href="/hub"' in r_root.read()

        with urllib.request.urlopen(f"{base}/arena", timeout=5) as r_arena:
            assert r_arena.status == 200
            assert b'href="/hub"' in r_arena.read()

        code_st, st = _req_json("GET", f"{base}/api/hub/status")
        assert code_st == 200
        assert "host" in st and "task" in st and "arena" in st
        assert st["arena"]["presenter_pin"] == "6420"
        assert st["arena"]["join_url"].endswith("/mobile")

        # Strict task and folder whitelists must reject arbitrary names with 400
        code_bad_task, _ = _req_json(
            "POST", f"{base}/api/hub/task/start", {"task_id": "rm_rf_hack"}
        )
        assert code_bad_task == 400

        code_bad_dir, _ = _req_json(
            "POST", f"{base}/api/hub/open-folder", {"folder": "C:/Windows", "dry_run": True}
        )
        assert code_bad_dir == 400

        code_ok_dir, ok_dir = _req_json(
            "POST", f"{base}/api/hub/open-folder", {"folder": "docs", "dry_run": True}
        )
        assert code_ok_dir == 200 and ok_dir["folder"] == "docs"


def test_hub_api_rejects_non_loopback_clients() -> None:
    """Ensure Control Hub API strictly distinguishes loopback vs remote LAN clients."""
    assert StudioRequestHandler._is_loopback_ip("127.0.0.1") is True
    assert StudioRequestHandler._is_loopback_ip("::1") is True
    assert StudioRequestHandler._is_loopback_ip("::ffff:127.0.0.1") is True
    assert StudioRequestHandler._is_loopback_ip("192.168.43.25") is False
    assert StudioRequestHandler._is_loopback_ip("10.0.0.5") is False
