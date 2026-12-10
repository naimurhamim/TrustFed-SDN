"""Local & LAN web server for Visual Studio (`/`), Live Arena (`/arena`), and `/mobile` PWA."""

from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import mimetypes
import queue
import socket
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.arena_engine import (  # noqa: E402
    ArenaAuthError,
    ArenaEngine,
    ArenaForbiddenError,
    ArenaRateLimitError,
    SlotTakenError,
)
from demo.engine import TrustFedStudioEngine  # noqa: E402
from demo.hub_manager import HubManager  # noqa: E402

STATIC_DIR = REPO_ROOT / "demo" / "static"
_MAX_BODY_BYTES = 25 * 1024 * 1024
_CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionAbortedError, ConnectionResetError)
_LOOPBACK_ADDRS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
_QR_SVG_CACHE: dict[str, str] = {}


def detect_lan_ipv4() -> str:
    """Detect primary outbound LAN/Hotspot IPv4 address without internet access."""
    for target in (("10.255.255.255", 1), ("192.168.1.1", 80), ("8.8.8.8", 80)):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.settimeout(0.2)
            sock.connect(target)
            ip = str(sock.getsockname()[0])
            if ip and not ip.startswith("127."):
                return ip
        except OSError:
            pass
        finally:
            sock.close()
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def list_local_ipv4s() -> list[str]:
    """Return unique non-loopback local IPv4 addresses (including VMware VMnet hosts)."""
    found: list[str] = []
    primary = detect_lan_ipv4()
    if primary and primary != "127.0.0.1":
        found.append(primary)
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addr = str(info[4][0])
            try:
                ip_obj = ipaddress.ip_address(addr)
            except ValueError:
                continue
            if not ip_obj.is_loopback and addr not in found:
                found.append(addr)
    except OSError:
        pass
    if "127.0.0.1" not in found:
        found.append("127.0.0.1")
    return found


def render_qr_svg_string(url: str) -> str:
    """Render an offline ISO/IEC 18004 crisp SVG QR code string for `url` cleanly."""
    cached = _QR_SVG_CACHE.get(url)
    if cached is not None:
        return cached

    from scripts.make_qr import encode_qr

    ecc = "M" if len(url.encode("utf-8")) <= 106 else "L"
    enc = encode_qr(url, ecc_level=ecc)
    mat = enc.matrix
    quiet = 4
    cell = 10
    n = int(mat.shape[0])
    total = (n + 2 * quiet) * cell
    rects: list[str] = []
    for r in range(n):
        for c in range(n):
            if mat[r, c]:
                x = (c + quiet) * cell
                y = (r + quiet) * cell
                rects.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}"/>')
    svg = "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
            f'width="{total}" height="{total}" shape-rendering="crispEdges">',
            f'  <rect width="{total}" height="{total}" fill="#FFFFFF"/>',
            '  <g fill="#0A0A0F">',
            *[f"    {line}" for line in rects],
            "  </g>",
            "</svg>",
        ]
    )
    _QR_SVG_CACHE[url] = svg
    return svg


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    engine: TrustFedStudioEngine | None
    arena: ArenaEngine
    hub: HubManager
    public_host: str

    def server_close(self) -> None:
        try:
            self.hub.close()
        except Exception:
            pass
        try:
            self.arena.close()
        except Exception:
            pass
        super().server_close()


class StudioRequestHandler(BaseHTTPRequestHandler):
    """Serve Classic Studio (`/`), Control Hub (`/hub`), `/arena`, and `/mobile` PWA."""

    server: _DaemonThreadingHTTPServer  # type: ignore[assignment]
    arena: ArenaEngine
    hub: HubManager
    public_host: str

    @staticmethod
    def _is_loopback_ip(client_ip: str) -> bool:
        return str(client_ip).strip() in _LOOPBACK_ADDRS

    def _require_loopback(self) -> bool:
        if not self._is_loopback_ip(str(self.client_address[0])):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "Control Hub API is restricted to localhost only."},
            )
            return False
        return True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _get_engine(self) -> TrustFedStudioEngine:
        eng = self.server.engine
        if eng is None:
            eng = self.arena._get_studio_engine()
            self.server.engine = eng
        return eng

    def _mobile_join_url(self) -> str:
        port = int(self.server.server_address[1])
        return f"http://{self.public_host}:{port}/mobile"

    def _send_bytes(
        self, status: int, content_type: str, data: bytes, *, cache: str = "no-store"
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)
        except _CLIENT_DISCONNECT_ERRORS:
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw, cache="no-store")

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        if length > _MAX_BODY_BYTES:
            raise ValueError("Payload exceeds 25 MB safety limit.")
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        return dict(json.loads(raw.decode("utf-8")))

    def _serve_static(self, rel_path: str) -> None:
        if rel_path in ("", "/"):
            clean = "index.html"
        elif rel_path == "/arena":
            clean = "arena.html"
        elif rel_path == "/mobile":
            clean = "mobile.html"
        elif rel_path == "/hub":
            if not self._is_loopback_ip(str(self.client_address[0])):
                self.send_error(HTTPStatus.FORBIDDEN, "Control Hub is restricted to localhost.")
                return
            clean = "hub.html"
        else:
            clean = rel_path.lstrip("/")

        target = (STATIC_DIR / clean).resolve()
        if not target.is_file() or STATIC_DIR.resolve() not in target.parents:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        if clean.endswith(".webmanifest"):
            ctype = "application/manifest+json; charset=utf-8"
        elif clean.endswith(".js"):
            ctype = "application/javascript; charset=utf-8"
        elif clean.endswith(".css"):
            ctype = "text/css; charset=utf-8"
        elif clean.endswith(".html"):
            ctype = "text/html; charset=utf-8"
        else:
            ctype, _ = mimetypes.guess_type(str(target))
            ctype = ctype or "application/octet-stream"
        self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes(), cache="no-cache")

    def _handle_sse(self) -> None:
        q = self.arena.subscribe_events()
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            idle_ticks = 0
            while not self.arena._shutdown_event.is_set():
                try:
                    frame = q.get(timeout=0.5)
                    if frame is None:
                        break
                    self.wfile.write(frame.encode("utf-8"))
                    self.wfile.flush()
                    idle_ticks = 0
                except queue.Empty:
                    idle_ticks += 1
                    if idle_ticks >= 30:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        idle_ticks = 0
        except (*_CLIENT_DISCONNECT_ERRORS, OSError):
            pass
        finally:
            self.arena.unsubscribe_events(q)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/init":
                self._send_json(HTTPStatus.OK, self._get_engine().get_initial_state())
                return
            if parsed.path == "/api/vm/status":
                self._send_json(HTTPStatus.OK, self._get_engine().get_vm_status())
                return
            if parsed.path == "/api/hub/status":
                if not self._require_loopback():
                    return
                hub_st = self.hub.get_status()
                snap = self.arena.get_snapshot()
                taken_cnt = sum(1 for s in snap["slots"] if s["taken"])
                hub_st["arena"] = {
                    "execution_mode": snap["execution_mode"],
                    "vm_connected": snap["vm_connected"],
                    "taken_slots": taken_cnt,
                    "total_slots": len(snap["slots"]),
                    "spectator_count": snap["spectator_count"],
                    "fl_round": snap["fl_round"],
                    "honest_majority_warning": snap["honest_majority_warning"],
                    "join_url": self._mobile_join_url(),
                    "lan_ip": self.public_host,
                    "port": int(self.server.server_address[1]),
                    "presenter_pin": self.arena.presenter_pin,
                }
                self._send_json(HTTPStatus.OK, hub_st)
                return
            if parsed.path == "/api/arena/state":
                qs = parse_qs(parsed.query)
                snap = self.arena.get_snapshot()
                snap["join_url"] = self._mobile_join_url()
                snap["lan_ip"] = self.public_host
                snap["port"] = int(self.server.server_address[1])
                client_ip = str(self.client_address[0])
                if qs.get("include_pin", ["0"])[0] == "1" and client_ip in _LOOPBACK_ADDRS:
                    snap["presenter_pin"] = self.arena.presenter_pin
                self._send_json(HTTPStatus.OK, snap)
                return
            if parsed.path == "/api/arena/qr.svg":
                svg = render_qr_svg_string(self._mobile_join_url())
                self._send_bytes(
                    HTTPStatus.OK,
                    "image/svg+xml; charset=utf-8",
                    svg.encode("utf-8"),
                    cache="no-store",
                )
                return
            if parsed.path == "/api/arena/events":
                self._handle_sse()
                return
            if parsed.path == "/api/arena/vm-bridge/poll":
                qs = parse_qs(parsed.query)
                timeout_s = float(qs.get("timeout", ["10"])[0])
                tok = self.headers.get("X-Bridge-Token")
                res = self.arena.poll_vm_bridge(str(tok or ""), timeout_sec=timeout_s)
                self._send_json(HTTPStatus.OK, res)
                return
            self._serve_static(parsed.path)
        except ArenaAuthError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
            # Classic Studio routes
            if parsed.path == "/api/step":
                step = int(body.get("step", 0))
                self._send_json(HTTPStatus.OK, self._get_engine().run_pipeline_step(step))
                return
            if parsed.path == "/api/reset":
                self._send_json(HTTPStatus.OK, self._get_engine().reset_pipeline())
                return
            if parsed.path == "/api/inspect-sample":
                name = str(body.get("pcap_name", "")).strip()
                threshold = body.get("threshold")
                raw_dir = (REPO_ROOT / "data" / "live" / "raw_pcaps").resolve()
                pcap_path = (raw_dir / name).resolve()
                if not pcap_path.is_file() or raw_dir not in pcap_path.parents:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": f"Invalid PCAP sample: {name}"},
                    )
                    return
                res = self._get_engine().inspect_pcap_path(
                    pcap_path, threshold=float(threshold) if threshold is not None else None
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                return
            if parsed.path == "/api/inspect-upload":
                fname = str(body.get("filename", "upload.pcap"))
                b64 = str(body.get("content_b64", ""))
                threshold = body.get("threshold")
                raw = base64.b64decode(b64)
                res = self._get_engine().inspect_uploaded_bytes(
                    fname, raw, threshold=float(threshold) if threshold is not None else None
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                return
            if parsed.path == "/api/lab/poison":
                res = self._get_engine().simulate_poisoning(
                    malicious_pct=int(body.get("malicious_pct", 33)),
                    attack_type=str(body.get("attack_type", "scaling")),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                return
            if parsed.path == "/api/lab/tamper":
                res = self._get_engine().simulate_tamper(
                    tamper_mode=str(body.get("tamper_mode", "none"))
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                return
            if parsed.path == "/api/vm/step":
                step = int(body.get("step", 0))
                safe_mode = bool(body.get("safe_mode", False))
                auto_fallback = bool(body.get("auto_fallback", True))
                res = self._get_engine().run_vm_step(
                    step,
                    safe_mode=safe_mode,
                    auto_fallback=auto_fallback,
                    vm_user=body.get("vm_user"),
                    vm_pass=body.get("vm_pass"),
                    vmx_path=body.get("vmx_path"),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/vm/stop":
                self._send_json(
                    HTTPStatus.OK,
                    self._get_engine().stop_vm(
                        vm_user=body.get("vm_user"),
                        vm_pass=body.get("vm_pass"),
                        vmx_path=body.get("vmx_path"),
                    ),
                )
                return
            if parsed.path == "/api/vm/reset":
                self._send_json(HTTPStatus.OK, self._get_engine().reset_vm())
                return
            if parsed.path == "/api/vm/setup":
                res = self._get_engine().auto_setup_vm(
                    vm_user=body.get("vm_user"),
                    vm_pass=body.get("vm_pass"),
                    vmx_path=body.get("vmx_path"),
                    safe_mode=bool(body.get("safe_mode", False)),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/vm/inspect-file":
                rel_path = str(body.get("path", "")).strip()
                res = self._get_engine().inspect_vm_file(rel_path)
                self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
                return

            # Control Hub routes (localhost loopback strictly enforced)
            if parsed.path == "/api/hub/site/start":
                if not self._require_loopback():
                    return
                self._send_json(HTTPStatus.OK, self.hub.start_site())
                return
            if parsed.path == "/api/hub/site/stop":
                if not self._require_loopback():
                    return
                self._send_json(HTTPStatus.OK, self.hub.stop_site())
                return
            if parsed.path == "/api/hub/task/start":
                if not self._require_loopback():
                    return
                res = self.hub.start_task(str(body.get("task_id", "")))
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/hub/task/stop":
                if not self._require_loopback():
                    return
                self._send_json(HTTPStatus.OK, self.hub.stop_task())
                return
            if parsed.path == "/api/hub/task/clear":
                if not self._require_loopback():
                    return
                self._send_json(HTTPStatus.OK, self.hub.clear_logs())
                return
            if parsed.path == "/api/hub/open-folder":
                if not self._require_loopback():
                    return
                res = self.hub.open_folder(
                    str(body.get("folder", "")),
                    dry_run=bool(body.get("dry_run", False)),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/hub/shutdown":
                if not self._require_loopback():
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "status": "SHUTTING_DOWN"})

                def _delayed_shutdown(srv_obj: _DaemonThreadingHTTPServer) -> None:
                    time.sleep(0.15)
                    try:
                        srv_obj.shutdown()
                    except Exception:
                        pass

                threading.Thread(target=_delayed_shutdown, args=(self.server,), daemon=True).start()
                return

            # Interactive Arena & Mobile PWA routes
            if parsed.path == "/api/arena/join":
                res = self.arena.join_slot(
                    role_id=str(body.get("role_id", "")),
                    display_name=str(body.get("display_name", "")),
                    session_token=body.get("session_token"),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/leave":
                res = self.arena.leave_slot(str(body.get("session_token", "")))
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/release":
                res = self.arena.admin_release_slot(
                    str(body.get("role_id", "")),
                    pin=str(body.get("pin", "")),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/reset":
                res = self.arena.reset_arena(
                    pin=str(body.get("pin", "")),
                    release_slots=bool(body.get("release_slots", False)),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/insider":
                res = self.arena.toggle_insider(
                    str(body.get("session_token", "")),
                    enabled=bool(body.get("enabled", False)),
                    poison_type=str(body.get("poison_type", "scaling")),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/action/normal":
                res = self.arena.run_normal_traffic(
                    session_token=body.get("session_token"),
                    pin=body.get("pin"),
                    target_tenant=body.get("target_tenant"),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/action/attack":
                res = self.arena.launch_attack(
                    str(body.get("session_token", "")),
                    attack_type=str(body.get("attack_type", "")),
                    target_tenant=body.get("target_tenant"),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/action/fl-round":
                res = self.arena.run_fl_round(
                    pin=str(body.get("pin", "")),
                    tamper_mode=body.get("tamper_mode"),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/lan-sync":
                res = self.arena.ingest_lan_fl_summary(body, pin=str(body.get("pin", "")))
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/vm/prepare":
                port = int(self.server.server_address[1])
                cand_ips = list(dict.fromkeys([self.public_host, *list_local_ipv4s()]))
                urls = [f"http://{ip}:{port}" for ip in cand_ips if ip]
                res = self.arena.prepare_vm_arena(pin=str(body.get("pin", "")), bridge_urls=urls)
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/vm/stop":
                res = self.arena.stop_vm_arena(pin=str(body.get("pin", "")))
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/vm-bridge/register":
                tok = self.headers.get("X-Bridge-Token")
                res = self.arena.register_vm_bridge(str(tok or ""), body.get("meta"))
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/vm-bridge/result":
                tok = self.headers.get("X-Bridge-Token")
                res = self.arena.submit_vm_bridge_result(
                    str(tok or ""),
                    str(body.get("cmd_id", "")),
                    dict(body.get("result", {})),
                )
                self._send_json(HTTPStatus.OK, res)
                return
            if parsed.path == "/api/arena/vm-bridge/disconnect":
                tok = self.headers.get("X-Bridge-Token")
                res = self.arena.disconnect_vm_bridge(str(tok or ""))
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API route"})
        except SlotTakenError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"ok": False, "error": str(exc), "owner_name": exc.owner_name},
            )
        except (ArenaAuthError, ArenaForbiddenError) as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)})
        except ArenaRateLimitError as exc:
            self._send_json(
                HTTPStatus.TOO_MANY_REQUESTS,
                {"ok": False, "error": str(exc), "retry_after": exc.retry_after},
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def make_studio_server(
    engine: TrustFedStudioEngine | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8050,
    arena: ArenaEngine | None = None,
    hub: HubManager | None = None,
    lazy_engine: bool = False,
    public_host: str | None = None,
    presenter_pin: str | None = None,
) -> _DaemonThreadingHTTPServer:
    """Create a ``ThreadingHTTPServer`` serving Classic Studio, `/hub`, `/arena`, and `/mobile`."""
    eng: TrustFedStudioEngine | None = engine
    if eng is None and not lazy_engine:
        eng = TrustFedStudioEngine()
        eng.ensure_model_bundle()
    elif eng is not None and not lazy_engine:
        eng.ensure_model_bundle()

    arena_obj = arena or ArenaEngine(eng, presenter_pin=presenter_pin)
    hub_obj = hub or HubManager(REPO_ROOT)
    resolved_public_host = (
        str(public_host).strip()
        if public_host
        else (detect_lan_ipv4() if host in ("0.0.0.0", "") else host)
    )

    class _Handler(StudioRequestHandler):
        arena = arena_obj
        hub = hub_obj
        public_host = resolved_public_host

    srv = _DaemonThreadingHTTPServer((host, int(port)), _Handler)
    srv.engine = eng
    srv.arena = arena_obj
    srv.hub = hub_obj
    srv.public_host = resolved_public_host
    return srv


def main() -> int:
    parser = argparse.ArgumentParser(description="TrustFed-SDN Visual Studio & Control Hub Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--lan", action="store_true", help="Bind on 0.0.0.0 for Mobile/LAN access")
    parser.add_argument("--public-host", default=None, help="Explicit LAN/Hotspot IPv4 for QR code")
    parser.add_argument("--pin", default=None, help="Explicit 4-digit Presenter PIN")
    parser.add_argument(
        "--arena-only",
        action="store_true",
        help="Lazy-load ML engine (~45 MB idle RAM) and open /arena directly",
    )
    parser.add_argument(
        "--hub",
        action="store_true",
        help="Lazy-load ML engine (~45 MB idle RAM) and open /hub Control Center",
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    bind_host = "0.0.0.0" if args.lan else str(args.host)
    pub_host = args.public_host or (detect_lan_ipv4() if bind_host == "0.0.0.0" else bind_host)
    lazy_mode = bool(args.arena_only or args.hub)

    if args.hub:
        mode_label = "Control Center Hub (lazy ML)"
    elif args.arena_only:
        mode_label = "Live Arena (lazy ML)"
    else:
        mode_label = "Visual Studio + Control Hub + Live Arena"
    print(f"[TrustFed Studio] Booting {mode_label}...", flush=True)
    server: _DaemonThreadingHTTPServer | None = None
    for offset in range(11):
        try_port = args.port + offset
        try:
            server = make_studio_server(
                host=bind_host,
                port=try_port,
                lazy_engine=lazy_mode,
                public_host=pub_host,
                presenter_pin=args.pin,
            )
            if offset > 0:
                print(
                    f"[TrustFed Studio] Port {args.port} busy; bound safely to {try_port}.",
                    flush=True,
                )
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError(f"Ports {args.port}..{args.port + 10} are all busy.")

    actual_port = int(server.server_address[1])
    local_base = f"http://127.0.0.1:{actual_port}"
    lan_base = f"http://{pub_host}:{actual_port}"
    print(f"[TrustFed Hub]   Control Center Hub  : {local_base}/hub", flush=True)
    print(f"[TrustFed Arena] Projector Dashboard : {local_base}/arena", flush=True)
    print(f"[TrustFed Arena] Mobile Join (QR)    : {lan_base}/mobile", flush=True)
    print(f"[TrustFed Arena] Classic Studio      : {local_base}/", flush=True)
    print(f"[TrustFed Arena] Presenter PIN       : {server.arena.presenter_pin}", flush=True)
    print("[TrustFed Studio] Ready (Ctrl+C to stop)", flush=True)

    if not args.no_browser:
        if args.hub:
            target_url = f"{local_base}/hub"
        elif args.arena_only:
            target_url = f"{local_base}/arena"
        else:
            target_url = f"{local_base}/"
        webbrowser.open(target_url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[TrustFed Studio] Stopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
