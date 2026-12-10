"""Lightweight process, telemetry, and folder manager powering `/hub` Control Center.

Zero PyTorch imports at module load time so `--hub` starts cleanly in <0.5s (~45 MB RAM).
All routes calling this manager must strictly enforce loopback client addresses.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

ALLOWED_FOLDERS: tuple[str, ...] = ("results", "figures", "docs", "root")
ALLOWED_TASKS: tuple[str, ...] = ("lan_smoke", "lan_aggregator", "make_check", "quick_demo")


class HubManager:
    """Thread-safe controller for local website preview, whitelisted tasks, and telemetry."""

    def __init__(self, repo_root: Path, *, cache_ttl_sec: float = 2.0) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.site_dir = (self.repo_root.parent / "07_Website" / "trustfed-sdn-site").resolve()
        self._cache_ttl = max(0.5, float(cache_ttl_sec))
        self._lock = threading.RLock()

        self._site_proc: subprocess.Popen[bytes] | None = None
        self._task_proc: subprocess.Popen[str] | None = None
        self._task_name: str | None = None
        self._task_status: str = "IDLE"
        self._task_exit_code: int | None = None
        self._task_logs: deque[str] = deque(maxlen=250)

        self._host_cache: dict[str, Any] = {}
        self._host_cache_ts: float = 0.0
        self._vm_runner_ref: Any | None = None

    @staticmethod
    def _creation_flags() -> int:
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0

    def _get_host_telemetry(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if self._host_cache and (now - self._host_cache_ts) < self._cache_ttl:
                return dict(self._host_cache)

        from demo.vm_runner import LiveVMRunner

        if self._vm_runner_ref is None:
            self._vm_runner_ref = LiveVMRunner(self.repo_root)
        safety = self._vm_runner_ref.get_host_safety()
        compact = {
            "host_ram_available_gb": safety.get("host_ram_available_gb", 0.0),
            "host_ram_total_gb": safety.get("host_ram_total_gb", 0.0),
            "host_ram_used_pct": safety.get("host_ram_used_pct", 0.0),
            "host_cpu_pct": safety.get("host_cpu_pct", 0.0),
            "vmrun_available": bool(safety.get("vmrun_available", False)),
            "vmx_available": bool(safety.get("vmx_available", False)),
            "vm_running": bool(safety.get("vm_running", False)),
            "safe_to_boot": bool(safety.get("safe_to_boot", False)),
            "guard_reason": str(safety.get("guard_reason", "")),
        }
        with self._lock:
            self._host_cache = dict(compact)
            self._host_cache_ts = time.monotonic()
        return compact

    def _is_site_running_locked(self) -> bool:
        if self._site_proc is None:
            return False
        if self._site_proc.poll() is not None:
            self._site_proc = None
            return False
        return True

    def start_site(self) -> dict[str, Any]:
        """Start local static HTTP server on `127.0.0.1:8080` for `07_Website`."""
        with self._lock:
            if not self.site_dir.is_dir():
                raise ValueError(f"Website directory not found at {self.site_dir}")
            if self._is_site_running_locked():
                return {"ok": True, "site_running": True, "site_url": "http://127.0.0.1:8080/"}

            cmd = [
                sys.executable,
                "-m",
                "http.server",
                "8080",
                "--bind",
                "127.0.0.1",
                "--directory",
                str(self.site_dir),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=self._creation_flags(),
            )
            self._site_proc = proc

        time.sleep(0.25)
        with self._lock:
            rc = proc.poll()
            if rc is not None:
                err_txt = ""
                if proc.stderr is not None:
                    err_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()
                self._site_proc = None
                raise RuntimeError(
                    f"Website server exited immediately (port 8080 busy? rc={rc}): {err_txt}"
                )
        return {"ok": True, "site_running": True, "site_url": "http://127.0.0.1:8080/"}

    def stop_site(self) -> dict[str, Any]:
        """Stop the local static website preview server cleanly."""
        with self._lock:
            proc = self._site_proc
            self._site_proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        return {"ok": True, "site_running": False}

    def _build_task_command(self, task_id: str) -> list[str]:
        py = sys.executable
        if task_id == "lan_smoke":
            return [
                py,
                str(self.repo_root / "scripts" / "run_lan_fl_demo.py"),
                "--role",
                "local-smoke",
            ]
        if task_id == "lan_aggregator":
            return [
                py,
                str(self.repo_root / "scripts" / "run_lan_fl_demo.py"),
                "--role",
                "aggregator",
                "--host",
                "0.0.0.0",
                "--rounds",
                "3",
            ]
        if task_id == "make_check":
            if os.name == "nt":
                return ["cmd", "/c", "make.cmd", "check"]
            return [py, "-m", "pytest"]
        if task_id == "quick_demo":
            return [py, str(self.repo_root / "scripts" / "run_step08_live.py"), "--demo"]
        raise ValueError(f"Unsupported task_id {task_id!r}. Allowed: {ALLOWED_TASKS}")

    def _stream_task_output(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                with self._lock:
                    self._task_logs.append(line)
            rc = proc.wait()
            with self._lock:
                if self._task_proc is proc:
                    self._task_exit_code = int(rc)
                    if self._task_status == "RUNNING":
                        self._task_status = "SUCCESS" if rc == 0 else "FAILED"
                    self._task_proc = None
        except Exception as exc:
            with self._lock:
                self._task_logs.append(f"[Hub Runner Error] {exc}")
                if self._task_proc is proc:
                    self._task_status = "FAILED"
                    self._task_proc = None

    def start_task(self, task_id: str) -> dict[str, Any]:
        """Start one whitelisted background task cleanly, streaming logs to `/hub`."""
        tid = str(task_id or "").strip()
        if tid not in ALLOWED_TASKS:
            raise ValueError(f"Invalid task_id {tid!r}. Must be one of {ALLOWED_TASKS}.")
        cmd = self._build_task_command(tid)

        with self._lock:
            if self._task_proc is not None and self._task_proc.poll() is None:
                raise RuntimeError(
                    f"Task '{self._task_name}' is already running. Stop it before starting another."
                )
            self._task_logs.clear()
            self._task_logs.append(f"$ {' '.join(cmd)}")
            self._task_name = tid
            self._task_status = "RUNNING"
            self._task_exit_code = None

            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=self._creation_flags(),
            )
            self._task_proc = proc

        th = threading.Thread(target=self._stream_task_output, args=(proc,), daemon=True)
        th.start()
        return {"ok": True, "task_id": tid, "status": "RUNNING"}

    def stop_task(self) -> dict[str, Any]:
        """Terminate currently running background Hub task if any."""
        with self._lock:
            proc = self._task_proc
            if proc is None or proc.poll() is not None:
                return {"ok": True, "stopped": False, "status": self._task_status}
            self._task_status = "STOPPED"
            self._task_logs.append("[Hub] Task stopped by user.")

        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        with self._lock:
            self._task_proc = None
        return {"ok": True, "stopped": True, "status": "STOPPED"}

    def clear_logs(self) -> dict[str, Any]:
        with self._lock:
            self._task_logs.clear()
        return {"ok": True}

    def open_folder(self, folder_id: str, *, dry_run: bool = False) -> dict[str, Any]:
        """Open a strictly whitelisted project directory in the OS file explorer."""
        fid = str(folder_id or "").strip().lower()
        mapping = {
            "results": self.repo_root / "results",
            "figures": self.repo_root / "figures",
            "docs": self.repo_root / "docs",
            "root": self.repo_root,
        }
        target = mapping.get(fid)
        if target is None:
            raise ValueError(f"Unsupported folder {fid!r}. Allowed: {ALLOWED_FOLDERS}.")
        if not target.exists():
            raise ValueError(f"Target folder does not exist: {target}")
        if not dry_run and hasattr(os, "startfile"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        return {"ok": True, "folder": fid, "path": str(target)}

    def get_status(self) -> dict[str, Any]:
        """Return website preview, running task, logs, and cached host telemetry."""
        host_info = self._get_host_telemetry()
        with self._lock:
            site_up = self._is_site_running_locked()
            task_running = self._task_proc is not None and self._task_proc.poll() is None
            return {
                "site_available": self.site_dir.is_dir(),
                "site_running": site_up,
                "site_url": "http://127.0.0.1:8080/",
                "live_url": "https://trustfed.naimurrashid.dev/",
                "task": {
                    "name": self._task_name,
                    "status": "RUNNING" if task_running else self._task_status,
                    "exit_code": self._task_exit_code,
                    "logs": list(self._task_logs),
                },
                "host": host_info,
            }

    def close(self) -> None:
        """Stop all Hub child processes cleanly on server shutdown."""
        try:
            self.stop_site()
        except Exception:
            pass
        try:
            self.stop_task()
        except Exception:
            pass


__all__ = ["ALLOWED_FOLDERS", "ALLOWED_TASKS", "HubManager"]
