(() => {
  const $ = (id) => document.getElementById(id);
  let presenterPin = "";
  let siteRunning = false;
  let joinUrl = "";
  let shutdownDone = false;

  function setBanner(msg, isErr = false) {
    const el = $("hub-banner");
    el.textContent = msg;
    el.style.color = isErr ? "#fb7185" : "#34d399";
  }

  async function postJson(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function taskPillClass(st) {
    if (st === "RUNNING") return "pill pill-warn";
    if (st === "SUCCESS") return "pill pill-live";
    if (st === "FAILED") return "pill pill-danger";
    return "pill pill-muted";
  }

  async function refreshStatus() {
    if (shutdownDone || document.hidden) return;
    try {
      const res = await fetch("/api/hub/status");
      if (!res.ok) return;
      const data = await res.json();
      const host = data.host || {};
      const arena = data.arena || {};
      const task = data.task || {};

      presenterPin = arena.presenter_pin || presenterPin;
      joinUrl = arena.join_url || "";
      siteRunning = Boolean(data.site_running);

      $("t-ram").textContent = `${Number(host.host_ram_available_gb || 0).toFixed(1)} GB`;
      $("t-cpu").textContent = `${Number(host.host_cpu_pct || 0).toFixed(0)}%`;
      $("t-vm").textContent = arena.vm_connected
        ? "LIVE BRIDGE"
        : host.vm_running
          ? "RUNNING"
          : host.vmrun_available
            ? "STOPPED"
            : "UNAVAILABLE";
      $("t-ip").textContent = arena.lan_ip || "127.0.0.1";
      $("t-phones").textContent = `${arena.taken_slots || 0}/${arena.total_slots || 4}`;
      $("t-pin").textContent = presenterPin || "----";

      const arenaPill = $("c-arena-pill");
      arenaPill.textContent = arena.execution_mode === "LIVE_VM" ? "LIVE VM MININET" : "LOCAL ENGINE";
      arenaPill.className = arena.execution_mode === "LIVE_VM" ? "pill pill-live" : "pill pill-local";
      if (joinUrl) $("c-join-url").textContent = joinUrl;
      $("c-slots").textContent = `${arena.taken_slots || 0} / ${arena.total_slots || 4} Claimed`;
      $("c-spec").textContent = String(arena.spectator_count || 0);

      const sitePill = $("c-site-pill");
      const siteBtn = $("btn-site-toggle");
      sitePill.textContent = siteRunning ? "RUNNING :8080" : "OFFLINE STOPPED";
      sitePill.className = siteRunning ? "pill pill-live" : "pill pill-muted";
      siteBtn.textContent = siteRunning ? "Stop Offline (:8080)" : "Start & Open (:8080)";

      const vmPill = $("c-vm-pill");
      vmPill.textContent = arena.vm_connected ? "LIVE_VM ACTIVE" : host.vm_running ? "VM BOOTED" : "STOPPED";
      vmPill.className = arena.vm_connected ? "pill pill-live" : host.vm_running ? "pill pill-warn" : "pill pill-muted";
      $("c-vm-desc").textContent = host.guard_reason || "VMware crash-guarded runner ready.";

      const tStatus = task.status || "IDLE";
      const taskPill = $("c-task-pill");
      taskPill.textContent = tStatus;
      taskPill.className = taskPillClass(tStatus);
      $("console-task-name").textContent = task.name ? `${task.name} (${tStatus})` : "No active task";
      const outEl = $("console-output");
      const lines = task.logs || [];
      outEl.textContent = lines.length ? lines.join("\n") : "Ready.";
      outEl.scrollTop = outEl.scrollHeight;
    } catch (_) {}
  }

  $("btn-copy-mob").addEventListener("click", async () => {
    if (!joinUrl) return;
    try {
      await navigator.clipboard.writeText(joinUrl);
      setBanner(`Copied Mobile Join URL: ${joinUrl}`);
    } catch (_) {
      setBanner(joinUrl);
    }
  });

  $("btn-site-toggle").addEventListener("click", async () => {
    try {
      if (siteRunning) {
        await postJson("/api/hub/site/stop");
        setBanner("Stopped local Thesis Website preview.");
      } else {
        const res = await postJson("/api/hub/site/start");
        setBanner(`Serving local Thesis Website at ${res.site_url}`);
        window.open(res.site_url, "_blank", "noopener");
      }
      refreshStatus();
    } catch (err) {
      setBanner(err.message, true);
    }
  });

  $("btn-vm-prep").addEventListener("click", async () => {
    setBanner("Checking RAM guards & starting Ubuntu 22.04 Live Mininet Arena...");
    try {
      await postJson("/api/arena/vm/prepare", { pin: presenterPin });
      setBanner("Ubuntu VM Arena Daemon launching (status flips to LIVE_VM once ready).");
      refreshStatus();
    } catch (err) {
      setBanner(err.message, true);
    }
  });

  $("btn-vm-halt").addEventListener("click", async () => {
    try {
      await postJson("/api/arena/vm/stop", { pin: presenterPin });
      setBanner("Ubuntu VM suspended cleanly; RAM reclaimed.");
      refreshStatus();
    } catch (err) {
      setBanner(err.message, true);
    }
  });

  async function launchTask(taskId, label) {
    try {
      await postJson("/api/hub/task/start", { task_id: taskId });
      setBanner(`Started background task: ${label}`);
      refreshStatus();
    } catch (err) {
      setBanner(err.message, true);
    }
  }

  $("btn-lan-smoke").addEventListener("click", () => launchTask("lan_smoke", "1-Laptop mTLS Smoke"));
  $("btn-lan-agg").addEventListener("click", () => launchTask("lan_aggregator", "3-Laptop Aggregator"));
  $("btn-make-check").addEventListener("click", () => launchTask("make_check", "make.cmd check (Tests)"));
  $("btn-quick-demo").addEventListener("click", () => launchTask("quick_demo", "CLI Quick Demo"));

  $("btn-task-stop").addEventListener("click", async () => {
    try {
      await postJson("/api/hub/task/stop");
      setBanner("Stopped active task.");
      refreshStatus();
    } catch (err) {
      setBanner(err.message, true);
    }
  });

  $("btn-task-clear").addEventListener("click", async () => {
    try {
      await postJson("/api/hub/task/clear");
      refreshStatus();
    } catch (_) {}
  });

  document.querySelectorAll(".btn-folder").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await postJson("/api/hub/open-folder", { folder: btn.dataset.folder });
        setBanner(`Opened folder: ${res.path}`);
      } catch (err) {
        setBanner(err.message, true);
      }
    });
  });

  $("btn-shutdown").addEventListener("click", async () => {
    try {
      shutdownDone = true;
      await postJson("/api/hub/shutdown");
      setBanner("TrustFed-SDN server shut down cleanly. You may close this window.");
    } catch (err) {
      setBanner(err.message, true);
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshStatus();
  });

  refreshStatus();
  setInterval(refreshStatus, 2000);
})();
