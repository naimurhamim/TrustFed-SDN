(() => {
  const $ = (id) => document.getElementById(id);
  const KEY_NAME = "tf_arena_name";
  const KEY_TOKEN = "tf_arena_token";
  const KEY_ROLE = "tf_arena_role";

  let sessionToken = localStorage.getItem(KEY_TOKEN) || "";
  let currentRole = localStorage.getItem(KEY_ROLE) || "";
  let currentName = localStorage.getItem(KEY_NAME) || "";
  let lastSnapshot = null;

  if (currentName) {
    $("name-input").value = currentName;
  }

  function showToast(msg, isErr = false) {
    const el = $("m-toast");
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

  function setActiveView(viewId) {
    for (const id of ["view-picker", "view-tenant", "view-attacker", "view-spectator"]) {
      $(id).classList.toggle("hidden", id !== viewId);
    }
  }

  function renderLogs(el, logs) {
    el.replaceChildren();
    if (!logs || logs.length === 0) {
      const d = document.createElement("div");
      d.className = "log-line";
      d.textContent = "Waiting for live actions...";
      el.appendChild(d);
      return;
    }
    for (const item of logs) {
      const d = document.createElement("div");
      d.className = "log-line";
      d.textContent = `[${item.ts || "--:--:--"}] ${item.message || ""}`;
      el.appendChild(d);
    }
  }

  function renderRolePicker(snap) {
    const wrap = $("role-cards");
    wrap.replaceChildren();
    for (const slot of snap.slots || []) {
      const btn = document.createElement("button");
      btn.className = "role-btn";
      btn.disabled = Boolean(slot.taken);

      const left = document.createElement("div");
      const title = document.createElement("div");
      title.className = "role-btn-title";
      title.textContent = slot.title;
      const sub = document.createElement("div");
      sub.className = "role-btn-sub";
      sub.textContent = `${slot.subnet} · ${slot.specialty}`;
      left.append(title, sub);

      const badge = document.createElement("span");
      badge.className = slot.taken ? "pill pill-muted" : "pill pill-live";
      badge.textContent = slot.taken ? `Taken: ${slot.owner_name}` : "Available";

      btn.append(left, badge);
      btn.addEventListener("click", () => claimRole(slot.role_id));
      wrap.appendChild(btn);
    }
  }

  function renderTenantView(snap, slot) {
    $("t-role-title").textContent = `${slot.title} (${slot.owner_name || currentName})`;
    $("t-net-info").textContent = `${slot.ben_ip} (${slot.switch}) · ${slot.subnet}`;
    const pill = $("t-status-pill");
    pill.textContent = slot.status;
    pill.className = slot.insider_enabled ? "pill pill-danger" : "pill pill-live";

    $("t-loss").textContent = `${Number(slot.benign_loss_pct || 0).toFixed(1)}%`;
    $("t-verdict").textContent = slot.last_verdict || "IDLE";
    $("t-fl-round").textContent = String(snap.fl_round || 0);

    $("chk-insider").checked = Boolean(slot.insider_enabled);
    if (slot.insider_poison_type) {
      $("sel-poison").value = slot.insider_poison_type;
    }
    document.querySelectorAll(".btn-insider-atk").forEach((b) => {
      b.disabled = !slot.insider_enabled;
    });
    renderLogs($("t-logs"), slot.logs || []);
  }

  function renderAttackerView(snap, slot) {
    $("rt-owner").textContent = `Red-Team Operator: ${slot.owner_name || currentName}`;
    renderLogs($("rt-logs"), slot.logs && slot.logs.length ? slot.logs : snap.global_logs || []);
  }

  function renderSpectatorView(snap) {
    $("sp-name").textContent = `Spectator: ${currentName || "Viewer"}`;
    const list = $("sp-slots");
    list.replaceChildren();
    for (const s of snap.slots || []) {
      const row = document.createElement("div");
      row.className = "sp-row";
      const left = document.createElement("span");
      left.textContent = `${s.short_label} (${s.owner_name || "Vacant"})`;
      const right = document.createElement("span");
      right.className = "pill pill-muted";
      right.textContent = s.last_verdict || s.status;
      row.append(left, right);
      list.appendChild(row);
    }
    if (snap.latest_fl) {
      const fl = snap.latest_fl;
      $("sp-fl").textContent =
        `Round #${fl.round}: Accepted=${(fl.accepted_clients || []).length}, ` +
        `Rejected=[${(fl.rejected_clients || []).join(", ")}], SecAgg=${fl.secagg_verified}`;
    } else {
      $("sp-fl").textContent = "No FL rounds executed yet.";
    }
    renderLogs($("sp-logs"), snap.global_logs || []);
  }

  function clearSessionToPicker(reason) {
    localStorage.removeItem(KEY_ROLE);
    localStorage.removeItem(KEY_TOKEN);
    currentRole = "";
    sessionToken = "";
    setActiveView("view-picker");
    if (reason) showToast(reason, true);
  }

  function renderSnapshot(snap) {
    lastSnapshot = snap;
    const mPill = $("m-mode-pill");
    if (snap.execution_mode === "LIVE_VM") {
      mPill.textContent = "LIVE VM";
      mPill.className = "pill pill-live";
    } else {
      mPill.textContent = "LOCAL ENGINE";
      mPill.className = "pill pill-local";
    }

    if (!currentRole || !sessionToken) {
      setActiveView("view-picker");
      renderRolePicker(snap);
      return;
    }

    if (currentRole === "spectator") {
      setActiveView("view-spectator");
      renderSpectatorView(snap);
      return;
    }

    const mySlot = (snap.slots || []).find((s) => s.role_id === currentRole);
    if (!mySlot || !mySlot.taken) {
      clearSessionToPicker("Your role was released by Presenter. Pick a role again.");
      renderRolePicker(snap);
      return;
    }

    if (currentRole === "red_team_attacker") {
      setActiveView("view-attacker");
      renderAttackerView(snap, mySlot);
    } else {
      setActiveView("view-tenant");
      renderTenantView(snap, mySlot);
    }
  }

  async function claimRole(roleId) {
    const name = ($("name-input").value || "").trim();
    if (!name) {
      showToast("Please enter your name first.", true);
      $("name-input").focus();
      return;
    }
    try {
      const res = await postJson("/api/arena/join", {
        role_id: roleId,
        display_name: name,
        session_token: sessionToken || undefined,
      });
      currentName = res.display_name;
      currentRole = res.role_id;
      sessionToken = res.session_token;
      localStorage.setItem(KEY_NAME, currentName);
      localStorage.setItem(KEY_ROLE, currentRole);
      localStorage.setItem(KEY_TOKEN, sessionToken);
      showToast(`Connected as ${currentName} (${currentRole}).`);
      renderSnapshot(res.snapshot);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function leaveRole() {
    if (sessionToken) {
      try {
        await postJson("/api/arena/leave", { session_token: sessionToken });
      } catch (_) {}
    }
    clearSessionToPicker("Left role.");
    if (lastSnapshot) renderRolePicker(lastSnapshot);
  }

  $("btn-spectator").addEventListener("click", () => claimRole("spectator"));
  $("btn-t-leave").addEventListener("click", leaveRole);
  $("btn-rt-leave").addEventListener("click", leaveRole);
  $("btn-sp-leave").addEventListener("click", leaveRole);

  $("btn-t-normal").addEventListener("click", async () => {
    try {
      const res = await postJson("/api/arena/action/normal", { session_token: sessionToken });
      showToast(`Benign traffic OK (${res.mode_used})`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  async function syncInsider() {
    try {
      const enabled = $("chk-insider").checked;
      const poison = $("sel-poison").value;
      const res = await postJson("/api/arena/insider", {
        session_token: sessionToken,
        enabled,
        poison_type: poison,
      });
      showToast(enabled ? `Insider Mode ON (${poison})` : "Insider Mode OFF (Honest)");
      renderSnapshot(res.snapshot);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  $("chk-insider").addEventListener("change", syncInsider);
  $("sel-poison").addEventListener("change", () => {
    if ($("chk-insider").checked) syncInsider();
  });

  document.querySelectorAll(".btn-insider-atk").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await postJson("/api/arena/action/attack", {
          session_token: sessionToken,
          attack_type: btn.dataset.atk,
        });
        showToast(res.outcome.summary || "Insider attack mitigated");
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  document.querySelectorAll(".btn-rt-atk").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const res = await postJson("/api/arena/action/attack", {
          session_token: sessionToken,
          attack_type: btn.dataset.atk,
          target_tenant: $("sel-target").value,
        });
        showToast(res.outcome.summary || "Attack executed");
      } catch (err) {
        showToast(err.message, true);
      }
    });
  });

  async function init() {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
    try {
      const res = await fetch("/api/arena/state");
      const snap = await res.json();
      if (currentRole && sessionToken && currentName) {
        // Attempt idempotent re-sync if server restarted or session survived
        try {
          const rejoined = await postJson("/api/arena/join", {
            role_id: currentRole,
            display_name: currentName,
            session_token: sessionToken,
          });
          renderSnapshot(rejoined.snapshot);
        } catch (_) {
          clearSessionToPicker("Previous role unavailable; please select a role.");
          renderRolePicker(snap);
        }
      } else {
        renderSnapshot(snap);
      }
    } catch (err) {
      showToast(`Connection failed: ${err.message}`, true);
    }

    const es = new EventSource("/api/arena/events");
    const onState = (ev) => {
      try {
        renderSnapshot(JSON.parse(ev.data));
      } catch (_) {}
    };
    es.addEventListener("snapshot", onState);
    es.addEventListener("state", onState);
  }

  init();
})();
