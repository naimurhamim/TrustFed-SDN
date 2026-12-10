(() => {
  const $ = (id) => document.getElementById(id);
  let lastSnapshot = null;

  function getPin() {
    return ($("pin-input").value || "").trim();
  }

  function showToast(msg, isError = false) {
    const el = $("global-toast");
    el.textContent = msg;
    el.style.color = isError ? "#fb7185" : "#34d399";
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

  function appendLogLines(container, logs) {
    container.replaceChildren();
    if (!logs || logs.length === 0) {
      const empty = document.createElement("div");
      empty.className = "log-line lvl-info";
      empty.textContent = "No events yet.";
      container.appendChild(empty);
      return;
    }
    for (const item of logs) {
      const row = document.createElement("div");
      const lvl = item.level || "info";
      row.className = `log-line lvl-${lvl}`;
      const ts = document.createElement("span");
      ts.className = "log-ts";
      ts.textContent = `[${item.ts || "--:--:--"}]`;
      row.appendChild(ts);
      row.appendChild(document.createTextNode(item.message || ""));
      container.appendChild(row);
    }
  }

  function statusPillClass(status) {
    if (status === "ONLINE") return "pill pill-live";
    if (status === "INSIDER_ROGUE" || status === "ACTIVE_ATTACK") return "pill pill-danger";
    if (status === "MITIGATED") return "pill pill-local";
    return "pill pill-muted";
  }

  function renderSlots(slots) {
    const grid = $("slots-grid");
    grid.replaceChildren();
    for (const s of slots) {
      const card = document.createElement("article");
      const extraClass = s.insider_enabled
        ? "is-rogue"
        : s.role_id === "red_team_attacker"
          ? "is-attacker"
          : s.status === "MITIGATED"
            ? "is-mitigated"
            : "";
      card.className = `slot-card ${extraClass}`;

      const head = document.createElement("div");
      head.className = "slot-head";

      const left = document.createElement("div");
      const title = document.createElement("div");
      title.className = "slot-title";
      title.textContent = s.title;
      const owner = document.createElement("div");
      owner.className = `slot-owner ${s.taken ? "claimed" : ""}`;
      owner.textContent = s.taken
        ? `Connected: ${s.owner_name}`
        : "Available — scan QR on mobile to claim";
      left.append(title, owner);

      const right = document.createElement("div");
      right.className = "slot-head-right";
      const badge = document.createElement("span");
      badge.className = statusPillClass(s.status);
      badge.textContent = s.status;
      right.appendChild(badge);

      const relBtn = document.createElement("button");
      relBtn.className = "btn btn-xs btn-outline";
      relBtn.textContent = "Release";
      relBtn.disabled = !s.taken;
      relBtn.addEventListener("click", async () => {
        try {
          await postJson("/api/arena/release", { role_id: s.role_id, pin: getPin() });
          showToast(`Released ${s.short_label}.`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
      right.appendChild(relBtn);
      head.append(left, right);

      const meta = document.createElement("div");
      meta.className = "meta-row";
      const chips = [
        ["Switch", s.switch],
        ["Subnet", s.subnet],
        ["Benign IP", s.ben_ip],
        ["Benign Loss", `${Number(s.benign_loss_pct || 0).toFixed(1)}%`],
        ["Verdict", s.last_verdict || "IDLE"],
      ];
      if (s.insider_enabled) {
        chips.push(["Insider", s.insider_poison_type || "scaling"]);
      }
      for (const [k, v] of chips) {
        const c = document.createElement("span");
        c.className = "chip";
        c.appendChild(document.createTextNode(`${k}: `));
        const b = document.createElement("strong");
        b.textContent = String(v);
        c.appendChild(b);
        meta.appendChild(c);
      }

      const ovs = document.createElement("div");
      ovs.className = "ovs-box";
      ovs.textContent =
        s.active_ovs_rules && s.active_ovs_rules.length > 0
          ? s.active_ovs_rules[s.active_ovs_rules.length - 1]
          : `No active drop rules on ${s.switch} (normal forwarding)`;

      const logs = document.createElement("div");
      logs.className = "log-box";
      appendLogLines(logs, s.logs);

      card.append(head, meta, ovs, logs);
      grid.appendChild(card);
    }
  }

  function renderFL(snap) {
    $("fl-round-badge").textContent = `Round ${snap.fl_round || 0}`;
    const banner = $("s02-banner");
    if (snap.honest_majority_warning) {
      banner.textContent =
        "S-02 HONEST-MAJORITY BOUNDARY WARNING: >= 2/3 tenants have Insider Mode ON — honest majority broken! PKI / Root Trust required.";
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    const box = $("fl-summary-grid");
    box.replaceChildren();
    const fl = snap.latest_fl;
    if (!fl) {
      const empty = document.createElement("div");
      empty.className = "fl-empty";
      empty.textContent =
        "No FL rounds executed yet. Toggle Insider Mode on a tenant phone or click Run FL Round.";
      box.appendChild(empty);
      return;
    }

    const stats = [
      ["Accepted Tenants", (fl.accepted_clients || []).join(", ") || "None"],
      ["Rejected (Cosine)", (fl.rejected_clients || []).join(", ") || "None"],
      ["TrustFed Alignment", `${Number(fl.cosine_alignment_trustfed || 0).toFixed(4)}`],
      ["Naive FedAvg Align", `${Number(fl.cosine_alignment_fedavg || 0).toFixed(4)}`],
      [
        "SecAgg Proof",
        fl.secagg_verified
          ? `VERIFIED (${fl.verify_ms || 0} ms)`
          : `REJECTED (${fl.secagg_reason || "tamper"})`,
      ],
      ["Merkle Root", fl.merkle_root_hex || "n/a"],
    ];
    for (const [k, v] of stats) {
      const item = document.createElement("div");
      item.className = "fl-stat";
      const kEl = document.createElement("div");
      kEl.className = "k";
      kEl.textContent = k;
      const vEl = document.createElement("div");
      vEl.className = "v";
      vEl.textContent = v;
      item.append(kEl, vEl);
      box.appendChild(item);
    }
  }

  function renderSnapshot(snap) {
    lastSnapshot = snap;
    const modeEl = $("mode-pill");
    if (snap.execution_mode === "LIVE_VM") {
      modeEl.textContent = "LIVE VM MININET";
      modeEl.className = "pill pill-live";
    } else {
      modeEl.textContent = "LOCAL REAL ENGINE";
      modeEl.className = "pill pill-local";
    }

    $("spectator-pill").textContent = `${snap.spectator_count || 0} Spectators`;
    if (snap.join_url) {
      $("join-url-code").textContent = snap.join_url;
    }
    if (snap.presenter_pin && !$("pin-input").value) {
      $("pin-input").value = snap.presenter_pin;
      $("pin-hint").textContent = `Presenter PIN: ${snap.presenter_pin}`;
    }

    renderSlots(snap.slots || []);
    appendLogLines($("global-log-list"), snap.global_logs || []);
    renderFL(snap);
  }

  async function init() {
    try {
      const res = await fetch("/api/arena/state?include_pin=1");
      const snap = await res.json();
      renderSnapshot(snap);
    } catch (err) {
      showToast(`Failed to load arena state: ${err.message}`, true);
    }

    const es = new EventSource("/api/arena/events");
    const onState = (ev) => {
      try {
        const snap = JSON.parse(ev.data);
        if (lastSnapshot && lastSnapshot.join_url && !snap.join_url) {
          snap.join_url = lastSnapshot.join_url;
        }
        renderSnapshot(snap);
      } catch (_) {}
    };
    es.addEventListener("snapshot", onState);
    es.addEventListener("state", onState);
    es.onerror = () => showToast("Reconnecting live SSE stream...", true);
  }

  $("btn-copy-url").addEventListener("click", async () => {
    const url = $("join-url-code").textContent;
    try {
      await navigator.clipboard.writeText(url);
      showToast(`Copied ${url}`);
    } catch (_) {
      showToast(url);
    }
  });

  $("btn-normal-all").addEventListener("click", async () => {
    try {
      const data = await postJson("/api/arena/action/normal", { pin: getPin() });
      showToast(`Normal traffic OK (${data.mode_used})`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-fl-round").addEventListener("click", async () => {
    try {
      const data = await postJson("/api/arena/action/fl-round", { pin: getPin() });
      const rs = data.round_summary;
      showToast(`FL Round #${rs.round} done (SecAgg verified=${rs.secagg_verified})`);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-reset").addEventListener("click", async () => {
    try {
      await postJson("/api/arena/reset", { pin: getPin(), release_slots: false });
      showToast("Arena OVS rules & logs reset.");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-vm-prepare").addEventListener("click", async () => {
    showToast("Checking host safety & starting Ubuntu VM Mininet Arena...");
    try {
      const data = await postJson("/api/arena/vm/prepare", { pin: getPin() });
      showToast("Ubuntu VM Arena Daemon launching (badge flips to LIVE VM MININET once ready).");
      if (data.snapshot) renderSnapshot(data.snapshot);
    } catch (err) {
      showToast(`VM unavailable — staying on LOCAL REAL ENGINE (${err.message})`, true);
    }
  });

  $("btn-vm-stop").addEventListener("click", async () => {
    try {
      await postJson("/api/arena/vm/stop", { pin: getPin() });
      showToast("Ubuntu VM suspended cleanly.");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  init();
})();
