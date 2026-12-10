// ============================================================================
// TrustFed-SDN — Shared Website-Parity Theme, Ambient Logo Canvas & Mini-Robot
// Runs identically across Control Hub (/hub), Live Arena (/arena),
// Mobile Controller (/mobile), and Visual Studio (/).
// ============================================================================

(function () {
  const html = document.documentElement;
  const brandLogos = () => document.querySelectorAll("[data-brand-logo]");

  function applyTheme(theme) {
    const clean = theme === "light" ? "light" : "dark";
    html.setAttribute("data-theme", clean);
    const src = clean === "light" ? "images/logo-gradient.png" : "images/logo.png";
    brandLogos().forEach((img) => {
      img.src = src;
    });
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute("content", clean === "light" ? "#FBF7EC" : "#090B10");
    }
    return clean;
  }

  function initThemeSync() {
    const initial = localStorage.getItem("theme") || html.getAttribute("data-theme") || "dark";
    applyTheme(initial);

    const btn = document.getElementById("themeToggleBtn");
    if (btn && !btn.dataset.themeBound) {
      btn.dataset.themeBound = "1";
      btn.addEventListener("click", () => {
        const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
        localStorage.setItem("theme", next);
        applyTheme(next);
      });
    }

    window.addEventListener("storage", (e) => {
      if (e.key === "theme" && e.newValue) {
        applyTheme(e.newValue);
      }
    });
  }

  /* ---------- Ambient Floating Brand Logos Canvas ---------- */
  function initAmbientCanvas() {
    const canvas = document.getElementById("ambientCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let width = 0;
    let height = 0;
    let dpr = 1;
    let logos = [];
    let dots = [];
    let animId = null;
    const mouse = { targetX: 0, targetY: 0, currentX: 0, currentY: 0 };

    const darkLogo = new Image();
    darkLogo.src = "images/logo-glow.png";
    const lightLogo = new Image();
    lightLogo.src = "images/logo-ash.png";
    const baseLogo = new Image();
    baseLogo.src = "images/logo.png";

    function isLight() {
      return html.getAttribute("data-theme") === "light";
    }

    function makeLogo(bx, by, cat, depth) {
      let baseSize = 36;
      let darkAlpha = 0.5;
      let lightAlpha = 0.12;
      if (cat === "large") {
        baseSize = 76 + Math.random() * 18;
        darkAlpha = 0.65;
        lightAlpha = 0.14;
      } else if (cat === "medium") {
        baseSize = 44 + Math.random() * 16;
        darkAlpha = 0.52;
        lightAlpha = 0.11;
      } else {
        baseSize = 24 + Math.random() * 10;
        darkAlpha = 0.36;
        lightAlpha = 0.09;
      }
      return {
        x: bx,
        y: by,
        size: baseSize * dpr,
        vx: (Math.random() - 0.5) * 0.18 * dpr,
        vy: (Math.random() - 0.5) * 0.15 * dpr,
        seed: Math.random() * 100,
        floatSpeed: 0.009 + Math.random() * 0.006,
        swaySpeed: 0.005 + Math.random() * 0.005,
        swayAmp: 0.05 + Math.random() * 0.04,
        depth,
        darkAlpha,
        lightAlpha,
        pulseOffset: Math.random() * Math.PI * 2,
      };
    }

    function resize() {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = canvas.width = Math.max(window.innerWidth, 320) * dpr;
      height = canvas.height = Math.max(window.innerHeight, 320) * dpr;
    }

    function seed() {
      logos = [];
      dots = [];
      const mobile = width < 768 * dpr;
      if (mobile) {
        logos.push(makeLogo(width * 0.16, height * 0.24, "medium", 0.65));
        logos.push(makeLogo(width * 0.84, height * 0.72, "medium", 0.75));
        logos.push(makeLogo(width * 0.82, height * 0.20, "small", 0.5));
      } else {
        logos.push(makeLogo(width * 0.09, height * 0.38, "large", 0.95));
        logos.push(makeLogo(width * 0.91, height * 0.62, "large", 1.0));
        logos.push(makeLogo(width * 0.24, height * 0.18, "medium", 0.75));
        logos.push(makeLogo(width * 0.78, height * 0.22, "medium", 0.75));
        logos.push(makeLogo(width * 0.18, height * 0.80, "small", 0.6));
        logos.push(makeLogo(width * 0.82, height * 0.82, "small", 0.6));
      }

      const dotCount = mobile ? 14 : 26;
      for (let i = 0; i < dotCount; i += 1) {
        dots.push({
          x: Math.random() * width,
          y: Math.random() * height,
          vx: (Math.random() - 0.5) * 0.24 * dpr,
          vy: -(0.16 + Math.random() * 0.32) * dpr,
          r: (1.0 + Math.random() * 1.4) * dpr,
          alpha: 0.16 + Math.random() * 0.38,
          twinkle: Math.random() * Math.PI * 2,
        });
      }
    }

    window.addEventListener(
      "mousemove",
      (e) => {
        mouse.targetX = (e.clientX / Math.max(window.innerWidth, 1) - 0.5) * 20;
        mouse.targetY = (e.clientY / Math.max(window.innerHeight, 1) - 0.5) * 20;
      },
      { passive: true }
    );

    function render(ts) {
      if (document.hidden) {
        if (!prefersReducedMotion) animId = requestAnimationFrame(render);
        return;
      }

      const light = isLight();
      ctx.clearRect(0, 0, width, height);
      mouse.currentX += (mouse.targetX - mouse.currentX) * 0.05;
      mouse.currentY += (mouse.targetY - mouse.currentY) * 0.05;

      dots.forEach((p) => {
        p.x += p.vx;
        p.y += p.vy;
        p.twinkle += 0.02;
        if (p.y < -12 * dpr) {
          p.y = height + 10 * dpr;
          p.x = Math.random() * width;
        }
        if (p.x < -12 * dpr) p.x = width + 10 * dpr;
        if (p.x > width + 12 * dpr) p.x = -10 * dpr;

        ctx.beginPath();
        ctx.arc(p.x, p.y, light ? p.r * 0.85 : p.r, 0, Math.PI * 2);
        if (light) {
          ctx.fillStyle = `rgba(122, 110, 92, ${p.alpha * 0.26})`;
          ctx.shadowBlur = 0;
        } else {
          const curA = p.alpha * (0.6 + 0.4 * Math.sin(p.twinkle));
          ctx.fillStyle = `rgba(244, 63, 94, ${curA})`;
          ctx.shadowColor = `rgba(244, 63, 94, ${curA * 0.7})`;
          ctx.shadowBlur = 5 * dpr;
        }
        ctx.fill();
        ctx.shadowBlur = 0;
      });

      const img = light
        ? lightLogo.complete && lightLogo.naturalWidth > 0
          ? lightLogo
          : baseLogo
        : darkLogo.complete && darkLogo.naturalWidth > 0
          ? darkLogo
          : baseLogo;

      logos.forEach((l) => {
        l.x += l.vx;
        l.y += l.vy;
        if (l.x < width * 0.04) l.vx = Math.abs(l.vx);
        if (l.x > width * 0.96) l.vx = -Math.abs(l.vx);
        if (l.y < height * 0.06) l.vy = Math.abs(l.vy);
        if (l.y > height * 0.94) l.vy = -Math.abs(l.vy);

        l.seed += l.floatSpeed;
        const ox = Math.cos(l.seed * 0.75) * 4 * l.depth * dpr;
        const oy = Math.sin(l.seed) * 6 * l.depth * dpr;
        const px = l.x + ox + mouse.currentX * l.depth * dpr;
        const py = l.y + oy + mouse.currentY * l.depth * dpr;
        const sway = Math.sin(ts * l.swaySpeed * 0.05) * l.swayAmp;

        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(sway);
        const half = l.size / 2;

        if (light) {
          ctx.globalAlpha = l.lightAlpha;
          ctx.shadowBlur = 0;
          if (img.complete && img.naturalWidth > 0) {
            ctx.drawImage(img, -half, -half, l.size, l.size);
          }
        } else {
          const pulse = Math.sin(ts * 0.0025 + l.pulseOffset) * 0.14 + 0.86;
          ctx.globalAlpha = l.darkAlpha * pulse;
          const grad = ctx.createRadialGradient(0, 0, half * 0.2, 0, 0, half * 1.3);
          grad.addColorStop(0, `rgba(244, 63, 94, ${0.18 * ctx.globalAlpha})`);
          grad.addColorStop(1, "transparent");
          ctx.beginPath();
          ctx.arc(0, 0, half * 1.3, 0, Math.PI * 2);
          ctx.fillStyle = grad;
          ctx.fill();
          ctx.shadowColor = `rgba(244, 63, 94, ${0.55 * ctx.globalAlpha})`;
          ctx.shadowBlur = 12 * dpr;
          if (img.complete && img.naturalWidth > 0) {
            ctx.drawImage(img, -half, -half, l.size, l.size);
          }
          ctx.shadowBlur = 0;
        }
        ctx.restore();
      });

      if (!prefersReducedMotion) {
        animId = requestAnimationFrame(render);
      }
    }

    function start() {
      resize();
      seed();
      if (animId) cancelAnimationFrame(animId);
      if (prefersReducedMotion) {
        render(0);
      } else {
        animId = requestAnimationFrame(render);
      }
    }

    window.addEventListener("resize", start);
    start();
  }

  /* ---------- Interactive Autonomous Mini-Robot Companion ---------- */
  function initMiniRobot() {
    if (document.body.dataset.enableRobot !== "true") return;
    if (document.getElementById("miniRobotWidget")) return;

    const markup = `
      <div id="miniRobotWidget" class="mini-robot" role="button" tabindex="0" aria-label="Interactive TrustFed Mini-Robot Companion — drag to move or tap to interact">
        <div id="robotBubble" class="robot-bubble" role="status" aria-live="polite"></div>
        <div id="robotSparks" class="robot-sparks" aria-hidden="true"></div>
        <svg class="robot-svg" viewBox="0 0 120 136" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <ellipse class="robot-shadow" cx="60" cy="128" rx="22" ry="4.5" />
          <g class="robot-chassis">
            <circle class="robot-antenna-halo" cx="60" cy="9" r="7.5" />
            <line class="robot-antenna-stem" x1="60" y1="21" x2="60" y2="11" stroke-width="2.4" stroke-linecap="round" />
            <circle class="robot-antenna-bulb" cx="60" cy="9" r="3.8" />
            <path class="robot-arm arm-left" d="M 35 84 C 23 86, 19 96, 24 103" fill="none" stroke-width="5.5" stroke-linecap="round" />
            <path class="robot-arm arm-right" d="M 85 84 C 97 86, 101 96, 96 103" fill="none" stroke-width="5.5" stroke-linecap="round" />
            <rect class="robot-ear" x="18" y="38" width="7" height="19" rx="3.5" stroke-width="1.8" />
            <rect class="robot-ear" x="95" y="38" width="7" height="19" rx="3.5" stroke-width="1.8" />
            <rect class="robot-head" x="24" y="21" width="72" height="54" rx="18" stroke-width="1.8" />
            <rect class="robot-visor" x="31" y="29" width="58" height="39" rx="12" stroke-width="1.4" />
            <g id="robotFace" class="robot-face">
              <rect class="robot-eye eye-left" x="42" y="39" width="7" height="10" rx="3.5" />
              <rect class="robot-eye eye-right" x="71" y="39" width="7" height="10" rx="3.5" />
              <path class="robot-eye-happy eye-happy-left" d="M 40 46 Q 45.5 38 51 46" fill="none" stroke-width="2.6" stroke-linecap="round" />
              <path class="robot-eye-happy eye-happy-right" d="M 69 46 Q 74.5 38 80 46" fill="none" stroke-width="2.6" stroke-linecap="round" />
              <ellipse class="robot-cheek cheek-left" cx="38.5" cy="54" rx="3.8" ry="2.2" />
              <ellipse class="robot-cheek cheek-right" cx="81.5" cy="54" rx="3.8" ry="2.2" />
              <path id="robotMouth" class="robot-mouth" d="M 53 56 Q 60 61.5 67 56" fill="none" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" />
            </g>
            <rect class="robot-neck" x="51" y="75" width="18" height="6" rx="2" stroke-width="1.6" />
            <rect class="robot-torso" x="36" y="80" width="48" height="32" rx="12" stroke-width="1.8" />
            <polygon class="robot-core" points="60,88 67.5,96 60,104 52.5,96" stroke-width="1.5" />
            <path class="robot-thruster-base" d="M 46 112 L 74 112 L 69 119 L 51 119 Z" stroke-width="1.6" />
            <ellipse class="robot-thruster-glow" cx="60" cy="122" rx="11" ry="3.2" />
          </g>
        </svg>
      </div>`;

    document.body.insertAdjacentHTML("beforeend", markup);

    const robot = document.getElementById("miniRobotWidget");
    const face = document.getElementById("robotFace");
    const mouth = document.getElementById("robotMouth");
    const bubble = document.getElementById("robotBubble");
    const sparks = document.getElementById("robotSparks");
    if (!robot || !face || !mouth || !bubble || !sparks) return;

    const MOUTH_NORMAL = "M 53 56 Q 60 61.5 67 56";
    const MOUTH_LAUGH = "M 51 54 Q 60 64.5 69 54 Z";
    const MOUTH_DRAG = "M 56.5 57.5 Q 60 54.5 63.5 57.5 Q 60 60.5 56.5 57.5 Z";
    const STORAGE_KEY = "trustfed_demo_robot_anchor_v1";
    const LINES = [
      "OVS shields active!",
      "2PC SecAgg ready!",
      "121/121 tests green!",
      "Catching traitors!",
      "98.94% v2.0 R4 F1!",
      "Zero benign blocks!",
    ];

    let lineIdx = 0;
    let isPointerDown = false;
    let hasDragged = false;
    let activePointerId = null;
    let startClientX = 0;
    let startClientY = 0;
    let startAnchorX = 0;
    let startAnchorY = 0;
    let pointerClientX = window.innerWidth * 0.5;
    let pointerClientY = window.innerHeight * 0.5;
    let wanderX = 0;
    let wanderY = 0;
    let wanderTargetX = 0;
    let wanderTargetY = 0;
    let reactionTimer = null;
    let bubbleTimer = null;

    function getSize() {
      return { w: robot.offsetWidth || 68, h: robot.offsetHeight || 78 };
    }

    function clampAnchor(x, y) {
      const { w, h } = getSize();
      const m = 12;
      return {
        x: Math.max(m, Math.min(window.innerWidth - w - m, x)),
        y: Math.max(70, Math.min(window.innerHeight - h - m, y)),
      };
    }

    let anchor = (() => {
      const { w, h } = getSize();
      let defX = window.innerWidth - w - 20;
      let defY = window.innerHeight - h - 20;
      try {
        const raw = sessionStorage.getItem(STORAGE_KEY);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (typeof parsed.x === "number" && typeof parsed.y === "number") {
            defX = parsed.x;
            defY = parsed.y;
          }
        }
      } catch (_err) {
        // Ignore storage restrictions
      }
      return clampAnchor(defX, defY);
    })();

    let renderX = anchor.x;
    let renderY = anchor.y;

    function updateOrientation(cx, cy) {
      robot.classList.toggle("bubble-flip-x", cx < 185);
      robot.classList.toggle("bubble-flip-y", cy < 118);
    }

    function showBubble(text, ms) {
      updateOrientation(renderX, renderY);
      bubble.textContent = text;
      bubble.classList.add("show");
      if (bubbleTimer) clearTimeout(bubbleTimer);
      bubbleTimer = setTimeout(() => bubble.classList.remove("show"), ms || 2200);
    }

    function spawnSparks() {
      sparks.textContent = "";
      [
        { tx: "-26px", ty: "-32px", ring: false },
        { tx: "24px", ty: "-30px", ring: true },
        { tx: "-32px", ty: "-6px", ring: true },
        { tx: "32px", ty: "-8px", ring: false },
        { tx: "0px", ty: "-40px", ring: false },
      ].forEach((v) => {
        const dot = document.createElement("span");
        dot.className = v.ring ? "robot-spark-dot is-ring" : "robot-spark-dot";
        dot.style.setProperty("--tx", v.tx);
        dot.style.setProperty("--ty", v.ty);
        sparks.appendChild(dot);
        setTimeout(() => dot.remove(), 750);
      });
    }

    function cheer() {
      if (reactionTimer) clearTimeout(reactionTimer);
      robot.classList.remove("is-laughing", "is-winking");
      void robot.offsetWidth;
      robot.classList.add(lineIdx % 4 !== 3 ? "is-laughing" : "is-winking");
      mouth.setAttribute("d", MOUTH_LAUGH);
      spawnSparks();
      showBubble(LINES[lineIdx % LINES.length], 2300);
      lineIdx += 1;
      reactionTimer = setTimeout(() => {
        robot.classList.remove("is-laughing", "is-winking");
        if (!isPointerDown || !hasDragged) mouth.setAttribute("d", MOUTH_NORMAL);
      }, 1500);
    }

    function scheduleWander() {
      setTimeout(() => {
        if (!isPointerDown) {
          wanderTargetX = (Math.random() * 2 - 1) * 16;
          wanderTargetY = (Math.random() * 2 - 1) * 10;
        }
        scheduleWander();
      }, 2400 + Math.random() * 1900);
    }

    function scheduleBlink() {
      setTimeout(() => {
        if (!robot.classList.contains("is-laughing") && !robot.classList.contains("is-winking")) {
          robot.classList.add("is-blinking");
          setTimeout(() => robot.classList.remove("is-blinking"), 140);
        }
        scheduleBlink();
      }, 2800 + Math.random() * 2800);
    }

    const startTime = performance.now();
    function tick(now) {
      const t = (now - startTime) * 0.001;
      if (isPointerDown && hasDragged) {
        wanderX *= 0.75;
        wanderY *= 0.75;
        renderX += (anchor.x - renderX) * 0.65;
        renderY += (anchor.y - renderY) * 0.65;
      } else {
        wanderX += (wanderTargetX - wanderX) * 0.045;
        wanderY += (wanderTargetY - wanderY) * 0.045;
        const bobY = Math.sin(t * 3.1) * 4.0;
        const clamped = clampAnchor(anchor.x + wanderX, anchor.y + wanderY + bobY);
        renderX += (clamped.x - renderX) * 0.16;
        renderY += (clamped.y - renderY) * 0.16;
      }
      const vx = anchor.x + wanderX - renderX;
      const tilt = isPointerDown && hasDragged ? Math.max(-9, Math.min(9, vx * 0.3)) : Math.sin(t * 1.6) * 2.2;
      robot.style.transform = `translate3d(${renderX.toFixed(2)}px, ${renderY.toFixed(2)}px, 0) rotate(${tilt.toFixed(2)}deg)`;

      const { w, h } = getSize();
      const dx = pointerClientX - (renderX + w * 0.5);
      const dy = pointerClientY - (renderY + h * 0.42);
      const dist = Math.hypot(dx, dy) || 1;
      const s = Math.min(dist / 220, 1);
      face.style.transform = `translate(${((dx / dist) * 3.0 * s).toFixed(2)}px, ${((dy / dist) * 2.2 * s).toFixed(2)}px)`;

      requestAnimationFrame(tick);
    }

    document.addEventListener(
      "pointermove",
      (e) => {
        pointerClientX = e.clientX;
        pointerClientY = e.clientY;
      },
      { passive: true }
    );

    robot.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      isPointerDown = true;
      hasDragged = false;
      activePointerId = e.pointerId;
      startClientX = e.clientX;
      startClientY = e.clientY;
      startAnchorX = anchor.x;
      startAnchorY = anchor.y;
      try {
        robot.setPointerCapture(e.pointerId);
      } catch (_err) {
        // Ignore capture failure
      }
    });

    robot.addEventListener("pointermove", (e) => {
      if (!isPointerDown || e.pointerId !== activePointerId) return;
      const dx = e.clientX - startClientX;
      const dy = e.clientY - startClientY;
      if (!hasDragged && Math.hypot(dx, dy) > 6) {
        hasDragged = true;
        robot.classList.add("is-dragging");
        robot.classList.remove("is-laughing", "is-winking");
        mouth.setAttribute("d", MOUTH_DRAG);
      }
      if (hasDragged) anchor = clampAnchor(startAnchorX + dx, startAnchorY + dy);
    });

    function finish(e, cancelled) {
      if (!isPointerDown || e.pointerId !== activePointerId) return;
      isPointerDown = false;
      activePointerId = null;
      try {
        if (robot.hasPointerCapture && robot.hasPointerCapture(e.pointerId)) {
          robot.releasePointerCapture(e.pointerId);
        }
      } catch (_err) {
        // Ignore
      }
      if (hasDragged) {
        robot.classList.remove("is-dragging");
        mouth.setAttribute("d", MOUTH_NORMAL);
        wanderTargetX = 0;
        wanderTargetY = 0;
        try {
          sessionStorage.setItem(STORAGE_KEY, JSON.stringify(anchor));
        } catch (_err) {
          // Ignore
        }
        if (!cancelled) showBubble("Patrolling here!", 1700);
      } else if (!cancelled) {
        cheer();
      }
      hasDragged = false;
    }

    robot.addEventListener("pointerup", (e) => finish(e, false));
    robot.addEventListener("pointercancel", (e) => finish(e, true));
    robot.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        cheer();
      }
    });
    window.addEventListener("resize", () => {
      anchor = clampAnchor(anchor.x, anchor.y);
      updateOrientation(anchor.x, anchor.y);
    });

    scheduleWander();
    scheduleBlink();
    requestAnimationFrame(tick);
    setTimeout(() => showBubble("Tap me or drag me!", 2400), 900);
  }

  function boot() {
    initThemeSync();
    initAmbientCanvas();
    initMiniRobot();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
