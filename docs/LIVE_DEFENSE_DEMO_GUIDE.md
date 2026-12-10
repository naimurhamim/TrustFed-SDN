# TrustFed-SDN Live Defense Demo Guide (`DEMO-3L` & `/arena` + `/mobile` PWA)

> Step 8 Live Defense Setup · Supports **4 Interactive Mobile Phones + Unlimited Spectators + Pre-warmed Ubuntu VM / Local Real Engine + 3-Laptop LAN mTLS FL**.

---

## 1. Defense Room Network Setup (Zero Campus Wi-Fi Blocking)

Campus Wi-Fi often enables *Client Isolation*, blocking phone-to-laptop LAN requests. For a guaranteed `< 5 ms` connection:

1. Turn on **Mobile Wi-Fi Hotspot** on your phone (no internet data required).
2. Connect your main laptop (`Laptop 1`) and any participant phones/laptops to that Hotspot.
3. Allow TCP ports `8050` (Arena + Mobile PWA) and `8443–8445` (3-Laptop mTLS FL) in Windows Firewall once from an Administrator PowerShell:

```powershell
New-NetFirewallRule -DisplayName "TrustFed-SDN Defense Demo" `
  -Direction Inbound -Protocol TCP -LocalPort 8050,8443,8444,8445 -Action Allow
```

*(Windows Defender may also pop up a Python Private/Public Network prompt — check **Private/Public** and click **Allow access**.)*

---

## 2. Mode 1 — Desktop App Control Center (`/hub`) & Unified QR Arena

Double-click **`LAUNCH_TRUSTFED_DEMO.bat`** inside `TrustFed-SDN\`! It starts the background server silently (~45 MB RAM, zero CMD window) and opens the graphical **TrustFed-SDN Control Center (`/hub`)** in standalone Edge/Chrome Desktop App mode with 6 inventory cards:

1. **Visual Studio (`Options A–C`)** — Classic Studio + 1-click **`Option D · Live LAN Arena (QR)`**
2. **Live LAN Arena & Mobile QR (`Option D`)** — Live role count + mini QR + `/arena`
3. **Thesis Monograph Website** — Start/Stop Offline (`http://127.0.0.1:8080/`) or Open Live (`trustfed.naimurrashid.dev`)
4. **Ubuntu 22.04 Live Mininet VM** — Crash-guarded `Prepare Live VM` & `Stop & Suspend`
5. **3-Laptop LAN mTLS FL (`DEMO-3L`)** — 1-Laptop Smoke & Laptop-1 Aggregator
6. **Health Tests & Project Folders** — `make.cmd check` + live log console + `Results` / `Figures` / `Docs`

Or launch directly from PowerShell:

```powershell
cd "d:\StudyFolder\UFTB\study backup\4th year\Thesis\TrustFed-SDN"
.\make.cmd hub      # Opens standalone Graphical Control Center (/hub) on 0.0.0.0
.\make.cmd studio   # Unified Visual Studio (Options A-C + 1-click Option D -> /arena & Phone QR on LAN)
.\make.cmd arena    # Ultra-light Live LAN Arena only (~45 MB RAM idle, opens /arena directly)
```

- Every workspace (`/hub`, `/`, `/arena`) links to the others in 1 click, and **`Shutdown Server`** cleanly stops background processes.
- Remote phones are strictly blocked from `/hub` and `/api/hub/*` (`403 Forbidden`), while Presenter PIN auto-populates only on localhost.
- Terminal prints the exact LAN/Hotspot URL **`http://<LAN-IP>:8050/mobile`** rendered inside the projector QR code.

### Live Walkthrough (Up to 4 Active Roles + Spectators)
1. **Scan QR on Phones:** Each examiner/teammate scans the projector QR code, enters their name, and selects one of **4 active roles**:
   - `T1 Finance` (`10.10.1.0/24`, `s1`)
   - `T2 Healthcare` (`10.10.2.0/24`, `s2`)
   - `T3 Education` (`10.10.3.0/24`, `s3`)
   - `Red-Team Attacker` *(External multi-tenant adversary)*
   - Once claimed, that card locks (`409` / greyed out as `Taken by ...`) across all connected phones in real time via SSE. Extra viewers (5th+) click **Watch Live Only (Spectator Mode)**.
2. **Normal Baseline:** Click **`Run Normal All`** on the projector (or **`Send Normal Traffic`** on any tenant phone) to stream real benign traffic/GRU inference (`0.0%` benign loss).
3. **External Red-Team Attacks:** On the Red-Team phone, pick target (`T1/T2/T3`) and trigger:
   - `SYN Flood` / `UDP Flood` $\to$ Live GRU detection + OVS `priority=300` drop (`0.0%` benign loss)
   - `Spoof Benign IP` $\to$ `AntiSpoofingGuard` (`priority=350` IP+MAC+Port drop, `S-07`)
   - `Cross-Tenant Probe` $\to$ Core switch `s0` (`priority=200` `L1` isolation, `100%` drop)
   - `Tamper Server Aggregate` $\to$ Next FL round triggers cryptographic `SecAgg` Merkle verification rejection (`E5`)
4. **Insider Threat Mode & `S-02` Boundary (`Go Rogue`):** On any `T1/T2/T3` phone, flip the **`Go Rogue (Insider Threat Mode)`** switch:
   - With **`1/3` (`33%`)** insiders active, click **`Run FL Round`** on the projector: real `CosineClusteringAggregator` isolates and rejects the poisoned update (`SecAgg` proof `VERIFIED`).
   - With **`>= 2/3` (`67%`)** insiders toggled simultaneously, **`Run FL Round`** triggers a red **`S-02 Honest-Majority Boundary Alert`**, transparently demonstrating why PKI admission (`S-05`) / clean-root `FLTrust` (`S-02`) is required above 50% collusion.
5. **Presenter Cleanup:** Use per-card **`Release`** or **`Reset`** on `/arena` anytime.

### Optional Pre-Warmed Ubuntu 22.04 VM Live Mininet Engine (`LIVE_VM`)
- Click **`Prepare Live VM`** on `/arena` (or keep it off for instant **`LOCAL REAL ENGINE`** execution).
- Boots the `nogui` Ubuntu VM once (enforcing `>= 1.5 GB` free RAM) and launches **`scripts/vm_arena_daemon.py`**, which maintains ONE persistent Mininet+OVS topology (`s0..s3`, 9 hosts) and connects **outbound** via `/api/arena/vm-bridge/*` (`0` per-click `vmrun` calls, `0` Ubuntu `ufw` edits).
- The projector badge switches from `LOCAL REAL ENGINE` to green **`LIVE VM MININET`**. Click **`Stop VM`** anytime to suspend the VM cleanly and reclaim host RAM; the arena automatically falls back to `LOCAL REAL ENGINE`.

---

## 3. Mode 2 — 3-Laptop LAN Mutual-TLS Federated Learning (`DEMO-3L`)

To demonstrate true distributed cross-machine 2PC-screened SecAgg over HTTPS/mTLS:

1. **Laptop 1 (Aggregator + Local Tenant 1):**
```powershell
cd "d:\StudyFolder\UFTB\study backup\4th year\Thesis\TrustFed-SDN"
.\.venv\Scripts\python.exe scripts\run_lan_fl_demo.py --role aggregator --host 0.0.0.0 --rounds 3
```
   *(Optionally add `--arena-url http://127.0.0.1:8050 --arena-pin <PIN>` to mirror rounds live on `/arena`.)*
   Copy `testbed/certs/ca.crt`, `client.crt`, and `client.key` to `testbed/certs/` on Laptops 2 and 3.
2. **Laptop 2 (Honest Tenant 2 — Healthcare):**
```powershell
python scripts/run_lan_fl_demo.py --role tenant --tenant-id tenant_2_healthcare --server-host <LAPTOP1_IP>
```
3. **Laptop 3 (Rogue/Poisoning Tenant 3 — Education):**
```powershell
python scripts/run_lan_fl_demo.py --role tenant --tenant-id tenant_3_education --server-host <LAPTOP1_IP> --poison scaling
```
4. **Single-Laptop mTLS LAN Smoke Verification:**
```powershell
.\.venv\Scripts\python.exe scripts\run_lan_fl_demo.py --role local-smoke
```
