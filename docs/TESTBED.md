# TrustFed-SDN Testbed Architecture & Operations (`docs/TESTBED.md`)

> Approved at Design Checkpoint `07.1` (`2026-11-14`) | Results logged in `results/07_testbed/` & `docs/EXPERIMENT_RESULTS_LOG.md` (Section 8).

---

## 1. Isolation Level & Host Stack (`L1`)

- **Isolation Level:** **`L1`** — One **Ubuntu 22.04 LTS VMware guest (`4096 MB` RAM, 2 vCPUs)** running Mininet `2.3.0` network namespaces (`9` hosts) + per-tenant Open vSwitch `2.17.12` bridges (`s1, s2, s3`, core `s0`) + dedicated `os-ken==3.0.1` OpenFlow `1.3` controller instances (`ports 6653, 6654, 6655`).
- **Why L1?** Host system has `15.67 GB` RAM (`1.1 GB` free with 1 desktop VM active); Pure L3 (`9+` VMs) requires `18–24 GB` RAM (`docs/ENVIRONMENT.md`). Optional L3 multi-VM reference scripts remain available in [`testbed/vm/`](../testbed/vm/README.md).

## 2. Multi-Tenant SDN Topology Diagram

```text
                    +-------------------------------------------+
                    |      Core Policy Switch s0 (OF 1.3)       |
                    |  priority=200: DROP cross-tenant IP/ARP   |
                    +------+--------------+--------------+------+
                           |              |              |
              +------------+              |              +------------+
              v                           v                           v
    +-------------------+       +-------------------+       +-------------------+
    | OVS Bridge s1     |       | OVS Bridge s2     |       | OVS Bridge s3     |
    | Controller: c1    |       | Controller: c2    |       | Controller: c3    |
    | Port: 6653        |       | Port: 6654        |       | Port: 6655        |
    +----+----+----+----+       +----+----+----+----+       +----+----+----+----+
         |    |    |                 |    |    |                 |    |    |
       h1_b h1_v h1_a              h2_b h2_v h2_a              h3_b h3_v h3_a
      .1.10 .1.50 .1.100          .2.10 .2.50 .2.100          .3.10 .3.50 .3.100
   Tenant 1 — Finance          Tenant 2 — Healthcare       Tenant 3 — Education
     (10.10.1.0/24)              (10.10.2.0/24)              (10.10.3.0/24)
```

## 3. Address Plan & Safety Guard (`10.10.0.0/16`)

| Tenant | Subnet | Hosts | Specialty Attack Scenarios | Controller Port |
|---|---|---|---|---|
| **Tenant 1 — Finance** | `10.10.1.0/24` | `h1_ben` (`.10`), `h1_vic` (`.50`), `h1_atk` (`.100`) | `BruteForce` (`SSH`), `WebAttack` (`HTTP SQLi/XSS`), `DoS` | `6653` (`c1`) |
| **Tenant 2 — Healthcare** | `10.10.2.0/24` | `h2_ben` (`.10`), `h2_vic` (`.50`), `h2_atk` (`.100`) | `DoS` (`SYN Flood`), `DDoS` (`UDP Flood`, `ICMP Flood`) | `6654` (`c2`) |
| **Tenant 3 — Education** | `10.10.3.0/24` | `h3_ben` (`.10`), `h3_vic` (`.50`), `h3_atk` (`.100`) | `Probe` (`Port Scan`), `DoS` (`HTTP`), `DDoS` (`UDP Flood`) | `6655` (`c3`) |

> **Hard Safety Invariant:** [`testbed/traffic/safety_guard.py`](../testbed/traffic/safety_guard.py) (`validate_testbed_target`) is called before opening any socket or packet generator in [`benign_traffic.py`](../testbed/traffic/benign_traffic.py) and [`attack_traffic.py`](../testbed/traffic/attack_traffic.py). Any IP outside `10.10.1.0/24`–`10.10.3.0/24` (loopback, `192.168.x.x`, public IPs) raises `SafetyGuardError` immediately. Never bridge testbed virtual switches to external interfaces.

## 4. Hybrid Flow Feature Extractor (`testbed/capture/`)

- **CICFlowMeter-Compatible Bidirectional Extractor ([`flow_extractor.py`](../testbed/capture/flow_extractor.py)):** Parses raw `libpcap` captures (`data/live/raw_pcaps/`) into exact Step 01 training feature schemas (`configs/data/features_insdn.yaml` `19` features and `configs/data/features_aseados_sdn_iot.yaml` `12` features) with identical names, column order, and units (microseconds for duration/IATs, L4 transport bytes for header lengths, payload bytes for packet sizes).
- **SDN-Native OpenFlow 1.3 Stats ([`tenant_controller_13.py`](../testbed/ryu_apps/tenant_controller_13.py)):** Polls `OFPFlowStatsRequest` and `OFPPortStatsRequest` per switch/tenant into `results/07_testbed/of_stats_t{1,2,3}.jsonl`.

## 5. How to Start, Stop & Analyze

Inside the Ubuntu 22.04 LTS VM:
```bash
# Start full testbed, verify L1 isolation, capture labeled live dataset:
make testbed-up      # or: sudo bash scripts/run_step07_testbed.sh

# Clean up Mininet / OVS virtual interfaces:
make testbed-down    # or: sudo mn -c
```

On Windows or Linux (Sim-to-Live evaluation + figures + manifest):
```bash
.venv/Scripts/python.exe scripts/analyze_step07_testbed.py
```

## 6. Verified Live Capture & Sim-to-Live Baseline (`2026-11-14`)

- **VM Execution Verification (`Ubuntu 22.04.5 LTS`, `Mininet 2.3.0`, `OVS 2.17.12`, `os-ken==3.0.1`):**
  - Intra-tenant reachability: **`18/18` (`0.0%` packet loss)**.
  - Cross-tenant isolation (`s0` + per-tenant `TenantController13`): **`6/6` blocked (`0` leaked, `100.0%` isolation)**.
  - Live dataset captured (`data/live/`): **`4,392` labeled bidirectional flows** (`1,992` `tenant_1_finance`, `997` `tenant_2_healthcare`, `1,403` `tenant_3_education`; `2,733` Attack, `1,659` Benign) across `12` `.pcap` files (`data/live/MANIFEST.md`).
  - Schema check: `19/19` `InSDN` features and `12/12` `ASEADOS-SDN-IoT` features match exact names/order with `0` NaN/Inf (`results/07_testbed/capture_summary.json`).
- **Sim-to-Live Transfer (`results/07_testbed/sim_to_live_gap.csv`):**
  - `InSDN` FedAvg GRU: `0.9953` offline Macro-F1 $\to$ `0.4425` zero-shot live (`0.7089` ROC-AUC after Z-calibration) $\to$ **`0.7546` Macro-F1 (`0.8728` ROC-AUC)** after live adaptation.
  - `ASEADOS-SDN-IoT` FedAvg GRU: `0.9133` offline Macro-F1 $\to$ `0.3346` zero-shot live (`0.4953` Z-calibrated) $\to$ **`0.7462` Macro-F1 (`0.8549` ROC-AUC)** after live adaptation.

## 7. `v2.0` Step 7 Hardening, Calibration, 60-Episode Expansion, E2E TTM & Kernel `tc netem` WAN Validation (`2026-12-10`)

Executed live on **Ubuntu 22.04.5 LTS (`Mininet 2.3.0`, `OVS 2.17.12`, `os-ken==3.0.1`)** via [`scripts/verify_step07_sdn_live.py`](../scripts/verify_step07_sdn_live.py) using pure-NumPy VM inference ([`testbed/ryu_apps/numpy_inference.py`](../testbed/ryu_apps/numpy_inference.py), `< 1e-4` PyTorch logit parity):

- **`D-04` 60-Episode Wilson 95% CI Expansion ([`results/improve/D04/d04_episodes_summary.json`](../results/improve/D04/d04_episodes_summary.json), [`data/live/live_flows_v2_episodes.csv`](../data/live/live_flows_v2_episodes.csv)):** Expanded from `3/3` trials to **`60` real episodes (`30` attack, `30` benign, `18,169` bidirectional flows)** across all 3 tenants (`7,207` Finance, `4,602` Healthcare, `6,360` Education). OVS attack block succeeded in **`30/30` (`100.0%`, Wilson 95% CI `[0.8865, 1.000]`)** with **`0/30` (`0.0%`, Wilson 95% CI `[0.000, 0.1135]`)** benign collateral block.
- **`T-04` End-to-End Time-to-Mitigate ([`results/improve/T04/t04_ttm_results.json`](../results/improve/T04/t04_ttm_results.json), [`results/improve/T04/fig_t04_e2e_ttm.png`](../results/improve/T04/fig_t04_e2e_ttm.png)):** Across **`45`** timestamped live attack episodes (`{1s, 2s, 5s}` flow-stats poll intervals × `5` attack classes):
  - `1s` poll: **`2167.28 ± 437.12 ms`** (`p95 = 2608.4 ms`; Wait `703.36 ms`, Infer `46.33 ms`, Install `30.41 ms`, First Dataplane Drop `1387.17 ms`, Benign Alive `100.0%`).
  - `2s` poll: **`2548.91 ± 590.39 ms`** (`p95 = 3431.76 ms`; Wait `1023.1 ms`, Infer `42.69 ms`, Install `16.33 ms`, Benign Alive `100.0%`).
  - `5s` poll: **`3939.70 ± 981.16 ms`** (`p95 = 5349.23 ms`; Wait `2513.59 ms`, Infer `58.25 ms`, Install `17.24 ms`, Benign Alive `100.0%`).
- **`S-07` IP-Spoofing Immunity & Confidence-Tiered OpenFlow Meters ([`results/improve/S07/s07_antispoof_results.json`](../results/improve/S07/s07_antispoof_results.json)):** Tested across all 3 tenants (`s1, s2, s3`). Legacy IP-only filtering suffered **`100.0%`** benign collateral loss when the attacker spoofed the benign host's IP; hardened `AntiSpoofingGuard` (`IP+MAC+in_port` bindings, `priority=350`) installed `2` rules/switch, dropped **`118` spoofed frames/switch** (`4`/`6`/`6` controller spoof-drop events), preserved **`0.0%`** benign loss (`0.533 ms` / `0.523 ms` / `0.127 ms` RTT), and verified native OVS 2.17.12 OpenFlow 1.3 **`ovs_meter_rate_limit`** (`141.7 ms`/`130.5 ms`/`116.0 ms`) plus hard **`ovs_cli_drop`** (`83.0 ms`/`100.7 ms`/`93.4 ms`, `100.0%` attacker loss, `100%` benign alive).
- **`S-08` 126-IP Flow-Table Flood Stress Test ([`results/improve/S08/s08_stress_results.json`](../results/improve/S08/s08_stress_results.json)):** Under a `1,200`-packet / `126`-spoofed-IP flood, unprotected OVS grew to **`1,341` total flows** and **`126` `/32` drop rules** (`126` peak active). Hardened `PrefixRuleManager` (`/28` subnet aggregation + bounded LRU eviction + per-port `PortPacketInRateLimiter`) compressed table state to **`79` OVS flows (`-94.11%`)** and **`8` `/28` rules (`15` peak, `-88.10%`)**, shed `4` flooded `PacketIn` events, kept benign ping loss at **`0.0%` (`0.381 ms` RTT)**, and bounded controller RSS (`+0.56 MB` vs `+4.27 MB`).
- **`T-05` Dual-Netns Kernel `tc netem` WAN mTLS FL ([`results/improve/T05/t05_wan_netem_results.json`](../results/improve/T05/t05_wan_netem_results.json)):** Over dedicated namespaces (`tf_wan_srv <-> tf_wan_cli`, `1,175,100 B`/round 3-tenant SecAgg+proofs) using two-stage `tbf + netem` shaping across `25` live mTLS FL rounds: `LAN 0ms/0%` (`596.32 ± 71.06 ms`), `Metro 20ms/0.5%/100Mbps` (`987.0 ± 22.25 ms`), `WAN 80ms/1%/50Mbps` (`3674.87 ± 406.65 ms`), `Lossy WAN 200ms/3%/10Mbps` (`9755.4 ± 1376.85 ms`), `Extreme WAN 200ms/5%/10Mbps` (`12010.27 ± 1408.82 ms`), with **`0` retries and `0/25` (`0.0%`) aborts**.
- **`L-04` Calibration, Unsupervised CORAL & Episode-Disjoint Adaptation ([`results/improve/L04/sim_to_live_v2.json`](../results/improve/L04/sim_to_live_v2.json)):** Replaced the boundary-clipped `0.98` search with `[0.05, 0.999]` temperature-scaled calibration ([`trustfed/models/calibration.py`](../trustfed/models/calibration.py)), verifying an interior threshold (`0.73`, `temperature=0.5962`, val ECE `0.0614 -> 0.0484`, ROC-AUC `0.8889`) on the Step 08 bundle. On strictly episode-disjoint 60-episode splits (`12` adapt / `12` cal / `36` eval episodes, 3 seeds), 18-feature `OpenFlow+CORAL` zero-shot (`th=0.50, T=1.0`) slashes `InSDN` benign FBR from `65.86% -> 2.62%` (`ROC-AUC 0.7024`), `CORAL+TempCal` cuts ECE `0.4107 -> 0.0812`, and `20% Adapt + TempCal` achieves **`73.91 ± 7.13%` F1 / `0.8612` ROC-AUC / `4.69%` FBR** (`th=0.5567` interior) on `InSDN` and **`73.16 ± 4.39%` F1 / `0.8369` ROC-AUC / `4.85%` FBR** (`th=0.5533` interior) on `ASEADOS-SDN-IoT`. Seed-0 per-scenario breakdown shows **`83.89%` volumetric DoS+DDoS ADR** (`udp_flood 97.24%`, `ddos_mixed 86.14%`, `dos_http 82.39%`, `syn_flood 81.19%`, `port_scan 81.30%`) and **`15/18` (`83.33%`) episode-level detection** (`15/15` non-SSH attack episodes, `0/18` benign episode false blocks), while honestly documenting the `1.76%` portless SSH `brute_force` flow ceiling (`DEV-010`).
