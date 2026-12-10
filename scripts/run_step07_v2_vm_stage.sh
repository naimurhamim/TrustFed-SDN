#!/usr/bin/env bash
# TrustFed-SDN Step 7 v2.0 Stage Runner inside Ubuntu 22.04 LTS VM (requires sudo).
# Usage: sudo bash run_step07_v2_vm_stage.sh <d04|t04|s07|s08|t05>

set -euo pipefail

STAGE="${1:-}"
if [[ -z "${STAGE}" ]]; then
    echo "Usage: sudo bash $0 <d04|t04|s07|s08|t05>" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${ROOT_DIR}/out"
STATS_DIR="${ROOT_DIR}/stats"
CTRL_APP="${ROOT_DIR}/testbed/ryu_apps/tenant_controller_13.py"
DRIVER="${ROOT_DIR}/scripts/run_step07_v2_vm_driver.py"
WAN_BENCH="${ROOT_DIR}/scripts/run_step07_v2_wan_bench.py"

if [[ "${EUID}" -ne 0 ]]; then
    echo "ERROR: Run with sudo: sudo bash $0 ${STAGE}" >&2
    exit 1
fi

RYU_VENV=""
for cand in \
    "${ROOT_DIR}/.venv-ryu" \
    "/home/ubuntu/Desktop/.venv-ryu" \
    "/home/ubuntu/.venv-ryu" \
    "/home/ubuntu/TrustFed-SDN/.venv-ryu" \
    "/home/ubuntu/Desktop/TrustFed-SDN/.venv-ryu"; do
    if [[ -x "${cand}/bin/osken-manager" ]]; then
        RYU_VENV="${cand}"
        break
    fi
done
if [[ -z "${RYU_VENV}" ]]; then
    echo "ERROR: Could not locate .venv-ryu/bin/osken-manager inside Ubuntu VM." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}" "${STATS_DIR}"

if [[ "${STAGE}" == "t05" ]]; then
    echo "[VM Stage T-05] Running kernel tc netem WAN FL mTLS benchmark..."
    trap 'ip netns del tf_wan_srv 2>/dev/null || true; ip netns del tf_wan_cli 2>/dev/null || true; ip link del veth_fl_srv 2>/dev/null || true' EXIT
    "${RYU_VENV}/bin/python" -u "${WAN_BENCH}" --out-dir "${OUT_DIR}" --rounds-per-profile 5
    exit 0
fi

declare -a CTRL_PIDS=()
cleanup() {
    for pid in "${CTRL_PIDS[@]:-}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
    CTRL_PIDS=()
    mn -c >/dev/null 2>&1 || true
    for br in s0 s1 s2 s3; do
        ovs-vsctl --if-exists del-br "${br}" 2>/dev/null || true
    done
    for port in 6653 6654 6655 6656; do
        if command -v fuser >/dev/null 2>&1; then
            fuser -k "${port}/tcp" >/dev/null 2>&1 || true
        fi
    done
}
trap cleanup EXIT

start_controllers() {
    local anti_spoof="$1"
    local rate_limit="$2"
    local max_fwd="$3"
    local poll_sec="$4"
    cleanup
    systemctl start openvswitch-switch 2>/dev/null || service openvswitch-switch start
    rm -f "${STATS_DIR}/controller_pids.txt"
    local ports=(6653 6654 6655)
    for idx in 0 1 2; do
        local t_num=$((idx + 1))
        local port="${ports[$idx]}"
        rm -f "${STATS_DIR}/of_stats_t${t_num}.jsonl"
        PYTHONPATH="${ROOT_DIR}" \
        TENANT_FLOW_STATS_LOG="${STATS_DIR}/of_stats_t${t_num}.jsonl" \
        TENANT_STATS_POLL_SEC="${poll_sec}" \
        TENANT_ANTI_SPOOF="${anti_spoof}" \
        TENANT_RATE_LIMIT="${rate_limit}" \
        TENANT_MAX_FWD_RULES="${max_fwd}" \
        TENANT_PKTIN_RATE_PPS="200" \
        TENANT_PKTIN_BURST="100" \
            "${RYU_VENV}/bin/osken-manager" \
            --ofp-tcp-listen-port "${port}" \
            "${CTRL_APP}" >"${STATS_DIR}/controller_t${t_num}.log" 2>&1 &
        local pid=$!
        CTRL_PIDS+=("${pid}")
        echo "c${t_num}:${pid}" >> "${STATS_DIR}/controller_pids.txt"

        for _ in $(seq 1 30); do
            if "${RYU_VENV}/bin/python" -c "import socket; s=socket.create_connection(('127.0.0.1', ${port}), 0.5); s.close()" 2>/dev/null; then
                break
            fi
            sleep 0.3
        done
    done
}

case "${STAGE}" in
    d04)
        start_controllers 1 1 512 2.0
        PYTHONPATH="${ROOT_DIR}" "${RYU_VENV}/bin/python" -u "${DRIVER}" \
            --stage d04 --out-dir "${OUT_DIR}" --stats-dir "${STATS_DIR}" --d04-per-class 10
        ;;
    t04)
        start_controllers 1 1 512 1.0
        PYTHONPATH="${ROOT_DIR}" "${RYU_VENV}/bin/python" -u "${DRIVER}" \
            --stage t04 --out-dir "${OUT_DIR}" --stats-dir "${STATS_DIR}" --t04-repeats 3
        ;;
    s07)
        start_controllers 1 1 512 2.0
        PYTHONPATH="${ROOT_DIR}" "${RYU_VENV}/bin/python" -u "${DRIVER}" \
            --stage s07 --out-dir "${OUT_DIR}" --stats-dir "${STATS_DIR}"
        ;;
    s08)
        echo "[VM Stage S-08 1/2] Unprotected controller baseline..."
        start_controllers 0 0 10000 2.0
        PYTHONPATH="${ROOT_DIR}" "${RYU_VENV}/bin/python" -u "${DRIVER}" \
            --stage s08 --s08-mode unprotected --out-dir "${OUT_DIR}" --stats-dir "${STATS_DIR}"
        echo "[VM Stage S-08 2/2] Hardened v2.0 rate-limited & bounded controller..."
        start_controllers 1 1 128 2.0
        PYTHONPATH="${ROOT_DIR}" "${RYU_VENV}/bin/python" -u "${DRIVER}" \
            --stage s08 --s08-mode hardened --out-dir "${OUT_DIR}" --stats-dir "${STATS_DIR}"
        ;;
    *)
        echo "ERROR: Unknown stage '${STAGE}'" >&2
        exit 1
        ;;
esac
