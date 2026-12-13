#!/usr/bin/env bash
# One-click Cloud GPU Server Runner for Paper 2 (OrthoHier-OSR) P2-E1 Go/No-Go Gate
# Strictly preserves full stdout + stderr logs (L-P10-10: NEVER redirect to /dev/null!)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOG_DIR="/root/autodl-tmp/paper2_orthohier/logs"
mkdir -p "${LOG_DIR}"

echo "[1/3] Running CPU invariant & mutation tests before GPU compute..."
pytest -v "${REPO_ROOT}/tests/test_invariants.py" 2>&1 | tee "${LOG_DIR}/unit_tests.log"

echo "[2/3] Checking GPU availability..."
nvidia-smi 2>&1 | tee "${LOG_DIR}/gpu_info.log"

echo "[3/3] Launching P2-E1 Week-1 Go/No-Go Gate on DRFF-R2 (5 folds x 3 seeds, bf16)..."
python "${REPO_ROOT}/scripts/p2_e1_gate_drffr2.py" \
  --paths "${REPO_ROOT}/configs/paths_server.yaml" \
  --cfg "${REPO_ROOT}/configs/default.yaml" \
  --gate_cfg "${REPO_ROOT}/configs/p2_e1_gate.yaml" \
  --device cuda \
  2>&1 | tee "${LOG_DIR}/p2_e1_gate_run.log"

echo "[DONE] P2-E1 Gate complete. Report: /root/autodl-tmp/paper2_orthohier/results/tables/p2_e1_gate_drffr2.csv"
