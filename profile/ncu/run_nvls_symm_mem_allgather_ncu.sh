#!/usr/bin/env bash
# Standalone verify, CUDA-Graph benchmark, PTX/SASS dump, and multi-GPU Nsight
# Compute (NCU) capture pipeline for the Triton NVLS multimem.st symmetric-memory
# AllGather kernel.
#
# IMPORTANT NCU NOTE FOR CROSS-GPU SPIN-BARRIER KERNELS:
#   _nvls_symm_mem_allgather_kernel uses entry/exit cross-GPU CAS barriers over
#   remote signal pads. Default NCU `--replay-mode kernel` cannot roll back
#   peer GPUs' remote signal-pad writes and will deadlock on multi-pass metrics.
#   Always profile all ranks together with `--target-processes all` and
#   `--replay-mode application` (or a single-pass metric list). Use the CUDA
#   Graph benchmark (`--mode bench`) for true latency/bandwidth because NCU
#   host interception adds cross-rank skew into the entry barrier duration.
#
# Usage:
#   NPROC=8 PYTHON_BIN=/path/to/python bash profile/ncu/run_nvls_symm_mem_allgather_ncu.sh
#   RUN_NCU=0 NPROC=8 PYTHON_BIN=/path/to/python bash profile/ncu/run_nvls_symm_mem_allgather_ncu.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

VENV_DIR="${VIRTUAL_ENV:-$PROJECT_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-$VENV_DIR/bin/python}"
NCU_BIN="${NCU_BIN:-$(command -v ncu || echo ncu)}"
NPROC="${NPROC:-8}"
COLS="${COLS:-4096}"
ROWS="${ROWS:-16,64,160,256,512,1024}"
NCU_ROWS="${NCU_ROWS:-256}"
MAX_MB="${MAX_MB:-160}"
RUN_NCU="${RUN_NCU:-1}"

SM_TAG="${SM_TAG:-$("$PYTHON_BIN" -c 'import torch; m, n = torch.cuda.get_device_capability(); print(f"sm{m}{n}")')}"
OUT_ROOT="${OUT_ROOT:-/tmp/poiesis/nvls_symm_mem_allgather_${SM_TAG}_tp${NPROC}}"
TARGET_SCRIPT="$PROJECT_ROOT/experiments/ops/triton/nvls_symm_mem_allgather_profile.py"

mkdir -p "$OUT_ROOT/ptx_sass" "$OUT_ROOT/ncu"

echo "=== Target arch=${SM_TAG} | NPROC=${NPROC} | COLS=${COLS} | PYTHON=${PYTHON_BIN} ==="

echo "=== 1. Multi-GPU bit-exact verification (eager, misaligned, odd-layer CG) ==="
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
  "$TARGET_SCRIPT" \
  --mode verify \
  --rows "$ROWS" \
  --cols "$COLS" \
  --max-mb "$MAX_MB" | tee "$OUT_ROOT/verify_summary.txt"

echo "=== 2. CUDA-Graph benchmark (NVLS multimem.st vs NCCL all_gather_into_tensor) ==="
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
  "$TARGET_SCRIPT" \
  --mode bench \
  --rows "$ROWS" \
  --cols "$COLS" \
  --max-mb "$MAX_MB" | tee "$OUT_ROOT/bench_summary.txt"

echo "=== 3. Dump compiled Triton PTX and SASS ==="
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
  "$TARGET_SCRIPT" \
  --mode dump \
  --ncu-rows "$NCU_ROWS" \
  --cols "$COLS" \
  --max-mb "$MAX_MB" \
  --out-dir "$OUT_ROOT/ptx_sass" | tee "$OUT_ROOT/dump_summary.txt"

if [[ "$RUN_NCU" == "1" ]]; then
  echo "=== 4. Capture multi-GPU NCU report (application replay, all ranks) ==="
  REP="$OUT_ROOT/ncu/nvls_symm_mem_allgather_${SM_TAG}_tp${NPROC}_r${NCU_ROWS}"
  "$NCU_BIN" \
    --target-processes all \
    --replay-mode application \
    --profile-from-start off \
    --kernel-name _nvls_symm_mem_allgather_kernel \
    --launch-count 1 \
    --set full \
    --force-overwrite \
    -o "$REP" \
    "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
      "$TARGET_SCRIPT" \
      --mode ncu \
      --ncu-rows "$NCU_ROWS" \
      --cols "$COLS" \
      --max-mb "$MAX_MB"

  RAW_CSV="${REP}_raw.csv"
  "$NCU_BIN" --import "${REP}.ncu-rep" --page raw --csv > "$RAW_CSV"
  echo "[ncu] Exported raw CSV to $RAW_CSV"
fi
