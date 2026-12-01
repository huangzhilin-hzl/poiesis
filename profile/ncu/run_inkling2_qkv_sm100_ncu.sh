#!/usr/bin/env bash
# Reproduce the complete Inkling-2 Blackwell (SM100/SM103) fused QKV3 PTX,
# SASS, NCU, and Cold-HBM profiling pipeline.
#
# Usage:
#   PYTHON_BIN=/path/to/python bash profile/ncu/run_inkling2_qkv_sm100_ncu.sh
#   CUDA_VISIBLE_DEVICES=7 PYTHON_BIN=/path/to/python \
#     bash profile/ncu/run_inkling2_qkv_sm100_ncu.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

VENV_DIR="${VIRTUAL_ENV:-$PROJECT_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-$VENV_DIR/bin/python}"
NCU_BIN="${NCU_BIN:-$(command -v ncu || echo ncu)}"
SM_TAG="${SM_TAG:-$("$PYTHON_BIN" -c 'import torch; m, n = torch.cuda.get_device_capability(); print(f"sm{m}{n}")')}"
NUM_SMS="${NUM_SMS:-$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.get_device_properties(0).multi_processor_count)')}"
OUT_ROOT="${OUT_ROOT:-/tmp/poiesis/inkling2_qkv_sm100_${SM_TAG}}"

TARGET_SCRIPT="$PROJECT_ROOT/experiments/ops/triton/inkling2_qkv_sm100_profile.py"

mkdir -p "$OUT_ROOT/ptx_sass" "$OUT_ROOT/ncu" "$OUT_ROOT/export"

echo "=== Target arch=${SM_TAG} | SMs=${NUM_SMS} | PYTHON=${PYTHON_BIN} | NCU=${NCU_BIN} ==="
echo "=== 1. Dump PTX, SASS & static resource/instruction breakdown ==="
"$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode dump \
  --out-dir "$OUT_ROOT/ptx_sass" | tee "$OUT_ROOT/dump_summary.txt"

echo "=== 2. Capture Nsight Compute full metrics (Cold-L2, base clock) ==="
REP="$OUT_ROOT/ncu/inkling2_qkv_sm100_${SM_TAG}"
"$NCU_BIN" \
  --profile-from-start off \
  --set full \
  --cache-control all \
  --clock-control base \
  --force-overwrite \
  -o "$REP" \
  "$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode ncu

echo "=== 3. Export NCU raw CSV, per-launch details, and annotated SASS ==="
RAW_CSV="$OUT_ROOT/ncu/inkling2_qkv_sm100_${SM_TAG}_raw.csv"
"$NCU_BIN" --import "${REP}.ncu-rep" --page raw --csv > "$RAW_CSV"

"$PYTHON_BIN" "$TARGET_SCRIPT" --mode export-map --num-sms "$NUM_SMS" --csv "$RAW_CSV" | tee "$OUT_ROOT/manifest.txt"
export_launch() {
  local id="$1"
  local base="$2"
  "$NCU_BIN" --import "${REP}.ncu-rep" --launch-skip "$id" --launch-count 1 \
    --page details --print-details all > "$OUT_ROOT/export/${base}.txt"
  "$NCU_BIN" --import "${REP}.ncu-rep" --launch-skip "$id" --launch-count 1 \
    --page source --print-source sass > "$OUT_ROOT/export/${base}_sass.txt" \
    || echo "WARN: --page source sass unavailable for launch $id ($base)"
}

while IFS='|' read -r raw_id raw_case raw_var raw_role _rest; do
  id="$(echo "$raw_id" | xargs)"
  case_name="$(echo "$raw_case" | xargs)"
  var="$(echo "$raw_var" | xargs | tr '[:upper:]' '[:lower:]')"
  role="$(echo "$raw_role" | xargs)"
  if [[ "$role" == "fused" ]]; then
    export_launch "$id" "${SM_TAG}_${var}_${case_name}"
  elif [[ "$role" == "base_q" ]]; then
    case "$case_name" in
      mini_tp1_m1|mini_tp1_m64|small_tp1_m64)
        export_launch "$id" "${SM_TAG}_base_q_${case_name}"
        ;;
    esac
  fi
done < "$OUT_ROOT/manifest.txt"

echo "=== 4. Parse NCU CSV summary tables ==="
"$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode parse-ncu \
  --num-sms "$NUM_SMS" \
  --csv "$RAW_CSV" | tee "$OUT_ROOT/ncu_summary.txt"

echo "=== 5. Cold-HBM 3-way rotating-ring CUDA-Graph benchmark (8 shapes x 11 M) ==="
"$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode bench | tee "$OUT_ROOT/bench_summary.txt"

echo "=== 6. 4-TMA low-M ablation & eager-mode latency ==="
"$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode bench-ablation | tee "$OUT_ROOT/ablation_summary.txt"
