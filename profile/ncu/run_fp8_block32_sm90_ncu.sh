#!/usr/bin/env bash
# Reproduce the complete SM90 block-32x32 FP8 dense GEMM PTX, SASS, NCU, and
# Cold-L2 profiling pipeline on either 78-SM H20 or 132-SM H200-class GPUs.
#
# Usage:
#   PYTHON_BIN=/opt/sglang/bin/python3 bash profile/ncu/run_fp8_block32_sm90_ncu.sh
#   SKU=h200 PYTHON_BIN=/opt/conda/bin/python3 NCU_BIN=/opt/nvidia/nsight-compute/2024.1.1/ncu \
#     bash profile/ncu/run_fp8_block32_sm90_ncu.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

VENV_DIR="${VIRTUAL_ENV:-$PROJECT_ROOT/.venv}"
PYTHON_BIN="${PYTHON_BIN:-$VENV_DIR/bin/python}"
NCU_BIN="${NCU_BIN:-$(command -v ncu || echo ncu)}"
SKU="${SKU:-$("$PYTHON_BIN" -c 'import torch; sms = torch.cuda.get_device_properties(0).multi_processor_count; print("h20" if sms <= 96 else "h200")')}"
OUT_ROOT="${OUT_ROOT:-/tmp/poiesis/fp8_block32_sm90_${SKU}}"

TARGET_SCRIPT="$PROJECT_ROOT/experiments/ops/triton/fp8_block32_sm90_profile.py"

mkdir -p "$OUT_ROOT/ptx_sass" "$OUT_ROOT/ncu" "$OUT_ROOT/export"

echo "=== Target SKU: ${SKU} | PYTHON=${PYTHON_BIN} | NCU=${NCU_BIN} ==="
echo "=== 1. Dump PTX, SASS & static resource/instruction breakdown ==="
"$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode dump \
  --sku "$SKU" \
  --out-dir "$OUT_ROOT/ptx_sass" | tee "$OUT_ROOT/dump_summary.txt"

echo "=== 2. Capture Nsight Compute full metrics (Cold-L2, base clock) ==="
REP="$OUT_ROOT/ncu/fp8_block32_sm90_${SKU}"
"$NCU_BIN" \
  --profile-from-start off \
  --set full \
  --cache-control all \
  --clock-control base \
  --force-overwrite \
  -o "$REP" \
  "$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode ncu \
  --sku "$SKU"

echo "=== 3. Export NCU raw CSV, per-launch details, and annotated SASS ==="
RAW_CSV="$OUT_ROOT/ncu/fp8_block32_sm90_${SKU}_raw.csv"
"$NCU_BIN" --import "${REP}.ncu-rep" --page raw --csv > "$RAW_CSV"

# Export details + annotated SASS for key GEMM launches using manifest indices.
"$PYTHON_BIN" "$TARGET_SCRIPT" --mode manifest --sku "$SKU" | tee "$OUT_ROOT/manifest.txt"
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
  if [[ "$role" == "gemm" ]]; then
    case "$case_name" in
      shared_w2_m1|wo_b_m1|qkv_a_m16|qkv_a_m32|lm_head_m16|shared_w2_m64|qkv_a_m128)
        export_launch "$id" "${SKU}_${var}_${case_name}"
        ;;
    esac
  fi
done < "$OUT_ROOT/manifest.txt"

echo "=== 4. Parse NCU CSV summary tables ==="
"$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode parse-ncu \
  --sku "$SKU" \
  --csv "$RAW_CSV" | tee "$OUT_ROOT/ncu_summary.txt"

echo "=== 5. Cold-L2 rotating-ring CUDA-Graph benchmark ==="
"$PYTHON_BIN" "$TARGET_SCRIPT" \
  --mode bench \
  --sku "$SKU" | tee "$OUT_ROOT/bench_summary.txt"
