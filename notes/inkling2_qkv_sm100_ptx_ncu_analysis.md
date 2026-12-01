# Inkling-2 Blackwell Fused Separate-Input QKV3 (`qkv_sm100`): PTX / SASS & NCU Microarchitectural Analysis (B300 SM103)

## Question

1. At the PTX, SASS, and Nsight Compute (NCU) level on Blackwell Ultra (**B300, SM103, 148 SMs**), why does our split-free segment-aligned Triton kernel pair (`_qkv_tma_w_kernel` for `1 <= M <= 32` and `_qkv_tma_kernel` for `33 <= M <= 128`) outperform **3× `linear()`** (`3× FlashInfer CuTe-DSL` at `M <= 32`, `3× cuBLAS` at `M = 64, 128`) across all 8 Inkling-2 TP shapes?
2. Why can we not unify into a single kernel by shrinking the mid-M 4-TMA warp-specialized kernel (`_qkv_tma_kernel`) down to `BM = 16/32` for `M <= 32`?
3. Why does vLLM's existing SM12x/SM90 `qkv_bmm` kernel (`ll_gemm_sm120.py`) regress against 3× `linear()` on 7 of 8 Inkling-2 shapes on SM103 and trail `_qkv_tma_w_kernel` by **1.48×–1.80×** in NCU?

## Environments

| Property | B300 (SM103) |
| --- | --- |
| GPU | NVIDIA B300 SXM6 AC (275 GB HBM3e) |
| Arch / SMs / L2 / Opt-in SMEM | SM103 (`sm_103a`) / **148 SMs** / 126 MB L2 / 232,448 B |
| NCU Locked Base Clock (`SM` / `DRAM`) | ~980–1,050 MHz SM (~0.5× of 2.03 GHz boost) / 3.99 GHz DRAM |
| CUDA / NCU / Python Stack | CUDA 13.0 / NCU `2025.3.0` / PyTorch `2.14.1+cu130` / Triton `3.8.0` |
| NCU Profile Flags | `--profile-from-start off --set full --cache-control all --clock-control base` |

Representative 8-case PTX/SASS/NCU matrix (covering every compiled tile/schedule regime across Inkling-2-Mini & Inkling-2-Small, plus `qkv_bmm` and `tma4_abl` ablations):

- `mini_tp1_m1` `(K=2304, q_side=6552, kv=1024, M=1)` — single-wave low-M `tma_w_m16n64k256_s4` (`135 CTAs`), plus `qkv_bmm` & `tma4_abl (BM=16)`
- `mini_tp1_m32` `(K=2304, q_side=6552, kv=1024, M=32)` — low-M `BM=32` `tma_w_m32n64k256_s4` (`135 CTAs`), plus `tma4_abl (BM=32)`
- `small_tp1_m1` `(K=4608, q_side=13104, kv=1024, M=1)` — multi-wave occupancy tier `tma_w_m16n64k128_s5` (`237 CTAs`), plus `qkv_bmm` & `tma4_abl (BM=16)`
- `mini_tp2_m8` `(K=2304, q_side=3276, kv=512, M=8)` — mid-narrow TP wave-fill tier `tma_w_m16n32k256_s4` (`136 CTAs`)
- `mini_tp8_m8` `(K=2304, q_side=819, kv=128, M=8)` — ultra-narrow TP + unaligned `q_side=819` tier `tma_w_m16n16k256_s4` (`69 CTAs`)
- `mini_tp1_m64` `(K=2304, q_side=6552, kv=1024, M=64)` — mid-M 4-TMA `tcgen05` `tma4_m64n64k128_w4s5` (`135 CTAs`)
- `mini_tp1_m128` `(K=2304, q_side=6552, kv=1024, M=128)` — mid-M `BM=128` `tcgen05` `tma4_m128n64k128_w4s4` (`135 CTAs`)
- `small_tp1_m64` `(K=4608, q_side=13104, kv=1024, M=64)` — wide multi-wave `tcgen05` `tma4_m64n128k128_w8s4` (`119 CTAs`)

All 13 compiled Triton variants pass exact fp64 rounding verification (`|(out - ref)| <= 2e-4 + |bf16(ref) - ref|`) on SM103.

## Procedure & Artifacts

- **Standalone profiling & benchmark harness (exact vLLM `qkv_sm100` kernels + `3x linear` + `qkv_bmm` + `tma4_abl`)**: [`experiments/ops/triton/inkling2_qkv_sm100_profile.py`](../experiments/ops/triton/inkling2_qkv_sm100_profile.py)
- **End-to-end PTX / SASS / NCU / Cold-HBM reproduction script**: [`profile/ncu/run_inkling2_qkv_sm100_ncu.sh`](../profile/ncu/run_inkling2_qkv_sm100_ncu.sh)
- **Raw B300 SM103 NCU CSV (39 launches: 8 cases × baseline Q/K/V [+2 cuBLAS `splitKreduce`] + Ours + 2 `qkv_bmm` + 3 `tma4_abl`)**: [`profile/ncu/inkling2_qkv_sm100_sm103_raw.csv`](../profile/ncu/inkling2_qkv_sm100_sm103_raw.csv)
- **Static SM103 PTX dumps (13 kernels)**: [`profile/ptx/inkling2_qkv_sm100/`](../profile/ptx/inkling2_qkv_sm100/)
- **Static SM103 `cuobjdump` SASS + NCU `--page details` & `--page source --print-source sass` (45 files)**: [`profile/sass/inkling2_qkv_sm100/`](../profile/sass/inkling2_qkv_sm100/)

### Reproducible Kernel & End-to-End Commands

```bash
# 1. Re-parse checked-in SM103 NCU CSV locally (CPU-only)
python3 experiments/ops/triton/inkling2_qkv_sm100_profile.py \
  --mode parse-ncu --num-sms 148 --csv profile/ncu/inkling2_qkv_sm100_sm103_raw.csv

# 2. Inspect NCU launch manifest (CPU-only)
python3 experiments/ops/triton/inkling2_qkv_sm100_profile.py --mode manifest --num-sms 148

# 3. Full GPU reproduction (dumps PTX/SASS, runs NCU --set full, exports, runs Cold-HBM + ablation)
PYTHON_BIN=/path/to/python bash profile/ncu/run_inkling2_qkv_sm100_ncu.sh

# 4. Standalone Cold-HBM 8-shape x 11-M kernel benchmark & 4-TMA/Eager ablation
python3 experiments/ops/triton/inkling2_qkv_sm100_profile.py --mode bench
python3 experiments/ops/triton/inkling2_qkv_sm100_profile.py --mode bench-ablation

# 5. vLLM unit & model tests (in vllm worktree, commit 2ee9567e18)
pytest tests/models/inkling2/test_core_ops.py -k "sm100_qkv or sm100_attention_project_with_lora" -q
VLLM_GPU_SYNC_CHECK=error pytest tests/models/inkling2/test_model.py -k "not test_tiny_model_routed_experts" -q

# 6. vLLM full-model forward benchmark (ABBA across base and PR, Inkling-2-Mini TP1 DSpark-7)
vllm bench forward \
  --model thinkingmachines/Inkling-2-Mini --load-format auto \
  --tensor-parallel-size 1 --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --exclude-sampler --kv-len-jitter 0 --iters 20 --samples 5 --seed 0 \
  --case d1=1*1@2048 --case v1=1*8@2048:7 --case v2=2*8@2048:7 \
  --case v4=4*8@2048:7 --case v8=8*8@2048:7 --case v16=16*8@2048:7 --case p256=256 \
  --output-json forward_arm.json --profile-dir forward_arm_prof

# 7. vLLM steady-state non-speculative online serving (ABBA across base and PR)
vllm serve thinkingmachines/Inkling-2-Mini \
  --tensor-parallel-size 1 --reasoning-parser inkling \
  --gpu-memory-utilization 0.90 --port 18012
for pair in "1:16" "8:32" "16:48" "32:96" "64:128"; do
  C="${pair%%:*}"; N="${pair##*:}"
  vllm bench serve --backend vllm --model thinkingmachines/Inkling-2-Mini \
    --port 18012 --dataset-name random \
    --random-input-len 1024 --random-output-len 512 \
    --num-prompts "$N" --max-concurrency "$C" \
    --ignore-eos --temperature 0 --seed 0 --num-warmups 4
done
```

---

## Evidence

### 1. Static PTX, SASS & Resource Usage (`cuobjdump --dump-resource-usage`, SM103)

| Case | Var | Config | `REG` | `LOC` | PTX | SASS | `UTCHMMA` | `HMMA` | `UTMALDG` | `LDGSTS` | `LDSM` | `mbarrier` (PTX) | `BAR/SYNC` | `SETMAXREG` | `GDC` (`ACQBULK`/`PREEXIT`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mini_tp1_m1` | **Ours** | `tma_w_m16n64k256_s4` | **106** | 0 | **463** | **504** | 0 | 32 | **4** | 16 | 32 | **11** | **24** | **0** | 2 |
| `mini_tp1_m1` | `qkv_bmm` | `qkv_bmm_m16n32k128_s4` | 48 | 0 | 448 | 448 | 0 | 16 | **0** | **32** | 20 | 0 | 6 | 0 | 2 |
| `mini_tp1_m1` | `tma4_abl` | `tma4_abl_m16n64k128_s5` | **255** | 0 | 993 | 1,216 | **0** | **48** | 6 | 0 | 48 | **104** | **153** | **12** | 2 |
| `mini_tp1_m32` | **Ours** | `tma_w_m32n64k256_s4` | **128** | 0 | **687** | **736** | 0 | 64 | **4** | 32 | 48 | **11** | **24** | **0** | 2 |
| `mini_tp1_m32` | `tma4_abl` | `tma4_abl_m32n64k128_s5` | **255** | 0 | 1,167 | 1,384 | **0** | **96** | 6 | 0 | 72 | **104** | **153** | **12** | 2 |
| `small_tp1_m1` | **Ours** | `tma_w_m16n64k128_s5` | **62** | 0 | **412** | **504** | 0 | 16 | **5** | 10 | 16 | **14** | **29** | **0** | 2 |
| `small_tp1_m1` | `qkv_bmm` | `qkv_bmm_m16n32k128_s4` | 48 | 0 | 415 | 408 | 0 | 16 | **0** | **32** | 20 | 0 | 6 | 0 | 2 |
| `small_tp1_m1` | `tma4_abl` | `tma4_abl_m16n64k128_s4` | **255** | 0 | 929 | 1,104 | **0** | **48** | 6 | 0 | 48 | **88** | **137** | **12** | 2 |
| `mini_tp2_m8` | **Ours** | `tma_w_m16n32k256_s4` | **69** | 0 | 382 | 432 | 0 | 16 | 4 | 16 | 24 | 11 | 24 | 0 | 2 |
| `mini_tp8_m8` | **Ours** | `tma_w_m16n16k256_s4` | **61** | 0 | 369 | 424 | 0 | 16 | 4 | 16 | 24 | 11 | 24 | 0 | 2 |
| `mini_tp1_m64` | **Ours** | `tma4_m64n64k128_w4s5` | 255 | 0 | 1,212 | 1,664 | **48** | **0** | 6 | 0 | 4 | 65 | 120 | 16 | 2 |
| `mini_tp1_m128` | **Ours** | `tma4_m128n64k128_w4s4` | 255 | 0 | 1,571 | 1,944 | **48** | **0** | 6 | 0 | 8 | 57 | 112 | 16 | 2 |
| `small_tp1_m64` | **Ours** | `tma4_m64n128k128_w8s4` | **168** | 0 | 1,203 | 1,640 | **48** | **0** | 6 | 0 | 4 | 57 | 112 | 16 | 2 |

**Key PTX / SASS findings** (verified directly in [`profile/sass/inkling2_qkv_sm100/`](../profile/sass/inkling2_qkv_sm100/)):

1. **Blackwell `tcgen05` (`UTCHMMA`) requires `BM >= 64` — proving why shrinking `_qkv_tma_kernel` to `BM = 16/32` fails**:
   - At `BM = 64/128` (`mini_tp1_m64`, `mini_tp1_m128`, `small_tp1_m64`), Triton emits **48× `tcgen05.mma.cta_group::1` → `UTCHMMA gdesc[...], tmem[...]`** ([`sm103_ours_small_tp1_m64_cuobjdump.sass`](../profile/sass/inkling2_qkv_sm100/sm103_ours_small_tp1_m64_cuobjdump.sass) `0x3a60–0x3b40`) plus 19 `tcgen05.{alloc,dealloc,st,ld,commit}` ops and **zero `HMMA`**.
   - When `_qkv_tma_kernel` is shrunk to `BM = 16` or `32` (`tma4_abl`), `UTCHMMA` drops to **0** and Triton silently falls back to warp-level **`HMMA.16816.F32.BF16`** ([`sm103_tma4_abl_mini_tp1_m1_cuobjdump.sass`](../profile/sass/inkling2_qkv_sm100/sm103_tma4_abl_mini_tp1_m1_cuobjdump.sass) `0x0f60`), **while still paying the entire warp-specialized producer/consumer scaffold**: `255` registers (`USETMAXREG.TRY_ALLOC.CTAPOOL` `0x0090`, 12× total), **88–104 `mbarrier`** ops (vs 11–14 in `_qkv_tma_w_kernel`), and **137–153 `BAR/SYNC`** (vs 24–29).
2. **`_qkv_tma_w_kernel` combines hardware 2D TMA weight loads (`UTMALDG.2D`) with lean warp-level `HMMA` and zero register spills (`LOC = 0`)**:
   - In [`sm103_ours_mini_tp1_m1_cuobjdump.sass`](../profile/sass/inkling2_qkv_sm100/sm103_ours_mini_tp1_m1_cuobjdump.sass), weights load via 4× `UTMALDG.2D` (`0x0980`, `0x0a80`, `0x0b50`, `0x14b0`), tiny activations load via `LDGSTS.E.BYPASS.128` (`0x09c0+`), PDL lowers cleanly to `ACQBULK` (`0x0030`) and `PREEXIT` (`0x1e40`), and multi-wave `small_tp1_m1` drops to just **`REG = 62`** (allowing 2 concurrent CTAs/SM).
3. **`qkv_bmm` emits zero TMA (`UTMALDG = 0`) and unconditionally double-executes `tl.dot`**:
   - In [`sm103_qkv_bmm_mini_tp1_m1_cuobjdump.sass`](../profile/sass/inkling2_qkv_sm100/sm103_qkv_bmm_mini_tp1_m1_cuobjdump.sass) (`0x04f0–0x09d0`), every CTA loads weights and *both* `x_lo` and `x_hi` via 32× `LDGSTS.E.BYPASS.128` and runs two `tl.dot` chains per K-step even for interior tiles that never cross a Q/K or K/V boundary.

---

### 2. Nsight Compute Full Metrics (`--set full --cache-control all --clock-control base`, B300 SM103)

> Note: `--clock-control base` locks B300 to ~980–1,050 MHz SM (~0.5× of boost), so compare relative ratios and hardware counters inside NCU and use Section 4's boost-clock CUDA Graph benchmark for production µs.

#### Combined 3× `linear()` vs Fused Latency (NCU Base Clock, µs)

| Case | 3× `linear()` Launches | 3× Base (µs) | Ours (µs) | Ours vs Base | `qkv_bmm` (µs) | Ours vs `qkv_bmm` | `tma4_abl` (µs) | Ours vs `tma4_abl` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mini_tp1_m1` | 3× CuTe-DSL (`16.77 + 6.91 + 7.20`) | 30.88 | **16.45** | **1.88×** | 24.35 | **1.48×** | 19.52 | **1.19×** |
| `mini_tp1_m32` | 3× CuTe-DSL (`19.23 + 9.28 + 9.57`) | 38.08 | **20.61** | **1.85×** | — | — | 22.53 | **1.09×** |
| `small_tp1_m1` | 3× CuTe-DSL (`29.92 + 7.97 + 8.03`) | 45.92 | **37.86** | **1.21×** | 68.00 | **1.80×** | 50.40 | **1.33×** |
| `mini_tp2_m8` | 3× CuTe-DSL (`9.70 + 8.29 + 7.81`) | 25.79 | **14.27** | **1.81×** | — | — | — | — |
| `mini_tp8_m8` | 3× CuTe-DSL (`10.21 + 7.10 + 7.26`) | 24.58 | **12.58** | **1.95×** | — | — | — | — |
| `mini_tp1_m64` | 3× cuBLAS (`15.14 + 12.35 + 13.28`) | 40.77 | **17.95** | **2.27×** | — | — | — | — |
| `mini_tp1_m128` | 3× cuBLAS (`14.85 + 13.02 + 13.54`) | 41.41 | **21.63** | **1.91×** | — | — | — | — |
| `small_tp1_m64` | 3× cuBLAS + 2× `splitKreduce` (`28.64 + 19.65 + 20.83`) | 69.12 | **36.90** | **1.87×** | — | — | — | — |

#### Per-Launch Pipe Utilization, Occupancy & Bandwidth (Key Launches)

| ID | Case | Var | Config | Grid | Dur (µs) | Cycles | SM% | TC% | LSU% | DRAM (GB/s) | Reg | SMEM (KB) | ThOcc% | AchOcc% | Iss% |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `mini_tp1_m1` | Base Q | `cutedsl_Q(6552)` | `(103,2,1)` | 16.77 | 17,707 | 15.0 | 4.6 | 0.9 | 1,801.7 | 20 | 233.5 | 12.5 | 10.8 | 10.0 |
| 1–2 | `mini_tp1_m1` | Base K,V | `cutedsl_K/V(1024)` | `(512,1,1)` | 6.91 / 7.20 | 7.5k | 4.0 | 0.0 | 10.2 | 684 / 657 | 48 | 1.2 | 60.9 | 15.8 | 13.0 |
| 3 | `mini_tp1_m1` | **Ours** | `tma_w_m16n64k256_s4` | `(135,1,1)` | **16.45** | **17,355** | 12.4 | **20.5** | 16.3 | **2,410.8** | 106 | 124.0 | 6.2 | 6.2 | 15.6 |
| 4 | `mini_tp1_m1` | `qkv_bmm` | `qkv_bmm_m16n32k128_s4` | `(269,1,1)` | 24.35 | 26,309 | 18.7 | 22.1 | 25.3 | 1,628.3 | 48 | 50.2 | 25.0 | 11.6 | 21.4 |
| 5 | `mini_tp1_m1` | `tma4_abl` | `tma4_abl_m16n64k128_s5` | `(135,1,1)` | 19.52 | 20,983 | 9.8 | 15.7 | 10.4 | 2,032.1 | 255 | 103.8 | 12.5 | 12.3 | 12.4 |
| 9 | `mini_tp1_m32` | **Ours** | `tma_w_m32n64k256_s4` | `(135,1,1)` | **20.61** | **21,263** | 19.5 | **30.0** | 17.1 | **1,945.2** | 128 | 148.6 | 6.2 | 6.3 | 17.3 |
| 10 | `mini_tp1_m32` | `tma4_abl` | `tma4_abl_m32n64k128_s5` | `(135,1,1)` | 22.53 | 23,816 | 17.9 | 26.3 | 12.2 | 1,779.9 | 255 | 124.3 | 12.5 | 12.9 | 13.3 |
| 14 | `small_tp1_m1` | **Ours** | `tma_w_m16n64k128_s5` | `(237,1,1)` | **37.86** | **39,403** | 19.4 | **25.6** | 23.3 | **3,792.3** | 62 | 83.1 | 12.5 | 10.4 | 24.5 |
| 15 | `small_tp1_m1` | `qkv_bmm` | `qkv_bmm_m16n32k128_s4` | `(474,1,1)` | 68.00 | 73,164 | 22.4 | 27.0 | 29.8 | 2,104.8 | 48 | 50.2 | 25.0 | 20.1 | 22.9 |
| 16 | `small_tp1_m1` | `tma4_abl` | `tma4_abl_m16n64k128_s4` | `(237,1,1)` | 50.40 | 54,532 | 13.8 | 19.1 | 12.3 | 2,847.7 | 255 | 83.3 | 12.5 | 12.5 | 13.0 |
| 20 | `mini_tp2_m8` | **Ours** | `tma_w_m16n32k256_s4` | `(136,1,1)` | **14.27** | **15,275** | 9.4 | 12.3 | 16.1 | **1,398.0** | 69 | 74.9 | 18.8 | 6.2 | 16.1 |
| 24 | `mini_tp8_m8` | **Ours** | `tma_w_m16n16k256_s4` | `(69,1,1)` | **12.58** | **13,676** | 5.1 | 13.5 | 17.5 | **405.3** | 61 | 50.3 | 25.0 | 6.2 | 17.5 |
| 25–27 | `mini_tp1_m64` | Base Q/K/V | `3x_cublas` | `(104..128,1,1)` | 15.14 / 12.35 / 13.28 | 43.0k sum | 25.9 | 22.9 / 7.1 | 0.5 | 2,015 / 407 / 379 | 255 | 157–221 | 12.5 | 9.6 | 8.9 |
| 28 | `mini_tp1_m64` | **Ours** | `tma4_m64n64k128_w4s5` | `(135,1,1)` | **17.95** | **18,544** | 26.6 | **37.1** | 1.8 | **2,258.8** | 255 | 165.1 | 12.5 | 12.2 | 11.2 |
| 32 | `mini_tp1_m128` | **Ours** | `tma4_m128n64k128_w4s4` | `(135,1,1)` | **21.63** | **21,110** | 34.6 | 30.1 | 2.5 | **1,916.1** | 255 | 197.9 | 12.5 | 12.2 | 11.4 |
| 33–37 | `small_tp1_m64` | Base Q/K/V | `3x_cublas + 2x splitKred` | `(138 / 64 / 32x4)` | 28.64 + 19.65 + 20.83 | 71.5k sum | 47.7 / 15 | 64.1 / 14 | 0.3–4.4 | 4,360 / 804 / 70 | 255/32 | 214/173/1 | 12.5 | 10.4 | 6.8–14 |
| 38 | `small_tp1_m64` | **Ours** | `tma4_m64n128k128_w8s4` | `(119,1,1)` | **36.90** | **36,172** | **44.2** | **65.3** | 1.5 | **3,931.5** | **168** | 197.9 | **18.8** | **18.2** | 9.3 |

---

### 3. Memory Traffic, Dynamic Instructions & Warp Stall CPI Breakdown

| ID | Case | Var | `Inst(K)` | TMA (MB) | DRAM (MB) | L1Hit% | L2Hit% | `long_sb` | `short_sb` | `barrier` | `wait` | `not_sel` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `mini_tp1_m1` | Base Q | 500.4 | 34.17 | 30.21 | 9.7 | 3.0 | **10.97** | 1.09 | 0.71 | 1.97 | 0.03 |
| 3 | `mini_tp1_m1` | **Ours** | **936.8** | **39.81** | 39.65 | 0.5 | 0.9 | **1.69** | 1.25 | **0.15** | 1.90 | 0.00 |
| 4 | `mini_tp1_m1` | `qkv_bmm` | **2,403.8** | **0.00** | 39.65 | 0.0 | 1.5 | 0.35 | **4.77** | 0.26 | 1.76 | 0.11 |
| 5 | `mini_tp1_m1` | `tma4_abl` | 981.3 | **49.77** | 39.67 | 0.0 | 5.2 | **5.42** | 0.66 | **5.43** | 2.63 | 0.02 |
| 9 | `mini_tp1_m32` | **Ours** | 1,436.8 | **39.81** | 40.09 | 0.9 | 12.6 | **1.21** | 1.08 | **0.14** | 1.84 | 0.00 |
| 10 | `mini_tp1_m32` | `tma4_abl` | 1,260.5 | **59.72** | 40.10 | 27.3 | 11.8 | **4.75** | 0.62 | **4.97** | 2.74 | 0.02 |
| 14 | `small_tp1_m1` | **Ours** | **4,163.3** | **139.79** | 143.56 | 0.3 | 0.6 | **1.26** | 2.17 | **0.32** | 1.58 | 0.12 |
| 15 | `small_tp1_m1` | `qkv_bmm` | **7,373.5** | **0.00** | 143.12 | 0.0 | 1.9 | 0.66 | **9.40** | 0.41 | 1.80 | 0.31 |
| 16 | `small_tp1_m1` | `tma4_abl` | 2,960.8 | **174.74** | 143.52 | 0.0 | 5.3 | **5.86** | 0.47 | **4.80** | 2.85 | 0.02 |
| 28 | `mini_tp1_m64` | **Ours** | 741.9 | 79.63 | 40.55 | 31.0 | 19.5 | **2.74** | 0.85 | 10.32 | 1.30 | 0.02 |
| 32 | `mini_tp1_m128` | **Ours** | 920.8 | 119.44 | 41.45 | 33.2 | 33.9 | **2.73** | 0.85 | 10.13 | 1.12 | 0.01 |
| 38 | `small_tp1_m64` | **Ours** | 1,270.6 | 210.57 | 145.06 | 36.3 | 14.6 | **4.42** | 1.10 | 22.36 | 1.22 | 0.18 |

Every latency gap maps directly to hardware counters:
- **`tma4_abl` vs Ours (`_qkv_tma_w_kernel`)**: `barrier` stall CPI explodes **15×–36×** (`0.15 -> 5.43` on `mini_tp1_m1`, `0.14 -> 4.97` on `mini_tp1_m32`, `0.32 -> 4.80` on `small_tp1_m1`), `long_sb` jumps **3.2×–4.7×**, and TMA read traffic rises **+25% to +50%** (`39.81 -> 49.77 / 59.72 MB`, `139.79 -> 174.74 MB`) because all 4 TMA descriptors fetch full `BM`-row activation tiles over the crossbar for `HMMA` consumers that cannot use `tcgen05`.
- **`qkv_bmm` vs Ours**: `qkv_bmm` executes **1.77×–2.57× more dynamic warp instructions** (`2,404K` vs `937K` on `mini_tp1_m1`, `7,374K` vs `4,163K` on `small_tp1_m1`) with **zero TMA (`0.00 MB`)**, causing `short_sb` (SMEM/LDSM/LDGSTS dependency stalls) to spike **3.8×–4.3×** (`4.77` vs `1.25`, `9.40` vs `2.17`) and cutting effective DRAM bandwidth nearly in half (`2,105` vs `3,792 GB/s`).
- **`3x cuBLAS` vs Ours (`M = 64, 128`)**: on `mini_tp1_m64`, cuBLAS runs `Q` at `2,015 GB/s`, then runs `K` and `V` (`N = 1024`) separately at only **379–407 GB/s** (`12.35 + 13.28 us`). On `small_tp1_m64` (`K = 4608, N = 1024`), cuBLAS resorts to split-K on both `K` and `V`, adding two `cublasLt::splitKreduce` launches (`7.14 us` + `8.35 us` at `65–76 GB/s`), totaling **5 launches / `69.12 us`** vs our single **119-CTA `UTCHMMA` launch (`36.90 us`, `3,932 GB/s`, `65.3%` TC)**.

---

### 4. Cold-HBM Rotating-Ring CUDA Graph Benchmark (Boost Clock, Ring ≥ 420 MB, 6 ABBA Rounds)

| Shape (`K, q_side, kv`) | `M=1` | `M=8` | `M=16` | `M=32` | `M=64` | `M=128` | `M=256` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mini TP1 (`2304, 6552, 1024`) | 13.79 → **9.14 µs** (`1.51×`, `4.34 TB/s`) | 12.92 → **9.17 µs** (`1.41×`) | 14.12 → **9.24 µs** (`1.53×`) | 15.28 → **10.13 µs** (`1.51×`) | 17.15 → **10.20 µs** (`1.68×`) | 16.80 → **11.47 µs** (`1.46×`) | 19.43 → 19.41 µs (`1.00×` fb) |
| Mini TP2 (`2304, 3276, 512`) | fallback (`1.00×`) | 7.43 → **6.54 µs** (`1.14×`) | 8.11 → **6.56 µs** (`1.24×`) | 10.43 → **7.51 µs** (`1.39×`) | 15.18 → **7.92 µs** (`1.92×`) | 14.44 → **9.48 µs** (`1.52×`) | 14.86 → 14.85 µs (`1.00×` fb) |
| Mini TP4 (`2304, 1638, 256`) | fallback (`1.00×`) | 8.64 → **5.68 µs** (`1.52×`) | 8.32 → **5.71 µs** (`1.46×`) | 9.15 → **6.51 µs** (`1.41×`) | 14.55 → **7.23 µs** (`2.01×`) | 14.56 → **9.00 µs** (`1.62×`) | 13.89 → 13.89 µs (`1.00×` fb) |
| Mini TP8 (`2304, 819, 128`) | fallback (`1.01×`) | 7.73 → **5.32 µs** (`1.45×`) | 8.79 → **5.33 µs** (`1.65×`) | 8.62 → **6.19 µs** (`1.39×`) | 13.59 → **7.03 µs** (`1.93×`) | 14.00 → **8.82 µs** (`1.59×`) | 14.34 → 14.34 µs (`1.00×` fb) |
| Small TP1 (`4608, 13104, 1024`) | 27.33 → **24.53 µs** (`1.11×`, `5.69 TB/s`) | 26.51 → **24.85 µs** (`1.07×`) | 27.95 → **25.11 µs** (`1.11×`) | 33.01 → **27.21 µs** (`1.21×`) | 35.33 → **27.09 µs** (`1.30×`) | 37.91 → **29.96 µs** (`1.27×`) | 43.66 → 42.74 µs (`1.02×` fb) |
| Small TP2 (`4608, 6552, 512`) | 18.47 → **14.39 µs** (`1.28×`) | 19.19 → **14.55 µs** (`1.32×`) | 19.88 → **14.60 µs** (`1.36×`) | 22.27 → **16.19 µs** (`1.38×`) | 25.24 → **15.87 µs** (`1.59×`) | 25.79 → **18.13 µs** (`1.42×`) | 30.64 → 30.73 µs (`1.00×` fb) |
| Small TP4 (`4608, 3276, 256`) | fallback (`1.00×`) | 12.47 → **10.17 µs** (`1.23×`) | 12.36 → **10.25 µs** (`1.21×`) | 15.61 → **12.14 µs** (`1.29×`) | 18.10 → **12.12 µs** (`1.49×`) | 21.23 → **15.16 µs** (`1.40×`) | 22.25 → 22.26 µs (`1.00×` fb) |
| Small TP8 (`4608, 1638, 128`) | fallback (`1.00×`) | 10.11 → **9.08 µs** (`1.11×`) | 12.40 → **9.09 µs** (`1.36×`) | 12.78 → **10.67 µs** (`1.20×`) | 16.62 → **11.27 µs** (`1.48×`) | 17.03 → **14.60 µs** (`1.17×`) | 20.36 → 20.36 µs (`1.00×` fb) |

#### 4-TMA Low-M Boost-Clock Ablation (`M <= 32`) & Eager-Mode Overhead

- **4-TMA low-M ablation (`--mode bench-ablation`)**:
  - Mini TP1: `tma_w` `9.14–10.15 µs` (`1.40–1.52×`) vs `tma4(BM=16)` `10.22–10.25 µs` at `M=1..16` and `16.92 µs` (`0.91×`) at `M=32`; `tma4(BM=32)` `10.99–11.42 µs`; `tma4(BM=64)` `13.01–13.36 µs` (`0.97–1.09×` at `M=1..16`).
  - Small TP1: `tma_w` `24.54–27.25 µs` (`1.07–1.21×`) vs `tma4(BM=16)` `31.30–31.79 µs` (`0.84–0.87×`, `58.93 µs` / `0.56×` at `M=32`); `tma4(BM=32)` `34.84–35.90 µs` (`0.75–0.93×`); `tma4(BM=64)` `32.04–44.19 µs` (`0.61–1.02×`).
- **Eager-mode (non-CUDA-Graph) wall-clock latency**:
  - `M = 1, 16, 32`: `525–633 µs` (`3x FlashInfer CuTe-DSL` Python dispatch) → **`21.0–27.1 µs`** (**`22.5×–28.3×` faster**).
  - `M = 64, 128`: `32.0–39.1 µs` (`3x cuBLAS`) → **`28.2–29.7 µs`** (**`1.09×–1.32×` faster** despite 4 `TensorDescriptor` constructions).
- **Cold JIT & End-to-End vLLM Validation (Inkling-2-Mini TP1 on SM103)**:
  - Cold Triton JIT compile (fresh cache): `~2.0 s` total across all 4 tile configs; full `vllm serve` startup is `161 s / 162 s` (PR) vs `173 s / 181 s` (Base), with zero runtime JIT monitor warnings.
  - `vllm bench forward --exclude-sampler` (DSpark-7, KV=2048, ABBA): `-2.83%` (`d1`), `-2.59%` (`v1`), `-2.29%` (`v2`), `-1.11%` (`v4`), `-2.24%` (`v8`), `-1.78%` (`v16`), `-0.08%` (`p256`).
  - Steady-state non-speculative `vllm bench serve` (`1024 in / 512 out`, `C=1..64`, ABBA): median ITL improves `-1.01%` to `-3.55%` across all concurrencies (`+1.36%` to `+3.40%` output throughput for `C = 1..32`, `-0.60%` at `C = 64` within TTFT variance).
  - GSM8K 8-shot greedy (all 1,319 test questions): `1,215/1,319` (`92.12%`) Base vs `1,215/1,319` (`92.12%`) PR.

## Interpretation

1. **Why fusion wins across both low-M and mid-M on 148-SM Blackwell**: Inkling-2's `K` and `V` projections (`N = 1024` at TP1 down to `N = 128` at TP8) are too narrow to saturate 148 SMs alone. Running them sequentially forces either severely underfilled launches (`88–684 GB/s` in CuTe-DSL / `379–407 GB/s` in cuBLAS) or cuBLAS split-K with a `7–8 µs` `splitKreduce` launch tax. A single segment-aligned 2D grid packs Q+K+V into one ~1-wave launch (`119–136 CTAs`), cutting 56 launches/step and lifting effective DRAM bandwidth to `2.4–3.9 TB/s` (locked base clock) / `4.3–5.7 TB/s` (boost clock).
2. **Why the two-kernel split at `M = 32` is hardware-mandated by SM100/SM103 `tcgen05`**: `UTCHMMA` requires `BM >= 64`. Below `M = 32`, `warp_specialize=True` 4-TMA falls back to `HMMA` while retaining 255-register `USETMAXREG` pools, 88–104 `mbarrier` ops, and 15×–36× higher barrier stall CPI. Keeping `_qkv_tma_w_kernel` (TMA weights + `LDGSTS` activations, `REG = 61–128`) for `M <= 32` and `_qkv_tma_kernel` (4-TMA `tcgen05` `UTCHMMA`) for `33 <= M <= 128` gets the hardware sweet spot of each regime.
3. **Why `qkv_bmm` cannot be reused on SM103**: lacking TMA (`0.00 MB`) and unconditionally running double `tl.dot` on every CTA doubles dynamic instruction count and causes `short_sb` stalls to jump 4×, making it slower than 3× `linear()` on 7 of 8 shapes.

## Limits

- All PTX, SASS, NCU, and runtime benchmarks were collected on **SM103 (B300, 148 SMs)**. SM100 (B200) shares `is_device_capability_family(100)` and the same TMA / `tcgen05` / PDL ISA, but has not yet been hardware-benchmarked or NCU-profiled here (tile thresholds in `qkv_sm100.py` scale by runtime `num_compute_units()`).
- In NCU `--mode ncu`, `small_tp1_m64` triggers cuBLAS's split-K path (`5` baseline launches including 2× `splitKreduce`); `parse_ncu_csv` aligns these dynamically via `map_ncu_rows`.

## Next question

- On 148-SM B300, `small_tp1_m64` (`tma4_m64n128k128_w8s4`) reaches `65.3%` TC utilization and `3.93 TB/s` (locked base clock) with `barrier` stall CPI at `22.36` (producer-consumer TMA/tcgen05 synchronization under 1 CTA/SM). Testing whether persistent scheduling or 2-CTA `tcgen05.mma.cta_group::2` multicast (when Triton exposes cluster TMA multicast cleanly for segmented Q/K/V) can push `M = 64..128` past `6.0 TB/s`—and collecting matching NCU counters on SM100 (B200)—is the natural follow-up.
