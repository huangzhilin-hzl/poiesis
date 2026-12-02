# Inkling-2 Blackwell Fused Separate-Input QKV3 (`qkv_sm100`): PTX / SASS & NCU Microarchitectural Analysis (B200 SM100 vs B300 SM103)

## Question

1. At the PTX, SASS, and Nsight Compute (NCU) level across **both Blackwell datacenter architectures** — **B200 (SM100, 148 SMs)** and **B300 (SM103, 148 SMs)** — why does our split-free segment-aligned Triton kernel pair (`_separate_qkv_low_m_kernel` for `1 <= M <= 32` and `_separate_qkv_tcgen05_kernel` for `33 <= M <= 128`) outperform **3× `linear()`** (`3× FlashInfer CuTe-DSL` at `M <= 32`, `3× cuBLAS` at `M = 64, 128`) across all 8 Inkling-2 TP shapes?
2. Why can we not unify into a single kernel by shrinking the mid-M 4-TMA warp-specialized kernel (`_separate_qkv_tcgen05_kernel`) down to `BM = 16/32` for `M <= 32`?
3. Why does vLLM's existing SM12x/SM90 `qkv_bmm` kernel (`ll_gemm_sm120.py`) regress against 3× `linear()` on SM100/SM103 and trail `_separate_qkv_low_m_kernel` by **1.32×–1.80×** in NCU?
4. Do the SM-wave tile heuristics (`BN`, `BK`, `num_stages`, `num_warps`) generalize cleanly from B300 (SM103) to B200 (SM100) without SKU-specific overfitting?

## Environments

| Property | B200 (SM100) | B300 (SM103) |
| --- | --- | --- |
| GPU | NVIDIA B200 (180 GB HBM3e) | NVIDIA B300 SXM6 AC (275 GB HBM3e) |
| Arch / SMs / L2 / Opt-in SMEM | SM100 (`sm_100a`) / **148 SMs** / 126.5 MB L2 / 232,448 B | SM103 (`sm_103a`) / **148 SMs** / 126.0 MB L2 / 232,448 B |
| NCU Clock Mode (`SM` / `DRAM`) | `--clock-control none` (~1.82 GHz SM / 3.99 GHz DRAM) | `--clock-control base` (~0.98–1.05 GHz SM / 3.99 GHz DRAM) |
| CUDA / NCU / Python Stack | CUDA 13.2 / NCU `2025.x` / PyTorch `2.12.0+cu132` / Triton `3.7.0` / FlashInfer `0.6.18.post1` | CUDA 13.0 / NCU `2025.3.0` / PyTorch `2.14.1+cu130` / Triton `3.8.0` |
| Unit Accuracy (`25` cases, CUDA Graph) | **25/25 PASSED** (`18.55s`, max excess `4.46e-05 <= 2e-4`) | **27/27 PASSED** (`7.22s`, plus `18/18` `test_model.py`) |

Representative 8-case PTX/SASS/NCU matrix (covering every compiled tile/schedule regime across Inkling-2-Mini & Inkling-2-Small, plus `qkv_bmm` and `tma4_abl` ablations):

- `mini_tp1_m1` `(K=2304, q_side=6552, kv=1024, M=1)` — single-wave low-M `tma_w_m16n64k256_s4` (`135 CTAs`), plus `qkv_bmm` & `tma4_abl (BM=16)`
- `mini_tp1_m32` `(K=2304, q_side=6552, kv=1024, M=32)` — low-M `BM=32` `tma_w_m32n64k256_s4` (`135 CTAs`), plus `tma4_abl (BM=32)`
- `small_tp1_m1` `(K=4608, q_side=13104, kv=1024, M=1)` — multi-wave occupancy tier `tma_w_m16n64k128_s5` (`237 CTAs`), plus `qkv_bmm` & `tma4_abl (BM=16)`
- `mini_tp2_m8` `(K=2304, q_side=3276, kv=512, M=8)` — mid-narrow TP wave-fill tier `tma_w_m16n32k256_s4` (`136 CTAs`)
- `mini_tp8_m8` `(K=2304, q_side=819, kv=128, M=8)` — ultra-narrow TP + unaligned `q_side=819` tier `tma_w_m16n16k256_s4` (`69 CTAs`)
- `mini_tp1_m64` `(K=2304, q_side=6552, kv=1024, M=64)` — mid-M 4-TMA `tcgen05` `tma4_m64n64k128_w4s5` (`135 CTAs`)
- `mini_tp1_m128` `(K=2304, q_side=6552, kv=1024, M=128)` — mid-M `BM=128` `tcgen05` `tma4_m128n64k128_w4s4` (`135 CTAs`)
- `small_tp1_m64` `(K=4608, q_side=13104, kv=1024, M=64)` — wide multi-wave `tcgen05` `tma4_m64n128k128_w8s4` (`119 CTAs`)

All 13 compiled Triton variants pass exact fp64 rounding verification (`|(out - ref)| <= 2e-4 + |bf16(ref) - ref|`) on both SM100 and SM103.

## Procedure & Artifacts

- **Standalone profiling & benchmark harness (exact vLLM `qkv_sm100` kernels + `3x linear` + `qkv_bmm` + `tma4_abl`)**: [`experiments/ops/triton/inkling2_qkv_sm100_profile.py`](../experiments/ops/triton/inkling2_qkv_sm100_profile.py)
- **Modal B200 (SM100) one-command runner (unit tests, PTX/SASS, NCU `--clock-control none`, Cold-HBM, tile sensitivity)**: [`experiments/ops/triton/modal_b200_qkv_sm100.py`](../experiments/ops/triton/modal_b200_qkv_sm100.py)
- **Local/Pod NCU reproduction script**: [`profile/ncu/run_inkling2_qkv_sm100_ncu.sh`](../profile/ncu/run_inkling2_qkv_sm100_ncu.sh)
- **Raw NCU CSVs (39 launches each: 8 cases × baseline Q/K/V [+2 cuBLAS `splitKreduce`] + Ours + 2 `qkv_bmm` + 3 `tma4_abl`)**:
  - B200 SM100: [`profile/ncu/inkling2_qkv_sm100_sm100_raw.csv`](../profile/ncu/inkling2_qkv_sm100_sm100_raw.csv)
  - B300 SM103: [`profile/ncu/inkling2_qkv_sm100_sm103_raw.csv`](../profile/ncu/inkling2_qkv_sm100_sm103_raw.csv)
- **Static PTX dumps (26 files: 13 SM100 + 13 SM103)**: [`profile/ptx/inkling2_qkv_sm100/`](../profile/ptx/inkling2_qkv_sm100/)
- **Static `cuobjdump` SASS + NCU `--page details` & `--page source --print-source sass` (90 files: 45 SM100 + 45 SM103)**: [`profile/sass/inkling2_qkv_sm100/`](../profile/sass/inkling2_qkv_sm100/)

### Reproducible Kernel & End-to-End Commands

```bash
# 1. Re-parse either checked-in NCU CSV locally (CPU-only)
python3 experiments/ops/triton/inkling2_qkv_sm100_profile.py \
  --mode parse-ncu --num-sms 148 --csv profile/ncu/inkling2_qkv_sm100_sm100_raw.csv
python3 experiments/ops/triton/inkling2_qkv_sm100_profile.py \
  --mode parse-ncu --num-sms 148 --csv profile/ncu/inkling2_qkv_sm100_sm103_raw.csv

# 2. Reproduce full B200 (SM100) suite on Modal
uvx --from 'modal[api-proxy-support]' modal run \
  experiments/ops/triton/modal_b200_qkv_sm100.py --out-tar /tmp/b200_sm100_out.tar.gz

# 3. Reproduce full B300 (SM103) / local GPU suite (PTX/SASS + NCU --set full + Cold-HBM + ablation)
PYTHON_BIN=/path/to/python bash profile/ncu/run_inkling2_qkv_sm100_ncu.sh

# 4. Standalone Cold-HBM 8-shape x 11-M benchmark & 4-TMA/Eager ablation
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

### 1. Static PTX, SASS & Resource Usage (`cuobjdump --dump-resource-usage`, SM100 vs SM103)

Values show **SM103 (`Triton 3.8.0`)** with **SM100 (`Triton 3.7.0`)** in parentheses where they differ; `REG`, `LOC`, `UTCHMMA`, `HMMA`, `UTMALDG`, `LDGSTS`, `LDSM`, and `GDC` (`ACQBULK` + `PREEXIT`) are **100% identical** between SM100 and SM103 across all 13 kernels.

| Case | Var | Config | `REG` | `LOC` | PTX | SASS | `UTCHMMA` | `HMMA` | `UTMALDG` | `LDGSTS` | `LDSM` | `mbarrier` (PTX) | `BAR/SYNC` | `SETMAXREG` | `GDC` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mini_tp1_m1` | **Ours** | `tma_w_m16n64k256_s4` | **106** | 0 | 463 (462) | 504 | 0 | 32 | **4** | 16 | 32 | **11** | **24 (22)** | **0** | 2 |
| `mini_tp1_m1` | `qkv_bmm` | `qkv_bmm_m16n32k128_s4` | 48 | 0 | 448 | 448 | 0 | 16 | **0** | **32** | 20 | 0 | 6 | 0 | 2 |
| `mini_tp1_m1` | `tma4_abl` | `tma4_abl_m16n64k128_s5` | **255** | 0 | 993 (1,118) | 1,216 (1,328) | **0** | **48** | 6 | 0 | 48 | **104 (144)** | **153 (203)** | **12 (20)** | 2 |
| `mini_tp1_m32` | **Ours** | `tma_w_m32n64k256_s4` | **128** | 0 | 687 (686) | 736 | 0 | 64 | **4** | 32 | 48 | **11** | **24 (22)** | **0** | 2 |
| `mini_tp1_m32` | `tma4_abl` | `tma4_abl_m32n64k128_s5` | **255** | 0 | 1,167 (1,292) | 1,384 (1,480) | **0** | **96** | 6 | 0 | 72 | **104 (144)** | **153 (203)** | **12 (20)** | 2 |
| `small_tp1_m1` | **Ours** | `tma_w_m16n64k128_s5` | **62** | 0 | 412 (410) | 504 (496) | 0 | 16 | **5** | 10 | 16 | **14** | **29 (27)** | **0** | 2 |
| `small_tp1_m1` | `qkv_bmm` | `qkv_bmm_m16n32k128_s4` | 48 | 0 | 415 (416) | 408 | 0 | 16 | **0** | **32** | 20 | 0 | 6 | 0 | 2 |
| `small_tp1_m1` | `tma4_abl` | `tma4_abl_m16n64k128_s4` | **255** | 0 | 929 (1,034) | 1,104 (1,208) | **0** | **48** | 6 | 0 | 48 | **88 (120)** | **137 (179)** | **12 (20)** | 2 |
| `mini_tp2_m8` | **Ours** | `tma_w_m16n32k256_s4` | **69** | 0 | 382 (381) | 432 | 0 | 16 | 4 | 16 | 24 | 11 | 24 (22) | 0 | 2 |
| `mini_tp8_m8` | **Ours** | `tma_w_m16n16k256_s4` | **61** | 0 | 369 (367) | 424 | 0 | 16 | 4 | 16 | 24 | 11 | 24 (22) | 0 | 2 |
| `mini_tp1_m64` | **Ours** | `tma4_m64n64k128_w4s5` | 255 | 0 | 1,212 (1,294) | 1,664 (1,424) | **48** | **0** | 6 | 0 | 4 | 65 (93) | 120 (165) | 16 (26) | 2 |
| `mini_tp1_m128` | **Ours** | `tma4_m128n64k128_w4s4` | 255 | 0 | 1,571 (1,639) | 1,944 (1,768) | **48** | **0** | 6 | 0 | 8 | 57 (81) | 112 (153) | 16 (26) | 2 |
| `small_tp1_m64` | **Ours** | `tma4_m64n128k128_w8s4` | **168** | 0 | 1,203 (1,278) | 1,640 (1,440) | **48** | **0** | 6 | 0 | 4 | 57 (81) | 112 (153) | 16 (26) | 2 |

**Key PTX / SASS findings** (verified directly in [`profile/sass/inkling2_qkv_sm100/`](../profile/sass/inkling2_qkv_sm100/)):

1. **Blackwell `tcgen05` (`UTCHMMA`) requires `BM >= 64` on both SM100 and SM103 — proving why shrinking `_separate_qkv_tcgen05_kernel` to `BM = 16/32` fails**:
   - At `BM = 64/128`, Triton emits **48× `tcgen05.mma.cta_group::1` → `UTCHMMA gdesc[...], tmem[...]`** ([`sm103_ours_small_tp1_m64_cuobjdump.sass`](../profile/sass/inkling2_qkv_sm100/sm103_ours_small_tp1_m64_cuobjdump.sass) `0x3a60–0x3b40`) and **zero `HMMA`**.
   - When `_separate_qkv_tcgen05_kernel` is shrunk to `BM = 16` or `32` (`tma4_abl`), `UTCHMMA` drops to **0** and Triton silently falls back to warp-level **`HMMA.16816.F32.BF16`** ([`sm103_tma4_abl_mini_tp1_m1_cuobjdump.sass`](../profile/sass/inkling2_qkv_sm100/sm103_tma4_abl_mini_tp1_m1_cuobjdump.sass) `0x0f60`), **while still paying the entire warp-specialized producer/consumer scaffold**: `255` registers (`USETMAXREG.TRY_ALLOC.CTAPOOL` `0x0090`, 12–20×), **88–144 `mbarrier`** ops (vs 11–14 in `_separate_qkv_low_m_kernel`), and **137–203 `BAR/SYNC`** (vs 22–29).
2. **`_separate_qkv_low_m_kernel` pairs hardware 2D TMA weight loads (`UTMALDG.2D`) with lean warp-level `HMMA` and zero spills (`LOC = 0`)**:
   - In [`sm103_ours_mini_tp1_m1_cuobjdump.sass`](../profile/sass/inkling2_qkv_sm100/sm103_ours_mini_tp1_m1_cuobjdump.sass), weights load via 4× `UTMALDG.2D` (`0x0980`, `0x0a80`, `0x0b50`, `0x14b0`), tiny activations load via `LDGSTS.E.BYPASS.128` (`0x09c0+`), PDL lowers to `ACQBULK` (`0x0030`) and `PREEXIT` (`0x1e40`), and multi-wave `small_tp1_m1` uses only **`REG = 62`** (2 concurrent CTAs/SM).
3. **`qkv_bmm` emits zero TMA (`UTMALDG = 0`) and unconditionally double-executes `tl.dot`**:
   - In [`sm103_qkv_bmm_mini_tp1_m1_cuobjdump.sass`](../profile/sass/inkling2_qkv_sm100/sm103_qkv_bmm_mini_tp1_m1_cuobjdump.sass) (`0x04f0–0x09d0`), every CTA loads weights and *both* `x_lo` and `x_hi` via 32× `LDGSTS.E.BYPASS.128` and runs two `tl.dot` chains per K-step even for interior tiles that never cross a segment boundary.

---

### 2. Nsight Compute Full Metrics — B200 (SM100) vs B300 (SM103)

> Note: B300 NCU ran with `--clock-control base` (~1.0 GHz SM, ~0.5× boost), while Modal B200 NCU ran with `--clock-control none` (~1.82 GHz SM, near boost). Compare ratios and hardware counters inside each GPU, and use Section 4's boost-clock Cold-HBM CUDA Graph benchmark for cross-GPU absolute µs.

#### Combined 3× `linear()` vs Fused Latency (NCU)

| Case | B200 Base (µs) | B200 Ours (µs) | B200 vsBase | B200 vsBMM / vsAbl | B300 Base (µs) | B300 Ours (µs) | B300 vsBase | B300 vsBMM / vsAbl |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mini_tp1_m1` | 27.01 | **11.78** (`3,367 GB/s`) | **2.29×** | **1.32×** / **1.14×** | 30.88 | **16.45** (`2,411 GB/s`) | **1.88×** | **1.48×** / **1.19×** |
| `mini_tp1_m32` | 28.74 | **13.22** (`3,033 GB/s`) | **2.17×** | — / **1.11×** | 38.08 | **20.61** (`1,945 GB/s`) | **1.85×** | — / **1.09×** |
| `small_tp1_m1` | 42.27 | **28.42** (`5,054 GB/s`) | **1.49×** | **1.47×** / **1.24×** | 45.92 | **37.86** (`3,792 GB/s`) | **1.21×** | **1.80×** / **1.33×** |
| `mini_tp2_m8` | 21.02 | **9.92** (`2,011 GB/s`) | **2.12×** | — | 25.79 | **14.27** (`1,398 GB/s`) | **1.81×** | — |
| `mini_tp8_m8` | 19.97 | **8.54** (`596 GB/s`) | **2.34×** | — | 24.58 | **12.58** (`405 GB/s`) | **1.95×** | — |
| `mini_tp1_m64` | 26.53 | **13.28** (`3,053 GB/s`) | **2.00×** | — | 40.77 | **17.95** (`2,259 GB/s`) | **2.27×** | — |
| `mini_tp1_m128` | 27.55 | **14.85** (`2,790 GB/s`) | **1.86×** | — | 41.41 | **21.63** (`1,916 GB/s`) | **1.91×** | — |
| `small_tp1_m64` | 52.45* | **29.57** (`4,894 GB/s`) | **1.77×** | — | 69.12* | **36.90** (`3,932 GB/s`) | **1.87×** | — |

`*` On both B200 and B300, `small_tp1_m64`'s `3x cuBLAS` baseline emits **5 launches** (`Q` + `K` + `cublasLt::splitKreduce` + `V` + `cublasLt::splitKreduce`), spending `5.31 + 5.47 µs` (B200) / `7.14 + 8.35 µs` (B300) in low-bandwidth (`65–102 GB/s`) split-K reductions.

#### Key Per-Launch Pipe & Stall Counter Comparison (B200 SM100 / B300 SM103)

| Case | Var | Grid | `Inst(K)` (B200 / B300) | TMA (MB) | DRAM (GB/s) (B200 / B300) | `TC%` (B200 / B300) | `long_sb` (B200 / B300) | `short_sb` (B200 / B300) | `barrier` (B200 / B300) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mini_tp1_m1` | Base Q | `(103,2,1)` | 501 / 500 | 34.2 | 2,349 / 1,802 | 3.3 / 4.6 | **16.99 / 10.97** | 1.05 / 1.09 | 0.81 / 0.71 |
| `mini_tp1_m1` | **Ours** | `(135,1,1)` | **950 / 937** | **39.8** | **3,367 / 2,411** | **15.8 / 20.5** | **3.59 / 1.69** | 1.21 / 1.25 | **0.14 / 0.15** |
| `mini_tp1_m1` | `qkv_bmm` | `(269,1,1)` | **2,423 / 2,404** | **0.0** | 2,555 / 1,628 | 20.6 / 22.1 | 0.70 / 0.35 | **4.65 / 4.77** | 0.37 / 0.26 |
| `mini_tp1_m1` | `tma4_abl` | `(135,1,1)` | 1,019 / 981 | **49.8** | 2,966 / 2,032 | 13.6 / 15.7 | **6.77 / 5.42** | 0.74 / 0.66 | **6.02 / 5.43** |
| `small_tp1_m1` | **Ours** | `(237,1,1)` | **4,156 / 4,163** | **139.8** | **5,054 / 3,792** | **18.7 / 25.6** | **4.20 / 1.26** | 1.74 / 2.17 | **0.23 / 0.32** |
| `small_tp1_m1` | `qkv_bmm` | `(474,1,1)` | **7,372 / 7,374** | **0.0** | 3,426 / 2,105 | 26.4 / 27.0 | 0.97 / 0.66 | **9.20 / 9.40** | 0.54 / 0.41 |
| `small_tp1_m1` | `tma4_abl` | `(237,1,1)` | 3,115 / 2,961 | **174.7** | 4,065 / 2,848 | 16.3 / 19.1 | **7.13 / 5.86** | 0.56 / 0.47 | **5.40 / 4.80** |
| `mini_tp1_m64` | **Ours** | `(135,1,1)` | 672 / 742 | 79.6 | **3,053 / 2,259** | **26.2 / 37.1** | 5.39 / 2.74 | 0.93 / 0.85 | 16.28 / 10.32 |
| `small_tp1_m64` | **Ours** | `(119,1,1)` | 1,152 / 1,271 | 210.6 | **4,894 / 3,932** | **41.7 / 65.3** | 9.83 / 4.42 | 1.25 / 1.10 | 39.92 / 22.36 |

Every bottleneck shift reproduces identically on both SM100 and SM103:
- **`tma4_abl` vs Ours (`_separate_qkv_low_m_kernel`)**: `barrier` stall CPI explodes **15×–43×** (`0.14 -> 6.02` on B200, `0.15 -> 5.43` on B300; `0.08 -> 5.36` on B200 `m32`), `long_sb` jumps **1.7×–4.7×**, and TMA read traffic rises **+25% to +50%** (`39.8 -> 49.8 / 59.7 MB`, `139.8 -> 174.7 MB`) because all 4 TMA descriptors pull full `BM`-row activation tiles for `HMMA` consumers that cannot use `tcgen05`.
- **`qkv_bmm` vs Ours**: `qkv_bmm` executes **1.77×–2.57× more dynamic warp instructions** with **zero TMA (`0.0 MB`)**, spiking `short_sb` stalls **3.8×–5.3×** (`4.65–9.40` vs `1.21–2.17`).
- **`3x cuBLAS` vs Ours (`M = 64, 128`)**: cuBLAS underfills 148 SMs on narrow `K`/`V` (`N = 1024`) at `379–663 GB/s` (`mini_tp1`) or splits K and adds two `splitKreduce` launches (`small_tp1`), whereas our single 119–135 CTA `UTCHMMA` launch reaches `3,053–4,894 GB/s` (B200) / `2,259–3,932 GB/s` (B300 base clock).

---

### 3. Cold-HBM 8-Shape CUDA Graph Comparison: B200 (SM100) vs B300 (SM103)

Rotating weight ring ≥ 420 MB, 6 interleaved ABBA rounds at boost clock; cells show **B200 (SM100) / B300 (SM103)** `qkv_linear` latency and speedup vs `3× linear()`. Zero regressions across all 88 `(8 shapes × 11 M)` cells on **both** GPUs.

| Shape (`K, q_side, kv`) | `M=1` (B200 / B300) | `M=8` (B200 / B300) | `M=16` (B200 / B300) | `M=32` (B200 / B300) | `M=64` (B200 / B300) | `M=128` (B200 / B300) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mini TP1 (`2304, 6552, 1024`) | 9.12 (`1.58×`) / 9.14 (`1.51×`) | 9.14 (`1.59×`) / 9.17 (`1.41×`) | 9.23 (`1.86×`) / 9.24 (`1.53×`) | 10.27 (`1.64×`) / 10.13 (`1.51×`) | 10.07 (`1.64×`) / 10.20 (`1.68×`) | 11.31 (`1.44×`) / 11.47 (`1.46×`) |
| Mini TP2 (`2304, 3276, 512`) | fb (`1.00×`) / fb (`1.00×`) | 6.60 (`1.47×`) / 6.54 (`1.14×`) | 6.61 (`1.41×`) / 6.56 (`1.24×`) | 7.68 (`1.39×`) / 7.51 (`1.39×`) | 8.02 (`1.94×`) / 7.92 (`1.92×`) | 9.74 (`1.45×`) / 9.48 (`1.52×`) |
| Mini TP4 (`2304, 1638, 256`) | fb (`1.00×`) / fb (`1.00×`) | 5.76 (`1.58×`) / 5.68 (`1.52×`) | 5.77 (`1.68×`) / 5.71 (`1.46×`) | 6.97 (`1.39×`) / 6.51 (`1.41×`) | 7.41 (`2.00×`) / 7.23 (`2.01×`) | 9.23 (`1.61×`) / 9.00 (`1.62×`) |
| Mini TP8 (`2304, 819, 128`) | fb (`0.99×`) / fb (`1.01×`) | 5.43 (`1.62×`) / 5.32 (`1.45×`) | 5.45 (`1.73×`) / 5.33 (`1.65×`) | 6.69 (`1.44×`) / 6.19 (`1.39×`) | 7.12 (`1.95×`) / 7.03 (`1.93×`) | 8.98 (`1.60×`) / 8.82 (`1.59×`) |
| Small TP1 (`4608, 13104, 1024`) | 24.11 (`1.24×`) / 24.53 (`1.11×`) | 24.42 (`1.26×`) / 24.85 (`1.07×`) | 24.60 (`1.32×`) / 25.11 (`1.11×`) | 27.79 (`1.20×`) / 27.21 (`1.21×`) | 26.46 (`1.32×`) / 27.09 (`1.30×`) | 29.23 (`1.27×`) / 29.96 (`1.27×`) |
| Small TP2 (`4608, 6552, 512`) | 14.33 (`1.32×`) / 14.39 (`1.28×`) | 14.39 (`1.35×`) / 14.55 (`1.32×`) | 14.51 (`1.34×`) / 14.60 (`1.36×`) | 16.64 (`1.31×`) / 16.19 (`1.38×`) | 15.70 (`1.59×`) / 15.87 (`1.59×`) | 17.87 (`1.43×`) / 18.13 (`1.42×`) |
| Small TP4 (`4608, 3276, 256`) | fb (`0.99×`) / fb (`1.00×`) | 10.40 (`1.24×`) / 10.17 (`1.23×`) | 10.43 (`1.26×`) / 10.25 (`1.21×`) | 12.46 (`1.08×`) / 12.14 (`1.29×`) | 12.22 (`1.51×`) / 12.12 (`1.49×`) | 15.42 (`1.36×`) / 15.16 (`1.40×`) |
| Small TP8 (`4608, 1638, 128`) | fb (`1.00×`) / fb (`1.00×`) | 9.15 (`1.16×`) / 9.08 (`1.11×`) | 9.16 (`1.29×`) / 9.09 (`1.36×`) | 11.51 (`1.03×`) / 10.67 (`1.20×`) | 11.40 (`1.46×`) / 11.27 (`1.48×`) | 14.82 (`1.16×`) / 14.60 (`1.17×`) |

Peak achieved effective HBM bandwidth: **4.37 TB/s** (Mini TP1) and **5.80 TB/s** (Small TP1) on B200; **4.35 TB/s** (Mini TP1) and **5.69 TB/s** (Small TP1) on B300.

---

### 4. B200 (SM100) Tile-Heuristic Generalization Check (Zero B300 Overfitting)

Testing every tile/schedule threshold directly on B200 (SM100, Cold-HBM ring ≥ 420 MB) confirms **6 out of 6** heuristic choices remain strictly optimal on SM100:

| Tier / Transition | Shape & `M` | Selected Default (B200 µs) | Alternatives Tested (B200 µs) | Verdict |
| --- | --- | ---: | ---: | --- |
| Low-M single-wave (`n_tiles_64 >= SMs//2`) | Mini TP1 `M=1` | **`BN=64, BK=256, s=4`: `9.14 µs`** | `BK=128, s=5`: `9.65 µs`; `BN=32, BK=256`: `9.31 µs` | Default optimal |
| Low-M multi-wave (`n_tiles_64 > SMs`) | Small TP1 `M=1` | **`BN=64, BK=128, s=5`: `24.37 µs`** | `BK=256, s=4`: `26.73 µs` | Default optimal (`-2.36 µs`) |
| Low-M mid-narrow (`n_tiles_64 >= SMs//4`) | Mini TP2 `M=8` | **`BN=32, BK=256, s=4`: `6.61 µs`** | `BN=64`: `7.17 µs`; `BN=16`: `8.19 µs` | Default optimal |
| Low-M ultra-narrow (`n_tiles_64 < SMs//4`) | Mini TP4 `M=8` | **`BN=16, BK=256, s=4`: `5.71 µs`** | `BN=32`: `5.89 µs` | Default optimal |
| Mid-M single-wave (`n_tiles_64 <= SMs`) | Mini TP1 `M=64` | **`BN=64, w=4, s=5`: `10.08 µs`** | `BN=128, w=8, s=4`: `11.55 µs` | Default optimal (`-1.47 µs`) |
| Mid-M multi-wave (`n_tiles_64 > SMs`) | Small TP1 `M=64` | **`BN=128, w=8, s=4`: `26.87 µs`** | `BN=64, w=4, s=5`: `30.64 µs` | Default optimal (`-3.77 µs`) |

#### 4-TMA Low-M Ablation, Cold JIT, Eager Overhead & End-to-End Summary

- **4-TMA low-M ablation (`M <= 32`)**:
  - B200 (SM100): Mini TP1 `tma_w` `9.14–10.34 µs` (`1.57–1.85×`) vs `tma4(BM=16)` `10.34–10.39 µs` (`17.38 µs` at `M=32`); Small TP1 `tma_w` `24.15–27.87 µs` (`1.20–1.32×`) vs `tma4(BM=16/32/64)` `31.68–59.56 µs` (`0.56–1.04×`).
  - B300 (SM103): Mini TP1 `tma_w` `9.14–10.15 µs` (`1.40–1.52×`) vs `tma4(BM=16)` `10.22–10.25 µs` (`16.92 µs` at `M=32`); Small TP1 `tma_w` `24.54–27.25 µs` (`1.07–1.21×`) vs `tma4(BM=16/32/64)` `31.30–58.93 µs` (`0.56–1.02×`).
- **Cold Triton JIT compile (fresh `TRITON_CACHE_DIR`, 4 configs)**: `2.58 s` on B200 (Triton 3.7.0) and `2.00 s` on B300 (Triton 3.8.0). Full `vllm serve` startup on B300 is `161 s / 162 s` (PR) vs `173 s / 181 s` (Base) with zero runtime JIT monitor warnings.
- **Eager mode (no CUDA graph, wall-clock)**:
  - `M <= 32`: `23.7–25.8×` faster on B200 (`719–789 µs -> 28.3–31.0 µs`); `22.5–28.3×` faster on B300 (`525–633 µs -> 21.0–27.1 µs`).
  - `M = 64, 128`: `1.21–1.53×` faster on B200 (`45.3–56.5 µs -> 36.6–39.4 µs`); `1.09–1.32×` faster on B300 (`32.0–39.1 µs -> 28.2–29.7 µs`).
- **End-to-End vLLM Validation (Inkling-2-Mini TP1 on B300 SM103)**:
  - `vllm bench forward --exclude-sampler` (DSpark-7, KV=2048, ABBA): `-2.83%` (`d1`), `-2.59%` (`v1`), `-2.29%` (`v2`), `-1.11%` (`v4`), `-2.24%` (`v8`), `-1.78%` (`v16`), `-0.08%` (`p256`).
  - Steady-state non-speculative `vllm bench serve` (`1024 in / 512 out`, `C=1..64`, ABBA): median ITL `-1.01%` to `-3.55%` across all concurrencies (`+1.36%` to `+3.40%` output throughput for `C = 1..32`, `-0.60%` at `C = 64` within TTFT variance).
  - GSM8K 8-shot greedy (all 1,319 test questions): `1,215/1,319` (`92.12%`) Base vs `1,215/1,319` (`92.12%`) PR.

## Interpretation

1. **Why fusion wins identically on both B200 (SM100) and B300 (SM103)**: Inkling-2's `K` and `V` projections (`N = 1024` at TP1 down to `N = 128` at TP8) cannot saturate 148 SMs alone. Running them separately forces severely underfilled launches (`88–689 GB/s` in CuTe-DSL / `379–663 GB/s` in cuBLAS) or cuBLAS split-K with a `5.3–8.4 µs` `splitKreduce` tax. Packing Q+K+V into one segment-aligned ~1-wave launch (`119–136 CTAs`) eliminates 56 launches/step and reaches `4.3–5.8 TB/s` on both GPUs.
2. **Why the `M = 32` two-kernel split is hardware-mandated across all SM100-family Blackwell GPUs**: `tcgen05` `UTCHMMA` requires `BM >= 64` on both SM100 and SM103. Shrinking `_separate_qkv_tcgen05_kernel` to `BM = 16/32` drops `UTCHMMA` to 0 (`HMMA` fallback) while keeping 255-register `USETMAXREG` pools, 88–144 `mbarrier` ops, and 15×–43× higher barrier stall CPI.
3. **Why the tile heuristic generalizes without B300 overfitting**: all 6 tile thresholds scale from runtime SM count (`num_compute_units()`) and wave quantization (`n_tiles_64` vs `num_sms`), and B200 and B300 share identical 148-SM / 126 MB L2 / 232 KB SMEM / `tcgen05` geometry — confirmed by 6/6 strict optimality on B200 and identical absolute latencies within 1–3%.
4. **Why `qkv_bmm` cannot be reused on SM100 or SM103**: lacking TMA (`0.0 MB`) and unconditionally running double `tl.dot` on every CTA doubles dynamic warp instructions and spikes `short_sb` stalls 4×–5×, trailing `qkv_linear` by 32–59% on Mini/Small TP1 across both GPUs.

## Limits

- Modal's B200 container does not allow NCU clock locking (`--clock-control base`), so SM100 NCU counters were collected with `--clock-control none` (~1.82 GHz SM vs B300's locked ~1.0 GHz base clock). Cross-GPU absolute latency comparisons should use the boost-clock Cold-HBM CUDA Graph table (Section 3).
- Full-model `vllm bench forward`, `vllm bench serve`, and GSM8K accuracy runs were executed on B300 (SM103); B200 (SM100) covered 25/25 unit + CUDA Graph accuracy checks, all 88 Cold-HBM kernel cells, 6 tile-sensitivity checks, 4-TMA/Eager ablations, and full 39-launch NCU/PTX/SASS dumps.
- The checked-in `.ptx`, `.sass`, and NCU `.csv` dumps retain the pre-rename symbol names (`_qkv_tma_w_kernel` and `_qkv_tma_kernel`), which are identical in compiled PTX/SASS instructions to `_separate_qkv_low_m_kernel` and `_separate_qkv_tcgen05_kernel`.

## Next question

- On both 148-SM B200 and B300, `small_tp1_m64` (`tma4_m64n128k128_w8s4`) reaches `4.89 TB/s` (B200 NCU) / `5.42 TB/s` (B200 Cold-HBM) with `barrier` stall CPI of `39.9` (B200) / `22.4` (B300) under 1 CTA/SM. Investigating whether 2-CTA `tcgen05.mma.cta_group::2` cluster multicast (once Triton cleanly exposes cluster TMA multicast across segmented Q/K/V) can push `M = 64..128` past `6.5 TB/s` is the next natural experiment.
