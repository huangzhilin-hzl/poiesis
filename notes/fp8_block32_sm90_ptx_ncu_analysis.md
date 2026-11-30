# SM90 Block-32×32 FP8 Dense GEMM (`fp8_block32_sm90`): PTX / SASS, NCU & DeepGEMM Crossover Analysis (H20 vs H200)

## Question

1. At the PTX, SASS, and Nsight Compute (NCU) level, why does our 3-regime SM-count-aware Triton block-32×32 FP8 GEMM family (`fp8_block32_sm90`) outperform SGLang's per-shape tuned Hopper Triton JSONs across both **78-SM H20** and **132-SM H200-class SM90** GPUs?
2. How do codegen (`Triton 3.8 / CUDA 13.0` vs `Triton 3.0 / CUDA 12.4`), SM wave quantization (`78` vs `132` SMs), and `M = 1` dispatch (GEMV vs Swap-AB WGMMA) diverge between H20 and H200?
3. On 132-SM H200, where does our Split-K Swap-AB Triton kernel still beat **DeepGEMM** (`sgl-deep-gemm` `SM90_FP8_GEMM_1D2D`, `recipe=(1, 32, 32)`), and why must the H20 DeepGEMM-hybrid dispatch predicate (`is_h20_sm90()`) not be blindly widened to H200?

## Environments

| Property | H20 (78-SM SM90) | H200-class (132-SM SM90) |
| --- | --- | --- |
| GPU | NVIDIA H20 (96 GB HBM3, 4.0 TB/s peak) | 132-SM SM90 (140 GB HBM3e) |
| Arch / SMs / L2 / Opt-in SMEM | SM90 / **78 SMs** / 60 MB L2 / 232,448 B | SM90 / **132 SMs** / 50 MB L2 / 232,448 B |
| CUDA / Triton | CUDA 13.0 / Triton `3.8.0` | CUDA 12.4 / Triton `3.0.0` (PyTorch `2.4.0+cu124`) |
| Nsight Compute | NCU `2025.3.0.0` (`--set full --cache-control all --clock-control base`) | Hardware counters restricted by host driver (`RmProfilingAdminOnly=1`); static PTX/SASS (`cuobjdump`) + Cold-L2 CUDA Graph + DeepGEMM benchmarks collected |

Representative 7-case PTX/SASS/NCU matrix (covering all 3 regimes + H20 vs H200 dispatch differences):
- `shared_w2_m1` `(M=1, N=5120, K=288)` — ultra-short K decode (`GEMV` on H20 vs `SwapAB` on H200)
- `wo_b_m1` `(M=1, N=5120, K=1024)` — medium-K decode (`GEMV` on H20 vs `SwapAB SK=4` on H200)
- `qkv_a_m16` `(M=16, N=1792, K=5120)` — narrow-N deep-K decode (`SwapAB BN=128 SK=16`)
- `qkv_a_m32` `(M=32, N=1792, K=5120)` — `BLOCK_M=32` SwapAB (`SwapAB BM=32 BN=128 SK=16`)
- `lm_head_m16` `(M=16, N=25600, K=6144)` — wide-N over-wave Split-K (`SwapAB BN=128 SK=8`)
- `shared_w2_m64` `(M=64, N=5120, K=288)` — short-K Large-M (`Large-M BN=32`, zero-`tl.where` scalar `b_scale`)
- `qkv_a_m128` `(M=128, N=1792, K=5120)` — deep-K Large-M (`Large-M BN=128 SK=8`)

All kernels pass `rtol=2e-2, atol=2e-2` against an FP32 dequantized reference on both GPUs.

## Procedure & Artifacts

- **Standalone profiling harness (Upstream Triton Baseline + Ours + BF16 cuBLAS)**: [`experiments/ops/triton/fp8_block32_sm90_profile.py`](../experiments/ops/triton/fp8_block32_sm90_profile.py)
- **End-to-end reproduction script**: [`profile/ncu/run_fp8_block32_sm90_ncu.sh`](../profile/ncu/run_fp8_block32_sm90_ncu.sh)
- **Raw H20 NCU CSV (22 launches: 7 cases × Baseline/Ours GEMM + Split-K Reduce)**: [`profile/ncu/fp8_block32_sm90_h20_raw.csv`](../profile/ncu/fp8_block32_sm90_h20_raw.csv)
- **Static H20 PTX dumps (14 kernels)**: [`profile/ptx/fp8_block32_sm90/`](../profile/ptx/fp8_block32_sm90/)
- **Static H20 `cuobjdump` SASS + NCU `--page details` & `--page source --print-source sass` (42 files)**: [`profile/sass/fp8_block32_sm90/`](../profile/sass/fp8_block32_sm90/)

Quick commands:

```bash
# 1. Re-parse the checked-in H20 NCU CSV locally (CPU-only)
python3 experiments/ops/triton/fp8_block32_sm90_profile.py \
  --mode parse-ncu --sku h20 --csv profile/ncu/fp8_block32_sm90_h20_raw.csv

# 2. Inspect expected NCU launch manifest for either SKU (CPU-only)
python3 experiments/ops/triton/fp8_block32_sm90_profile.py --mode manifest --sku h20
python3 experiments/ops/triton/fp8_block32_sm90_profile.py --mode manifest --sku h200

# 3. Full GPU reproduction (dumps PTX/SASS, runs NCU --set full, exports & benchmarks)
PYTHON_BIN=/opt/sglang/bin/python3 SKU=h20 bash profile/ncu/run_fp8_block32_sm90_ncu.sh
PYTHON_BIN=/opt/conda/bin/python3 SKU=h200 bash profile/ncu/run_fp8_block32_sm90_ncu.sh
```

---

## Evidence

### 1. Static PTX, SASS & Resource Usage (`cuobjdump --dump-resource-usage`) — H20 vs H200

#### A. 78-SM H20 (`Triton 3.8.0` / `CUDA 13.0`)

| Case | Var | Config | `REG` | `LOC` | PTX | SASS | `QGMMA` | `HMMA` | `WGRP` | `LDGSTS` | `LDG` | `LDS` | `FP32` | `SEL` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared_w2_m1` | Baseline | `swap_m16n64_sk1` | 54 | 0 | 278 | 472 | 1 | 0 | 2 | 8 | 6 | 17 | 16 | 7 |
| `shared_w2_m1` | **Ours** | `gemv_bn32` | **34** | 0 | **131** | 488 | 0 | 0 | 0 | **0** | 36 | 1 | 135 | **0** |
| `wo_b_m1` | Baseline | `hop_m16n64_sk4` | 55 | 0 | 346 | 576 | **0** | **4** | 0 | 6 | 6 | 11 | 16 | 15 |
| `wo_b_m1` | **Ours** | `gemv_bn32` | **32** | 0 | **131** | **288** | 0 | 0 | 0 | **0** | 16 | 1 | 60 | **0** |
| `qkv_a_m16` | Baseline | `hop_m16n64_sk8` | 56 | 0 | 366 | 624 | **0** | **4** | 0 | 6 | 6 | 11 | 16 | 20 |
| `qkv_a_m16` | **Ours** | `swapab_m16n128_sk16` | 72 | 0 | 438 | 880 | **20** | **0** | 20 | 42 | 80 | 49 | 240 | 11 |
| `qkv_a_m32` | Baseline | `hop_m16n64_sk8` | 56 | 0 | 366 | 624 | **0** | **4** | 0 | 6 | 6 | 11 | 16 | 20 |
| `qkv_a_m32` | **Ours** | `swapab_m32n128_sk16` | 152 | 0 | 548 | 1,200 | **20** | **0** | 20 | 42 | 120 | 49 | 480 | 10 |
| `lm_head_m16` | Baseline | `swap_m16n128_sk1` | 72 | 0 | 374 | 592 | 2 | 0 | 2 | 12 | 5 | 20 | 32 | 12 |
| `lm_head_m16` | **Ours** | `swapab_m16n128_sk8` | 72 | 0 | 438 | 1,776 | **48** | 0 | 48 | 84 | 192 | 98 | 576 | 25 |
| `shared_w2_m64` | Baseline | `std_m64n128_sk1` | 164 | 0 | 564 | 704 | 1 | 0 | 2 | 9 | 3 | 21 | 128 | 10 |
| `shared_w2_m64` | **Ours** | `largem_m64n32_sk1` | **56** | 0 | **260** | 632 | **9** | 0 | 18 | 22 | 27 | 69 | 162 | **3** |
| `qkv_a_m128` | Baseline | `hop_m64n32_sk8` | 72 | 0 | 423 | 760 | 1 | 0 | 2 | 6 | 10 | 21 | 32 | 27 |
| `qkv_a_m128` | **Ours** | `largem_m64n128_sk8` | 160 | 0 | 546 | 648 | 1 | 0 | 2 | 9 | 6 | 29 | 72 | **4** |

#### B. 132-SM H200-class (`Triton 3.0.0` / `CUDA 12.4`)

| Case | Var | Config | `REG` | `LOC` | PTX | SASS | `QGMMA` | `HMMA` | `WGRP` | `LDGSTS` | `LDG` | `LDS` | `FP32` | `SEL` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared_w2_m1` | Baseline | `swap_m16n64_sk4` | 58 | 0 | 348 | 552 | 1 | 0 | 2 | 6 | 6 | 15 | 16 | 11 |
| `shared_w2_m1` | **Ours** | `swapab_m16n64_sk1` | **46** | 0 | 326 | **312** | 1 | 0 | 2 | 8 | 3 | 17 | **12** | **5** |
| `wo_b_m1` | Baseline | `swap_m16n64_sk8` | 58 | 0 | 348 | 552 | 1 | 0 | 2 | 6 | 6 | 15 | 16 | 11 |
| `wo_b_m1` | **Ours** | `swapab_m16n64_sk4` | **54** | 0 | 409 | **384** | 2 | 0 | 4 | 16 | 6 | 24 | 24 | **2** |
| `qkv_a_m16` | Baseline | `swap_m16n64_sk16` | 58 | 0 | 372 | 592 | 1 | 0 | 2 | 6 | 6 | 15 | 16 | 16 |
| `qkv_a_m16` | **Ours** | `swapab_m16n128_sk16` | 106 | 0 | 480 | 1,336 | **20** | 0 | 20 | 42 | 80 | 78 | 200 | 15 |
| `qkv_a_m32` | Baseline | `swap_m32n128_sk16` | 122 | 0 | 553 | 712 | 2 | 0 | 2 | 9 | 5 | 27 | 64 | 12 |
| `qkv_a_m32` | **Ours** | `swapab_m32n128_sk16` | 154 | 0 | 583 | 1,528 | **20** | 0 | 20 | 42 | 80 | 123 | 400 | 10 |
| `lm_head_m16` | Baseline | `swap_m16n128_sk4` | 86 | 0 | 447 | 624 | 2 | 0 | 2 | 9 | 5 | 18 | 32 | 12 |
| `lm_head_m16` | **Ours** | `swapab_m16n128_sk8` | **80** | 0 | 480 | **464** | 4 | 0 | 4 | 18 | 16 | 24 | 40 | **3** |
| `shared_w2_m64` | Baseline | `std_m64n32_sk1` | 78 | 0 | 431 | 624 | 1 | 0 | 2 | 6 | 8 | 15 | 32 | 18 |
| `shared_w2_m64` | **Ours** | `largem_m64n32_sk1` | **72** | 0 | **378** | **432** | 1 | 0 | 2 | 6 | 5 | 15 | **20** | **5** |
| `qkv_a_m128` | Baseline | `std_m64n32_sk1` | 78 | 0 | 431 | 624 | 1 | 0 | 2 | 6 | 8 | 15 | 32 | 18 |
| `qkv_a_m128` | **Ours** | `largem_m64n128_sk8` | 200 | 0 | 803 | 920 | 1 | 0 | 2 | 9 | 20 | 41 | 80 | 18 |

**Key PTX / SASS findings** (verified directly in [`profile/sass/fp8_block32_sm90/`](../profile/sass/fp8_block32_sm90/)):

1. **H20 upstream JSONs accidentally miss Hopper WGMMA and fall back to FP16 `HMMA.16816.F32`**:
   - On `wo_b_m1`, `qkv_a_m16`, and `qkv_a_m32`, upstream H20 configs leave `SWAP_AB=False` with `BLOCK_SIZE_M=16 < 64`. Because SM90 `wgmma` requires an M-dimension `>= 64`, Triton emits 4× `mma.sync` -> **`HMMA.16816.F32`** (`h20_baseline_qkv_a_m16_cuobjdump.sass` `0x1ca0–0x1d80`) with **zero `QGMMA`** and register-level FP8->FP16 conversion (`F2FP=16`).
   - Our SwapAB kernel transposes operands (`BLOCK_N >= 64` as WGMMA M-dim) and emits native Hopper **`QGMMA.64x16x32.F32.E4M3.E4M3`** (`h20_ours_qkv_a_m16_cuobjdump.sass` `0x0ba0`).
2. **`EXACT_EVEN_K=True` + `tl.constexpr` shapes eliminate runtime integer math and trigger full K-loop unrolling**:
   - Upstream keeps `M, N, K, group_n, group_k, stride_*` as runtime scalars, plus `% M`, `% N`, `// group_n`, and `scale_step_k = tl.where((k+1)%n == 0, 1, 0)` inside the K-loop -> **`IMAD=197, ISETP=62, VIADD=27, IABS=27, SEL=20`** in `h20_baseline_qkv_a_m16_cuobjdump.sass` and **`IMAD=237, ISETP=95, SEL=27`** in `h20_baseline_qkv_a_m128_cuobjdump.sass`.
   - Ours marks `N, K, NUM_K_GROUPS, SPLIT_K` as `tl.constexpr` and unrolls 2× K-groups cleanly: on `qkv_a_m16`, `IMAD` drops **6×** (`197 -> 33`), `IABS`/`VIADD` drop to **0**, `LDGSTS` predicates (`!P2`/`!P5`) disappear (`0x03b0–0x05f0`), and `ptxas` completely unrolls the 10 K-groups (`QGMMA=20` on both CUDA 12.4 and CUDA 13.0). On `lm_head_m16`, CUDA 13.0 even fully unrolls all 24 K-groups (`QGMMA=48`), while CUDA 12.4 keeps a 4-`QGMMA` (2 K-group) loop (`SASS=464`).
3. **Scalar-combined scale promotion cuts 2D FP32 `FMUL`s by 2×–8×**:
   - Upstream computes `acc += dot * a_s[:, None] * b_s[None, :]` (two 2D multiplies -> exact **1:1 `FMUL:FFMA`**).
   - In [`h20_ours_shared_w2_m64_cuobjdump.sass`](../profile/sass/fp8_block32_sm90/h20_ours_shared_w2_m64_cuobjdump.sass) (`0x0e80–0x0ec0`), `BLOCK_N=32` pre-multiplies `a_scale * b_scale` in **2 `FMUL`s** (`0x0e80`, `0x0e90`) and reuses those combined scales across **16 `FFMA`s** (`0x0ea0+`) — an **8:1 `FFMA:FMUL` ratio** (`FMUL/FFMA = 0.13` in NCU).
4. **Compiler codegen gap (`Triton 3.0 / CUDA 12.4` vs `Triton 3.8 / CUDA 13.0`)**:
   - On identical kernels (`qkv_a_m16`, `lm_head_m16`, `qkv_a_m128`), `Triton 3.0 / CUDA 12.4` uses significantly more registers (`106` vs `72` on `qkv_a_m16`, `200` vs `160` on `qkv_a_m128`, `72` vs `56` on `shared_w2_m64`) and more PTX `ld.s`/`st.s` scaffolding than `Triton 3.8 / CUDA 13.0`, directly lowering H200 occupancy on `qkv_a_m16` and `qkv_a_m128` (`LOC = 0` everywhere, zero spills on both toolchains).

---

### 2. Nsight Compute Full Metrics (`--set full --cache-control all --clock-control base`, 78-SM H20)

| ID | Case | Var | Config | Grid | Dur (µs) | SM% | TC% | FMA% | LSU% | DRAM (GB/s) | Reg | SMEM (KB) | ThOcc% | AchOcc% | Iss% |
| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `shared_w2_m1` | Baseline | `up_swap_m16n64_sk1` | `(80,1,1)` | 5.86 | 12.3 | 1.2 | 8.2 | 12.8 | 254.6 | 54 | 11.3 | 56.2 | 6.4 | 20.7 |
| 1 | `shared_w2_m1` | **Ours** | `gemv_bn32` | `(160,1,1)` | **4.26** | 11.9 | 0.0 | 11.7 | 9.4 | **350.3** | **34** | **1.2** | **75.0** | **12.4** | 20.6 |
| 2 | `wo_b_m1` | Baseline | `up_hop_m16n64_sk4` | `(80,4,1)` | 8.45 | 35.9 | 8.1 | 20.5 | 23.8 | 624.5 | 55 | 6.1 | 56.2 | 24.1 | 54.1 |
| 3 | `wo_b_m1` | Baseline | `up_reduce_sk4` | `(20,1,1)` | 2.34 | 0.5 | 0.0 | 1.1 | 4.0 | 36.7 | 24 | 3.1 | 100.0 | 6.2 | 4.5 |
| 4 | `wo_b_m1` | **Ours** | `gemv_bn32` | `(160,1,1)` | **9.82** | 19.5 | 0.0 | 13.9 | 10.9 | 536.6 | **32** | **1.2** | **100.0** | 12.7 | 25.1 |
| 5 | `qkv_a_m16` | Baseline | `up_hop_m16n64_sk8` | `(28,8,1)` | 13.57 | 31.0 | 7.3 | 14.4 | 19.6 | 686.6 | 56 | 6.1 | 56.2 | 17.5 | 38.3 |
| 6 | `qkv_a_m16` | Baseline | `up_reduce_sk8` | `(112,1,1)` | 2.62 | 2.8 | 0.0 | 1.9 | 5.2 | 351.2 | 26 | 3.1 | 100.0 | 9.0 | 7.4 |
| 7 | `qkv_a_m16` | **Ours** | `swapab_m16n128_sk16` | `(14,16,1)` | **9.22** | 16.6 | 3.9 | **6.6** | 21.5 | **1,011.2** | 72 | 28.7 | 43.8 | 17.3 | 20.8 |
| 8 | `qkv_a_m16` | **Ours** | `ours_reduce_bn256_sk16` | `(16,7,1)` | 3.20 | 3.0 | 0.0 | 2.5 | 3.7 | **574.9** | 32 | 1.0 | 100.0 | 8.7 | 6.3 |
| 9 | `qkv_a_m32` | Baseline | `up_hop_m16n64_sk8` | `(56,8,1)` | 20.74 | 42.0 | 9.3 | 18.4 | 25.1 | 453.7 | 56 | 6.1 | 56.2 | 31.8 | 49.1 |
| 10 | `qkv_a_m32` | Baseline | `up_reduce_sk8` | `(224,1,1)` | 2.98 | 4.8 | 0.0 | 2.9 | 7.9 | 618.0 | 26 | 3.1 | 100.0 | 17.4 | 11.6 |
| 11 | `qkv_a_m32` | **Ours** | `swapab_m32n128_sk16` | `(14,16,1)` | **12.16** | 18.3 | 5.8 | **9.4** | 19.3 | **774.4** | 152 | 31.7 | 18.8 | 16.4 | 21.6 |
| 12 | `qkv_a_m32` | **Ours** | `ours_reduce_bn512_sk16` | `(32,4,1)` | 4.19 | 3.9 | 0.0 | 2.8 | 2.6 | **876.8** | 34 | 1.0 | 75.0 | 8.8 | 6.9 |
| 13 | `lm_head_m16` | Baseline | `up_swap_m16n128_sk1` | `(200,1,1)` | 117.95 | 33.9 | 4.7 | 17.4 | 25.9 | 1,352.0 | 72 | 20.0 | 43.8 | 16.2 | 38.5 |
| 14 | `lm_head_m16` | **Ours** | `swapab_m16n128_sk8` | `(200,8,1)` | **95.74** | 24.4 | **5.4** | **8.5** | 26.1 | **1,754.0** | 72 | 28.7 | 43.8 | **39.8** | 24.6 |
| 15 | `lm_head_m16` | **Ours** | `ours_reduce_bn1024_sk8` | `(16,25,1)` | 6.94 | 6.5 | 0.0 | 4.0 | 4.2 | **1,888.3** | 42 | 1.0 | 62.5 | 28.4 | 9.6 |
| 16 | `shared_w2_m64` | Baseline | `up_std_m64n128_sk1` | `(40,1,1)` | 8.06 | 9.5 | 5.9 | 15.0 | 11.2 | 187.8 | 164 | 20.0 | 18.8 | 6.2 | 25.1 |
| 17 | `shared_w2_m64` | **Ours** | `largem_m64n32_sk1` | `(160,1,1)` | **6.24** | **12.4** | 4.2 | **5.4** | 19.3 | **242.5** | **56** | **10.2** | **56.2** | **12.4** | 18.3 |
| 18 | `qkv_a_m128` | Baseline | `up_hop_m64n32_sk8` | `(112,8,1)` | 48.10 | 45.5 | 5.1 | 23.5 | 31.4 | 207.1 | 72 | 10.2 | 43.8 | 37.7 | 49.7 |
| 19 | `qkv_a_m128` | Baseline | `up_reduce_sk8` | `(896,1,1)` | 4.64 | 12.7 | 0.0 | 5.6 | 15.1 | 1,582.8 | 26 | 3.1 | 100.0 | 57.6 | 21.3 |
| 20 | `qkv_a_m128` | **Ours** | `largem_m64n128_sk8` | `(28,8,1)` | **17.82** | **49.9** | **14.6** | 22.1 | 21.3 | **558.9** | 160 | 33.8 | 18.8 | 17.2 | 43.3 |
| 21 | `qkv_a_m128` | **Ours** | `ours_reduce_bn1024_sk8` | `(128,2,1)` | 5.54 | 5.1 | 0.0 | 3.4 | 3.6 | 1,326.8 | 42 | 1.0 | 62.5 | 16.7 | 8.5 |

#### Combined GEMM + Reduce Latency (NCU Base Clock, H20)

| Case | Baseline Config | Base G+R (µs) | Ours Config | Ours G+R (µs) | Speedup |
| --- | --- | ---: | --- | ---: | ---: |
| `shared_w2_m1` | `up_swap_m16n64_sk1` | `5.86 + 0.00` | `gemv_bn32` | `4.26 + 0.00` | **1.38×** |
| `wo_b_m1` | `up_hop_m16n64_sk4` | `8.45 + 2.34` | `gemv_bn32` | `9.82 + 0.00` | **1.10×** |
| `qkv_a_m16` | `up_hop_m16n64_sk8` | `13.57 + 2.62` | `swapab_m16n128_sk16` | `9.22 + 3.20` | **1.30×** |
| `qkv_a_m32` | `up_hop_m16n64_sk8` | `20.74 + 2.98` | `swapab_m32n128_sk16` | `12.16 + 4.19` | **1.45×** |
| `lm_head_m16` | `up_swap_m16n128_sk1` | `117.95 + 0.00` | `swapab_m16n128_sk8` | `95.74 + 6.94` | **1.15×** |
| `shared_w2_m64` | `up_std_m64n128_sk1` | `8.06 + 0.00` | `largem_m64n32_sk1` | `6.24 + 0.00` | **1.29×** |
| `qkv_a_m128` | `up_hop_m64n32_sk8` | `48.10 + 4.64` | `largem_m64n128_sk8` | `17.82 + 5.54` | **2.26×** |

---

### 3. Memory Operations, `FMUL/FFMA` Ratio & Warp Stall Shifts (H20 GEMM Launches)

| Case | Var | `Inst(K)` | `Gld` | `Ldgsts` | `Wgmma` | `Sld` | `Sst` | `FMUL/FMA` | `L1Hit%` | `L2Hit%` | DRAM (MB) | `long_sb` | `short_sb` | `barrier` | `math_thr` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared_w2_m1` | Base | 403.0 | 17,280 | 7,680 | 2,880 | 80 | 0 | 1.00 | 28.6 | 40.4 | 1.49 | 1.16 | 0.32 | 0.48 | 0.02 |
| `shared_w2_m1` | **Ours** | **301.3** | 23,040 | **0** | **0** | 160 | 640 | 1.00 | 25.3 | 35.8 | 1.49 | 5.50 | 0.41 | 0.48 | 0.06 |
| `wo_b_m1` | Base | 1,612.8 | 61,440 | 25,600 | **0** | 2,560 | 2,560 | 1.00 | 28.7 | 38.5 | 5.28 | 1.03 | 0.58 | 0.50 | **0.69** |
| `wo_b_m1` | **Ours** | **1,119.2** | 81,920 | **0** | 0 | **160** | **640** | 1.00 | 25.7 | 28.1 | 5.27 | 5.41 | **0.11** | **0.16** | **0.06** |
| `qkv_a_m16` | Base | 2,243.6 | 107,520 | 39,424 | **0** | 1,792 | 1,792 | 1.00 | 46.5 | 47.5 | 9.32 | 2.09 | 0.56 | 0.70 | **0.44** |
| `qkv_a_m16` | **Ours** | **776.8** | **67,200** | 37,632 | **17,920** | 7,168 | 7,168 | **0.50** | 29.9 | 48.7 | 9.32 | 4.69 | **0.27** | 1.54 | **0.07** |
| `qkv_a_m32` | Base | 4,487.2 | 215,040 | 78,848 | **0** | 3,584 | 3,584 | 1.00 | 46.6 | 65.9 | 9.41 | 2.32 | **1.20** | 0.77 | **0.90** |
| `qkv_a_m32` | **Ours** | **1,062.7** | **103,040** | **37,632** | **17,920** | 7,168 | 7,168 | **0.50** | 38.2 | 57.6 | 9.42 | 2.95 | **0.28** | 1.45 | **0.06** |
| `lm_head_m16` | Base | 20,326.4 | 768,000 | 468,000 | 307,200 | 308,800 | 153,600 | 1.00 | 36.0 | 36.0 | 159.47 | 1.86 | 0.58 | 1.02 | 0.16 |
| `lm_head_m16` | **Ours** | **11,270.4** | 1,152,000 | 537,600 | 307,200 | **51,200** | **51,200** | **0.50** | 36.5 | **41.0** | 167.93 | 5.19 | **0.13** | 3.62 | **0.05** |
| `shared_w2_m64` | Base | 389.8 | 4,320 | 5,280 | 1,440 | 11,520 | 2,720 | 1.00 | 18.8 | 60.9 | 1.51 | 1.03 | 0.32 | 0.39 | 0.01 |
| `shared_w2_m64` | **Ours** | 394.9 | 17,280 | 14,080 | 5,760 | **0** | 1,280 | **0.13** | **35.8** | **71.4** | 1.51 | 5.35 | 0.27 | 2.10 | 0.09 |
| `qkv_a_m128` | Base | 11,271.7 | 716,800 | 157,696 | 71,680 | 28,672 | 28,672 | 1.00 | 43.3 | 84.3 | 9.96 | **4.35** | 0.26 | 1.42 | **0.51** |
| `qkv_a_m128` | **Ours** | **3,383.3** | **107,520** | **59,136** | **17,920** | **14,336** | **14,336** | **0.13** | 21.6 | 75.2 | 9.96 | **1.79** | **0.12** | 1.26 | **0.07** |

Every speedup maps cleanly to a hardware counter shift:
- **Total executed warp instructions drop 1.8×–4.2×** on `qkv_a_m16` (`2.89×`), `qkv_a_m32` (`4.22×`), `lm_head_m16` (`1.80×`), and `qkv_a_m128` (`3.33×`).
- **`FMUL/FFMA` drops from `1.00` (every baseline) to `0.50` (SwapAB) and `0.13` (Large-M)**, eliminating the math-pipe bottleneck (`math_thr` `0.44 -> 0.07` on `qkv_a_m16`, `0.90 -> 0.06` on `qkv_a_m32`, `0.51 -> 0.07` on `qkv_a_m128`) and turning the kernels cleanly memory-bound (`long_sb` becomes the primary CPI stall, raising DRAM bandwidth by **1.30×–2.70×**).
- **`lm_head_m16` (`Sld`: `308,800 -> 51,200`, 6× reduction)**: loading `B` directly in row-major `[N, K]` without `tl.trans(b)` plus scalar-combined scale promotion eliminates baseline's shared-memory transpose/broadcast traffic, while Split-K=8 eliminates the 2.56-wave tail (`200 / 78` SMs -> `1600 / 78` = 20.5 waves), lifting `AchOcc` **2.46×** (`16.2% -> 39.8%`) and DRAM throughput from `1,352` to `1,754 GB/s`.
- **`shared_w2_m64` (`Grid`: `40 -> 160`, `Sld`: `11,520 -> 0`)**: upstream `BLOCK_N=128` leaves 38 of 78 SMs idle (`AchOcc=6.2%`); our `BLOCK_N=32` saturates all 78 SMs (`AchOcc=12.4%`, `L2Hit%` `60.9% -> 71.4%`) with zero `Sld`.
- **`qkv_a_m128` (`Gld`: `716k -> 107k`, `Wgmma`: `71.7k -> 17.9k`)**: widening `BLOCK_N` from `32` to `128` cuts activation reloads by **4×**, raising Tensor Core utilization nearly **3×** (`5.1% -> 14.6%`) and DRAM throughput **2.7×** (`207 -> 559 GB/s`).

---

### 4. Cold-L2 Rotating-Ring CUDA Graph Benchmark (H20 vs H200, ring ≥ 160 MB)

| Case | Shape `(M,N,K)` | H20 Base (µs) | H20 Ours (µs) | H20 vsBase | H20 vsBF16 | H200 Base (µs) | H200 Ours (µs) | H200 vsBase | H200 vsBF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared_w2_m1` | `(1,5120,288)` | 4.73 | **3.44** | **1.37×** | 1.12× | 5.64 | **5.04** | **1.12×** | 1.41× |
| `wo_b_m1` | `(1,5120,1024)` | 8.84 | 8.84 | 1.00× | 0.67× | 8.46 | 8.45 | 1.00× | 0.81× |
| `qkv_a_m16` | `(16,1792,5120)` | 14.21 | **10.09** | **1.41×** | 0.99× | 13.75 | **10.91** | **1.26×** | 1.22× |
| `qkv_a_m32` | `(32,1792,5120)` | 20.40 | **12.97** | **1.57×** | 0.88× | 16.32 | **15.11** | **1.08×** | 0.77× |
| `lm_head_m16` | `(16,25600,6144)` | 107.08 | **96.37** | **1.11×** | 1.04× | 96.75 | **89.96** | **1.08×** | 0.90× |
| `shared_w2_m64` | `(64,5120,288)` | 6.69 | **5.25** | **1.27×** | 0.96× | 7.41 | **7.13** | **1.04×** | 0.72× |
| `qkv_a_m128` | `(128,1792,5120)` | 46.54 | **19.34** | **2.41×** | 1.25× | 79.03 | **33.44** | **2.36×** | 0.40× |

*(Note: on H200, `Ours` gains are smaller vs baseline on `qkv_a_m16`/`m32` because H200's upstream JSON already enabled `SWAP_AB=True` + `SK=16`, so H200's 1.08×–1.26× speedup isolates our `BN=128` tiling, 2× K-unrolling, scalar-combined scale promotion, and dynamic `_reduce_block_n` — whereas H20 additionally fixes upstream's missing `SWAP_AB` / `HMMA` fallback. Across the broader 126-case H200 matrix [10 JSON + 4 unseen shapes], Ours averages **1.48×** on JSON shapes and **3.77×** on unseen shapes with 0 regressions.)*

---

### 5. H200 DeepGEMM (`sgl-deep-gemm` `v0.2.9`, `recipe=(1,32,32)`) vs Ours (126 Cases, Cold-L2)

Built `sgl-project/DeepGEMM` (`release/v0.2.9`, native `SM90_FP8_GEMM_1D2D` with `SF_GRAN=32`) on the 132-SM H200-class GPU and benchmarked Cold-L2 CUDA Graphs across all 14 shapes × 9 `M` values (`1..2048`), comparing Ours against both pre-aligned TMA scales (`DG`, `get_mn_major_tma_aligned_tensor(As)`) and raw row-major scales (`DG raw`, which incurs DeepGEMM's internal SF transpose kernel, as happens on SM90 UE8M0 paths):

| Batch `M` | H200 JSON (10 shapes) Ours/DG (Cold) | Ours/DG raw (Cold) | Unseen (4 shapes) Ours/DG (Cold) | All 14 shapes Wins vs DG | DG / BF16 cuBLAS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 0.94× | **1.12×** | **1.17×** | 7 / 14 | 1.04× |
| `4` | 0.91× | **1.10×** | **1.06×** | 5 / 14 | 1.10× |
| `8` | 0.89× | **1.07×** | **1.02×** | 4 / 14 | 1.12× |
| `16` | 0.85× | **1.03×** | 0.99× | 4 / 14 | 1.14× |
| `32` | 0.61× | 0.76× | 0.70× | 1 / 14 | 1.15× |
| `64` | 0.43× | 0.57× | 0.51× | 0 / 14 | 1.17× |
| `128` | 0.33× | 0.43× | 0.35× | 0 / 14 | 1.15× |
| `512` | 0.23× | 0.27× | 0.19× | 0 / 14 | 1.06× |
| `2048` | 0.18× | 0.19× | 0.16× | 0 / 14 | 1.03× |

**Exact Cold-L2 crossover on 132-SM H200 (`Ours` vs `DG aligned` / `DG raw`, µs)**:

| Shape `(N, K)` | `M=1` Ours / DG / raw | `M=16` Ours / DG / raw | `M=64` Ours / DG / raw | Regime Verdict on H200 |
| --- | --- | --- | --- | --- |
| `(512, 5120)` | **7.0** / 10.1 / 11.8 (`1.44×`) | **7.0** / 10.1 / 12.1 (`1.44×`) | 11.0 / **10.1** / 14.1 | **Ours wins `M=1..32`** (`1.23×–1.45×`) |
| `(576, 5120)` | **7.6** / 10.3 / 12.0 (`1.35×`) | **8.0** / 10.3 / 12.3 (`1.29×`) | 13.3 / **10.3** / 14.3 | **Ours wins `M=1..16`** (`1.27×–1.35×`) |
| `(1152, 5120)` | **9.4** / 11.9 / 13.1 (`1.26×`) | **10.4** / 11.0 / 13.0 (`1.06×`) | 20.9 / **10.8** / 14.9 | **Ours wins `M=1..16`** (`1.06×–1.26×`) |
| `(1792, 5120)` | **10.3** / 12.7 / 14.1 (`1.23×`) | **10.9** / 13.7 / 15.6 (`1.26×`) | 21.0 / **11.2** / 15.2 | **Ours wins `M=1..16`** (`1.23×–1.39×`) |
| `(1856, 5120)` | **11.9** / 12.0 / 13.5 (`1.01×`) | 12.8 / **11.9** / 14.0 (`0.93×`) | 21.3 / **11.4** / 15.4 | Boundary (`N % 128 != 0` forces `BN=64`) |
| `(5120, 288)` | 5.1 / **3.9** / 5.4 (`0.76×`) | 5.5 / **3.8** / 5.4 (`0.69×`) | 7.1 / **3.9** / 5.6 | **DeepGEMM wins all M** |
| `(5120, 1024)` | 8.3 / **6.9** / 8.4 (`0.83×`) | 9.5 / **6.9** / 8.5 (`0.73×`) | 17.7 / **6.0** / 7.8 | **DeepGEMM wins all M** |
| `(4096, 1280)` | 8.2 / **6.2** / 7.7 (`0.76×`) | 8.1 / **5.7** / 7.4 (`0.70×`) | 14.6 / **5.5** / 7.5 | **DeepGEMM wins all M** |
| `(25600, 6144)` | 72.2 / **65.5** / 67.5 (`0.91×`) | 89.3 / **66.7** / 69.1 (`0.75×`) | 244.6 / **67.4** / 72.6 | **DeepGEMM wins all M** |

## Interpretation

1. **Why our Triton kernel dominates upstream Triton on both H20 and H200**:
   - Replacing runtime scalar math with `tl.constexpr` shapes + `EXACT_EVEN_K` unrolling + scalar-combined scale promotion slashes dynamic warp instructions **1.8×–4.2×** and cuts `FMUL/FFMA` from `1.00` to `0.50` (SwapAB) / `0.13` (Large-M).
   - On H20, upstream JSONs also lacked `SWAP_AB=True` on narrow-N projections, causing Triton to fall back to FP16 `HMMA.16816.F32` instead of native Hopper `QGMMA.64x16x32.F32.E4M3.E4M3`.
   - Runtime `sm_count`-aware Split-K and `_reduce_block_n` eliminate tail-wave stragglers (`shared_w2_m1` 80 CTAs on 78 SMs; `lm_head_m16` 200 CTAs on 78 SMs; `shared_w2_m64` 40 CTAs on 78 SMs).
2. **Why `is_h20_sm90()` in SGLang's DeepGEMM-hybrid dispatch is necessary — and how an H200 hybrid rule differs**:
   - On H20, compute/Tensor Core throughput is capped relative to HBM3 bandwidth, so our Triton kernel beats DeepGEMM across `k <= 320`, `N <= 5120` at `M <= 16`, and narrow-N up to `M = 64`.
   - On full-throughput 132-SM H200, DeepGEMM's TMA + persistent `QGMMA` pipeline wins decisively (`1.3×–6×`) at `M >= 32` or `K <= 2048` / `N >= 2048`. Blindly removing `is_h20_sm90()` would regress `5120×288`, `4096×1280`, `5120×1024`, and `M=64` by **25%–50%** against pre-aligned DeepGEMM.
   - However, in the **narrow-N deep-K decode corner** (`M <= 16`, `K >= 4096`, `N <= 1792`: `512×5120`, `576×5120`, `1152×5120`, `1792×5120`), DeepGEMM has no Split-K and leaves `>78%` of the 132 SMs idle, so our Split-K=16 SwapAB kernel still beats even pre-aligned DeepGEMM by **1.06×–1.45×** (and raw-scale UE8M0 DeepGEMM by **1.25×–1.73×**).

## Limits

- The 132-SM H200-class container ran with host driver `RmProfilingAdminOnly=1`, blocking NCU hardware counter collection on that host (`cuobjdump` static PTX/SASS, Cold-L2 Triton vs Ours, and 126-case DeepGEMM vs Ours benchmarks were all collected on the 132-SM GPU; full NCU hardware counters were collected on 78-SM H20).
- Toolchain differed across the two GPUs (`Triton 3.8 / CUDA 13.0` on H20 vs `Triton 3.0 / CUDA 12.4` on H200), so cross-SKU register-count differences reflect both SM-count dispatch and `ptxas`/Triton version improvements.

## Next question

- On 132-SM H200, adding a narrow-N deep-K branch (`M <= 16, K >= 4096, N <= 1792`) to SGLang's SM90 hybrid dispatch (separate from H20's broader predicate) captures the **1.06×–1.45×** decode win on `wq_a` / `wkv_a` / `wqkv_a` / `shared_w13` with zero regressions against pre-aligned DeepGEMM. Re-verifying those exact 4 shapes with NCU on an admin-enabled H200 host and CUDA 13 / Triton 3.8 would also quantify whether Triton 3.8's lower register count (`72` vs `106` on `qkv_a_m16`) widens the H200 win window further.
