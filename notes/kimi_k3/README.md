# Kimi-K3 Architecture

![Kimi-K3 Architecture](kimi_k3_architecture.png)

- **High-res PNG (`7200 × 5960`)**: [`kimi_k3_architecture.png`](kimi_k3_architecture.png)
- **High-res JPG (`7200 × 5960`)**: [`kimi_k3_architecture.jpg`](kimi_k3_architecture.jpg)
- **Editable Vector Source (SVG)**: [`kimi_k3_architecture.svg`](kimi_k3_architecture.svg)
- **Diagram Generator**: [`generate_architecture_diagram.py`](generate_architecture_diagram.py)

## Overview

Kimi-K3 (`KimiK3ForConditionalGeneration`, `model_type = kimi_k3`,
`moonshotai/Kimi-K3`, arXiv:2607.24653) is a **2.78T-parameter** (`~2.8T`)
native multimodal Mixture-of-Experts model with a **93-layer 3:1 hybrid
KDA/Gated-MLA (NoPE)** backbone, **Block Attention Residuals**
(`attn_res_block_size = 12`), **Stable LatentMoE** (`7168 → 3584` latent
bottleneck, `896` MXFP4 routed experts `top-16` + `2` full-width BF16 shared
experts, bounded **SiTU-GLU**), and a **27-layer MoonViT-V2 + PatchMergerMLPV2**
native vision tower, supporting a **1M-token context window**
(`1,048,576` tokens) at **27.0 KiB/token (BF16)** or **13.5 KiB/token (FP8)**
of persistent MLA latent KV cache plus **414.0 MiB/req (FP32)** of length-independent
KDA recurrent state.

| Component | Parameters | Checkpoint Bytes | Notes |
| --- | ---: | ---: | --- |
| 92L Routed Experts (`L1–L92`, `896E`, `3584→3072→3584`) | `2.7227T` | `1,446.46 GB` | `97.94%` of params / `92.67%` of bytes; QAT MXFP4 E2M1 + group-32 UE8M0 (`17.55 MB`/expert) |
| 92L Shared Experts (`2` fused) + Latent Down/Up/Norm + Gate | `17.473B` | `34.95 GB` | Per layer: `132.12M` Shared (`7168→6144→7168` BF16) + `51.38M` Latent (`7168↔3584`) + `6.42M` Gate |
| 69L KDA Attention (`KimiDeltaAttention`) | `30.618B` | `61.26 GB` | `443.74M`/layer; `96h × 128d`, BF16 projections + FP32 `q/k/v_conv1d`, `dt_bias`, `A_log` `[128]` (`96` active + `32` zero-pad), `o_norm` |
| 24L Gated MLA (`KimiMLAAttention`, NoPE) | `5.573B` | `11.15 GB` | `232.20M`/layer; all BF16, `q_lora=1536`, `kv_lora=512`, `k_shared=64` (NoPE), `g_proj` sigmoid output gate |
| 1L Layer-0 Dense MLP (`L0`, `KimiMLP`) | `0.727B` | `1.45 GB` | `7168 → 33,792 → 7168` BF16, bounded SiTU-GLU (`β₁ = 4.0`, `β₂ = 25.0`) |
| Embed + Untied LM-Head + Norms + Block AttnRes | `2.353B` | `4.71 GB` | `embed_tokens` (`1.174B`) + untied `lm_head` (`1.174B`, vocab `163,840`) + `93×6` layer norms/AttnRes + `output_attn_res` + `model.norm` |
| 27L MoonViT-V2 (`401.21M`) + `PatchMergerMLPV2` (`46.14M`) | `0.447B` | `0.89 GB` | All BF16, zero biases; `dim=1024`, expanded `qkv=1536` (`12h × 128d`), `sd2_tpool` `2×2` + temporal mean → `7168` |
| **Total Checkpoint (`diff = 0 B` vs. safetensors index)** | **`2.7799T`** | **`1,560.86 GB`** | `497,220` tensors (`60` unique patterns) across `96` safetensors shards (`1.420 TiB`) |
| **Active / Token (Non-Embed / +LM-Head / +Embed&Head)** | **`103.02B` / `104.19B` / `105.36B`** | — | `3.7%` active sparsity (`16 / 896` routed experts + `2` shared + latent/gate + attention) |

## 93-Layer Hybrid & Block AttnRes Topology (`L0–L92`, 0-based)

`config.json` lists `kda_layers` (`1..91`, 69 layers) and `full_attn_layers`
(`4, 8, ..., 92, 93`, 24 layers) in **1-based** indexing
(`is_kda_layer(layer_idx)` checks `(layer_idx + 1) in kda_layers`). Every
`attn_res_block_size = 12` layers aligns cleanly with `3 × (3 KDA + 1 Gated MLA)`
cycles, followed by a 9-layer tail block ending in **back-to-back global MLA at
`L91` and `L92`**:

| 0-Based Layers | AttnRes Block | Attention Composition | FFN / MoE | Block AttnRes Boundary Behavior (`_forward_attn_residual`) |
| --- | --- | --- | --- | --- |
| `L0` | Block 1 start | `1× KDA` | **Dense `KimiMLP`** (`33,792` BF16) | `block_residual` empty → skips `self_attention_res`; `0 % 12 == 0` commits **`B0 = inputs_embeds`**, resets `prefix_sum = None` |
| `L1–L11` | Block 1 (`L0–L11`) | `8× KDA` (`L1–2, 4–6, 8–10`) + `3× Gated MLA` (`L3, 7, 11`) | Stable LatentMoE (`896E Top-16 + 2 Shared`) | Attends over `[B0, prefix_sum]`; accumulates `sum(L0..L11)` into `prefix_sum` |
| `L12–L83` (`6` blocks × `12L`) | Blocks 2–7 (`L12–23` … `L72–83`) | Per 12L block: `9× KDA` + `3× Gated MLA` (`54 KDA + 18 MLA` total) | Stable LatentMoE (`896E Top-16 + 2 Shared`) | At `L12, 24, 36, 48, 60, 72`: runs `self_attention_res` first, then commits previous 12L `prefix_sum` as **`B1..B6`** and resets `prefix_sum = None` |
| `L84–L90` | Tail Block 8 (`L84–L92`) | `6× KDA` (`L84–86, L88–90`) + `1× Gated MLA` (`L87`) | Stable LatentMoE (`896E Top-16 + 2 Shared`) | At `L84`: runs `self_attention_res`, then commits `sum(L72..L83)` as **`B7`** and resets `prefix_sum = None` |
| `L91–L92` | Tail Block 8 end | **Back-to-back `2× Gated MLA`** (`L91` periodic + `L92` final global) | Stable LatentMoE (`896E Top-16 + 2 Shared`) | Finishes `prefix_sum = sum(L84..L92)`; followed by **`output_attn_res`** mixing `[B0..B7, tail]` (**9 depth streams**) → `model.norm` → `lm_head` |

## Persistent MLA Latent KV & KDA State Cache Accounting (`1M` Context)

Only the **24 Gated MLA layers** (`25.8%` of the backbone) grow with sequence
length; the **69 KDA layers** hold constant `O(1)` state per request:

- **24L Gated MLA Compressed Latent KV Cache** (production matrix-absorbed vLLM / SGLang / FlashMLA layout storing `[kv_a_layernorm(c_KV) (512) | k_shared (64)] = 576` dims/token/layer):
  - **BF16**: `24 × 576 × 2 B = 27,648 B/token` = **`27.0 KiB / token`** → **`27.00 GiB` @ 1M (`1,048,576`) tokens**
  - **FP8 E4M3**: `24 × 576 × 1 B = 13,824 B/token` = **`13.5 KiB / token`** → **`13.50 GiB` @ 1M tokens**
  - Compression ratio: **`53.33×`** smaller than uncompressed HF eager `K[96,192] + V[96,128]` (`1,440.0 KiB/tok` BF16) and **`3.875×`** smaller than a 93-layer all-MLA model (`104.6 KiB/tok`).
- **69L KDA Constant `O(1)` State** (independent of context length):
  - **Recurrent Matrix State `S_t [96, 128, 128]`** (`transpose_state_layout = True`): **`414.00 MiB / req` (FP32)** or **`207.00 MiB / req` (BF16)**
  - **3-Stream `ShortConvolution` State** (`q_conv1d, k_conv1d, v_conv1d`, `W = 4`, `D = 12,288`, BF16): **`14.55 MiB / req`** (`W - 1 = 3` causal history taps) or **`19.41 MiB / req`** (`4`-slot ring buffer)
- **Total Per-Request Persistent Cache (MLA + FP32 KDA + 3-tap ShortConv)**:
  - `32K` tokens: `1.26 GiB` (BF16 MLA) / `0.84 GiB` (FP8 MLA)
  - `128K` tokens: `3.79 GiB` (BF16 MLA) / `2.11 GiB` (FP8 MLA)
  - `512K` tokens: `13.92 GiB` (BF16 MLA) / `7.17 GiB` (FP8 MLA)
  - `1M` (`1,048,576`) tokens: **`27.42 GiB`** (BF16 MLA) / **`13.92 GiB`** (FP8 MLA)

## Key Architectural Highlights

1. **Kimi Delta Attention (`KimiDeltaAttention`, 69L)**: Combines `W = 4` depthwise `ShortConvolution` + SiLU on `Q, K, V`, in-kernel per-head `L2Norm` on `q, k`, a low-rank (`7168 → 128 → 12,288`) bounded channel-wise forget gate `g_log = -5.0 · σ(exp(A_log) ⊙ (g_raw + dt_bias)) ∈ (-5, 0)` (`α_t = exp(g_log)`), per-head write rate `β_t = σ(b_proj(x))`, a generalized Householder delta state update `S_t = S_{t-1} Diag(α_t)(I - β_t k̂_t k̂_tᵀ) + β_t v_t k̂_tᵀ`, and full-rank sigmoid-gated output normalization `FusedRMSNormGated(o_t, g_proj(x))`.
2. **Gated MLA with NoPE (`KimiMLAAttention`, 24L)**: Retains DeepSeek-V3's `q_lora=1536` / `kv_lora=512` + `64`-dim shared MQA key tail structure, but sets **`mla_use_nope = True` (`rotary_emb = None`)** so zero positional embeddings exist in the text backbone (position awareness emerges from KDA's channel-wise exponential decay), and adds **`mla_use_output_gate = True`** (`attn_out ⊙ σ(g_proj(x))`) before `o_proj`.
3. **Stable LatentMoE (`7168 → 3584`) + Bounded SiTU-GLU (`SituAndMul`)**: Routes on full-width `7168` (`sigmoid` + quantile-balanced `e_score_correction_bias`, flat single-group `Top-16` of `896` experts, renormalized without auxiliary loss), then projects tokens down to a `3584`-dim latent space (`routed_expert_down_proj`) before expert dispatch — **halving both routed expert weight size and MoonEP All-to-All activation traffic** — followed by `routed_expert_norm` (`RMSNorm 3584`) and `routed_expert_up_proj`, summed with `2` parallel full-width BF16 shared experts. Every MLP/expert applies double-softcapped `SituAndMul`: `[4.0 · tanh(g / 4.0) · σ(g)] ⊙ [25.0 · tanh(u / 25.0)] ∈ (-100, 100)` in FP32 to prevent activation blow-up under MXFP4/MXFP8 quantization.
4. **Block Attention Residuals (`attn_res_block_size = 12`)**: Replaces uniform additive residual accumulation with FP32 depth-wise softmax attention over `8` committed 12-layer block sums (`B0..B7`) plus the running intra-block `prefix_sum`. In `_apply_attn_res`, only keys `k` are RMS-normalized for scoring against the fused pseudo-query `w_q = norm.weight ⊙ proj.weight`, while values `v_float` are mixed **un-normalized** (`probs @ v_float`).
5. **Native Vision (`MoonViT-V2` + `PatchMergerMLPV2`)**: A 27-layer `401.2M`-param ViT trained directly via Next-Token Prediction (no contrastive CLIP pretraining) with expanded `qkv_hidden_size = 1536` (`12 × 128` heads, `2D-RoPE`), bilinear `64×64` + 1D sin-cos `t ≤ 4` positional embeddings, `sd2_tpool` temporal mean + `2×2` spatial merge (`4096`), and a bias-free GELU + `RMSNorm` projector into `7168` that expands each `<|media_pad|>` (`163605`) placeholder in-place.
6. **Inference Co-Design (`FlashKDA`, `MoonEP`, KDA-Aware Prefix Cache, External EAGLE-3)**: CUTLASS `FlashKDA` accelerates chunkwise prefill (`1.7×–2.2×` over Triton on H20) and `fused_recurrent_kda` decode; `MoonEP` executes zero-copy static-shape All-to-All with dynamic redundant experts; vLLM/SGLang decouple fine-grained MLA token pages from coarse KDA state checkpoints with partial chunk replay and mount external MLA EAGLE-3 drafters (`num_nextn_predict_layers = 0` in the base checkpoint).

## Key Design Questions (Poiesis Checklist)

1. **What is the idea?**
   Combine 3:1 linear-to-global hybrid attention (`69` KDA + `24` NoPE Gated MLA), depth-wise Block Attention Residuals (`block_size = 12`), and a `7168 → 3584` Stable LatentMoE (`16/896` MXFP4 routed + `2` BF16 shared with bounded `SituAndMul`) to scale total capacity to `2.78T` (`1.42 TiB` QAT MXFP4 weights) while keeping active compute at `103B–104B` (`3.7%`) and 1M-context persistent cache down to `13.9–27.4 GiB/req`.
2. **What remains unclear / regime trade-offs?**
   Under short-context high-batch serving (`S ≤ 4K`, `B ≥ 128`), `69` KDA layers carry `414 MiB/req` of fixed FP32 recurrent state — **more memory per request than the `24` MLA layers' entire `4K`-token KV cache (`108 MiB` BF16 / `54 MiB` FP8)** — shifting the memory crossover point in favor of KDA only at medium-to-long contexts (`S ≳ 16K–32K`), while prefix caching requires coarse KDA checkpoints plus partial `FlashKDA` replay rather than zero-compute page reuse.
3. **What could we construct to test our understanding?**
   Profile a standalone single-layer benchmark comparing (a) `KimiDeltaAttention` (`chunk_kda` vs `fused_recurrent_kda`, FP32 vs BF16 `S_t`) against `KimiMLAAttention` (FlashMLA matrix-absorbed decode) across sequence lengths `4K..1M` and batch sizes `1..64`, and (b) `Stable LatentMoE` (`3584` All-to-All dispatch + `routed_expert_down/up_proj`) vs full-width `7168` MoE dispatch under TP8/EP32.
4. **What evidence would change our mind?**
   If long-horizon retrieval benchmarks (`AA-LCR` / `BrowseComp` at `512K–1M`) show accuracy degradation concentrated in the `24` NoPE MLA layers rather than KDA state capacity (explaining why subsequent K3.1 Pro explores sparse global attention), or if FP32 KDA state memory caps concurrent batch size before MLA KV cache does in short-turn agentic workloads, reducing KDA state precision/head-dim or shifting the KDA:MLA ratio would dominate.

## Regenerate

```bash
python3 notes/kimi_k3/generate_architecture_diagram.py
```

Requires Python 3 + Pillow and Google Chrome / Chromium (resolved via `CHROME_BIN`,
`PATH`, or the default macOS application bundle, rasterized headless at `2×` scale
into `7200 × 5960` PNG/JPG via atomic temp files).
