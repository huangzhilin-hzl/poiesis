# GLM-5.4 Architecture

![GLM-5.4 Architecture](glm_5_4_architecture.png)

- **High-res PNG (`7200 × 5960`)**: [`glm_5_4_architecture.png`](glm_5_4_architecture.png)
- **High-res JPG (`7200 × 5960`)**: [`glm_5_4_architecture.jpg`](glm_5_4_architecture.jpg)
- **Editable Vector Source (SVG)**: [`glm_5_4_architecture.svg`](glm_5_4_architecture.svg)
- **Diagram Generator**: [`generate_architecture_diagram.py`](generate_architecture_diagram.py)
- **Related Notes & Experiments**: [GLM-5.3 Sparse MLA SM100/SM103 Benchmark](../../experiments/model/glm53/README.md) · [EAGLE-3](../eagle3/README.md) · [Kimi-K3](../kimi_k3/README.md) · [DeepSeek-V4.1-Flash](../deepseek_v41_flash/README.md)

## Overview

**GLM-5.4** (`GlmLoopForConditionalGeneration`, `model_type = glm_loop`, `zai-org/GLM-5.4`, arXiv:2602.15763 & Z.ai GLM-5.4 Loop Transformer release) is Z.ai's natively multimodal **LoopLM Mixture-of-Experts (MoE)** model totaling **`753.99B` parameters** (**`744.03B`** multimodal target + **`9.95B`** built-in 1-layer NextN MTP draft at physical layer `L78`, **`780.22 GB` / `726.64 GiB`** in native `1×32` MXFP8):

- **Parameter-Shared Loop Transformer (`78L → 106S` effective depth)**: Splits `78` physical decoder layers into **`26` Prelude (`L0–L25`) + `28` Shared Loop (`L26–L53`, `loop_cycles = 2`) + `24` Coda (`L54–L77`)**, expanding to **`106` effective execution slots (`26 + 2×28 + 24`)**. Each loop cycle is committed by a learned per-token **Gated Progressive Update** (`GlmLoopDampGate`: parameter-free `F.rms_norm` → `Linear(6144 → 1, bias)` → `β_c = σ(·)`, `x_{c+1} = x_c + β_c ⊙ (z_c − x_c)`).
- **Dual-Bank Sparse MLA + 3-Level DSA `IndexShare`**: Wide-Q / Wide-V Multi-Head Latent Attention (`64` heads, `q_lora_rank = 2048`, `kv_lora_rank = 512`, `qk_nope = 192`, `qk_rope = 64` → `qk_head_dim = 256`, `v_head_dim = 256`, `scale = 1 / √256 = 0.0625`, interleaved 3D-MRoPE `[8, 12, 12]`, `θ = 8,000,000`) with Hadamard DSA `Top-2048` selection. `1:3` intra-region `IndexShare` plus **zero-indexer Cycle-1 reuse** runs only **`21`** indexers across all `106` target slots (`-80.2%`), while Cycle 1 attends via a single unified softmax over **Bank A** (Cycle-0 full-context `Top-2048`) concatenated with **Bank B** (Cycle-1 `128`-token sliding window `loop_swa_window = 128`).
- **Full-Width MXFP8 MoE + Built-in NextN MTP (`L78`) + `0.66B` Native Vision**: `3` Dense SwiGLU layers (`L0–L2`, `intermediate = 12,288`) + `75` target MoE layers (`L3–L77`, `256` routed `Top-8` + `1` shared expert, `moe_intermediate = 2048`, FP32 sigmoid `noaux_tc` routing, `routed_scaling_factor = 2.5`) + `1` built-in NextN EAGLE draft layer (`L78`, with its own 22nd full DSA indexer and `index_share_for_mtp_iteration = True`) + `24`-layer BF16 Vision Transformer with `Conv2d(2×2)` downsample and SwiGLU `PatchMerger`.
- **Context & `1M` Cache Footprint**: Supports **`1,048,576`-token (`1M`)** native context at **`46.58 GiB/req`** on Blackwell Raw FP8 (`576 B` MLA + `132 B` Index-K) or **`52.68 GiB/req`** on Hopper/FlashMLA tile-scaled FP8 (`656 B` MLA + `132 B` Index-K), plus only **`1.97–2.24 MiB/req`** for all `28` Cycle-1 SWA-128 layers (`+0.70–0.77 GiB` when `L78` NextN MTP is enabled).

| Component | Parameters | Checkpoint Bytes | Notes |
| --- | ---: | ---: | --- |
| 75L Target Routed Experts (`L3–L77`, `256E/L`, `6144→2048→6144`) | `724.776B` | `747.425 GB` | `96.13%` of params / `95.80%` of bytes; MXFP8 E4M3 + `[1,32]` UE8M0 (`37.75M` / `38.93 MB` per expert) |
| 75L Target Shared Expert (`1E/L`, MXFP8) + Router Gate (`BF16/F32`) | `2.949B` | `3.156 GB` | Per layer: `37.75M` Shared (`6144→2048→6144`, MXFP8) + `1.57M` `gate.weight` (BF16) + `256` `e_score_bias` (FP32) |
| 78L Target Main MLA (`165.02M/L`) + 21L Target DSA Indexer (`9.37M/L`) | `13.069B` | `13.481 GB` | `78×` MXFP8 `q_a/q_b/kv_a/kv_b/o_proj` + BF16 `q_a/kv_a_ln`; `21×` MXFP8 `wq_b/wk` + BF16 `weights_proj/k_norm` |
| 3L Dense SwiGLU MLP (`L0–L2`, `first_k_dense_replace = 3`) | `0.679B` | `0.701 GB` | `226.49M`/layer (`233.57 MB`); `6144 → 12,288 → 6144` MXFP8 (`swiglu_limit = None`) |
| Embed + Untied LM-Head + Norms + 2 Loop Damp Gates | `1.904B` | `3.808 GB` | All BF16: `embed_tokens` (`0.952B`) + untied `lm_head` (`0.952B`, vocab `154,880`) + `78×2` norms + `model.norm` + `loop_region_gate_1_{0,1}` (`12,290`) |
| 24L Vision Tower (`404.23M`) + `Conv2d` Downsample (`25.17M`) + SwiGLU Merger (`226.50M`) | `0.656B` | `1.312 GB` | All BF16 (`modules_to_not_convert`); `dim=1024`, `16h×64d`, `inter=4096`, `Conv3d [2,14,14]`, `Conv2d 2×2 → 6144`, `SwiGLU 6144→10240→6144` |
| **Target Multimodal Subtotal (`78L Text + 24L Vision`)** | **`744.033B`** | **`769.883 GB`** | Official `~744B` target (`743.377B` text + `0.656B` vision; `717.01 GiB`) |
| 1L Built-in NextN MTP Draft (`L78`, `num_nextn_predict_layers = 1`) | `9.953B` | `10.339 GB` | `enorm/hnorm/shared_head.norm` + `eh_proj [6144,12288]` (`75.50M` BF16) + `1×` MLA (`165.02M`) + `22nd` Indexer (`9.37M`) + `256E+1S` MoE (`9.703B`) |
| **Total Checkpoint (`diff = 0 B` vs. safetensors index)** | **`753.986B`** | **`780.221 GB`** | **`753,985,860,610` params** (`751.23B` F8_E4M3 + `2.76B` BF16 + `19,456` F32) + `23.48 GB` UE8M0; `118,980` tensors (`77` patterns) / `282` shards (`726.64 GiB`) |
| **Physical Unique Active / Token (`78L`: Non-Emb / +LMH / +Both)** | **`39.35B` / `40.30B` / `41.25B`** | — | `5.30%` active sparsity of `743.4B` physical target (`+0.66B` ViT = `41.91B`, official `~42B`) |
| **Compute-Equiv Active / Token (`106S`: Non-Emb / +LMH / +Both)** | **`53.52B` / `54.48B` / `55.43B`** | — | Adds Cycle-1 `28×(165.02M MLA + 341.31M MoE + Norms) = +14.18B` dynamic compute, `0` indexer compute (`+0.66B` ViT = `56.08B`, official `~56B`) |

## End-to-End Tensor Shape & Dtype Contract

Notation: `T` = packed tokens (`B · S`), `L_p` = raw 3D vision patches (`2×14×14`), `N_vis = L_p / 4` = spatially merged visual tokens, `M_e` = tokens routed to an expert, `S_kv ≤ 1,048,576` = sequence KV length, `S_sel ≤ 2,048` = DSA Top-K positions, `S_win ≤ 128` = Cycle-1 SWA window.

| Module / Stage | Input Tensor (`Shape · Dtype`) | Key Weights / Persistent State (`Shape · Dtype`) | Output Tensor (`Shape · Dtype`) |
| --- | --- | --- | --- |
| Tokenizer + Embedding | `input_ids [B, T] INT64`, `mm_token_type_ids`, `vis_emb [N_vis, 6144] BF16` | `embed_tokens [154880, 6144] BF16` (untied); shared placeholder `image_token_id = 154854` | `inputs_embeds [T, 6144] BF16`, `position_ids [3, B, T] INT64` |
| Vision Tower (`GlmLoopVisionModel`) | `pixel_values [L_p, 3, 2, 14, 14] BF16`, `grid_thw [N, 3]` (videos split per-frame `[1, H, W]`) | `patch_embed Conv3d(3→1024)`, `24× ViT` (`1024, 16h×64d, inter=4096, bias=True, q/k_norm`), `downsample Conv2d(1024→6144, k=2, s=2)`, `merger` (`proj 6144 + LN + GELU + SwiGLU 6144→10240→6144`) BF16 | `x_vit [L_p, 1024]` → `down [N_vis, 6144]` → `vis_emb [N_vis, 6144] BF16` |
| Loop Damp Gate (`GlmLoopDampGate`) | `x_c [T, 6144] BF16`, cycle output `z_c [T, 6144] BF16` | `loop_region_gate_1_{0,1}`: `weight [1, 6144]`, `bias [1]` BF16 (init `w=0, b=-ln(K-1)=0`); parameter-free `F.rms_norm` | `β_c [T, 1] BF16` → `x_{c+1} = x_c + β_c ⊙ (z_c − x_c) [T, 6144] BF16` |
| Main Sparse MLA (`GlmLoopAttention`, `78L` Bank A / `28L` Bank B) | `h_in [T, 6144] BF16/MXFP8`, `topk_idx [T, ≤2048] INT32` | `q_a [2048,6144]`, `q_b [16384,2048]`, `kv_a [576,6144]`, `kv_b [28672,512]`, `o_proj [6144,16384]` MXFP8; absorbed `w_kc [64,192,512]`, `w_vc [64,256,512]`; Bank A `[S_kv, 576B/656B]`, Bank B `[128, 576B/656B]` | `q_resid [T, 2048]`, `Q [T, 64, 256 / 576]` → `O [T, 64, 256]` (Single-Bank or Dual-Bank `A∪B`) → `attn_out [T, 6144] BF16` |
| DSA Indexer (`GlmLoopIndexer`, `21` Target + `1` MTP) | `q_resid [T, 2048] BF16`, `h_in [T, 6144] BF16` | `wq_b [4096,2048]`, `wk [128,6144]` MXFP8; `weights_proj [32,6144]` BF16 (FP32 matmul); `k_norm.{w,b} [128]` BF16 (FP32 LN); Index-K Cache `[S_kv, 132B]` (`128B FP8 + 4B F32s`) | `q_idx [T, 32, 128] FP8`, `k_idx [S_kv, 128] FP8+F32s`, `w_h [T, 32] FP32` → `topk_idx [T, ≤2048] INT32` |
| Dense MLP (`GlmLoopMLP`, `L0–L2`) | `mlp_in [T, 6144] BF16/MXFP8` | `gate_proj/up_proj [12288, 6144]`, `down_proj [6144, 12288]` MXFP8 (unclamped SiLU) | `mlp_out [T, 6144] BF16` |
| Sparse MoE (`GlmLoopMoE`, `L3–L77` + `L78`) | `mlp_in [T, 6144] BF16/MXFP8` | `gate.weight [256, 6144]` BF16 (FP32 matmul) + `e_score_bias [256]` FP32; `256E` routed + `1E` shared (`[2048,6144]` / `[6144,2048]`) MXFP8 | `topk_idx [T, 8] INT64`, `topk_w [T, 8] FP32` (`×2.5`) → `routed + shared = moe_out [T, 6144] BF16` |
| Readout (`model.norm` + `lm_head`) | `h_final [T, 6144] BF16` | `model.norm [6144]` BF16, untied `lm_head [154880, 6144]` BF16 | `logits [B, T, 154880] BF16/FP32` |
| Built-in NextN MTP (`L78` / `S106`) | `embed(y_t) [T, 6144]`, `h_target [T, 6144]` BF16 | `enorm/hnorm/shared_head.norm [6144]`, `eh_proj [6144, 12288]` BF16; `1×` full DecoderLayer (`MLA + 22nd Indexer + 256E MoE`); shared `embed`/`lm_head` | Draft token chain `[B, γ]` (`γ = 3` or `5`, `topk = 1`) + carried `dsa_topk_indices` |

### Step-by-Step Shape Flow (Prefill `[T, ...]` vs. Matrix-Absorbed Decode `[B, ...]`)

```text
[Vision Tower (GlmLoopVisionModel · All BF16)]
  RGB [B, t, 3, H, W]
    → 3D Patchify ([2,14,14])          : patches  [L_p, 3, 2, 14, 14] BF16
    → Conv3d(3→1024, k=s=[2,14,14])    : x_vis    [L_p, 1024] BF16
    → 24× GlmLoopVisionBlock           : qkv [L_p, 3, 16, 64] → FA2 → attn_out [L_p, 1024]
                                         → SwiGLU (1024→4096→1024) → x_vit [L_p, 1024] BF16
    → post_layernorm + 2×2 reshape     : [N_vis, 1024, 2, 2] BF16   (N_vis = L_p / 4)
    → downsample Conv2d(1024→6144,k=2) : down     [N_vis, 6144] BF16
    → merger.proj(6144) → LN → GELU    : [N_vis, 6144] BF16
    → merger SwiGLU (6144→10240→6144)  : vis_emb  [N_vis, 6144] BF16

[Multimodal Input & Embedding]
  input_ids [B, T] INT64 + vis_emb [N_vis, 6144] BF16 (masked_scatter at <|image|>=154854)
    → embed_tokens [154880, 6144] BF16 : inputs_embeds [T, 6144] BF16, position_ids [3, B, T] INT64

[Stage 1 · Prelude (L0–L25 / S0–S25)]
  L0–L2 (Dense Starter · 3× Full DSA Indexer):
    h [T, 6144] BF16 → input_layernorm → h_norm [T, 6144] MXFP8 → Single-Bank Sparse MLA → (+res) [T, 6144] BF16
    → post_attention_layernorm → mlp_in [T, 6144] MXFP8 → Dense SwiGLU (6144→12288→6144) → (+res) [T, 6144] BF16
  L3–L25 (MoE Prelude · 5 Full + 18 Shared Indexer):
    Same MLA + GlmLoopMoE (Router [T,256] FP32 → topk_idx [T,8] I64, topk_w [T,8] F32 →
      x_disp [M_e,6144] MXFP8 → 256E SwiGLU [M_e,2048] → y_e [M_e,6144] BF16 → routed_out + shared_out [T,6144])
    → x₀ [T, 6144] BF16

[Stage 2 · Shared Loop (L26–L53 × 2 Cycles / S26–S81)]
  Boundary S26 (Loop Entry):
    save cycle_input = x₀ [T, 6144] BF16
    β₀ = σ(gate₀(F.rms_norm(x₀, (6144,))))                             : β₀ [T, 1] BF16
  Cycle 0 (S26–S53 · Physical L26–L53 · 7 Full + 21 Shared Indexer):
    Writes Bank A [S_kv, 576] + snapshots cycle0_topk[0..27] [T, ≤2048] INT32 → z₀ [T, 6144] BF16
  Boundary S54 (Cycle 0 Commit + Cycle 1 Gate):
    x₁ = x₀ + β₀ ⊙ (z₀ − x₀)                                           : x₁ [T, 6144] BF16
    β₁ = σ(gate₁(F.rms_norm(x₁, (6144,))))                             : β₁ [T, 1] BF16
  Cycle 1 (S54–S81 · Weight-Aliased onto L26–L53 · 0 Indexers):
    Reuses cycle0_topk[0..27], writes Bank B SWA-128 [128, 576], runs Dual-Bank Single Softmax
    over concat(Bank A[≤2048], Bank B[≤128]) [≤2176, 576] → Aliased MoE → z₁ [T, 6144] BF16
  Boundary S82 (Cycle 1 Commit):
    x₂ = x₁ + β₁ ⊙ (z₁ − x₁)                                           : x₂ [T, 6144] BF16

[Stage 3 · Coda (L54–L77 / S82–S105 · 6×(1F+3S) + MoE)]
  x₂ [T, 6144] BF16 → 24× (Single-Bank Sparse MLA + GlmLoopMoE)        : h_final [T, 6144] BF16

[Readout & Built-in NextN MTP (L78 / S106)]
  h_final [T, 6144] BF16 → model.norm → h_norm [T, 6144] BF16 → untied lm_head [154880, 6144]
    → logits [B, T, 154880] BF16/FP32
  L78 NextN MTP:
    concat(enorm(embed(y_t)), hnorm(h_target)) [T, 12288] BF16 → eh_proj [6144, 12288] → h_mtp [T, 6144] BF16
    → 1× DecoderLayer (MLA + 22nd Indexer + 256E MoE) → shared_head.norm → lm_head → draft_ids [B, γ] INT64

[MLA Internal Shape Split: Prefill vs. Matrix-Absorbed Decode (scale = 1/√256 = 0.0625)]
  Shared projections:
    h_in [T, 6144] → q_a_proj → q_a_ln → q_resid [T, 2048] BF16 (tapped by DSA Indexer wq_b)
                   → q_b_proj → [T, 64, 256] = q_nope [T, 64, 192] ∥ q_rot [T, 64, 64] (3D-MRoPE)
    h_in [T, 6144] → kv_a_proj → kv_a_ln → c_KV [T, 512] ∥ k_rot [T, 1, 64] → Cache [S_kv, 576]
  Prefill (Unabsorbed):
    c_KV [S_sel, 512] → kv_b_proj [28672, 512] → K_nope [S_sel, 64, 192] ∥ V [S_sel, 64, 256]
    Q [T, 64, 256] × Kᵀ [S_sel, 64, 256] / √256 → O [T, 64, 256] → [T, 16384] → o_proj → attn_out [T, 6144]
  Decode (Matrix-Absorbed · batch B, 1 token/req):
    q_nope [B, 64, 192] × w_kc [64, 192, 512] → [B, 64, 512] ∥ q_rot [B, 64, 64] = Q_abs [B, 64, 576]
    Q_abs [B, 64, 576] × Cacheᵀ [≤2048 or ≤2176, 576] / √256 → O_lat [B, 64, 512]
    O_lat [B, 64, 512] × w_vc [64, 256, 512] → O [B, 64, 256] → [B, 16384] → o_proj → attn_out [B, 6144]
```

## 78-Layer Physical → 106-Slot Effective (+ `L78` NextN) Loop & IndexShare Topology

In `config.json`, `indexer_types` assigns `"full"` to `i < 3 or i % 4 == 2` (`21` physical anchors across `L0–L77`) and `"shared"` to the remaining `57` layers. Crucially, `L26` (`26 % 4 == 2`, start of the 28-layer loop) and `L54` (`54 % 4 == 2`, start of the 24-layer coda) **both land cleanly on `"full"` indexer anchors**, so the `1:3` `IndexShare` chains align without crossing region boundaries:

| Effective Slots | Physical Layers | Region / Role | MLP Type | DSA Indexer Mode (`Full` Anchors) | KV Cache Bank & Boundary Behavior |
| --- | --- | --- | --- | --- | --- |
| `S0–S2` (`3S`) | `L0–L2` (`3L`) | Prelude — Dense Starter | **Dense `GlmLoopMLP`** (`12,288`, MXFP8) | **`3× Full`** (`L0, L1, L2`) | Single-Bank **`Bank A`** full KV; `L2` `Top-2048` feeds `L3–L5` |
| `S3–S25` (`23S`) | `L3–L25` (`23L`) | Prelude — MoE Suffix | `GlmLoopMoE` (`256E Top-8 + 1S`) | **`5× Full`** (`L6, 10, 14, 18, 22`) + `18× Shared` | Single-Bank **`Bank A`** full KV (`S25` output = `x₀`) |
| `S26–S53` (`28S`) | `L26–L53` (`28L`) | **Loop Cycle 0** (Weight Master) | `GlmLoopMoE` (`256E Top-8 + 1S`) | **`7× Full`** (`L26, 30, 34, 38, 42, 46, 50`) + `21× Shared` | Entry `S26`: save `x₀`, compute `β₀ = σ(gate₀(rms(x₀)))`; writes **`Bank A`** full KV & snapshots **`cycle0_topk[0..27]`** |
| `S54–S81` (`28S`) | **`L26–L53` (Aliased)** | **Loop Cycle 1** (Weight Shared) | Aliased `GlmLoopMoE` (`100%` shared) | **`0× Full` (`28× Paired Reuse`)** — all slots reuse `cycle0_topk[0..27]` | Entry `S54`: commit `x₁ = x₀ + β₀⊙(z₀−x₀)`, compute `β₁`; writes **`Bank B` SWA-128** (`loop_swa_window=128`); **Dual-Bank Single Softmax over `Bank A ∪ Bank B`** |
| `S82–S105` (`24S`) | `L54–L77` (`24L`) | **Coda Region** | `GlmLoopMoE` (`256E Top-8 + 1S`) | **`6× Full`** (`L54, 58, 62, 66, 70, 74`) + `18× Shared` | Entry `S82`: commit `x₂ = x₁ + β₁⊙(z₁−x₁)`; Single-Bank **`Bank A`** full KV → `model.norm` → `lm_head` |
| `S106` (`1S`) | `L78` (`1L`) | **Built-in NextN MTP Draft** | `GlmLoopMoE` (`256E Top-8 + 1S`) | **`1× Full`** (`22nd` checkpoint indexer, `index_share_for_mtp_iteration=True`) | Own `1L` MLA KV + `1L` Index-K; `draft_extend` seeds `Top-2048` reused across `3/1/4` or `5/1/6` linear EAGLE draft iterations |

## Persistent 3-Pool `SWAKVPool` Cache Accounting (`1M` Context)

SGLang's `SWAKVPool` (`swa_memory_pool.py`, `page_size = 64`) separates full-context banks, compact DSA index keys, and Cycle-1 sliding-window banks so `106` effective layers only grow `78` MLA KV layers and `21` Index-K layers with sequence length:

1. **Pool 1 — `78L` Full-Context MLA Latent KV (`Bank A`, `26` Prelude + `28` Cycle-0 + `24` Coda)**:
   - **Blackwell Raw FP8 (`trtllm` / `prims_ts`, `kv_fp8_cast_on_write`)**: `576 B/tok/layer` → `78 × 576 B = 44,928 B/tok` (**`43.88 KiB/tok`**).
   - **Hopper / FlashMLA Tile-Scaled FP8 (`flashmla_sparse` / `flashmla_kv`)**: `512 B` FP8 + `16 B` (`4×FP32` scales) + `128 B` (`64×BF16` MRoPE) = `656 B/tok/layer` → `78 × 656 B = 51,168 B/tok` (**`49.97 KiB/tok`**).
   - **BF16**: `576 × 2 = 1,152 B/tok/layer` → `78 × 1,152 B = 89,856 B/tok` (**`87.75 KiB/tok`**).
   - Compression vs. uncompressed HF eager `K[64,256] + V[64,256]` (`64.0 KiB/tok/layer` BF16): **`56.89×`** (BF16) to **`113.78×`** (Raw FP8), plus **`26.4%` (`28/106`)** full-KV savings from capping Cycle 1 to `SWA-128`.
2. **Pool 2 — `21L` Compact DSA `Index-K` Cache (`_should_elide_dsa_index_k = True`)**:
   - Only the `21` target full-indexer layers allocate index keys (`57` shared physical layers and all `28` Cycle-1 slots are elided):
   - Per token per anchor layer: `128 B` FP8 E4M3 + `4 B` FP32 scale = `132 B/tok/layer` → `21 × 132 B = 2,772 B/tok` (**`2.71 KiB/tok`**) — **`5.05×`** smaller than allocating index keys across `106` effective slots.
3. **Pool 3 — `28L` Cycle-1 Sliding-Window MLA KV (`Bank B`, `loop_swa_window = 128`, `O(1)` per request)**:
   - Active `128`-token window per request: **`1.97 MiB/req`** (Raw FP8), **`2.24 MiB/req`** (FlashMLA Packed FP8), or **`3.94 MiB/req`** (BF16) — length-independent even at `1M` tokens (SGLang auto-sizes the SWA pool via `--swa-full-tokens-ratio 0.1`, or `0.15` on 4P prefill workers).
4. **Optional Built-in `L78` NextN MTP Cache**:
   - Adds `+1` full MLA layer + `+1` full DSA indexer layer: **`+708 B/tok`** (Raw FP8, `+0.70 GiB` @ 1M), **`+788 B/tok`** (FlashMLA FP8, `+0.77 GiB` @ 1M), or **`+1,284 B/tok`** (BF16 MLA + FP8 Idx, `+1.25 GiB` @ 1M).

| Context Length | Blackwell Raw FP8 (`576B` MLA + `132B` Idx) | Hopper / FlashMLA FP8 (`656B` + `132B`) | BF16 MLA + FP8 Idx (`1152B` + `132B`) | Raw FP8 w/ `L78` MTP (`+708 B/tok`) |
| --- | ---: | ---: | ---: | ---: |
| `32K` (`32,768`) | `1.46 GiB` | `1.65 GiB` | `2.83 GiB` | `1.48 GiB` |
| `128K` (`131,072`) | `5.82 GiB` | `6.59 GiB` | `11.31 GiB` | `5.91 GiB` |
| `512K` (`524,288`) | `23.29 GiB` | `26.34 GiB` | `45.23 GiB` | `23.64 GiB` |
| **`1M` (`1,048,576`)** | **`46.58 GiB`** | **`52.68 GiB`** | **`90.46 GiB`** | **`47.28 GiB`** |

*(Under `PCP8` + `--enable-kv-cache-sharding`, each rank holds `1/8` of the `78L` Bank A + `21L` Index-K footprint — **`~5.82 GiB/GPU`** @ 1M in Raw FP8 — plus the tiny unsharded `1.97 MiB` SWA-128 window.)*

## Key Architectural Highlights

1. **Weight-Shared LoopLM (`26 + 2×28 + 24 = 106` Slots) + Per-Token Damp Gates (`GlmLoopDampGate`)**: Re-executes the `28`-layer middle block (`L26–L53`) twice per token without adding physical parameters, scaling reasoning depth to `106` layers (`~56B` compute-equivalent active parameters) while keeping physical weights at `744B` (`~42B` physical active). To prevent activation norm blow-up across recurrent passes, each cycle computes a per-token scalar gate `β_c = σ(gate_c(F.rms_norm(x_c, (6144,))))` (using **parameter-free** RMSNorm and initialized at `w = 0, b = -ln(K - 1) = 0`) and commits `x_{c+1} = x_c + β_c ⊙ (z_c − x_c)`. In SGLang decode (`M ≤ 16`), `glm_loop_region_entry.cuh` fuses residual fold, prior-cycle blend, parameter-free RMSNorm, gate dot product, sigmoid, and `cycle_input` write into a single PDL kernel launch at `S26`, `S54`, and `S82`.
2. **Dual-Bank Sparse MLA with Wide-Q / Wide-V (`64H`, `q_lora = 2048`, `qk = v = 256`)**: Unlike DeepSeek-V3's `128H × (128+64)` / `v = 128`, GLM-5.4 uses `64` heads with **`qk_nope = 192` + `qk_rope = 64` = `256`** (`scaling = 1 / √256 = 0.0625`, never `1 / √576`) and **`v_head_dim = 256`** (`o_proj: 16,384 → 6,144`), while still compressing persistent KV to `576` dims via matrix absorption (`w_kc [64, 192, 512]`, `w_vc [64, 256, 512]`). During Cycle 1, `GlmLoopAttention` concatenates Cycle 0's sparse global `Bank A[cycle0_topk ≤ 2048]` with Cycle 1's fresh local `Bank B[SWA ≤ 128]` into **one unified softmax** — overlapping recent tokens deliberately appear twice so Cycle 1 attends to both Cycle-0 and Cycle-1 representations (`glm_loop_fp8_dual_bank_decode_h64.cuh` on SM100/SM103/SM107).
3. **3-Level DSA `IndexShare` + FP32 Orthonormal Hadamard (`GlmLoopIndexer`)**: Each full indexer runs `wq_b (2048 → 32×128)` and `wk (6144 → 128)` (`MXFP8`), FP32 `LayerNorm(128, eps=1e-6)` on `k`, interleaved 3D-MRoPE `[8, 12, 12]` on the first `64` dims of `q` and `k`, **FP32 orthonormal 128-dim Hadamard rotation (`normalized_hadamard`)**, and FP32 `weights_proj (6144 → 32) × 32^-0.5` scoring `∑_h w_h · ReLU(q_h · kᵀ / √128)` for exact per-token `Top-2048` (`index_group_size = 1`). Combining `1:3` intra-region sharing (`78 → 21` physical indexers), zero-indexer Cycle-1 paired reuse (`106 → 21` target slots, **`5.05×`** reduction), and `index_share_for_mtp_iteration = True` across multi-step `L78` EAGLE iterations eliminates indexing overhead from both Cycle 1 and autoregressive drafting.
4. **Full-Width `256E Top-8 + 1S` Native MXFP8 MoE (`GlmLoopMoE`)**: Retains full `6144` hidden width without a latent bottleneck (`3` dense `12,288` layers `L0–L2` + `75` target MoE layers `L3–L77`, `256` routed + `1` shared expert at `2048`, unclamped `SiLU`, FP32 sigmoid `noaux_tc` routing with `routed_scaling_factor = 2.5`). Native `1×32` `UE8M0` MXFP8 covers `99.63%` of weights (`751.23B` FP8 vs. `2.76B` BF16 norms/gates/embed/head/vision and `19,456` FP32 router biases), with SGLang fusing `RMSNorm + g32 swizzled MXFP8 quant` (`skip_bf16_out` on shared-indexer layers) and `silu_mul_mxfp8`.
5. **Native Multimodal Vision Tower (`GlmLoopVisionModel`, `0.656B` BF16)**: Uses `Conv3d(3→1024, [2, 14, 14])`, `24` biased ViT blocks (`1024` dim, `16h × 64d`, per-head `q/k_norm`, Axial 2D-RoPE, `SwiGLU 1024→4096→1024`), a `Conv2d(1024→6144, k=2, s=2)` spatial merger (`25.17M`), and a two-stage `GlmLoopVisionPatchMerger` (`proj 6144 → LayerNorm → GELU → SwiGLU 6144→10240→6144`, `226.50M`). Images (`16–8K` tok) and per-frame timestamped videos (`2 fps`, `16–240K` tok) share the same placeholder ID `<|image|>` (`154854`), disambiguated via `<|begin_of_image|>`/`<|end_of_image|>` (`154830/31`) vs. `<|begin_of_video|>`/`<|end_of_video|>` (`154832/33`) spans.
6. **Built-in `L78` NextN MTP & LoopLM Serving Constraints**: The in-checkpoint `9.95B` `L78` draft head runs linear-chain EAGLE (`--speculative-eagle-topk 1`, enforced because Cycle 1's SWA window tracks a linear draft chain; default `3/1/4` on TP, `5/1/6` on Blackwell MegaMoE DP). LoopLM imposes two structural parallelism rules: **`PP ∈ {1, 3}`** (`26 / 56 / 24` stage boundaries; `PP = 2` is forbidden because cutting mid-loop splits the damp blend from its cycle) and **`DCP = 1`** (dual-bank decode needs Bank A and Bank B co-located); 1M long-context prefill instead pairs **Interleaved Prefill CP (`PCP4/8`)** with **Logical-Page KV Cache Sharding (`--enable-kv-cache-sharding`, SGLang PR `#60975`)**, striping Bank A by `1 / cp_size` with non-monotonic Cycle-1 chunk re-gather while replicating the `1.97 MiB` SWA-128 pool.

## Key Design Questions (Poiesis Checklist)

1. **What is the idea?**
   Achieve `106`-layer effective reasoning depth (`~56B` compute-equivalent active FLOPs) from a `744B`-target (`727 GiB` MXFP8) footprint by looping `28` middle MoE/MLA layers twice with per-token `GlmLoopDampGate` progressive updates, while keeping 1M-context cache overhead bounded via `1:3` + cross-cycle DSA `IndexShare` (`21` indexers total) and a `128`-token Cycle-1 sliding-window second KV bank (`46.6 GiB` Raw FP8 @ 1M).
2. **What remains unclear / regime trade-offs?**
   - **Loop compute vs. memory-bandwidth regime**: During low-batch decode (`B = 1–8`), looping `L26–L53` reads the same `28` layers' active weights (`~14.2 GB` MXFP8) twice per token — roughly `+36%` weight HBM traffic and latency vs. a 78-layer pass — trading TPOT for intelligence unless amortized by `5/1/6` NextN MTP verification or higher DP batch size (`DEP8` MegaMoE).
   - **Duplicate recent tokens in Dual-Bank softmax & `DCP = 1` limit**: In Cycle 1, tokens within the recent `128`-token window that also appear in `Bank A`'s `Top-2048` enter the softmax twice (Cycle-0 + Cycle-1 keys), and requiring both banks on the same rank forbids Decode Context Parallelism (`DCP > 1`), shifting all 1M decode KV capacity pressure onto `TP` / `HiSparse` / `FP8` (or `NVFP4`) weight compression.
3. **What could we construct to test our understanding?**
   Extend our existing SM100/SM103 sparse MLA benchmark ([`experiments/model/glm53/sm103_mla.py`](../../experiments/model/glm53/sm103_mla.py), which already tests GLM-5's exact `64H / QK=576 / V=512 / scale=0.0625 / Top-2048` geometry!) to benchmark (a) **Dual-Bank `Bank A (2048) ∪ Bank B (128)`** (`glm_loop_fp8_dual_bank_decode_h64`) vs. **Single-Bank `2048`** latency and L2/HBM bandwidth across `B ∈ {1, 8, 32, 128}` and `S ∈ {32K..1M}`, and (b) single-launch `glm_loop_region_entry` vs. unfused PyTorch residual+blend+damp-gate boundary latency.
4. **What evidence would change our mind?**
   If long-horizon needle/agentic retrieval (`RULER2 991K` / multi-file refactoring) degrades when Cycle 1 reuses Cycle 0's `Top-2048` indices without re-indexing refined Cycle-1 queries (suggesting partial Cycle-1 re-indexing is needed), or if `1M`-context concurrent decode throughput is HBM-bottlenecked by the `78L` full Bank A (`46.6 GiB/req` vs. Kimi-K3's `13.9 GiB/req` or Ling-3.3-max's `8.57 GiB/req` hybrid linear-attention caches), combining LoopLM with hybrid linear/KDA prelude layers or cross-layer KV sharing would dominate.

## Regenerate

```bash
python3 notes/glm_5_4/generate_architecture_diagram.py
```

Requires Python 3 + Pillow and Google Chrome / Chromium (resolved via `CHROME_BIN`, `PATH`, or the default macOS application bundle, rasterized headless at `2×` scale into `7200 × 5960` PNG/JPG via atomic temp files).
