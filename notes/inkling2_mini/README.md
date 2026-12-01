# Inkling-2-Mini Architecture

![Inkling-2-Mini Architecture](inkling2_mini_architecture.png)

- **High-res PNG (`7200 × 5960`)**: [`inkling2_mini_architecture.png`](inkling2_mini_architecture.png)
- **High-res JPG (`7200 × 5960`)**: [`inkling2_mini_architecture.jpg`](inkling2_mini_architecture.jpg)
- **Editable Vector Source (SVG)**: [`inkling2_mini_architecture.svg`](inkling2_mini_architecture.svg)
- **Diagram Generator**: [`generate_architecture_diagram.py`](generate_architecture_diagram.py)

## Overview

Inkling-2-Mini (`Inkling2LoopForConditionalGeneration`, `model_type = inkling2_loop`,
`thinkingmachines/Inkling-2-Mini`) is a **26.7B-parameter** native multimodal
Looped Mixture-of-Experts model with a **24-physical-layer → 48-visit** looped
backbone, **Block Attention Residuals** (`block_size = 6`), **4-stream paged
ShortConv** (`W = 4`), **Relative-Bias GQA with L2 clipping and per-token
attention sinks**, a **23-layer PE-Lang ViT + 2×2 Merge Adapter**, and a
**3-layer Dense DSpark speculative draft head with a recurrent Markov head**,
supporting **1M context** at **32 KiB/token (BF16)** or **16 KiB/token (FP8 E4M3)**
of persistent global KV cache.

| Component | Parameters | Notes |
| --- | ---: | --- |
| 24L Looped Backbone (`hidden=2304`, Embed + untied LM-Head) | `26.07B` | All 24 layers are routed-only MoE (`128` experts, `top-8`, `0` shared, `24.47B`) + `12` cross-pass controllers (`28.3M`) |
| Vision Encoder + 2×2 Merge Adapter | `0.32B` | 23L PE-Lang ViT (`dim=1024, 16h, patch=20, 2D-RoPE`) + `2×2` merge GELU MLP (`4096 → 4096 → 2304`) |
| DSpark Draft (`mtp.0–2`, `block_size=8`, `n_spec=7`) | `0.32B` | 3 dense stages (`SWA/Full/SWA`, `inter=9216`) + `rnn_hidden` Markov head (`rank=256`, FP64 pre-folded into `lm_head`) |
| **Main Checkpoint / Grand Total (+MTP)** | **`26.39B` / `26.71B`** | `1,244` tensors / `19.53 GB` mixed NVFP4 (`L0–19`) + MXFP8 (`L20–23`) + BF16/FP32 + `mtp.safetensors` |
| **Active / Token (48 Visits Eff. / 24L Unique, non-embed)** | **`~4.42B` / `~2.21B`** | Including Embed + untied LM-Head: `~5.35B` / `~3.14B` |

## 48-Visit Layer Topology (`24 Physical Layers + 3 MTP`)

Every 6 physical layers form **1 AttnRes block** (`5 Local SWA-1024 + 1 Full Global`).
The 12-layer core (`L6–L17`, 2 AttnRes blocks) executes **3 passes**, expanding 24
physical layers into **48 runtime visits**:

| Visits | Layers | Stage | Attention & ShortConv | MoE Quant | Loop / DSpark Hooks |
| --- | --- | --- | --- | --- | --- |
| `V0–V4` | `L0–L4` (`P0`) | Prelude | Local SWA (`win=1024`) · Static K/V SConv | NVFP4 | `stack[0]` = `embed_norm(embed_tokens)` |
| `V5` | `L5` (`P0`) | Prelude | **Full Global** · Log-Tau (`n_floor=8192`) + Dynamic SConv | NVFP4 | **[T] DSpark Tap @ V5**; saves Prelude AttnRes snapshot |
| `V6–V17` | `L6–L17` (`P0`) | Core Pass 0 | `L6–10, L12–16` SWA · **`L11, L17` Full** | NVFP4 | No cross-pass messages; produces 2 core blocks → `Bank₀` |
| `V18–V29` | `L6–L17` (`P1`) | Core Pass 1 | Own Pass-1 KV & ConvState; Local splits Q/K/V too | NVFP4 | Resets to Prelude; blends `Bank₀` (`r=64`); **[T] Tap @ V23 (`L11·P1`)** → `Bank₁` |
| `V30–V41` | `L6–L17` (`P2`) | Core Pass 2 | Own Pass-2 KV & ConvState; Local splits Q/K/V too | NVFP4 | Resets to Prelude; blends `Bank₁` (`r=64`); **[T] Tap @ V41 (`L17·P2`)** |
| `V42–V43` | `L18–L19` (`P0`) | Coda | Local SWA (`win=1024`) · Static K/V SConv | NVFP4 | Continues from Pass-2 AttnRes stack |
| `V44–V46` | `L20–L22` (`P0`) | Coda | Local SWA (`win=1024`) · Static K/V SConv | **MXFP8** | High-precision tail experts (`hf_quant_config.json`) |
| `V47` | `L23` (`P0`) | Coda | **Full Global** · Log-Tau + Dynamic SConv | **MXFP8** | Final `output_query` AttnRes + `self.norm` (**[T] Tap @ V48**) |
| `MTP0–2` | `mtp.0–2` | DSpark Draft | `MTP0/2` SWA (`1024+8`) · **`MTP1` Full** | Dense BF16 | 4-tap DFlare context KV + bidirectional block-8 attn + Markov RNN |

## Persistent KV & ConvState Cache Accounting (`48 Visits`)

- **Global Full KV Cache (`8` Full Visits: `L5×1, L11×3, L17×3, L23×1`)**:
  - Per-layer slot: `2 (K, V) × 8 kv_heads × 128 head_dim = 2,048` elements
  - **BF16**: `8 × 4,096 B = 32 KiB / token`
  - **Unit-scale FP8 E4M3** (SM120 / SM8x, bounded by K L2-clip & V RMSNorm): `8 × 2,048 B = 16 KiB / token`
- **Bounded Constant Caches** (independent of 1M context length):
  - **Local SWA KV (`40` Visits, `win = 1024`)**: `160 MiB / req` (BF16) or `80 MiB / req` (FP8)
  - **4-Stream `InklingConvState` (`48` Visits, `win = 4`, TP=1)**: packs `K(128) + V(128) + AttnOut(288) + MLPOut(288) + Pad(192) = 1024` per KV head → `48 × 4 × 8 × 1024 × 2 B = 3.0 MiB / req` (BF16)
- **DSpark Draft KV (BF16 required)**: `+4 KiB / token` (`MTP1` Full) + `8 MiB / req` (`MTP0/2` SWA).

## Key Architectural Highlights

1. **Looped Core Weight Sharing (`12L × 3 Passes`)**: Reuses 12 core layers across 3 passes (`19.53 GB` checkpoint → `48`-layer effective depth) with per-pass KV/ConvState caches and low-rank (`r = 64`) cross-pass message controllers reading the previous pass's 2-block AttnRes bank.
2. **Block Attention Residuals (`block_size = 6`)**: Replaces a single residual stream with normalized-value FP32 softmax mixing over completed 6-layer blocks and the running partial block, fused with `short_conv` and (for small/medium TP batches) MNNVL Lamport all-reduce.
3. **Relative-Bias GQA + ShortConv Prologue**: Replaces standard RoPE with L2-clipped `q/k/r`, per-token log-scaling `τ(pos)`, pre-shifted sheared relative logits, static (Local) / dynamic (Full) `W = 4` K/V depthwise convolutions, weightless V RMSNorm, and `output · σ(gate) · σ(LSE - sink)`.
4. **Softcapped SwiGLU ("SiTU") + Pre-W2 Routing Weight**: Applies `gate_cap = 4.0`, `up_cap = 25.0`, and routing weight `γ` inside a fused `swiglu_quantize` kernel before the `w2` down-projection, with NVFP4 (`L0–19`) / MXFP8 (`L20–23`) experts dispatched across SM100 (TRT-LLM-gen), SM120 (Triton / Humming), and SM90/SM8x (Humming).
5. **DSpark + Recurrent Markov Speculator**: Captures 4 target visits `[5, 23, 41, 48]`, mixes them per draft layer via DFlare (`mix_rmsnorm`) into BF16 context KV, runs 3 dense bidirectional block-8 layers, and samples 7 draft tokens sequentially via a GRU-like `markov_gate` whose output projection is pre-folded into `lm_head` in FP64.

## Regenerate

```bash
python3 notes/inkling2_mini/generate_architecture_diagram.py
```

Requires Python 3 + Pillow and Google Chrome (used headless at `2×` scale to
rasterize the SVG into `7200 × 5960` PNG/JPG).
