# DFlash2 Speculative Decoding Inference Architecture

![DFlash2 Inference Architecture](dflash2_inference_architecture.png)

- **High-res PNG (`7200 × 5120`)**: [`dflash2_inference_architecture.png`](dflash2_inference_architecture.png)
- **High-res JPG (`7200 × 5120`)**: [`dflash2_inference_architecture.jpg`](dflash2_inference_architecture.jpg)
- **Editable Vector Source (SVG)**: [`dflash2_inference_architecture.svg`](dflash2_inference_architecture.svg)
- **Diagram Generator**: [`generate_architecture_diagram.py`](generate_architecture_diagram.py)
- **Companion Speculative Decoding Diagrams**: [EAGLE-3](../eagle3/README.md) · [DSpark](../dspark/README.md)

## Overview

**DFlash2** (*Inco AI, 2026*; building on *DFlash*, Chen et al., ICML 2026, and
analyzed in *SpecPilot*, arXiv:2611.02501) is a **1-pass non-causal block-diffusion
parallel drafter** whose backbone runs in a **constant single forward pass**
regardless of block size `B` (note: LM-head rows scale as `B−1`, intra-block
attention includes a `B × B` term, and the stock chain walk is linear in `B`, so
constant pass count keeps latency flat mainly while memory-bound at small `B`).
It addresses pure-parallel suffix decay and multi-mode continuation collisions via
**4 independent two-tap local dynamic depthwise convolutions per layer**,
**per-layer target Context KV injection**, and a **low-rank bilinear selector**
that builds a candidate **lattice** over the `B−1` newly drafted positions.

| Stage / Component | Key Mechanism | Tensor / Complexity Notes |
| --- | --- | --- |
| Target Context KV Injection | Taps `target_layer_ids` → `fc_ctx + RMSNorm` → every draft layer's K/V | Prevents context dilution across `4–8` draft layers; incremental for the `m+1` committed input rows (anchor + `m` matched drafts) |
| Parallel Block Backbone | Input `[x_0, MASK_1..MASK_{B-1}]` (`B` slots → **`B−1`** drafted proposals `[:, 1:]`) | 4 distinct Two-Tap Dynamic Convs per layer (pre/post Attn & pre/post MLP, `~3%` extra backbone params) with outer Transformer residuals |
| Low-Rank Pairwise Selector | `S_t(a, b) = U_t(b) + ⟨A[a] ⊙ H(h_t), B[b]⟩` (`r = 256`, `K = 16`) | `t = 1` scores 1 root row `[1, 16]` from anchor `x_0`; `t = 2..B−1` compute `[B−2, 16, 16]` in parallel; two `[V, r]` codebooks store `2Vr` params (e.g. `~77M` at `V=150K`, `~128M` on Qwen3.8-27B), while Top-16 indexing keeps runtime cost `~1%` |
| Stock Chain vs. Wide Tree | Stock emits 1 chain (greedy or sampled `T > 0`, max `τ ∈ [1, B]`); SpecPilot builds conditional Best-First greedy tree | Edge score `log_softmax(S_t(a, ·))_b`; exact greedy replay lifts `τ` from `4.25` (`B = 8` chain) to `5.38` (`B = 8, N = 32`) and **`6.25` (+47.1%, `1.47×`)** at `B = 16` (max depth 15), `N = 63` (Top-16 oracle `8.20`) |
| Hybrid Target Verification | Tree Attention Mask (Transformer) + Path / TreeWY kernels (GDN recurrent layers) | TreeWY matches Path kernel GDN layer outputs within `≤1 BF16 ulp` (same near-tie rounding regime as exact pass); single-request weight reads (`>80%`) make `N = 32..63` verify rows nearly free |

## Key Design Questions (Poiesis Checklist)

1. **What is the idea?**
   Keep the draft backbone to a single bidirectional forward pass (`[x_0, MASK×(B-1)]` + per-layer target Context KV), suppress tail decay with 4 block-bounded two-tap dynamic convolutions per layer, and score adjacent Top-16 candidate pairs in parallel (`[1, 16]` from anchor `x_0`, plus `[B−2, 16, 16]`) using a context-gated low-rank bilinear selector (`S_t(a, b)`).
2. **What remains unclear / regime trade-offs?**
   Stock DFlash2 discards 15 of 16 ranked candidates per slot by verifying only one chain. In memory-bound single-request serving, verifying a conditional Best-First wide tree (`B = 16, N = 63`) increases greedy accepted tokens per step by **47.1%** (`4.25 → 6.25`, approaching the `8.20` Top-16 oracle) for minimal extra GEMM latency. Under high-concurrency batching, however, extra verify rows add per-request attention, recurrent-state, and GEMM tile cost—inverting wide trees from a gain into a regression.
3. **What could we construct to test our understanding?**
   Replay recorded DFlash2 lattices offline to compare: (a) stock 1-chain greedy walk, (b) DDTree marginal-score tree, and (c) conditional `log_softmax` Best-First wide trees across `B ∈ {8, 16}` and `N ∈ {8, 16, 32, 63}` against the Top-16 oracle ceiling.
4. **What evidence would change our choice?**
   At high batch sizes where target step time scales sharply with total verified rows `M_total`, replacing fixed wide trees with load-aware prefix/node scheduling (as in [DSpark](../dspark/README.md) or SpecPilot's shared batch node budget) dominates static block verification.

## Regenerate

```bash
python3 notes/dflash2/generate_architecture_diagram.py
```

Requires Python 3 + Pillow and Google Chrome / Chromium (resolved via `CHROME_BIN`,
`PATH`, or the default macOS application bundle, rasterized headless at `2×` scale
into `7200 × 5120` PNG/JPG via atomic temp files).
