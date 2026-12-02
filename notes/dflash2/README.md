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
parallel drafter** that keeps both block drafting and adjacent-token pairwise
scoring completely parallel (`T_draft ≈ O(1)` w.r.t. block size `B`). It solves
pure-parallel suffix decay and cross-mode collision using **two-tap local dynamic
depthwise convolutions**, **per-layer target Context KV injection**, and a
**low-rank bilinear selector** that produces a `B × 16 × 16` candidate **lattice**.

| Stage / Component | Key Mechanism | Tensor / Complexity Notes |
| --- | --- | --- |
| Target Context KV Injection | Taps `target_layer_ids` → `fc_ctx + RMSNorm` → every draft layer's K/V | Prevents context dilution across `4–8` draft layers; incremental per accepted `τ` |
| Parallel Block Backbone | Input `[x_0, MASK_1..MASK_{B-1}]` (`B = 8` or `16`), bidirectional within block | Wrapped pre/post Attn & MLP with zero-init Two-Tap Dynamic Conv (`~3%` extra params) |
| Low-Rank Pairwise Selector | `S_t(a, b) = U_t(b) + ⟨A[a] ⊙ H(h_t), B[b]⟩` (`r = 256`, `K = 16`) | `~2M` params; 1 parallel batched GEMM computes full `[B, 16, 16]` lattice (`~1%` step time) |
| Stock Chain vs. Wide Tree | Stock walks 1 greedy chain (`τ = 4.25`); SpecPilot builds conditional Best-First tree | Edge score `log_softmax(S_t(a, ·))_b`; `B = 16, N = 63` reaches `τ = 6.25` (oracle `8.20`) |
| Hybrid Target Verification | Tree Attention Mask (Transformer) + Path / TreeWY kernels (GDN recurrent layers) | Single-request weight reads dominate (`>80%`), making `N = 32..63` verify rows nearly free |

## Key Design Questions (Poiesis Checklist)

1. **What is the idea?**
   Keep the entire draft pass parallel (`[x_0, MASK×(B-1)]` bidirectional block denoising + per-layer target Context KV), eliminate tail decay with block-bounded two-tap dynamic convolutions, and score all `16 × 16` adjacent candidate pairs in parallel with a context-gated low-rank bilinear selector (`S_t(a, b)`).
2. **What remains unclear / regime trade-offs?**
   Stock DFlash2 wastes 15 of 16 ranked candidates per position by verifying only one chain. In memory-bound single-request serving, verifying a conditional Best-First wide tree (`N = 32..63` over `B = 16`) nearly doubles accepted tokens for minimal extra GEMM latency. Under high-concurrency batching, however, extra verify rows add per-request attention, recurrent-state, and GEMM tile cost—inverting wide trees from a gain into a regression.
3. **What could we construct to test our understanding?**
   Replay recorded `B × 16 × 16` DFlash2 lattices offline to compare: (a) stock 1-chain greedy walk, (b) DDTree marginal-score tree, and (c) conditional `log_softmax` Best-First wide trees across `B ∈ {8, 16}` and `N ∈ {8, 16, 32, 63}` against the Top-16 oracle ceiling.
4. **What evidence would change our choice?**
   At high batch sizes where target step time scales sharply with total verified rows `M_total`, replacing fixed wide trees with load-aware prefix/node scheduling (as in [DSpark](../dspark/README.md) or SpecPilot's shared batch node budget) dominates static block verification.

## Regenerate

```bash
python3 notes/dflash2/generate_architecture_diagram.py
```

Requires Python 3 + Pillow and Google Chrome (used headless at `2×` scale to
rasterize the SVG into `7200 × 5120` PNG/JPG).
