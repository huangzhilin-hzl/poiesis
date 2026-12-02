# EAGLE-3 Speculative Decoding Inference Architecture

![EAGLE-3 Inference Architecture](eagle3_inference_architecture.png)

- **High-res PNG (`7200 × 5120`)**: [`eagle3_inference_architecture.png`](eagle3_inference_architecture.png)
- **High-res JPG (`7200 × 5120`)**: [`eagle3_inference_architecture.jpg`](eagle3_inference_architecture.jpg)
- **Editable Vector Source (SVG)**: [`eagle3_inference_architecture.svg`](eagle3_inference_architecture.svg)
- **Diagram Generator**: [`generate_architecture_diagram.py`](generate_architecture_diagram.py)
- **Companion Speculative Decoding Diagrams**: [DFlash2](../dflash2/README.md) · [DSpark](../dspark/README.md)

## Overview

**EAGLE-3** (*Li et al., arXiv:2503.01840*) is a feature-plus-token autoregressive
speculative decoding drafter that replaces EAGLE-1/2's top-layer feature regression
bottleneck with **multi-layer target feature fusion** (`[l, m, h] → fc_fuse`) and
**Training-Time Test (TTT)** multi-step self-feeding. Combined with a **reduced
draft vocabulary (`V_draft`) + `d2t` offset map** and **context-aware dynamic draft
trees**, EAGLE-3 delivers high per-step acceptance (`α ≈ 0.88–0.92`) with `<5%`
extra parameters and strictly lossless target verification.

| Stage / Component | Key Mechanism | Tensor / Complexity Notes |
| --- | --- | --- |
| Target Multi-Layer Taps | Extracts low (`l`), mid (`m`), and high (`h`) hidden states | `Concat([l, m, h]) [T, 3d] → fc_fuse → g [T, d]` |
| Shifted Feature+Token Fusion | Pairs feature at `j` with shifted token embedding `e_{j+1}` | Step 1 uses `g ⊕ e_anchor`; Steps `2..K` substitute self-generated `a_{s-1} ⊕ e_{x̂}` |
| Draft Decoder Core | Single Llama-style decoder layer + Draft KV Cache | Runs `K` sequential steps (`T_draft ∝ K`) with ancestor tree attention mask |
| Vocab Compression (`d2t`) | Pruned `draft_lm_head [d → V_draft]` (`e.g. 32K ≪ 128K`) | `target_id = draft_id + d2t[draft_id]` (`128 KB` INT32 table), cuts draft GEMV bytes `4×–6×` |
| Dynamic Tree & Verification | Global Top-`N` prefix-closed rerank + 1-pass Target Tree Attn | Accepts longest matching root path (`τ ∈ [1, K+1]`) + bonus token; greedy & stochastic both lossless |

## Key Design Questions (Poiesis Checklist)

1. **What is the idea?**
   Drop rigid top-layer feature regression (`L_reg`), fuse multi-depth target features `[l, m, h]` into `g`, train the single draft decoder layer with multi-step simulated self-feedback (**TTT**) so it seamlessly accepts both target features `g` (Step 1) and its own outputs `a_{s-1}` (Steps `2..K`), and verify a dynamically pruned Top-`N` draft tree in one target forward pass.
2. **What remains unclear / regime trade-offs?**
   Because EAGLE-3 drafts autoregressively (`K` serial kernel launches + `K` draft LM-head evaluations), its draft latency scales linearly with tree depth `K`. Under ultra-low-latency single-request regimes or long speculative horizons (`B = 8..16`), parallel block drafters ([DFlash2](../dflash2/README.md) / [DSpark](../dspark/README.md)) collapse `T_draft` toward `O(1)` passes at the cost of needing explicit pairwise/sequential heads to avoid cross-mode collisions.
3. **What could we construct to test our understanding?**
   Compare EAGLE-3's per-step latency breakdown `K · T_draft_step` vs. `T_verify(N)` across `K ∈ {3, 5, 7}` and `N ∈ {16, 32, 60}` at batch sizes `1, 8, 32`, isolating how much speedup comes from `d2t` vocab compression vs. dynamic tree pruning.
4. **What evidence would change our choice?**
   When `K · T_draft_step` exceeds `25%` of `T_verify(N)` (common on fast GPUs or small targets) or when target verification becomes compute-bound at large batch sizes, switching to parallel block drafting with confidence-scheduled prefix lengths or shared batch node budgets outperforms deep sequential tree expansion.

## Regenerate

```bash
python3 notes/eagle3/generate_architecture_diagram.py
```

Requires Python 3 + Pillow and Google Chrome (used headless at `2×` scale to
rasterize the SVG into `7200 × 5120` PNG/JPG).
