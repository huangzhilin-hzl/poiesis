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
| Shifted Feature+Token Fusion | Pairs feature at `j` with shifted token embedding `e_{j+1}` | Released Llama checkpoint normalizes `h` & `e` separately and feeds `2d` directly into Q/K/V (paper Fig. 5 conceptually draws `fc`); feeds **pre-`final_norm`** `a_{s-1}` to Step `s` |
| Draft Decoder Core | Single Llama-style decoder layer + Draft KV Cache | Runs `K` sequential steps (`T_draft ∝ K`) with ancestor tree attention mask; MLP residual taps post-attention sum `y = x + Attn` |
| Vocab Compression (`d2t`) | Pruned `draft_lm_head [d → V_draft]` (`e.g. 32K ≪ 128K`) | `target_id = draft_id + d2t[draft_id]` (`torch.long` ~`256 KB` for 32K entries; `128 KB` in INT32), shrinking LM-head weight bytes `4×–6×` |
| Dynamic Tree & Verification | Global Top-`N` prefix-closed rerank + 1-pass Target Tree Attn | For `m ∈ [0, K]` matched drafts, emits **`τ = m + 1 ∈ [1, K+1]` tokens total** (including 1 target bonus/correction token); deterministic Top-`k` stochastic verify tests children as point proposals with `p(x)` + zero-out renormalization |

## Key Design Questions (Poiesis Checklist)

1. **What is the idea?**
   Drop rigid top-layer feature regression (`L_reg`), fuse multi-depth target features `[l, m, h]` into `g`, train the single draft decoder layer with multi-step simulated self-feedback (**TTT**, restricting target logits to `V_draft` and renormalizing before KL) so it seamlessly accepts both target features `g` (Step 1) and its own pre-norm outputs `a_{s-1}` (Steps `2..K`), and verify a dynamically pruned Top-`N` draft tree in one target forward pass.
2. **What remains unclear / regime trade-offs?**
   Because EAGLE-3 drafts autoregressively (`K` serial kernel launches + `K` draft LM-head evaluations), its draft latency scales linearly with tree depth `K`. Under ultra-low-latency single-request regimes or long speculative horizons (`B = 8..16`), parallel block drafters ([DFlash2](../dflash2/README.md) / [DSpark](../dspark/README.md)) reduce backbone execution to a single pass, at the cost of needing explicit pairwise/sequential heads to avoid multi-mode continuation collisions.
3. **What could we construct to test our understanding?**
   Compare EAGLE-3's per-step latency breakdown `K · T_draft_step` vs. `T_verify(N)` across `K ∈ {3, 5, 7}` and `N ∈ {16, 32, 60}` at batch sizes `1, 8, 32`, isolating how much speedup comes from `d2t` vocab compression vs. dynamic tree pruning.
4. **What evidence would change our choice?**
   If profiling shows `K · T_draft_step` growing past `~25%` of `T_verify(N)`, use that as a trigger to benchmark end-to-end effective token latency `(T_draft + T_verify) / E[τ]` against parallel block drafters (with confidence-scheduled prefix lengths or shared batch node budgets) at the same batch load—choosing whichever minimizes `(T_draft + T_verify) / E[τ]`.

## Regenerate

```bash
python3 notes/eagle3/generate_architecture_diagram.py
```

Requires Python 3 + Pillow and Google Chrome / Chromium (resolved via `CHROME_BIN`,
`PATH`, or the default macOS application bundle, rasterized headless at `2×` scale
into `7200 × 5120` PNG/JPG via atomic temp files).
