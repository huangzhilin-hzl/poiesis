# DSpark Speculative Decoding Inference Architecture

![DSpark Inference Architecture](dspark_inference_architecture.png)

- **High-res PNG (`7200 × 5120`)**: [`dspark_inference_architecture.png`](dspark_inference_architecture.png)
- **High-res JPG (`7200 × 5120`)**: [`dspark_inference_architecture.jpg`](dspark_inference_architecture.jpg)
- **Editable Vector Source (SVG)**: [`dspark_inference_architecture.svg`](dspark_inference_architecture.svg)
- **Diagram Generator**: [`generate_architecture_diagram.py`](generate_architecture_diagram.py)
- **Companion Speculative Decoding Diagrams**: [EAGLE-3](../eagle3/README.md) · [DFlash2](../dflash2/README.md)

## Overview

**DSpark** (*Cheng et al., arXiv:2607.05147*; extended with conditional lattice
trees in *SpecPilot*, arXiv:2611.02501) is a **semi-autoregressive speculative
decoding** framework engineered for both long draft horizons and high-concurrency
production serving. It combines a **1-pass heavy parallel backbone** (which absorbs
`~99%` of draft compute independent of block length `γ`) with a **lightweight
sequential transition head** (low-rank first-order **Markov head** or **gated RNN
head**, `r = 256`) and a **calibrated confidence-scheduled prefix verifier** that
dynamically trims low-survival tail tokens under heavy batch loads.

| Stage / Component | Key Mechanism | Tensor / Complexity Notes |
| --- | --- | --- |
| Anchor-Packed Parallel Backbone | Input `[x_0, MASK_1..MASK_{γ-1}]` (`γ` slots → `γ` predictions) + Context KV | 1 forward pass yields all `h_{1..γ} [γ, d]` and base logits `U_{1..γ} [γ, V]` |
| Sequential Head A: Markov | `ℓ_k(y) = U_k(y) + ⟨W_1[x_{k-1}], W_2[y]⟩` (`B = W_1 W_2`, `r = 256`) | Low-rank bigram bias eliminates `"of problem"` cross-mode collisions at tiny serial cost |
| Sequential Head B: Gated RNN | `s_k = σ(W_g z_k) ⊙ s_{k-1} + (1−σ) ⊙ tanh(W_c z_k)`, `B_k = W_2ᵀ tanh(W_o z_k)` | Maintains intra-block state `s_k ∈ ℝ^r` across all preceding tokens `x_{<k}` |
| Confidence Head & Scheduler | `c_k = σ(wᵀ [h_k; W_1[x_{k-1}]])`, supervised by TV rate `1 − ½‖p^d − p^t‖_1` | Post-hoc calibration → `A_k = ∏ ĉ_j`; minimizes `(T_draft + T_verify(M)) / (1 + ∑ A_k)` |
| SpecPilot Conditional Lattice | Evaluates `base_s(y) + ⟨W_1[parent], W_2[y]⟩` across candidate parents | Ignoring parent conditioning halves accepted tokens; conditional tree yields `2.38×` over stock |

## Key Design Questions (Poiesis Checklist)

1. **What is the idea?**
   Split drafting into a **parallel stage** (`T_par` flat in `γ`) and a **tiny sequential stage** (`T_seq ≪ T_par`) so causal intra-block dependencies are restored without running `γ` full transformer passes—and pair it with a **calibrated confidence head + hardware-aware prefix scheduler** so high-concurrency batches stop paying verification compute on near-certain-to-reject tail tokens.
2. **What remains unclear / regime trade-offs?**
   Stock DSpark outputs a single greedy chain via its sequential head. Under memory-bound single-request serving, expanding DSpark's Markov head into a conditional **DSpark Lattice** and verifying a Best-First wide tree (`SpecPilot §4.2`) unlocks up to `2.38×` additional speedup over stock; under high concurrency, both DSpark's per-request prefix pruning and SpecPilot's shared batch node budget (`+6–14%` accepted tokens) converge on the same principle: allocate limited verification rows only to the highest-expected-return tokens across the batch.
3. **What could we construct to test our understanding?**
   Compare (a) Markov vs. Gated RNN head acceptance decay across positions `k = 1..8`, (b) calibrated vs. uncalibrated confidence error on `E[τ(m)]`, and (c) naive marginal-logit draft trees vs. parent-conditioned Markov lattice trees on the same recorded DSpark checkpoints.
4. **What evidence would change our choice?**
   When single-request latency is the sole priority and target hidden context varies rapidly per position, [DFlash2](../dflash2/README.md)'s context-gated fully parallel selector (`H(h_t)`) can outperform a static first-order Markov bias; when training a block-diffusion drafter is impractical, [EAGLE-3](../eagle3/README.md) remains the lightest drop-in speculator.

## Regenerate

```bash
python3 notes/dspark/generate_architecture_diagram.py
```

Requires Python 3 + Pillow and Google Chrome (used headless at `2×` scale to
rasterize the SVG into `7200 × 5120` PNG/JPG).
