---
title: "AE/VAE network: batched SIMD rework in Rust"
author: Vitali
date: 2026-12-08
branch: master
id: l-9d41a0c0
scope: repo
status: active
src: agent
touches:
  - Cargo.lock
  - Cargo.toml
  - eslint.config.mjs
  - package.json
  - packages/core/src/playground/autograd/engine.test.ts
  - packages/core/src/playground/autograd/engine.ts
  - packages/core/src/playground/autograd/graph.test.ts
  - packages/core/src/playground/autograd/graph.ts
  - packages/core/src/playground/autograd/latex.test.ts
  - packages/core/src/playground/autograd/latex.ts
---

## Decided
- Layout `[dim * width + point]` (row per neuron, points side by side, width padded to 16); register-blocked kernels 16 points × 4 rows; WASM built with `-C target-feature=+simd128` (`scripts/build-autoencoder-wasm.sh`).
- `tanh` replaced by a branch-free rational approximation (degree 6/6 in (x/8.3)², clamp ±8.3, max error 3.7e-8). Quality over 5 seeds is indistinguishable from libm.
- Step, batch 128, WASM: 2×32 0.20 ms, 2×128 2.3 ms, 4×128 6.5–6.8 ms (scalar Rust 0.45 / 4.3 / 11, JS 0.7–1 / 9 / 21–25). Native AVX2 another 1.7–1.9×.
- Page: while training, the visible workbench is redrawn every Nth frame with N = ceil(render ms / 12) (`REDRAW_BUDGET_MS`, `main.js` `frame()`); when stopped every change is drawn at once. 4×128: ~47 steps/s per network (was ~10).

## Tried and ruled out
- Batched layout without register blocking gained only 10–25%; `target-cpu=native` gains nothing in WASM. Profiling showed tanh at ~50% of the step, so the win came from blocking + fast tanh, not from batching alone.
- `RefCell` for activations/grads inside `Layer`: borrow fights. Buffers are passed explicitly (`Mlp { acts, d }`), `Layer` holds only weights and Adam moments.

## Watch out
- `accumulate` zeroes the gradients, so a test over batches > CHUNK must sum gradients per chunk itself.
- Row dims that are not multiples of 4 need the partial-block branches in `combine` / `outer`; `encode` must write the μ block then the σ block (easy to get interleaved by mistake).
- Only the visible workbench's status text is updated; a hidden one shows a stale step count. Status parsing with `\D+` merges step and max-steps digits.
- Browser: dynamic `import()` inside playwright `evaluate` fails ("importModule is not defined"); use `(0, eval)('import("/path.js")')`.
