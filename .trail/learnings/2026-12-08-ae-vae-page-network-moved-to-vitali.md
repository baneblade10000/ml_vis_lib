---
title: "AE/VAE page: network moved to Rust WASM, depth 2-4, 128 neurons"
author: Vitali
date: 2026-12-08
branch: master
id: l-5e23f563
scope: repo
status: active
src: agent
touches:
  - Cargo.lock
  - Cargo.toml
  - eslint.config.mjs
  - package.json
  - packages/playground/public/autoencoder/main.js
  - packages/playground/public/autoencoder/model.js
  - packages/react/src/playground/autograd/AutogradPalette.tsx
  - packages/react/src/playground/autograd/messages.ts
---

## Decided
- The AE/VAE network and Adam live in the Rust crate `crates/autoencoder` (WASM in `packages/playground/public/autoencoder/wasm`, built by `pnpm wasm:build:autoencoder`, output committed like the other WASM packages). `model.js` keeps the Gaussian mixtures, the RNG and a thin facade with the old function names; there is no second JS implementation of the network. Vitali asked for the rewrite in Rust (2026-12-08) after asking whether Rust would be faster.
- The WASM sits under `public/autoencoder/wasm/` and not under `src/wasm/` because `autoencoder.html` is a static page: Vite copies `public/` as is. `main.js` boots after `loadEngine()` and shows a message with the build command if the module fails to load.
- The page offers 2, 3 or 4 hidden layers (Vitali: more than 4 is not needed) and 16/32/64/128 neurons.
- Hidden layers use Xavier init with the tanh gain 5/3 (`std = 5/3·sqrt(1/inDim)`): without it the 4×128 net trains with loss jumps at lr 0.01, and the default 2×32 results are unchanged within noise.
- Verified in the browser on the WASM build: AE and VAE train to the same metric levels as the JS model (AE 2×32 on blobs MSE ≈ 0.003; VAE 2×32 MSE ≈ 0.06, KL ≈ 2.7, σ ≈ 0.27), the architecture line is right for 3 and 4 layers and for code dimensions 1–3.

## Tried and ruled out
- Rust is about 2× faster than the JS model, not an order of magnitude: one step (batch 128) costs 0.45 ms for 2×32, 4.3 ms for 2×128, 11 ms for 4×128, the same in node and in the browser (JS: 0.7–1, 9, 21–25 ms). Native and `-C target-cpu=native` builds give the same numbers: the scalar kernels are bound by memory traffic (two loads and one store per multiply-add), so there is nothing to vectorise as written. A further gain needs batched kernels with the points side by side (WASM `f64x2` gives at most ~2× more); not done, offered to Vitali as a follow-up.
- On the page at 4×128 the frame is limited not by training but by redraw: encoding and decoding 800 points plus samples costs ~56 ms per frame. Lowering the redraw rate for big nets is a page-side option, independent of the language.
- `console_error_panic_hook` has no `cc` feature in the locked version (cargo fails to resolve it offline); the plain optional dependency works.

## Watch out
- When the depth of the MLP became a parameter, the hard-coded activation indices (`ea[3]` for the code, `da[3]` for the output) silently made depth ≥ 3 use a hidden layer as the code: every weight gradient had the wrong sign. The output of a network is `acts[acts.length - 1]`; a gradient check per depth catches it, a convergence run alone does not.
- `batchLoss`, `accumulateBatch`, `trainBatch` are gone from `model.js`; `model.js` no longer runs standalone in node without the WASM module (pass the bytes: `init({ module_or_path: readFileSync(...) })`).
- The in-app browser tab may run no animation frames (`requestAnimationFrame` never fires), and then the page shows «шаг 0» and nothing redraws after a tab switch. Check a frame counter first; a reload usually makes frames run.
- 4×128 AE at lr 0.01 plateaus at a poor MSE (≈ 0.14); lr 0.003 reaches ≈ 0.003–0.005. The page does not change lr by itself.
