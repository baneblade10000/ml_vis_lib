---
title: "Transformer constructor: engine moved from JS to Rust/WASM"
author: Vitali
date: 2026-12-08
branch: master
id: l-fd9b3473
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
- The page's arithmetic (forward with caches, backward, Adam, evaluation) lives in `crates/transformer_blocks`; `packages/playground/public/transformer/engine.js` keeps the corpora, parser, presets and a thin `Model` facade. Build: `npm run wasm:build:transformer-blocks` → `public/transformer/wasm/`.
- The JS weight arrays stay the source of truth for weights: the page reads them and the embedding chart drags them, so the facade pushes them flat into WASM before every call and pulls them back after a training step. Generator state (`seed`) and `step` are pulled after every call.
- A page opened from `file://` cannot fetch the `.wasm`, and the page starts no worker there, so the build also writes the binary as a base64 ES module and `TEngine.load()` falls back to it; training then runs inline on the page.
- Snapshot format (version 2) is unchanged, so earlier saved experiments load.

## Tried and ruled out
- Comparing engines through Adam after several steps: the first step is `lr * sign(g)` wherever the gradient is below epsilon, so on a plan that chains all ten blocks a sixth of the weights jump by ±lr on rounding noise. Compare weights only where the gradient is real (then they agree to 1e-12), moments by relative error.
- Batching only when `batch > 0`: `batch = 0` must mean "every example once, in order, no draws", exactly as the JS engine, or the generator state and the gradients drift apart.

## Watch out
- Weights are created in the generator's order (E, Wout, then each block's Q,K,V,O / A,b,B,c / A,b / P / g,b); Rust and JS must keep the same order or the flat exchange silently mixes weights.
- The generator continues from the state left after seeding the weights: a fresh model must not be reseeded before its first step, or dropout masks no longer match the reference.
- The worker loads the engine with `importScripts('./engine.js','./training.js')`; dropping `training.js` gives «TrainingSession is not a constructor» only in the worker, i.e. as a toast.
- The in-app browser caches `engine.js`; reload with a changed query string after editing it.
- Never recompute the flat weights inside the per-weight loop of `restore`: it is quadratic and freezes the page on every state message.
