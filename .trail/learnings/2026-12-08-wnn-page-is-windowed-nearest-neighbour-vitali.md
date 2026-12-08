---
title: WNN page is Windowed nearest neighbour; iframe pages are captured by zooming the inner document only
author: Vitali
date: 2026-12-08
branch: master
id: l-9d7c1e54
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
- `wnn-playground` (public/wnn, wnn.html) is Windowed nearest neighbour, not a wavelet network: per-class Linear→ReLU→max-pool, weights = class training points, bias −½⟨x_k, P x_k⟩ per window mask, predicted class = argmin of the norm of outputs over windows. No training, no saved state.
- For report screenshots of iframe pages (public/*.html#embedded) do not zoom the top-level html: its vh-based layout does not shrink, the frame overflows and inner getBoundingClientRect goes stale. Zoom only the iframe document (`iframe.contentDocument.documentElement.style.zoom`), zoom `.viz-page-top` with an explicit width, dispatch a resize in the iframe, viewport 3200×1830, then clip-capture.

## Watch out
- The dev server reloads the page when other agents touch files: apply the layout and capture in one call, or the zoom is lost.
- `screenshot()` with a big clip sometimes times out (30 s) and the next capture returns a stale frame; wait and re-check DOM state before trusting it.
