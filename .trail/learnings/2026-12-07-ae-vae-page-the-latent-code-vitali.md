---
title: "AE/VAE page: the latent code has dimension 1, 2 or 3; ℝ¹ is a line with lanes, ℝ³ a hand-written canvas scene"
author: Vitali
date: 2026-12-07
branch: master
id: l-a09d4330
scope: repo
status: active
src: agent
touches:
  - packages/core/src/playground/autograd/engine.test.ts
  - packages/core/src/playground/autograd/engine.ts
  - packages/core/src/playground/autograd/graph.test.ts
  - packages/core/src/playground/autograd/graph.ts
  - packages/core/src/playground/autograd/index.ts
  - packages/core/src/playground/autograd/latex.test.ts
  - packages/core/src/playground/autograd/latex.ts
  - packages/core/src/playground/autograd/presets.test.ts
  - packages/core/src/playground/autograd/presets.ts
  - packages/core/src/playground/autograd/types.ts
---

## Decided
- The code dimension is a per-model parameter (`latent` = 1 | 2 | 3, «Размерность кода z»); model.js takes `latent` in createModel / samplePrior, and every buffer is laid out with `latent` values per point.
- ℝ³ is drawn as an orthographic orbit scene on the same 2D canvas (public/autoencoder/scene.js, in the manner of wnn/scene3d.js) instead of three.js: the public pages carry no 3D dependency, and the page's colour rule (tokens only) holds. Spheres of the prior stay circles under an orthographic projection; an axis-aligned ellipsoid projects to the ellipse of matrix A·Aᵀ (Cholesky), drawn as a 48-point polygon so the dash length is not distorted by a transform.
- A click on empty space in ℝ³ takes z from the plane through the origin parallel to the screen. The z₃ = 0 plane was the alternative and goes edge-on at a low camera pitch, leaving dead areas on the canvas.
- ℝ¹ is a line (createLine, drawLineFrame, drawDensityLine in plane.js): the prior is a dashed density curve with ±1σ, ±2σ, ±3σ, the codes are dots spread over 8 lanes under the axis, a VAE code carries its μ ± σ interval on the same lane. The code density is a filled curve in one scale with the prior, the scale being the higher of the two peaks.
- The decoder grid follows the dimension: the [−3, 3]² grid (ℝ², and the plane z₃ = 0 in ℝ³), the curve D(z) with integer marks in ℝ¹.
- There is no code density in ℝ³: the «плотность кодов» legend item is hidden, and the hint says so.

## Tried and ruled out
- three.js: a new dependency for one card of a static page.
- A heat map of codes in ℝ³: no honest 2D picture of a 3D density on this canvas.
- The code density scaled by the prior peak alone: a VAE's codes are denser than the prior, and the curve came out with flat clipped tops.

## Watch out
- `nearestIndex` had a local `const d` (squared distance); a dimension parameter of the same name hit the temporal dead zone and every frame after a click threw. The local is `dist2` now.
- `plane.world()` returns a plain Array, `line.world()` and `scene.world()` a Float64Array: `fmtVec` (subarray) only takes the latter.
- bindPlane picks with `wb.planeLatent`; in ℝ¹ it has to go through `wb.lineLatent`, which alone knows the lanes. With the plane the clicks never reached a code.
- A VAE-tab control is hidden until the tab is opened; an automation must click the tab before `selectOption` on `#vae-latent`.
- In the in-app browser a new tab may run no animation frames at all (`requestAnimationFrame` never fires, «шаг 0»), and clicks then look broken. Check the step counter first; for a check, replace `window.requestAnimationFrame` with a timer and load a second copy of main.js through a module `<script>`.

In the code: packages/playground/public/autoencoder/model.js (createModel `latent`), packages/playground/public/autoencoder/main.js (renderLatentTexts, drawLatentLine, drawLatentScene, bindScene), packages/playground/public/autoencoder/scene.js, packages/playground/public/autoencoder/plane.js (createLine)
