---
title: "AE/VAE page: decoder noise and beta weight the loss, contour levels come from Monte Carlo, the outer contour is the data region"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-8cf1acd9
scope: repo
status: active
replaces: l-5a89bf98
src: agent
touches:
  - eslint.config.mjs
  - packages/core/src/playground/network/dataset.ts
  - packages/core/src/playground/network/engine.test.ts
  - packages/core/src/playground/network/index.ts
  - packages/playground/src/catalog/tree.ts
  - packages/playground/src/i18n.ts
  - packages/playground/src/visualizations/index.ts
  - packages/react/src/playground/network/NetworkGraphPane.tsx
  - packages/react/src/playground/network/messages.ts
---

## Decided
- Loss = ½‖x − x̂‖²/σₓ² + β·KL(q(z|x) ‖ N(0, I)) with two knobs, σₓ (default 0.3) and β (default 1). With β alone over a unit-variance reconstruction, β = 1 is blurry on planar data (MSE 0.3–0.8 against 0.02–0.06 at σₓ = 0.3): it claims a data noise of 1 where the shapes have 0.13–0.2.
- Contour levels (50 / 90 / 99 % of the mass) are density quantiles of 20 000 Monte Carlo samples. A cumulative sum over the drawing grid was 4 points of mass off: 98.8 % of true samples fell inside its «95 %» level.
- «Область данных» is the outer 99 % contour, the one drawn, so the headline «сэмплы априора в области данных» can be checked by eye: AE 40–69 %, VAE 79–97 % over the four shapes.
- Default shape «Кластеры»: on thin manifolds (ring, spiral, moons) a continuous decoder must fill the holes, and even a trained VAE keeps only 74–97 % of prior samples inside the data.
- The model is a DOM-free module: node checks the gradients by finite differences (relative error ~1e-7) and the convergence per shape before anything is drawn.

## Tried and ruled out
- β alone as the KL weight; grid cumulative sums for contour levels; a 95 % criterion that is not drawn; fixed-size canvases as on the older sibling pages (CSS-sized square ones with a DPR-aware backing store stay sharp on hi-dpi).

## Watch out
- Both models start training on load and after every reset, 10 ms per frame each; a hidden tab keeps training. The selected point is shared by the AE and VAE tabs; a click on empty space clears it.

In the code: packages/playground/public/autoencoder/model.js (trainStep and evaluate take `w = 1/σₓ²` and `beta`; massLevels), packages/playground/public/autoencoder/main.js (reconWeight, HIT_SAMPLES, state.levelData, TRAIN_BUDGET_MS), packages/playground/public/autoencoder/plane.js
