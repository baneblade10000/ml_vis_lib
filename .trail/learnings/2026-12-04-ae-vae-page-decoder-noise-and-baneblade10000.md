---
title: "AE/VAE page: decoder noise and beta weight the loss, contour levels come from Monte Carlo, the outer contour is the data region"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-5a89bf98
scope: repo
status: active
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
- The page's loss is ½‖x − x̂‖²/σₓ² + β·KL(q(z|x) ‖ N(0, I)) with two knobs, «шум декодера σₓ» (default 0.3) and β (default 1). A β-only knob over a unit-variance reconstruction makes β = 1 blurry on planar data (MSE 0.3–0.8 against 0.02–0.06 at σₓ = 0.3): it claims the data noise is 1 while the shapes' noise is 0.13–0.2.
- Density contour levels (50 / 90 / 99 % of the mass) are quantiles of the density at 20 000 Monte Carlo samples, not a cumulative sum over the drawing grid. The grid sum put 98.8 % of true samples inside its «95 %» level (about 4 points of mass off); the Monte Carlo level gives 94–96 %.
- «Область данных» in the headline «доля сэмплов априора в области данных» is the outer (99 %) contour — the one drawn — so the number can be checked by eye. On it the AE scores 40–69 % and the VAE 79–97 % over the four shapes and several seeds.
- «Кластеры» (five anisotropic Gaussians) is the default shape. On thin manifolds (ring, spiral, moons) a continuous decoder has to fill the holes, so even a trained VAE lands only 74–97 % of prior samples inside the data region, and the first picture would teach the wrong lesson.
- The model (mixtures, networks, Adam) sits in a DOM-free module so node can check it before anything is drawn: finite differences against the analytic gradients (relative error ~1e-7) and a convergence sweep per shape.

## Tried and ruled out
- β alone as the KL weight: blurry at the textbook value of 1, see above.
- Grid cumulative sums for contour levels: 4 points of mass off at 128² cells.
- A 95 % criterion that is not drawn: same gap between the models, but invisible to the viewer.
- Fixed-size canvases as on the older sibling pages: square canvases sized by CSS (aspect-ratio 1) with a DPR-aware backing store stay readable on hi-dpi screens.

## Watch out
- Both models start training on load and after any reset (shape, sample, architecture). Each gets a 10 ms budget per frame, so the first seconds run at about 30 fps with both tabs training; a hidden tab keeps training.
- The selected point is shared by the AE and VAE tabs (the same data point in both); a click on empty space clears it.
- `pnpm lint:eslint` is the only gate for a public script's browser globals; the page must also keep zero colors of its own (audit: strip comments, then hex/rgba/white/black and unknown `var(--…)`).

In the code: packages/playground/public/autoencoder/model.js (trainStep and evaluate take `w = 1/σₓ²` and `beta`; massLevels(mix, masses, { samples: 20000 })), packages/playground/public/autoencoder/main.js (reconWeight, HIT_SAMPLES, state.levelData, TRAIN_BUDGET_MS), packages/playground/public/autoencoder/plane.js (drawHeat, drawContours)
