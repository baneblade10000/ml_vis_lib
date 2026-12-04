---
title: No page owns a color; canvas schemes follow the core numeric scale
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-bdd94d14
scope: repo
status: active
replaces: l-17e984cf
src: agent
touches:
  - packages/playground/public/ensemble.html
  - packages/playground/public/ensemble/main.js
  - packages/playground/public/ensemble/plot2d.js
  - packages/playground/public/ensemble/style.css
  - packages/playground/public/lottery.html
  - packages/playground/public/lottery/lottery.js
  - packages/playground/public/lottery/palette.js
  - packages/playground/public/tokens.css
  - packages/playground/public/wnn.html
  - packages/playground/public/wnn/main.js
---

## Decided
- The allowance for page-own semantic accents on public/ pages is canceled by Baneblade10000: no page defines a color. What were `--wnn-section`, `--ens-boost*`, `--ens-selected*` became shared tokens — section accents `--nn-section-classical` / `-classical-deep`, selection yellow `--nn-yellow` / `-nn-yellow-ink` in tokens.css; pages reference them (page css holds at most semantic aliases via var(), zero hex/rgba outside tokens.css).
- Canvas schemes of public pages follow the core numeric scale (packages/core/src/playground/network/colors.ts): signed weights are `weightColor(weightValueNormalized(w))` with tanh magnitude driving width/opacity; the binary decision field is `valueToRgb(p*2−1)` (probabilityToRgba); class points sit on the scale endpoints — `--scale-negative` (indigo, class 0) and `--scale-positive` (cyan, class 1). Graph neurons are neutral surface. lottery/palette.js mirrors these helpers on the --scale-* tokens.
- A demo's own green/red language (positive/negative edges, red/green classes) reads as a foreign scheme in the catalog and was rejected.

## Tried and ruled out
- "Pages may keep accents with a meaning of their own": revoked — everything shared.
- amber for the output neuron (--nn-amber): no house counterpart for node coloring (the app's nodes are neutral), token removed.

## Watch out
- public/tflow/app.js is a dead orphan still full of literal colors; the token test's file list excludes it (live script: constructor/app.js).

In the code: packages/playground/public/tokens.css, packages/playground/public/lottery/palette.js, packages/playground/public/lottery/lottery.js, packages/playground/public/lottery/main.js, packages/playground/public/wnn/style.css, packages/playground/public/ensemble/style.css, packages/playground/public/ensemble/main.js, packages/playground/public/ensemble/plot2d.js
