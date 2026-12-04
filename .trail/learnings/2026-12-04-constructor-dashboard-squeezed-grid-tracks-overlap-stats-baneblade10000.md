---
title: "Constructor dashboard: a constrained grid container silently compresses auto tracks when the item has min-height:0, causing overlapping rows"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-1a2b3c4d
scope: repo
status: active
src: agent
touches:
  - packages/playground/public/constructor/constructor.css
  - packages/playground/public/constructor/dashboard.js
  - packages/playground/public/constructor/app.js
  - packages/playground/public/tflow/engine.js
---

## Decided
- The merged «Обучение» card's menu (`.dash-training-menu`, `display:grid` + `overflow:auto` + a definite height from `max-height`/flex) did not scroll when its content was taller: the track holding `.stats` shrank to the leftover space and the stats' second row painted over the optimizer row, so buttons looked «cut off». Root cause: `.stats{min-height:0}` from the base stylesheet let the auto track's minimum collapse to 0 under a size-constrained grid container. Fixed by `.dash-training-menu .stats{min-height:auto}` — the track now sizes to content and the menu scrolls (with a thin visible scrollbar) instead of overlapping.
- The dashboard has three compaction levels driven from `applyGeo()`: `dash-tight` (block < 380px high/wide: chart pinned to 84px) and `dash-cramped` (block < 340px high: chart pinned to 56px, menu forced to 2 columns). Class-based overrides beat the `@container (max-width:520px)` single-column rule by specificity, which is deliberate.
- Auto-layout minimums live in `MIN_PX` (dashboard.js). Row/column placement clamps to them only when the surface actually fits all minimums; otherwise it degrades to pure weight-proportional (no clamping), so tiny viewports still lay out instead of collapsing a column to 0 width. The earlier bug: `clamp(rightW, min, max)` with `max < min` returned `max` (0), squeezing the right column invisible.
- The block palette lives in the toolbar as a dropdown: «Блоки 3/4 ▾» (`.dash-blocks` / `.dash-blocks-button` / `.dash-blocks-panel`). Items are still draggable onto the surface; the panel stays open during a drag via a `blocksDragging` flag that the outside-pointerdown handler respects, and closes on outside click or Escape. There is no bottom dock row anymore.

## Tried and ruled out
- Raising `MIN_PX.training.h` to fit the whole menu: on small viewports the surface cannot hold top+bottom minimums, so the layout would degrade anyway; compaction classes handle it instead.
- Trusting `scrollHeight > clientHeight` audits alone: the overlap happened without any scroll overflow because tracks, not content, were compressed.

## Watch out
- `#view-training.dash-enabled{display:flex}` broke tab switching: the id-specificity rule beat `.view{display:none}` so the training view stayed rendered over other tabs. Scope such rules with `.active` (`.view.active#view-training.dash-enabled`).
- Global `*::-webkit-scrollbar{display:none}` hides every scrollbar; any scrollable panel needs an explicit `::-webkit-scrollbar{display:block}` override or cut-off content looks frozen.
- Canvas text inherits the previous frame's `fillStyle`; set the colour inside each label loop (the attention-matrix row labels were drawn with a stale light cell colour).

In the code: packages/playground/public/constructor/dashboard.js, packages/playground/public/constructor/constructor.css
