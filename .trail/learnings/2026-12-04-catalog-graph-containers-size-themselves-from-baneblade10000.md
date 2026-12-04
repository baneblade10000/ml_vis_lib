---
title: "Catalog graph: containers size themselves from measured rows, declared heights are only estimates"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-1cb4a2d8
scope: repo
status: active
replaces: l-3453ea67
src: agent
touches:
  - packages/playground/src/catalog/CatalogFlowNodes.tsx
  - packages/playground/src/catalog/CatalogTopicGraph.tsx
  - packages/playground/src/catalog/layout.ts
  - packages/playground/src/catalog/tree.ts
  - packages/playground/src/i18n.ts
  - packages/playground/src/network-playground.css
  - packages/playground/src/pages/CatalogPage.tsx
  - packages/playground/src/visualizations/index.ts
---

## Decided
- Section containers hold their subtopics and viz cards as React Flow children (`parentId` + `extent: "parent"`, children not draggable — canonical stacking would fight manual drags). Child nodes declare only width; React Flow measures the real heights and a restack pass (`stackChildren` in CatalogTopicGraph.tsx) re-stacks rows and grows container heights on every `dimensions` change. Card heights vary with wrapped description text, so fixed numbers can never fit.
- Layout constants in `catalog/layout.ts` (header 46, 18px pad, gaps 12/8, subtopic 300px, card 268px) are first-paint estimates and the horizontal truth; vertical positions are always corrected from measurement. `boundsRef` carries post-measurement bounds to the fit pass (scheduled timers read it fresh).

## Tried and ruled out
- Computing container height from declared constants (CARD_HEIGHT 88): cards with long Russian descriptions render 120-140px, content poked out and overlapped the next row — the bug of 2026-12-04.
- Clamping card text to keep 88px: descriptions get cut mid-sentence.
- Allowing child drag: the restack snaps children back to canonical order.

## Watch out
- Child node width must still agree between layout.ts and network-playground.css (300/268) — width is not measured.
- The restack keeps sorting children by current y, so any manual reordering hack would be folded into the "canonical" order silently.
- tree.ts gains vizIds between sessions (wnn-playground, lottery-playground appeared mid-session); the layout renders whatever the tree says.

In the code: packages/playground/src/catalog/layout.ts (CONTAINER_STACK), packages/playground/src/catalog/CatalogTopicGraph.tsx (stackChildren, handleNodesChange), packages/playground/src/catalog/CatalogFlowNodes.tsx
