---
title: "Header status plate: the search track yields to 140px so the row fits at 768px"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-e06983cc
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
  - packages/playground/src/network-playground.css
  - packages/playground/src/pages/CatalogPage.tsx
  - packages/playground/src/visualizations/index.ts
  - packages/react/src/playground/network/NetworkGraphPane.tsx
---

## Decided
- The site status plate («Сайт в разработке» / «Under development») is the last control of the catalog header row, after the locale switcher: 2rem tall like its neighbours, pill-shaped, crimson text on the crimson soft tint inside a crimson frame — all from the tokens. Asked for on 2026-12-04 as «плашка на хедер … красная, в рамке».
- To make room, the search track's minimum went from 160px to 140px. Wide screens don't change: the track is at its 340px maximum there. Only English between 768px and about 800px is affected, where the search now yields to 150px instead of the row running into the right padding.
- The English label is the short «Under development». With «Site under development» the row ran 35px past the content box at 768px; with the short label and the old 160px minimum it still ran 9.5px past.

## Tried and ruled out
- Keeping the 160px minimum: the row overflowed by 9.5px in English at 768px.
- A second row for the plate on narrow screens, or flex-wrap on the header: a second row costs 48px of header height, and the graph canvas is `100dvh - 190px`, tuned to one row, so its bottom edge would go below the fold.

## Watch out
- English is the binding case at 768px: its locale switcher is 189px against 159px in Russian. And in a 900px-high window the list has a vertical scrollbar (15px) that narrows the content box — measure with it present, comparing each control's right edge with the header's own.
- The search track takes the free width down to its minimum; below that the grid overflows into the right padding without a scrollbar, so an overflowing header looks fine until the 2rem padding is used up.

In the code: packages/playground/src/network-playground.css (.catalog-intro-head, .catalog-wip-badge), packages/playground/src/pages/CatalogPage.tsx, packages/playground/src/i18n.ts (siteUnderDevelopment)
