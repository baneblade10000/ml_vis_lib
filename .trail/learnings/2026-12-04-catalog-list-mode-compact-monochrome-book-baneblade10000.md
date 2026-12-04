---
title: "Catalog list mode: compact monochrome book-style TOC, single left column, inline links"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-badaa76b
scope: repo
status: active
replaces: l-f41e6e50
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
- Catalog list mode is a book-style table of contents, compact and hugging the left: one narrow column (max-width 40rem, no centering), bold section titles with NO rule under them, indented numbered subtopics (gray numbers), viz links inline right after the subtopic title separated by middots.
- Monochrome: NO per-section accent colors in list mode — numbers are var(--nn-text-secondary), all links one var(--nn-accent). The per-section --topic-accent style prop was removed from the outline sections entirely.
- Subtopics without visualizations stay visible but dimmed (planned branches), like ghost nodes in the graph view. Search still reuses searchCatalog with stable tree-order numbering and the separate «other matches» group (i18n catalogOtherMatches).

## Tried and ruled out
- Full-width dotted leaders to right-aligned links: lines stretched ~1900px, double links stacked vertically at the far right — called «ужасно».
- Multi-column grid (CSS columns) of subtopics with pill links: not what «как оглавление в книге» means; person wanted a plain single column, «компактное, все слева».
- Per-section accent coloring (colored numbers/links): «убери разные цвета» — list is monochrome now; accents stay only in graph mode.

## Watch out
- Feedback was four rapid iterations (leaders → columns → compact left → monochrome); for catalog layout changes show a headless PNG first, keep the answer to a picture plus one line, and expect terse corrections.

In the code: packages/playground/src/pages/CatalogPage.tsx, packages/playground/src/network-playground.css
