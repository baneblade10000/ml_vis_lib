---
title: "Catalog list mode: hierarchical table of contents instead of card grid"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-aee5c4a8
scope: repo
status: active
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
- The catalog's list mode renders the knowledge tree as a book-style table of contents: numbered sections (accent color from the tree), indented numbered subtopics, dotted leaders to right-aligned viz links. Replaces the flat card grid that ignored the hierarchy. Graph mode untouched.
- Subtopics without visualizations stay visible but dimmed (planned branches), like ghost nodes in the graph view.
- Search reuses searchCatalog: only lit sections/subtopics/viz links render; numbering stays stable (taken from tree order, not filtered order). Viz matched but unreferenced by the tree get a separate group (new i18n key catalogOtherMatches).

## Tried and ruled out
- Keeping the card grid: the person called it wrong — wanted an outline resembling an оглавление, not cards.
- Dotted leader in var(--nn-border) (#e2e8f0): invisible over the page gradient; use color-mix(text-secondary 45%, transparent).

## Watch out
- The per-section tint in screenshots is the app-wide --nn-bg-gradient showing through transparent sections, not a section background.
- Playwright fill("") does not commit on the React-controlled catalog search input in the IAB; clear via keyboard (Ctrl+A/Backspace or Escape) when verifying search.

In the code: packages/playground/src/pages/CatalogPage.tsx, packages/playground/src/network-playground.css, packages/playground/src/i18n.ts
