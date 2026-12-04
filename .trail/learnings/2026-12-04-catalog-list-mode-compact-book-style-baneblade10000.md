---
title: "Catalog list mode: compact book-style TOC, single left column, inline links"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-f41e6e50
scope: repo
status: active
replaces: l-aee5c4a8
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
- Catalog list mode is a book-style table of contents, compact and hugging the left: one narrow column (max-width 40rem, no centering), numbered sections (accent-colored number, bold title, no rule under it), indented numbered subtopics, viz links inline right after the subtopic title separated by middots (accent-colored text links, no pills).
- Subtopics without visualizations stay visible but dimmed (planned branches), like ghost nodes in the graph view. Search still reuses searchCatalog with stable tree-order numbering and the separate «other matches» group (i18n catalogOtherMatches).

## Tried and ruled out
- Full-width dotted leaders to right-aligned links: lines stretched ~1900px, double links stacked vertically at the far right — called «ужасно».
- Multi-column grid (CSS columns) of subtopics with pill links: not what «как оглавление в книге» means; person wanted a plain single column, «компактное, все слева».

## Watch out
- Feedback was three iterations in a row (leaders → columns → compact left); for catalog layout changes show a headless PNG first and keep the answer to a picture plus one line.

In the code: packages/playground/src/pages/CatalogPage.tsx, packages/playground/src/network-playground.css
