---
title: "Catalog graph: no root — section containers hold their subtopics"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-3453ea67
scope: repo
status: active
replaces: l-c5bd8f82
src: agent
touches:
  - packages/playground/src/catalog/CatalogFlowNodes.tsx
  - packages/playground/src/catalog/CatalogTopicGraph.tsx
  - packages/playground/src/catalog/layout.ts
  - packages/playground/src/network-playground.css
---

## Decided
- The graph catalog draws no root node. Each big theme (section) is a container block with a header band (46px, accent-soft background, subtree viz count); its subtopics and their visualization cards are React Flow child nodes (`parentId` + `extent: "parent"`) positioned inside by pure layout math — dragging a container carries its content.
- Containers flow left → right in rows of four (masonry by rows, 80px gaps); the canvas fits the whole grid on load. Collapse/expand of sections is gone: every container shows everything. Clicks only navigate on viz cards; search dims everything outside the lit branch, the section header counts as lit when any child matches.

## Tried and ruled out
- The old left→right tidy tree (root → sections → subtopics → cards in columns): the person asked to remove the root and group themes into blocks.
- The earlier map with the root in the middle and eight tiles around it (replaced learning l-c5bd8f82): superseded by the container grid.
- Edges for containment or subtopic→card links: containment replaces section edges; a card sits directly under its subtopic, an edge would only add noise.

## Watch out
- Box geometry is duplicated between `catalog/layout.ts` constants (header 46, pad 18, subtopic 300×46, card 268×88) and `network-playground.css`; they must agree or children poke out of containers.
- Child node positions are container-relative; `computeBounds` in `CatalogTopicGraph.tsx` adds the container origin manually — React Flow nodes keep relative positions.
- `tree.ts` can gain vizIds between sessions (wnn-playground appeared mid-session); the layout renders whatever the tree says, so card counts per subtopic are data-driven.
- Container heights assume tree depth of exactly 2 (section → subtopic); a deeper tree needs the walk to recurse.

In the code: packages/playground/src/catalog/layout.ts, packages/playground/src/catalog/CatalogTopicGraph.tsx, packages/playground/src/catalog/CatalogFlowNodes.tsx, packages/playground/src/network-playground.css
