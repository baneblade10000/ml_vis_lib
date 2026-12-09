---
title: "Catalog graph: freeform board of hand-placed chapter clusters instead of column grid"
author: Baneblade10000
date: 2026-12-09
branch: master
id: l-d262d369
scope: repo
status: active
replaces: l-85ef0e
src: agent
touches:
  - packages/playground/src/catalog/layout.ts
---

## Decided
The catalog graph view drops the balanced 5-column layout: section containers are placed at hand-tuned spots (SECTION_SPOTS in layout.ts) forming an organic board like the reference board the user provided — dl-architectures top-centre, generative upper-right, dl-intro centre-left, supervised far-left, optimization far-right with math stacked under it (the only shared x, so restackColumns still re-flows that pair), rl lower-centre, evaluation lower-left, theory bottom. Edge anchors are picked by the dominant axis of the container offset (|dx| >= |dy| -> right/left, else bottom/top).

## Ruled out
Keeping the linear-partition column layout: the user explicitly showed a scattered Whimsical-style board as the target.

## Watch out
Measured container heights still grow after the first render; only containers sharing the exact same x are re-flowed, so overlaps between differently-placed clusters are possible if content grows a lot — keep generous whitespace in SECTION_SPOTS.
