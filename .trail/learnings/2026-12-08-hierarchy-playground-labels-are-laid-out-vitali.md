---
title: "Hierarchy playground: labels are laid out by pure functions checked from node, and overlaps are judged only on zoomed screenshots"
author: Vitali
date: 2026-12-08
branch: master
id: l-e15b50ef
scope: repo
status: active
src: agent
---

## Decided
- Sphere: `labelCandidates` and `layoutSphereLabels` in `scene.js`; plane: `hitsPoint`, `freeLabelSpot` in `plane.js` and `drawPlaneLabels` in `main.js`. They are pure in the scene state, so a node harness (labels.mjs) runs the page's own code over many seeds with a Proxy canvas that only answers `measureText`.
- Labels go level by level (`rank`), inside a level by cap size. A label avoids every sample point with a 3 px slack and the canvas edge within `LABEL_SLACK` = 12; a leaf may also stand next to its own points. Class labels are tried at the class centre first, then inward from the limb (the disc centre is free), then beyond the limb.
- Plane: the centroid, vertices, edge midpoints, and for cells over 4000 px² a grid of inner points (`insidePolygon`).

## Tried and ruled out
- Only candidates beyond the limb: the canvas ends for classes at the top and bottom. A leader line to every leaf: more clutter than it saves. All points as obstacles with no slack: no gain in yield, more dropped labels.
- Calling an overlap from a 1440×900 headless screenshot: «Животные» looked crossed by «Хвойные» where a cell edge showed through the hole of «Ж». Zoom the crop ×2–3 first.

## Watch out
- In flat mode leaf caps grow to most of the hemisphere: leaf labels go by their own points, not by the cap edge.
- The dev server serves stale modules of a public page after a change: touch the file, or the screenshot shows the old build.
- The catalog is on HashRouter: the page is at `/#/viz/hierarchy-playground`, the standalone one at `/hierarchy.html`; the catalog embeds it as an iframe and posts `{type: 'ml-vis:tab', id}`. Headless Chrome with a `#/…` URL sometimes writes no screenshot — run it again.
- `console` and `URLSearchParams` are not ESLint globals for public scripts: debug URL parameters and logging must be gone before `pnpm lint:eslint`.
- Root `pnpm lint:eslint` reports about 14k errors from `.venv/lib` and `agilab/.codex`; filter the output down to the page's files before reading it.
