---
title: All public pages draw color only from tokens.css; class palette tokenized
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-17e984cf
scope: repo
status: active
replaces: l-718a62c7
src: agent
touches:
  - packages/playground/public/ensemble.html
  - packages/playground/public/ensemble/main.js
  - packages/playground/public/ensemble/style.css
  - packages/playground/public/tokens.css
  - packages/playground/public/wnn.html
  - packages/playground/public/wnn/main.js
  - packages/playground/public/wnn/palette.js
  - packages/playground/public/wnn/scene3d.js
  - packages/playground/public/wnn/style.css
  - packages/playground/public/lottery.html
---

## Decided
- Every self-contained page in public/ draws color only from public/tokens.css: ensemble and wnn dropped their own `--nn-*`/`--scale-*` copies and now link the file (an iframe inherits no custom properties, so each page loads it itself). The copies had already drifted: wnn's lagged tokens.css by a dozen tokens (no value drift on migration day, so nothing shifted visually).
- The class dot palette is tokenized too: `--nn-class-1…10` in tokens.css; the per-page CLASS_COLORS hex arrays in palette.js are gone, canvas reads tokens through `token()`.
- Repeated alpha colors got shared tokens (`--nn-crimson-faint` 0.06, `--nn-crimson-strong` 0.3, `--nn-scrim-strong` 0.55 — the same literals lived on two pages); a one-off white alpha is `color-mix(in srgb, var(--nn-surface) 15%, transparent)`.
- What stays on a page by design: its own semantic accents with no shared counterpart (`--wnn-section`, `--ens-boost*`, `--ens-selected*`) — the tflow canon allows page-own tints; `--wnn-target` became `var(--nn-text)`, `--ens-ok/-deep` were deleted in favor of `--nn-green/-hover`.

## Tried and ruled out
- Keeping a per-page copy of the `--nn-*` block "so the page is standalone": it drifts silently, which is exactly what the pre-migration audit caught.

## Watch out
- `public/tflow/app.js` is an orphan with its own colors; the token test's file list excludes it, the live script is `constructor/app.js`.
- The audit tool: strip comments, then regex `#hex | rgba(…)| white|black` over every public file plus "defines `--nn-*`/`--scale-*` outside tokens.css" — the tflow test only pins tflow files and the `--scale-*` trio.

In the code: packages/playground/public/tokens.css, packages/playground/public/ensemble.html, packages/playground/public/ensemble/style.css, packages/playground/public/ensemble/main.js, packages/playground/public/wnn.html, packages/playground/public/wnn/style.css, packages/playground/public/wnn/palette.js, packages/playground/public/wnn/main.js, packages/playground/public/wnn/scene3d.js, packages/playground/public/lottery.html, packages/playground/public/lottery/
