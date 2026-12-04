---
title: "A public page script's browser globals come from one hand-kept ESLint list: a new one breaks lint while types and build still pass"
author: Baneblade10000
date: 2026-12-04
branch: master
id: l-65351929
scope: repo
status: active
src: agent
touches:
  - eslint.config.mjs
  - packages/playground/public/constructor/dashboard.js
---

## Decided
- A static page script under public/ may use only the browser globals named in the ESLint config's list for public scripts. When a page starts using a new one, the global is added there as readonly, in alphabetical order — not a `/* global */` comment or an eslint-disable inside the page. One list answers "which browser API may a public script use" for every page. On 2026-12-04 the constructor dashboard brought localStorage, Event and MutationObserver.

## Tried and ruled out
- Declaring the globals inside the page: each page would keep its own list, and the next page would copy the comment instead of extending the shared one.
- Taking `pnpm lint` and `vite build` as the gate before a merge: neither runs ESLint. The dashboard branch passed both and still failed `pnpm lint:eslint` with five no-undef errors; it surfaced only when the branch was merged into master.

## Watch out
- tsc passed on the same tree — the error shows up in `pnpm lint:eslint` alone. Run it before pushing a branch with a new public page, and again after merging anyone else's.

In the code: eslint.config.mjs (the block with files: packages/playground/public/**/*.js, languageOptions.globals), packages/playground/public/constructor/dashboard.js
