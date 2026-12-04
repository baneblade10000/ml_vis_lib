---
title: "Core exports changed: rebuild core/dist before trusting the react typecheck"
author: Baneblade10000
date: 2026-12-04
branch: master
cost: { minutes: 5 }
id: l-614428bc
scope: repo
status: active
src: agent
touches:
  - "packages/core/package.json#scripts"
  - "packages/playground/vite.config.ts#alias"
---

## Decided
The react package typechecks against the built `packages/core/dist`, not against source: `@ml-vis/core/*` resolves through the workspace symlink and the package exports, and dist is git-ignored. So the moment core gains an export (a new dataset id and generator), `tsc --noEmit` in packages/react reports "Type ... is not assignable" / "does not exist in type Record<...>" on correct code. The fix is to rebuild core first (`pnpm --filter @ml-vis/core build`), then the react errors disappear on their own.

## Tried and ruled out
Fixing the react files with casts or `@ts-expect-error`: the errors are phantom, the sources already agree with each other.

## Watch out
- The playground dev server aliases `@ml-vis/core/*` to source, so the browser shows a new core export immediately. "It works in the browser but tsc fails" is the signature of a stale dist, not of a real type error.
- The rebuild wipes dist and builds whatever is in the working tree, uncommitted edits included; the preview servers (vite preview on 4173/4174) serve packages/playground/dist, a different folder, and are untouched.

In the code: packages/core/package.json (`"build": "rm -rf dist && tsup"`, `"lint": "tsc --noEmit"`); packages/playground/vite.config.ts (`resolve.alias`, `coreSrc`); packages/react/node_modules/@ml-vis/core -> ../../../core; .gitignore line `dist/`.
