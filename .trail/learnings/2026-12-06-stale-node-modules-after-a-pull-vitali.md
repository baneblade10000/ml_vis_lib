---
title: "Stale node_modules after a pull: blank playground, install before pnpm dev"
author: Vitali
date: 2026-12-06
branch: master
cost: { minutes: 5 }
id: l-d3aa01f2
scope: repo
status: active
src: agent
touches:
  - packages/playground/package.json
  - packages/playground/src/catalog/CatalogTopicGraph.tsx
---

## Decided
Run `pnpm install --frozen-lockfile` before starting the playground. It is idempotent, took under a second with every package already in the store, and it is the only thing that links a dependency that an earlier pull added to a package's `package.json`. The dev server aliases `@ml-vis/core` and `@ml-vis/react` to source, so `pnpm dev` needs no dist rebuild, but `node_modules` has to match the lockfile.

## Tried and ruled out
- Judging by the pull's file list. "This pull didn't touch package.json or the lockfile" says nothing about `node_modules`: the local install can be older than an earlier pull.
- Reading the overlay's "Does the file exist?" as a wrong import path or a wrong xyflow version. It was neither: `@xyflow/react@12.11.1` sat in the store with `dist/style.css`, only not linked into `packages/playground/node_modules`, where it had been present solely as react's dependency.
- Checking `curl` of the entry modules. Vite analyses imports per module, so `/src/main.tsx` and `/src/pages/CatalogPage.tsx` returned 200 while `CatalogTopicGraph.tsx` failed. Only a real page load shows it.

## Watch out
- Signature: the dev server starts, `GET /` is 200, the page is blank and the Vite overlay says `Failed to resolve import "@xyflow/react/dist/style.css" from "src/catalog/CatalogTopicGraph.tsx". Does the file exist?`
- Quick check: `ls packages/playground/node_modules/@xyflow` is empty when stale; compare `node_modules/.modules.yaml` mtime with `git log -1 --format=%ci pnpm-lock.yaml`.
- The running dev server picked up the newly linked package without a restart; a reload was enough.

In the code: packages/playground/package.json (`dependencies`), packages/playground/src/catalog/CatalogTopicGraph.tsx (the `@xyflow/react/dist/style.css` import), packages/playground/vite.config.ts (`resolve.alias`), README.md ("Quick start (local)").
