---
title: "After a branch switch and a fast-forward merge the dev server keeps the transforms of the checkout state: a page is missing from the catalog until the files ar…"
author: Vitali
date: 2026-12-08
branch: master
cost: { minutes: 25 }
id: l-ae875372
scope: repo
status: active
src: agent
touches:
  - packages/playground/src/catalog/tree.ts
  - packages/playground/src/visualizations/index.ts
  - packages/playground/vite.config.ts
---

## Decided
- On 2026-12-08 Vitali wrote «не вижу в каталоге страницу с иерархической классификацией». The page was in the tree (`catalog/tree.ts`, `classical-svm` lists `hierarchy-playground` since d5d5e51), but the dev server on :5173 (started at 08:45, Vite 6.4.3) answered `GET /src/catalog/tree.ts` with the previous version of the file. `src/visualizations/index.ts` and `src/i18n.ts` were stale the same way. `src/pages/VizPage.tsx` was current only because it is a lazy route and no tab had asked for it since.
- The reflog shows the cause. At 19:49:44 `checkout: moving from playground-pages-2026-12-08 to master` and then `merge …: Fast-forward`, both in one second. The checkout rewrote 26 served files to the old state, the merge wrote the new one back. The open catalog tab reloaded in between, so the server transformed the old state, and the second write was never applied. Vite keeps a client module's transform in `module.transformResult` until a watcher event invalidates the module. The watcher was alive (two inotify instances, 255 watches, limits not reached) and `touch` repaired each module at once. Why the events of the second write were not applied is not established.
- Repair that was used: `find packages/playground/src packages/playground/index.html packages/core/src packages/react/src -type f -newermt "<dev server start>" -print0 | xargs -0 touch`. Only mtimes change, `git status` stays the same, open tabs reload by themselves.

## Tried and ruled out
- A filter in the catalog code (a cap on cards, a difference between the list and the graph): there is none, both modes render every `vizIds` entry. The stale tree reached both.

## Watch out
- When a page is missing from the catalog right after a merge, compare before editing: `grep <id> packages/playground/src/catalog/tree.ts` against `curl -s localhost:5173/src/catalog/tree.ts | grep <id>`. Present on disk and absent through the server is the cache, not the code.
- `.viz-page-title` in the catalog header shows only after the page posts `ml-vis:header`, and only `constructor/app.js` does. For the other embedded pages the tabs (`.viz-tab`) and the canvases inside the frame are the sign that the page loaded.
