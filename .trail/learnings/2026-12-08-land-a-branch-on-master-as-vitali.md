---
title: "Land a branch on master as two separate transitions, and return the shared tree to master after committing on a branch"
author: Vitali
date: 2026-12-08
branch: autoencoder-probe-click
cost: { minutes: 10 }
id: l-3ba8953e
scope: repo
status: active
src: agent
touches:
  - packages/playground/src/catalog/tree.ts
  - packages/playground/src/visualizations/index.ts
---

## Decided
- On 2026-12-08 at 19:49 the branch `playground-pages-2026-12-08` was landed as `git switch master && git merge --ff-only …` in one second. The checkout rewrote 26 served files to the old state and the merge wrote them back; after that the dev server on :5173 answered `catalog/tree.ts`, `visualizations/index.ts` and `i18n.ts` with the old content, and the hierarchy page was missing from the catalog (diagnosis and repair in the note «After a branch switch and a fast-forward merge the dev server keeps the transforms…»).
- From now on the two steps are two real transitions, never back to back. After committing on a branch: `git switch master` at once. Later, from master: `git merge --ff-only <branch>`. Or move the ref without a checkout, `git fetch . <branch>:master`, then `git switch master`: the working tree does not change at all.
- Several agent sessions work in this one tree at the same time, with one dev server. Their uncommitted files are in `git status`; a branch switch changes the branch under them. Stage files by name, and before a merge read `git status` for other sessions' changes in the files the merge touches.

## Watch out
- The dev server serves the working tree, not master. A fix left on a side branch is not in the pages until it is merged.
- Before judging a page in the browser, look at `git branch --show-current`.
