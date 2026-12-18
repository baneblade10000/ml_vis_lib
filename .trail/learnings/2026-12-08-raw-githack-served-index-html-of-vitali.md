---
title: "raw.githack served index.html of two older deploys for half an hour after the 19:50 deploy"
author: Vitali
date: 2026-12-08
branch: master
cost: { minutes: 10 }
id: l-d4352fee
scope: repo
status: active
src: agent
touches:
  - ".github/workflows/pages.yml"
---

## Decided
- On 2026-12-08 the 19:50 deploy (gh-pages 81c9bec, with the hierarchy page) was complete on raw.githubusercontent.com at once: `index.html` pointed to `assets/index-BDojYgrC.js`, which holds `hierarchy-playground`. Through raw.githack.com at 20:18–20:21 `index.html` still came from the 14:00 deploy (1301145) and once from the Dec 7 deploy (39baa51); both bundles were already gone from the origin (404). At 20:27 every try answered the new `index.html`, and the new bundle came with 200.

## Watch out
- The lag outlasted the ~20 minutes of the earlier note: 28–33 minutes, and a node may serve an `index.html` older than the previous deploy. Read the bundle name in the `index.html` a node answers to tell which deploy it has.
- A 404 from githack is an HTML page. Read the status line before grepping the body for a page id: a wrong URL once read as «the bundle lacks the page».
- The entry bundle is about 0.95 MB and holds the catalog, so grepping it for the visualization id is enough; the site need not be loaded.
