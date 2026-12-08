---
title: "Catalog graph: balanced columns top-to-bottom, containers re-flowed after measurement"
author: vitali
date: 2026-12-08
branch: master
scope: repo
status: active
src: agent
touches:
  - packages/playground/src/catalog/layout.ts
  - packages/playground/src/catalog/CatalogTopicGraph.tsx
---

## Decided
- The «TransformerFlow» name is gone: the page is «Transformer — конструктор», route `/viz/transformer-constructor`, folder `public/tflow` renamed to `public/transformer`, globals `TEngine`/`TEnginePalette`, drag MIME `application/x-transformer`, i18n keys `*transformerConstructor*`. The old `tflow/app.js` (now `transformer/app.js`) is referenced by no HTML — it was already orphaned before the rename.
- Overfit «at once» on the val curve was real: the built-in corpora were tiny (64 sentences) and parseDataset capped any dataset at 64 lines / 384 samples / 150 words. Caps are now 4000 lines / 16000 samples / 8000 words / 400k chars, and DEFAULT_TEXT plus the `en` dataset hold hand-written corpora (~2643 ru / ~1206 en sentences, vocab 6236 / 2416) assembled from four parallel authoring chunks plus earlier drafts.
- Full-batch `Model.train` on such data ran ~4 s/step in node, so train() now draws a random minibatch (default 256, `batch` option) per step; `evaluate()` probes a fixed prefix of at most 1200 samples so recorded curves stay comparable across steps. Reported `loss` fields are means over that probe.
## Watch out
- With vocab in the thousands the CE baseline is ln(V)≈8.7; a val loss flat near ln(V) is not a bug — accuracy ~3–5% on ru is expected at D=8.
- Node treats `public/transformer/engine.js` as ESM (repo package.json `type: module`), so smoke-testing it needs a copy in a plain-CJS folder.
- The working tree has a foreign debug `console.log("DBG changes"...)` in `CatalogTopicGraph.tsx` that breaks `tsc --noEmit`; not touched.
