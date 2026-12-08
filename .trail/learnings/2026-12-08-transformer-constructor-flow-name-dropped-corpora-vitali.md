---
title: "Transformer constructor: Flow name dropped, corpora hand-written, training made minibatch"
author: vitali
date: 2026-12-08
branch: master
id: l-restored-2026-12-08-transformer-constructor
scope: repo
status: active
reconstructed: true
src: agent
touches:
  - packages/playground/public/transformer/
  - packages/playground/src/visualizations/index.ts
  - packages/playground/src/i18n.ts
---

<!-- RECONSTRUCTED on 2026-12-08: the original note (uncommitted) was overwritten by another session's mistake. This text is rebuilt from that session's final report, not from the original. -->

## Decided
- The page is «Transformer — конструктор», not TransformerFlow: route `/viz/transformer-constructor`, folder `public/tflow` → `public/transformer`, globals `TEngine`, i18n keys, drag-and-drop MIME type and the localStorage key all renamed together. The word «Flow» is not wanted in the page name.
- Training corpora are written by hand, not generated from templates: Russian in three themed parts (home / nature / people and city) plus English, deduplicated and filtered. 2643 Russian lines (6236 words, ~10k continuation examples) and 1206 English lines (2416 words).
- `train()` takes a random minibatch (256 by default); `evaluate()` scores a fixed subsample of up to 1200 examples so curves stay comparable between steps. Parser limits raised to 4000 lines / 16000 examples / 8000 words.

## Tried and ruled out
- Synthetic grammar-generated sentences: «не делай синтетику, сам напиши предложения».
- Full-batch training on a large corpus: ~4 s per step, page unusable.
- Growing the vocabulary of the other transformer playground (`crates/transformer`): that was the wrong page — the complaint was about the constructor, whose built-in datasets had only 64 sentences.

## Watch out
- Two transformer playgrounds exist: `/viz/transformer` (WASM crate) and `/viz/transformer-constructor` (page in `public/transformer/` + `public/constructor/`, arithmetic in `crates/transformer_blocks`). Check which one is meant before touching either.
- A long hand-written file written in one go degraded at the end (truncated lines, junk, one-word chains); write it in parts and filter before use.
- `packages/playground/public/transformer/app.js` is not included by anything — it was orphaned before the rename.
- A subagent writing a long corpus stalled for 20 minutes; its 551 lines were kept and the rest was re-run.

In the code: packages/playground/public/transformer/
