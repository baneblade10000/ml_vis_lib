---
title: "Transformer playground: plain sentences in place of the shuffled toy grammar"
author: Vitali
date: 2026-12-06
branch: master
cost: { minutes: 40 }
id: l-4fc75b7e
scope: repo
status: active
src: agent
touches:
  - crates/transformer/src/tasks.rs
  - crates/transformer/tests/tasks.rs
  - crates/transformer/src/config.rs
  - packages/react/src/playground/transformer/TokenStrip.tsx
  - packages/react/src/playground/transformer/TransformerPlayground.tsx
  - packages/react/src/playground/transformer/messages.ts
  - packages/core/src/playground/transformer/index.ts
  - packages/playground/src/hooks/useIsMobile.ts
  - packages/playground/src/App.tsx
---

## Decided
- Vitali asked for «нормальные предложения» in the transformer layout. `Clause` in `crates/transformer/src/tasks.rs` now draws plain sentences: a living being (the first `ANIMATE_NOUNS` nouns) acts, a thing is acted upon, and a modifier appears only where it fits — `THING_ADJECTIVES` keeps `быстрый дом` out, `ADVERBS_BY_VERB` keeps `часто любит` out. The two languages differ as they really do: Russian has no articles and moves an adverb of manner around the verb, English is `the [adj] noun [often] verb [the [adj] noun] [adverb] .`
- `the` and `.` are tokens of the vocabulary (40 → 42). The capital letter is the view's: `sentenceLabels` in `TokenStrip.tsx` upper-cases the first word of every strip and of every heatmap, so the engine keeps one lower-case word per meaning.
- Reverse is the words of the same sentences from the last to the first, the full stop left at the end. It used to be a random bag of words.
- `TransformerConfig::default()` takes `alphabet_size` from `tasks::VOCAB`: `tests/gradcheck.rs` and `bin/smoke.rs` build a `Model` on that default directly. The TS mirror in `packages/core/src/playground/transformer/index.ts` is still kept by hand.
- The 18000-step convergence tests pass unchanged: loss is below 0.01 by step 2000 at the default learning rate on both tasks.

## Tried and ruled out
- Capitalised tokens (`Кот` beside `кот`): nine more tokens for what the view does with one `toUpperCase`.
- Reversing every token, the full stop first: it reads as a broken format. The words reversed with the stop kept still reads as a sentence.
- Keeping the old tricks (adjectives after the noun, two stacked adjectives) to save the «more than half of the pairs are shuffled» test: those tricks are what made the sentences read wrong. About a tenth of the pairs differ in word order now; the article already keeps the cross-attention off the diagonal.

## Watch out
- A new word means a rebuilt WASM (`pnpm wasm:build:transformer`): the UI reads the labels from the binary.
- The playground app is a `HashRouter`: the page is `/#/viz/transformer`, and `/viz/transformer` quietly shows the catalog.
- In Playwright a `fullPage: true` screenshot shrinks the viewport to 1×1 for a moment. `useIsMobile` shows the mobile stub, and the playground comes back with a fresh engine at step 0 — a training run then «ends» untrained, or in the other task. Count `page.on("worker")`: more than one means a remount. Take viewport screenshots and make the viewport tall instead.
- On a dev server shared with another session, a hot update remounts the playground the same way: mute the socket with `page.routeWebSocket(() => {})` for a quiet run. After four quick saves in one file the server also served one line a save behind; `touch` on the file fixed it.
