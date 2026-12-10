---
title: "Catalog graph: hand-placed sections are pushed apart after measurement, not re-tuned by hand"
author: Baneblade10000
date: 2026-12-10
branch: catalog-concept-fill
id: l-496ab8c5
scope: repo
status: active
replaces: l-d262d369
src: agent
touches:
  - packages/playground/src/catalog/layout.ts
  - packages/playground/src/catalog/CatalogTopicGraph.tsx
  - packages/playground/src/i18n.ts
---

## Decided
Section containers keep hand-tuned base spots (SECTION_SPOTS), but their heights are only known once React Flow measures the cards. After every restack the containers go through resolveOverlaps: taken top to bottom, the lower one of a pair whose x-ranges intersect moves below the upper one with a gap. x never changes: columns are keyed by the exact x, so a sideways nudge would split a column (optimization and math).
On 2026-12-10 Baneblade10000 asked to rewrite the card texts of the catalog graph: the old ones read as «какой-то булшит околотехнологический», the new ones must be «минималистично и академично». Every caption, ru and en alike, is one sentence of two or three card lines: the object or method, then what the interactive model shows. Examples: «Автоэнкодер и вариационный автоэнкодер: скрытый код, его распределение, восстановление данных.» and «Сеть 1–N–1 как сумма сдвинутых функций активации: приближение заданной кривой.»

## Tried and ruled out
Tuning the spots against a screenshot. Heights differ per locale (up to 100 px per container between ru and en) and change again when a subtopic folds or gets its first card: a board that looked clean with empty subtopics had two containers overlapping once every subtopic carried a card.
Checking for overlaps by eye on a whole-board screenshot: at fit zoom (about 0.2) a container header hidden under a neighbouring card cannot be seen. Measure the section nodes instead (their translate plus offsetWidth/offsetHeight are unscaled flow units).
Resolving along the smaller penetration axis (a sideways move when the x-overlap is a sliver): rejected, see x above.
Naming the implementation («Encoder-decoder seq2seq на Rust/WASM»), lists of panels and diagnostics, W0 notation. Transliterated slang in Russian («прунинг», «триплет-лосс», «loss»). Repeating the subtopic label as the caption of a card that has no page yet.

## Watch out
The push is downward only and lives in node state: a container stays lower after its neighbour folds.
With every subtopic filled the board is portrait (about 2400 x 2800 in ru) whatever the spots, so a landscape canvas keeps empty margins left and right.

In the code: SECTION_SPOTS, resolveOverlaps, restackColumns in packages/playground/src/catalog/layout.ts; stackChildren and computeBoundsFromNodes (skips hidden nodes) in CatalogTopicGraph.tsx.
A card is 268 px wide at 0.8rem, about 36 characters a line: 105 characters stay within three lines. Captions are search material too (catalog/search.ts).
The captions were rewritten from the previous captions, the page subtitles and the learnings, not from reading each page whole.
Titles are page names and were left alone: «Windowed nearest neighbour» and «Lottery Ticket Hypothesis» are English in the Russian UI, and the theory card is titled «NC». A title also shows in the list mode and in the page header, so renaming is the owner's decision.

In the code: viz*Description and theory*Description keys in packages/playground/src/i18n.ts.
