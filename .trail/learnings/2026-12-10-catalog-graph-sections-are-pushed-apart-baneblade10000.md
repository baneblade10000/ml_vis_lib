---
title: "Catalog graph: sections are pushed apart after measurement, captions are plain, card links are drawn under the cards"
author: Baneblade10000
date: 2026-12-10
branch: catalog-concept-fill
id: l-8e188d02
scope: repo
status: active
replaces: l-496ab8c5
src: agent
touches:
  - packages/playground/src/catalog/layout.ts
  - packages/playground/src/i18n.ts
---

## Decided
Section containers keep hand-tuned base spots (SECTION_SPOTS), but their heights are only known once React Flow measures the cards. After every restack the containers go through resolveOverlaps: taken top to bottom, the lower one of a pair whose x-ranges intersect moves below the upper one with a gap. x never changes: columns are keyed by the exact x, so a sideways nudge would split a column (optimization and math).
On 2026-12-10 Baneblade10000 asked to rewrite the card texts of the catalog graph: the old ones read as «какой-то булшит околотехнологический», the new ones must be «минималистично и академично». Every caption, ru and en alike, is one sentence of two or three card lines: the object or method, then what the interactive model shows. Examples: «Автоэнкодер и вариационный автоэнкодер: скрытый код, его распределение, восстановление данных.» and «Сеть 1–N–1 как сумма сдвинутых функций активации: приближение заданной кривой.»
On 2026-12-10 Baneblade10000 asked for links with arrows between the lowest-level cards: under every card, barely noticeable, gone when the section or subtopic they start from is folded. They are an SVG layer of the app's own in ViewportPortal. React Flow prints that portal after the nodes with z-index auto, so the layer covers the section containers (z-index 0) and stays under every card and subtopic row (z-index 1). layoutCardLinks rebuilds the geometry from the node boxes on every change of the node state, so folds, drags and the search restyle the links together with the board; a link with a hidden card is dropped, one with neither end lit is dimmed.
Cards of one column (same x and width) are linked by a lane in the container's right margin, 27 px past the card; cards of two columns by an S-curve whose control offset grows with the vertical distance (6 times its square root, from 32 to 160), so the line keeps to the gap between the containers and enters the card flat. Several links on one side of a card spread along its height, the outgoing above the incoming. The line is 1 px, non-scaling, in the source section's accent at 0.3; the head is 9 by 7 px at 0.5. «A → B» reads as «B builds on A», like SECTION_LINKS.

## Tried and ruled out
Tuning the spots against a screenshot. Heights differ per locale (up to 100 px per container between ru and en) and change again when a subtopic folds or gets its first card: a board that looked clean with empty subtopics had two containers overlapping once every subtopic carried a card.
Checking for overlaps by eye on a whole-board screenshot: at fit zoom (about 0.2) a container header hidden under a neighbouring card cannot be seen. Measure the section nodes instead (their translate plus offsetWidth/offsetHeight are unscaled flow units).
Resolving along the smaller penetration axis (a sideways move when the x-overlap is a sliver): rejected, see x above.
Naming the implementation («Encoder-decoder seq2seq на Rust/WASM»), lists of panels and diagnostics, W0 notation. Transliterated slang in Russian («прунинг», «триплет-лосс», «loss»). Repeating the subtopic label as the caption of a card that has no page yet.
React Flow edges between cards. React Flow lifts such an edge above the parent container, which is the layer needed, but an edge wants a handle on each card: handles declared on the node are wiped by the next measurement (updateNodeInternals overwrites handleBounds from the DOM), and DOM handles make every unfold log error 008 for a frame.
A link across other sections (gradient descent → neural network). The cards are opaque, so it showed as short fragments in the margins of the containers it crossed and could not be followed. Links stay inside a section or between neighbouring ones; the long dependencies stay on SECTION_LINKS.
getBezierPath for two cards of one column: its control offset is zero when both handles share an x, so the bracket collapsed onto a line hidden under the cards.

## Watch out
The push is downward only and lives in node state: a container stays lower after its neighbour folds.
With every subtopic filled the board is portrait (about 2400 x 2800 in ru) whatever the spots, so a landscape canvas keeps empty margins left and right.
Titles are page names and were left alone: «Windowed nearest neighbour» and «Lottery Ticket Hypothesis» are English in the Russian UI, and the theory card is titled «NC». A title also shows in the list mode and in the page header, so renaming is the owner's decision.
Concept cards take the same indent as real ones (CARD_INDENT). On the left edge of their row they made the cards of a section zigzag by 16 px and broke the same-column test.
Judge the links at zoom 1: at fit zoom they are hairlines and dots.

In the code: SECTION_SPOTS, resolveOverlaps, restackColumns in packages/playground/src/catalog/layout.ts; stackChildren, cardBoxes and worldBox in CatalogTopicGraph.tsx; viz*Description and theory*Description keys in packages/playground/src/i18n.ts; CARD_LINKS and layoutCardLinks in cardLinks.ts with CatalogCardLinks.tsx; conceptCardLinks and conceptCardKey in conceptCards.ts (concept branch only).
The captions were rewritten from the previous captions, the page subtitles and the learnings, not from reading each page whole. A card is 268 px wide at 0.8rem, about 36 characters a line; captions are search material too (catalog/search.ts).
