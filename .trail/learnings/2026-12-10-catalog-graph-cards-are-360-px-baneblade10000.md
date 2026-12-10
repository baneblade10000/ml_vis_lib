---
title: "Catalog graph: cards are 360 px wide, spots leave slack for the load-time push, card links are drawn under the cards"
author: Baneblade10000
date: 2026-12-10
branch: catalog-concept-fill
id: l-ab1f2eff
scope: repo
status: active
replaces: l-8e188d02
src: agent
touches:
  - packages/playground/src/catalog/layout.ts
  - packages/playground/src/network-playground.css
  - packages/playground/src/i18n.ts
  - packages/playground/src/catalog/CatalogTopicGraph.tsx
---

## Decided
Cards of the catalog graph are 360 px wide (Baneblade10000, 2026-12-10: «сами карточки тем очень узкие»); a subtopic row is 392, a section container 428. At the old 268 px a title wrapped and a description ran to four or five lines; now the title fits on one line and the description takes two or three. The number is the agent's choice, not the owner's: CARD_WIDTH in layout.ts, the row width derived from it, the same two widths repeated in network-playground.css. The spots were re-spaced so the wider containers keep their former gaps (smallest horizontal gap 44 px, vertical 80 px).
Section containers keep hand-tuned spots (SECTION_SPOTS), but their heights are only known once React Flow measures the cards. After every restack resolveOverlaps takes them top to bottom: of a pair whose x-ranges intersect, the lower one moves below the upper one with a gap. x never changes: columns are keyed by the exact x, so a sideways nudge would split a column (optimization and math).
Captions (Baneblade10000, 2026-12-10: the old ones read as «какой-то булшит околотехнологический», the new ones must be «минималистично и академично»): one sentence of two or three card lines in ru and in en, the object or method, then what the interactive model shows. Example: «Сеть 1–N–1 как сумма сдвинутых функций активации: приближение заданной кривой.»
Links between the lowest-level cards (Baneblade10000, 2026-12-10): under every card, barely noticeable, gone when the section or subtopic they start from is folded. They are an SVG layer of the app's own in ViewportPortal: React Flow prints that portal after the nodes with z-index auto, so it covers the section containers (z-index 0) and stays under every card and row (z-index 1). layoutCardLinks rebuilds the geometry from the node boxes on every change of the node state, so folds, drags and the search restyle links and board together; a link with a hidden card is dropped, one with neither end lit is dimmed.
Cards of one column are linked by a lane in the container's right margin, 27 px past the card; cards of two columns by an S-curve whose control offset grows with the vertical distance (6 times its square root, 32 to 160), so the line keeps to the gap between the containers and enters the card flat. Several links on one side of a card spread along its height, outgoing above incoming. Line 1 px, non-scaling, in the source section's accent at 0.3; head 9 by 7 px at 0.5. «A → B» reads as «B builds on A», like SECTION_LINKS.
On 2026-12-10 Baneblade10000 said the edges of the catalog graph were «очень тонкие». A section edge had a stroke of 1.6 in board units, so on the whole board (zoom 0.23 to 0.25) it was 0.4 px on screen, thinner than the card links (1 px, unscaled). Now a section edge is 2 px on screen at any zoom (vector-effect: non-scaling-stroke), with a dash that keeps its 7 px too: --edge-dash on the graph wrapper is 7 divided by the zoom from useViewport. The card links stay at 1 px: the owner asked for them to be barely noticeable.

## Tried and ruled out
Resetting containers to their spots on each restack, to undo a push from a load-time height: the neighbours of a folded container would jump on every fold. The spots got slack instead.
Tuning spots against a screenshot: heights differ per locale (up to about 50 px per container between ru and en) and change when a subtopic folds or gets its first card.
Checking overlaps by eye at fit zoom (about 0.25): a header hidden under a neighbouring card cannot be seen. Measure the section nodes (translate plus offsetWidth/offsetHeight are unscaled flow units).
Resolving along the smaller penetration axis: rejected, see x above.
Captions that name the implementation («Encoder-decoder seq2seq на Rust/WASM»), list panels and diagnostics, use W0 notation or transliterated slang («прунинг», «триплет-лосс»), or repeat the subtopic label.
React Flow edges between cards: such an edge is lifted above the parent container, which is the layer needed, but it wants a handle on each card; handles declared on the node are wiped by the next measurement (updateNodeInternals overwrites handleBounds from the DOM), and DOM handles make every unfold log error 008 for a frame.
A link across other sections (gradient descent → neural network): the cards are opaque, so it showed as fragments in the margins of the containers it crossed. Links stay inside a section or between neighbouring ones; long dependencies stay on SECTION_LINKS.
getBezierPath for two cards of one column: its control offset is zero when both handles share an x, so the bracket collapsed under the cards.
Raising the stroke width in board units: about 8 would be needed to show at fit zoom, and that is an 8 px line once zoomed in.
A dash left in board units under a non-scaling stroke: dash lengths still scale with the zoom, so at fit zoom the edge would turn into a row of dots.

## Watch out
The push is downward only and lives in node state: a container stays lower after a neighbour folds, and after a load-time height too.
For a few frames after the mount every container is taller than it ends up, until the web font replaces the fallback (up to about 20 px on 2026-12-10). A neighbour stacked closer than that below it is pushed down for good, and the first painted frame already shows it. With 4 px of slack «Теория» landed 10 px low on every load; with 24 px it lands on its spot, four loads out of four. Sample the section nodes every frame from the mount on to see it.
With every subtopic filled the board is about 2860 x 2580 in ru whatever the spots.
Titles are page names and were left alone: «Windowed nearest neighbour» and «Lottery Ticket Hypothesis» are English in the Russian UI, the theory card is titled «NC». A title also shows in the list mode and in the page header, so renaming is the owner's decision.
Concept cards take the same indent as real ones (CARD_INDENT): on the left edge of their row they made the cards of a section zigzag by 16 px and broke the same-column test.
Judge the links at zoom 1: at fit zoom they are hairlines and dots.

In the code: CARD_WIDTH, CARD_INDENT, SECTION_SPOTS, resolveOverlaps, restackColumns in packages/playground/src/catalog/layout.ts; .catalog-viz-node and .catalog-subtopic-node in packages/playground/src/network-playground.css; stackChildren, cardBoxes, worldBox in CatalogTopicGraph.tsx; viz*Description and theory*Description keys in packages/playground/src/i18n.ts; CARD_LINKS and layoutCardLinks in cardLinks.ts with CatalogCardLinks.tsx; conceptCardLinks and conceptCardKey in conceptCards.ts (concept branch only). Captions were rewritten from the previous captions, page subtitles and learnings, not from reading each page whole; a card line holds close to 50 characters; captions are search material too (catalog/search.ts).
A viewport set by writing the transform of .react-flow__viewport directly (how screenshots are framed) does not reach React Flow's store, so the dash keeps the zoom it last knew. Zoom with a real wheel event to check the edges.
Only the card links have arrowheads; the section edges have none.

In the code: EDGE_WIDTH, EDGE_DASH, the edge style in buildGraph and --edge-dash on the .catalog-graph wrapper in packages/playground/src/catalog/CatalogTopicGraph.tsx.
