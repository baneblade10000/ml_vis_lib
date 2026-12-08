---
title: "Hierarchy playground: triplet loss between the children of each node on the sphere, hierarchical softmax cross-entropy on the plane, caps and cells as separato…"
author: Vitali
date: 2026-12-08
branch: master
id: l-2217d1bf
scope: repo
status: active
src: agent
touches:
  - "packages/playground/public/hierarchy/model.js#tripletLoss"
  - "packages/playground/public/hierarchy/model.js#crossEntropy"
  - "packages/playground/public/hierarchy/model.js#buildCap"
  - "packages/playground/public/hierarchy/model.js#separability"
  - "packages/playground/public/hierarchy/data.js#generateDataset"
---

## Decided
- Sphere: `tripletLoss` makes every internal node separate its children — for a point a the positives are its siblings under the same node, the negatives the other children's points, L = [d(a,p) − d(a,n) + margin]₊, averaged over the nodes of the path of a. Separators are spherical caps: `buildCap` puts the radius halfway between the farthest own point and the nearest foreign one; `separability` reports per level the share of points for which all caps of that depth hold.
- Plane: `crossEntropy` is a softmax per internal node over its children, summed along the path. Cells are cut by the heads' separating lines (`buildCells`), so the children of every node are divided by straight lines.
- Flat mode is the same tree with all leaves as children of the root: one softmax, triplets only between leaves.
- Defaults Adam, lr 0.01, margin 0.2 (0.003 and 0.03 checked too). On the final trees the plane reaches ≥ 99.8 % path accuracy with CE ≤ 0.03 by 3000 steps; the caps separate 100 % from step 500–2750 in every run.
- Plane codes are rescaled into [−3, 3]² (`CODE_BOX`), the bound checked on the batch; the plane is drawn on [−4, 4]².
- `generateDataset`: leaf centres uniform in [−3, 3]³ regardless of the tree (`MIN_GAP` = 2), points N(c, σ²I), any point closer than `CLEAR_SPREAD`·σ = 2.5σ to a point of another class is re-drawn.

## Tried and ruled out
- Hardest negative mining (the closest negative per anchor): the encoder learned to hide the hard pairs instead of separating them.
- Triplets between all leaves with a hierarchy-aware margin: the constraints of the upper levels drowned among thousands of leaf pairs.
- Unbounded plane codes: cross-entropy ran away to large |z|, since the loss keeps improving as logits grow.

## Watch out
- «Stalls» (a loss plateau, caps not separating) came from pairs of points of different classes generated at nearly the same x. The sample was at fault, not the loss; the clearance removes them (`CLEAR_TRIES` = 12 re-draws, at large σ classes overlap honestly).
- Vary the data seed and the init seed separately when diagnosing: a bad run may be one init or one dataset.
- Class centroids of a ring lie on the limb, so «is this point in front of the sphere centre» is a coin flip for them: label placement goes by the cap's front edge, and `drawPoints` normalises depth.
- A cap that fails to separate its class is crimson; a cap hidden behind the sphere is dashed. Two different facts.
