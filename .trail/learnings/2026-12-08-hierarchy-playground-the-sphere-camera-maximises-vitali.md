---
title: "Hierarchy playground: the sphere camera maximises the shortest screen distance between top classes (bestView); the side is chosen by leaf mass with hysteresis"
author: Vitali
date: 2026-12-08
branch: master
id: l-94ce523b
scope: repo
status: active
src: agent
---

## Decided
- `bestView(centres, weights, previous)` in `public/hierarchy/scene.js` picks the view by one criterion: the soft minimum (`VIEW_SHARP = 6`) over class pairs of the squared screen distance l2 − (g·v)² must be as large as possible. One rule covers every arrangement: a ring of three classes lands on the limb, a class on the view axis lands in the disc centre in front of the rest, a cluster in one hemisphere is viewed from its centre.
- The search is `climbView` (tangent steps, 10° down to 0.2°) from `VIEW_SEEDS` (six axes and eight cube diagonals) plus a short refinement from `previous` (first step 4.5°, about 30° in total). The refined view is kept while no seed beats it by `VIEW_STICK = 0.06`.
- The side: front = Σ wᵢ·dᵢ·|dᵢ| (w = leaves of the class, d = depth). It flips only when front < −0.2·mass/count, so a class hidden on the axis (d = −1) weighs more than two classes a little behind the limb.
- Measured every 5 steps, 6 inits per tree: with three top classes all end on the limb and after step 1500 the view moves ≤ 6° per 5 steps; with five, the shortest screen distance ends at 0.86–1.0 of the radius and the axial class is in front. One late swing of 40–70° (the kept view losing to a seed) happened in 5 of 16 five-class runs and in no three-class run.

## Tried and ruled out
- A plane through three (four for five or more) class centroids, trimmed least squares: right for rings, hopeless when five classes sit in one hemisphere — candidates within 0.02 of each other, the camera swung 40° between them.
- Plain least squares (smallest eigenvector of Σ c cᵀ): stable, but the error is shared by all classes and none reaches the limb (r 0.82–0.95). Blending tied candidates by exp(−cost/0.02): continuous but fast, 24° in 5 steps.
- A 25° sideways tilt to move axial classes off the centre: two classes on one axis still coincide, and a tilt switching on at a depth threshold made 25° jumps.
- Linear front mass Σ wᵢdᵢ: left a small class hidden in the disc centre behind a bigger one at depth 0.57 (Города, init 4).

## Watch out
- The derivative of l2 − (g·v)² is −2(g·v)g. With the sign flipped the climber drove classes into each other while the jump statistics looked perfect — always read the end layout (screen distances), not only the jumps.
- `acos(|a·b|)` in a harness hides 180° turns; count dot < 0 separately.
- In the first ~700 steps the classes themselves move 10–30° per 5 steps: compare pairwise class angles before and after a jump before blaming the camera.
- Views within 20° of the world z axis are penalised (`VIEW_POLE`): there the screen's up vector depends on a tiny horizontal component and the picture spins.
