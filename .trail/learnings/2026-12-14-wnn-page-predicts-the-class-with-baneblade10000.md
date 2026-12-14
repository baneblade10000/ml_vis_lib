---
title: WNN page predicts the class with the maximum output norm; minimum was an inversion
author: Baneblade10000
date: 2026-12-14
branch: catalog-concept-fill
id: l-8bdafdc7
scope: repo
status: active
src: agent
touches:
  - packages/playground/public/wnn/main.js
  - packages/playground/public/wnn/wnn.js
---

## Decided
On the WNN page the predicted class is the one with the **maximum** norm of network outputs over windows. The output of a class in a window is relu(½⟨x, x⟩ − ½·d²) with d the distance to the nearest class sample in that projection, so it grows as the class gets closer. Choosing the minimum therefore returned the farthest class: on 2000 random points with the default classes the minimum matched the farthest class 1866 times and the nearest one 7 times. Vitali confirmed the fix on 2026-12-14. This supersedes the argmin wording in the learning of 2026-12-08, which stays valid for the rest of its content.

## Tried and ruled out
- Choosing by minimum of the norm (commits 823e54f → 7f1a9ee, 2026-11-30, no reason given in the message): an inversion, reverted.
- Comparing the predicted class with a plain nearest neighbour over the windows (sum of squared window distances): the two disagree on about 8 % of random points. The norm weights a window by the magnitude of the point's projection, so this is a property of the method, not a bug.

## Watch out
- The reference implementation wnn_nn.py is not in the repository; the rule was checked against an independent brute-force computation, not against the reference.
- The norm of outputs is not a distance: the code comments used to call it «вектор расстояний».

In the code: packages/playground/public/wnn/wnn.js (wnnClassify), packages/playground/public/wnn/main.js (renderDistances).
