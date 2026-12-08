---
title: "Gradient playground: the log scale is on Rosenbrock, Himmelblau and Goldstein–Price; every surface has one palette, dark blue at the minimum to white at the maximum"
author: Vitali
date: 2026-12-08
branch: master
id: l-a17621b6
scope: repo
status: active
src: agent
touches:
  - packages/playground/public/gradient/main.js
---

## Decided
- On 2026-12-08 Vitali asked to drop the log scale «for surfaces», then narrowed it the same day: Rosenbrock and Himmelblau keep it (`log: true` in SURFACES of public/gradient/main.js), Rastrigin, Ackley and x² − y² are linear. `log` still drives three things at once: the height in 3D (normZ), the isoline levels and the position on the colour scale.
- The colour map is one ramp for every surface and both scales: dark blue (`--nn-accent-hover`) at the minimum, through `--nn-accent`, to white (`--scale-zero`) at the maximum (`paletteRange(t)`). The signed palette (`paletteSigned`: white at zero, `--scale-negative` / `--scale-positive`) is gone from the page, the saddle included.
- Later on 2026-12-08 Vitali asked to add the Goldstein–Price function from a course slide (−2 ≤ x, y ≤ 2, global minimum f(0, −1) = 3): `goldstein` in SURFACES, the analytic gradient written as B·∇A + A·∇B.
- My choices for it, not stated by Vitali: `log: true` (on the square the function runs from 3 to about 10^6); the start [0.2, 0.2], from which the default Gradient descent reaches the global minimum in 46 steps while the default Adam stops in the local minimum f = 30 at (−0.6, −0.4); only the global minimum is marked, the three other local minima (30, 84, 840) carry no mark.
- The chip reads «Гольдштейн–Прайс», the spelling used in Russian sources (Russian Wikipedia); the slide Vitali sent has «Гольдшейна-Прайса».

## Tried and ruled out
- A linear scale on all five surfaces: Vitali asked for that first and then asked for the log scale back on Rosenbrock and Himmelblau. My reading (not stated by him): on a linear scale the range of Rosenbrock on its domain is 0…2509, and the valley floor flattens into a sheet.

## Watch out
- The palette used to be tied to the scale mode in the code (log → the dark-to-white ramp, linear → the signed palette). It is untied now: `t` is computed per scale and fed to the one `paletteRange`.
- With the default learning rate 1e-3 plain Gradient descent diverges from most of the Goldstein–Price square: outside the central valley the gradient is 10^4…10^6. A start far from the valley needs a smaller rate.
