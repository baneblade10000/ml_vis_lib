---
title: "Autograd inputs are circles as tall as a node, placed by their top-left corner"
author: Vitali
date: 2026-12-06
branch: master
cost: { minutes: 25 }
id: l-88e6a80c
scope: repo
status: active
src: agent
touches:
  - "packages/react/src/playground/autograd/AutogradFlowNodes.tsx#NodeBody"
  - "packages/react/src/playground/autograd/adapter.ts#autogradToFlow"
  - packages/playground/src/network-playground.css
  - packages/core/src/playground/autograd/presets.test.ts
---

## Decided
- An input node (`op: "input"`) in the computational-graph layout is a 64px circle, the node height, with its name, value and gradient centred inside and no "x" symbol. Operations and `const` nodes keep the rectangle: the request named only the inputs, which is my reading, not the user's word.
- `autogradToFlow` declares an input as `width = height`; `.ag-node--input` mirrors the 64px, and `nodeWidth` in presets.test.ts mirrors the box.
- The gradient line is one size down and inset 3px on each side, because the circle is narrowest at its bottom; the value line in the middle gets the full width.

## Tried and ruled out
- Offsetting circle positions in the adapter to centre them in the old 96px slot: a drag stores the top-left corner, so the node would jump by the offset on the next re-render.
- `overflow: hidden` on the node: it cuts in half the React Flow source handle, which sticks half out of the node box.
- A diameter above 64px: the circles stop lining up with the operation nodes.

## Watch out
- Check the fit after a backward pass: the gradient line, the widest, appears only then. Inter is not loaded in the dev page and the fallback digits are wide («∂ -0.393» is about 44px).
- `OP_SPECS.input.symbol` is still "x", and the palette icon for «Вход» shows it.
- With a stale `packages/core/dist`, `tsc` in packages/react fails on correct autograd lines. A temporary tsconfig outside the repo whose `paths` map `@ml-vis/core/*` to source, as vite.config.ts does, checks react without rebuilding dist.
