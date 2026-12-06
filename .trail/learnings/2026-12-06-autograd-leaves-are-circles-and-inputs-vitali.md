---
title: Autograd leaves are circles and inputs are named variables
author: Vitali
date: 2026-12-06
branch: master
id: l-39616f54
scope: repo
status: active
src: agent
touches:
  - packages/core/src/playground/autograd/types.ts
  - packages/playground/src/network-playground.css
  - packages/react/src/playground/NeuralNetworkPlayground.tsx
  - packages/react/src/playground/autograd/AutogradFlowNodes.tsx
  - packages/react/src/playground/autograd/AutogradPalette.tsx
  - packages/react/src/playground/autograd/adapter.ts
  - packages/react/src/playground/autograd/messages.ts
  - packages/react/src/playground/network/messages.ts
---

## Decided
Both autograd leaf kinds (`input` and `const`) use the same 64px circular layout. The palette calls inputs "Переменная" / "Variable" and uses a small curved SVG x instead of a text glyph.

## Watch out
Size and handle placement must use `node.isLeaf`, not only `op === "input"`, so constants keep the same geometry and edge attachment as variables.
