---
title: Autograd node symbols are explicit and editable
author: Vitali
date: 2026-12-06
branch: master
id: l-c5f81fdc
scope: repo
status: active
src: agent
touches:
  - packages/core/src/playground/autograd/engine.test.ts
  - packages/core/src/playground/autograd/engine.ts
  - packages/core/src/playground/autograd/graph.test.ts
  - packages/core/src/playground/autograd/graph.ts
  - packages/core/src/playground/autograd/index.ts
  - packages/core/src/playground/autograd/latex.test.ts
  - packages/core/src/playground/autograd/latex.ts
  - packages/core/src/playground/autograd/types.ts
  - packages/playground/src/network-playground.css
  - packages/react/src/playground/autograd/AutogradInspector.tsx
---

## Decided
AutogradNode.symbol is separate from label and editable for leaves and operations. A nonempty operation symbol is referenced by consumers and gets its own LaTeX definition; an explicitly empty symbol inlines the operation. Symbol edits do not invalidate values or gradients.

## Tried and ruled out
Inferring user-assigned symbols only from label text is ambiguous: labels such as a+b describe expressions, while user-defined multi-letter names cannot be distinguished reliably from operation captions.

## Watch out
Legacy presets and snapshots without symbol still use recognized mathematical labels as symbols. An empty string is intentional and must not fall back to label parsing.
