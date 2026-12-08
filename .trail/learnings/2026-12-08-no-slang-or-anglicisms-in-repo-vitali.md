---
title: "No slang or anglicisms in repo text: «сэмплы», «датасет» and the like are out"
author: Vitali
date: 2026-12-08
branch: master
id: l-220f253f
scope: repo
status: active
src: agent
touches:
  - Cargo.lock
  - Cargo.toml
  - eslint.config.mjs
  - package.json
  - packages/core/src/playground/autograd/engine.test.ts
  - packages/core/src/playground/autograd/engine.ts
  - packages/core/src/playground/autograd/graph.test.ts
  - packages/core/src/playground/autograd/graph.ts
  - packages/core/src/playground/autograd/latex.test.ts
  - packages/core/src/playground/autograd/latex.ts
---

## Decided
On 2026-12-08 Vitali asked to remove «сэмплы из априора» from the AE/VAE page and to keep that kind of language out of the whole repo. Replacements used: «сэмпл из априора» → «точка из априора N(0, I)», «Сэмплы из априора» → «Точки из априора», «датасет» → «данные» (user-visible text, aria-labels, i18n tables and code comments alike).

## Watch out
Write UI text and comments in plain Russian: no transliterated ML slang («сэмпл», «датасет», «лосс» and similar). Mathematical notation and standard terms (априор, код, восстановление, q(z|x)) are fine. My reading (not stated by Vitali): the rule covers identifiers in code only where they are user-facing words, not variable names like `dataset`.
