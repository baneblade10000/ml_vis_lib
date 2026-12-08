---
title: Catalog chapters follow the YSDA ML handbook order
author: Vitali
date: 2026-12-08
branch: master
id: l-c5fdc2bf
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
- Catalog sections mirror the ШАД ML handbook (https://education.yandex.ru/handbook/ml): supervised learning → model evaluation → probabilistic models → DL introduction / architectures / practice → generative → recommender → practical → RL → theory → optimization → Теормин last. Math is NOT up front, as in the handbook.
- Tree lives only in packages/playground/src/catalog/tree.ts; layout, graph and outline are generic over section → subtopic, so restructuring means editing that file plus SECTION_ACCENTS and SECTION_LINKS.
- The handbook TOC is not fetchable from gitbook (404); read it from https://contest.yandex.ru/tracks/ml/toc.js (JSON after the `=`).

## Watch out
- Feedback on 2026-12-08: previous structure («Основы / Классическое ML / Нейронные сети / CV / NLP / …») was called уебищная; domain buckets by application area are not wanted.
