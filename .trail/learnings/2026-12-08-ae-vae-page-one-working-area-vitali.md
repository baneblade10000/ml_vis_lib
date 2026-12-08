---
title: "AE/VAE page: one working area, training controls as on the Neural network page"
author: Vitali
date: 2026-12-08
branch: master
id: l-73606d0c
scope: repo
status: active
src: agent
touches:
  - packages/playground/public/autoencoder.html
  - packages/playground/public/autoencoder/main.js
  - packages/playground/public/autoencoder/model.js
  - packages/playground/public/autoencoder/plane.js
  - packages/playground/public/autoencoder/scene.js
  - packages/playground/public/autoencoder/style.css
  - packages/playground/src/i18n.ts
  - packages/playground/src/pages/VizPage.tsx
  - packages/playground/src/network-playground.css
---

## Decided
On 2026-12-08 Vitali had the AE/VAE page restructured: no inner tabs. The card «Модель» holds the AE/VAE switch and the model's parameters; «Данные» sits below it and also carries the row of random points N(0, I); the layer switches live in the page header (kept visible in #embedded mode). Training follows the Neural network page: «Сброс», «Пуск / Пауза», «Шаг», a step counter, no step limits — the page loads paused and trains until paused.

## Watch out
Vitali rejected the earlier wording and layout in strong terms: no «сэмплы», «датасет», «априор», no «Ещё 1000 шагов», and no separate card for settings that fit an existing one. Test tabs in the in-app browser throttle requestAnimationFrame while hidden: training looks stuck at step 0 until the tab is shown (a screenshot wakes it) — not a page bug.
