---
title: "Оптимизация страницы convolutional-network: профилирование и приёмы"
author: Vitali
date: 2026-12-06
branch: master
id: l-635e59e3
scope: repo
status: active
src: agent
touches:
  - crates/cnn/src/engine.rs
  - crates/cnn/src/wasm.rs
  - crates/transformer/src/config.rs
  - crates/transformer/src/tasks.rs
  - crates/transformer/tests/tasks.rs
  - packages/core/src/playground/autograd/presets.test.ts
  - packages/core/src/playground/cnn/index.ts
  - packages/core/src/playground/transformer/index.ts
  - packages/core/src/playground/workers/CnnTrainClient.ts
  - packages/core/src/playground/workers/index.ts
---

## Decided
- Профилирование playground-страниц делать в headless Chrome через CDP (профайлер в /tmp/mlvis-prof): IAB-панель/встроенный браузер троттлит вкладку, когда окно не на экране, — цифры из видимой сессии занижены и нестабильны. Headless без GPU-композитинга: opacity-анимации идут по главному потоку, поэтому выигрыш от композиторских правок в реальном браузере больше измеренного. Флаги --use-angle=swiftshader --enable-unsafe-swiftshader включают композитинг, но роняют FPS — годятся только для сравнения времени главного потока.
- Анимированный box-shadow на общей кнопке «Пуск» (network-playground.css) стоил ~46 мс/с главного потока (~28% занятости): repaint каждый кадр. Заменён на opacity-анимацию на ::after.
- По образцу соседней страницы (transformer): play-тики воркера шлют лёгкий снапшот (CnnTrainWireSnapshot без config/layers/galleryExamples/galleryPredictions/kernels), клиент дополняет по ссылке; история потерь ограничена loss_history_view(max) в crates/cnn — средние по равным бакам эпох, 1200 точек. Снапшот перестал расти (265 КБ → 1576 КБ за 5 мин стало ~290 КБ константно).
- Плитки feature maps красятся императивно через реестр (useTilePainter в featureMapPaint.ts, paintAllFeatureMaps() в коллбэке воркера) вместо ре-рендера React на каждый тик; график потерь — внешнее хранилище (liveStore/lossChartStore) вместо state.

## Tried and ruled out
- Только memo компонентов без императивной краски: работа не исчезает, а переезжает в синхронный flush внутри обработчика тика — итоговая занятость главного потока почти та же.
- Метрика «волокон на коммит» каркаса профайлера по флагу PerformedWork завышает числа (устаревшие флаги) — не использовать для выводов, опираться на scheduler ms/s и busy-probe.

## Watch out
- Headless-замеры занижают выигрыш от композиторских CSS-правок; сравнивать baseline/after только в одинаковой среде.
- Один hunk в network-playground.css (~строка 2595) и правки в crates/transformer, packages/*/playground/{autograd,transformer} — от параллельной сессии, не откатывать при работе в этом checkout.
