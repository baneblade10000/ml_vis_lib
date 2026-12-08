/*
 * Рабочая область вкладки «Обучение».
 *
 * Превращает фиксированную сетку карточек в настраиваемый дашборд:
 *   • «Сетка» + автомасштаб — адаптивная раскладка по весам: блоки тянутся
 *     за угол, остальные пересчитываются и сохраняют свои пропорции;
 *   • «Сетка» без автомасштаба — свободный холст: блоки двигаются и меняют
 *     размер в пикселях, холст прокручивается;
 *   • «Окна» — каждый блок становится мини-окном с вкладками сверху:
 *     окна можно таскать, сворачивать в вкладку и закрывать.
 *
 * Нижняя панель возвращает убранные блоки и служит палитрой: блок можно
 * перетащить прямо на рабочую область. Раскладка запоминается в localStorage.
 */
(function () {
  "use strict";

  const view = document.getElementById("view-training");
  if (!view) return;

  const STORE = "transformer-dashboard-v2";
  const TOTAL_WEIGHT = 96;
  const ROLES = ["leftTop", "right", "bottomLeft", "bottomRight"];
  const ROLE_DEFAULT = {
    training: "leftTop",
    embeddings: "right",
    analysis: "bottomLeft",
    prediction: "bottomRight",
  };
  const ORDER_DEFAULT = ["training", "embeddings", "analysis", "prediction"];
  // Вес — доля площади блока в адаптивной раскладке.
  const WEIGHT_DEFAULT = { training: 35, embeddings: 40, analysis: 12, prediction: 9 };
  const MIN_WEIGHT = { training: 12, embeddings: 14, analysis: 6, prediction: 6 };
  const MIN_PX = {
    training: { w: 430, h: 300 },
    embeddings: { w: 320, h: 250 },
    analysis: { w: 300, h: 200 },
    prediction: { w: 300, h: 190 },
  };
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

  /* ── Слияние «Динамики обучения» и «Эксперимента» в один блок ── */
  const lossCard = view.querySelector(".loss-card");
  const runCard = view.querySelector(".run-card");
  const embeddingCard = view.querySelector(".embedding-card");
  const analysisCard = view.querySelector(".analysis-card");
  const predictionCard = view.querySelector(".prediction-card");
  if (!lossCard || !embeddingCard || !analysisCard || !predictionCard) return;

  if (runCard) {
    const heading = lossCard.querySelector(".card-toolbar h2");
    if (heading) heading.textContent = "Обучение";
    const runState = runCard.querySelector("#runState");
    const lossToolbar = lossCard.querySelector(".card-toolbar");
    if (runState && lossToolbar) lossToolbar.appendChild(runState);

    const body = document.createElement("div");
    body.className = "dash-training-body";

    const chartColumn = document.createElement("div");
    chartColumn.className = "dash-training-chart";
    const chart = lossCard.querySelector("#learningChart");
    const chartFooter = lossCard.querySelector(".chart-footer");
    if (chart) chartColumn.appendChild(chart);
    if (chartFooter) chartColumn.appendChild(chartFooter);

    const menu = document.createElement("div");
    menu.className = "dash-training-menu";
    Array.from(runCard.children).forEach((child) => {
      if (!child.classList.contains("card-toolbar")) menu.appendChild(child);
    });

    body.append(chartColumn, menu);
    lossCard.appendChild(body);
    lossCard.classList.add("dash-training");
    runCard.remove();
  }

  /* ── Компактный «Анализ модели» ── */
  const analysisHeading = analysisCard.querySelector(".card-toolbar h2");
  if (analysisHeading) analysisHeading.textContent = "Анализ модели";
  const analysisToolbar = analysisCard.querySelector(".card-toolbar");
  const collapseBtn = document.createElement("button");
  collapseBtn.type = "button";
  collapseBtn.className = "dash-collapse";
  collapseBtn.textContent = "▾";
  collapseBtn.title = "Свернуть блок";
  if (analysisToolbar) analysisToolbar.appendChild(collapseBtn);

  const defs = [
    { id: "training", title: "Обучение", icon: "▶", el: lossCard },
    { id: "embeddings", title: "Эмбеддинги", icon: "✳", el: embeddingCard },
    { id: "analysis", title: "Анализ модели", icon: "▦", el: analysisCard },
    { id: "prediction", title: "Следующее слово", icon: "→", el: predictionCard },
  ];
  const byId = Object.fromEntries(defs.map((d) => [d.id, d]));
  const allIds = defs.map((d) => d.id);

  /* ── Состояние ── */
  function freshState() {
    return {
      mode: "grid",
      auto: true,
      order: [...ORDER_DEFAULT],
      hidden: [],
      minimized: [],
      weights: { ...WEIGHT_DEFAULT },
      roles: { ...ROLE_DEFAULT },
      geo: {},
    };
  }

  function sanitizeRoles(input) {
    const roles = {};
    const used = new Set();
    for (const id of allIds) {
      const role = input && input[id];
      if (ROLES.includes(role) && !used.has(role)) {
        roles[id] = role;
        used.add(role);
      }
    }
    const free = ROLES.filter((role) => !used.has(role));
    for (const id of allIds) {
      if (!roles[id]) roles[id] = free.shift() || ROLE_DEFAULT[id];
    }
    return roles;
  }

  function sanitizeWeights(input) {
    const weights = {};
    let sum = 0;
    for (const id of allIds) {
      const value = Number(input && input[id]);
      weights[id] = Number.isFinite(value) && value > 0 ? value : WEIGHT_DEFAULT[id];
      sum += weights[id];
    }
    const scale = sum > 0 ? TOTAL_WEIGHT / sum : 1;
    for (const id of allIds) {
      weights[id] = Math.max(MIN_WEIGHT[id], weights[id] * scale);
    }
    return weights;
  }

  function sanitizeGeo(input) {
    const geo = {};
    if (!input || typeof input !== "object") return geo;
    for (const id of allIds) {
      const g = input[id];
      if (!g || ![g.x, g.y, g.w, g.h].every(Number.isFinite)) continue;
      geo[id] = {
        x: Math.max(0, Math.round(g.x)),
        y: Math.max(0, Math.round(g.y)),
        w: Math.max(MIN_PX[id].w, Math.round(g.w)),
        h: Math.max(MIN_PX[id].h, Math.round(g.h)),
      };
    }
    return geo;
  }

  function loadState() {
    const state = freshState();
    let saved = null;
    try {
      saved = JSON.parse(localStorage.getItem(STORE) || "null");
    } catch {
      saved = null;
    }
    if (!saved || typeof saved !== "object") return state;

    state.mode = saved.mode === "windows" ? "windows" : "grid";
    state.auto = saved.auto !== false;
    if (Array.isArray(saved.order)) {
      state.order = [
        ...saved.order.filter((id) => allIds.includes(id)),
        ...allIds.filter((id) => !saved.order.includes(id)),
      ];
    }
    if (Array.isArray(saved.hidden)) {
      state.hidden = saved.hidden.filter((id) => allIds.includes(id));
    }
    if (Array.isArray(saved.minimized)) {
      state.minimized = saved.minimized.filter((id) => allIds.includes(id));
    }
    state.weights = sanitizeWeights(saved.weights);
    state.roles = sanitizeRoles(saved.roles);
    state.geo = sanitizeGeo(saved.geo);
    return state;
  }

  let state = loadState();
  let activeId =
    state.order.find((id) => !state.hidden.includes(id) && !state.minimized.includes(id)) ||
    state.order.find((id) => !state.hidden.includes(id)) ||
    "training";
  let zTop = 40;

  function save() {
    try {
      localStorage.setItem(STORE, JSON.stringify(state));
    } catch {
      /* приватный режим или переполнение — раскладка просто не запомнится */
    }
  }

  /* ── Разметка рабочей области ── */
  const toolbar = document.createElement("div");
  toolbar.className = "dash-toolbar";
  const toolbarTitle = document.createElement("span");
  toolbarTitle.className = "dash-title";
  toolbarTitle.textContent = "Рабочая область";

  const autoLabel = document.createElement("label");
  autoLabel.className = "dash-auto";
  autoLabel.title = "Выключите, чтобы свободно двигать и растягивать блоки";
  const autoBox = document.createElement("input");
  autoBox.type = "checkbox";
  autoLabel.append(autoBox, document.createTextNode("Автомасштаб"));

  const modes = document.createElement("div");
  modes.className = "dash-modes";
  modes.setAttribute("role", "group");
  modes.setAttribute("aria-label", "Режим рабочей области");
  const modeButtons = {};
  for (const [mode, label, hint] of [
    ["grid", "Сетка", "Адаптивная сетка блоков"],
    ["windows", "Окна", "Блоки как мини-окна с вкладками"],
  ]) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.dashMode = mode;
    button.textContent = label;
    button.title = hint;
    button.addEventListener("click", () => setMode(mode));
    modes.appendChild(button);
    modeButtons[mode] = button;
  }

  const resetButton = document.createElement("button");
  resetButton.type = "button";
  resetButton.className = "dash-reset";
  resetButton.textContent = "Сбросить раскладку";
  resetButton.addEventListener("click", () => {
    if (!window.confirm("Вернуть раскладку по умолчанию?")) return;
    state = freshState();
    activeId = "training";
    try {
      localStorage.removeItem(STORE);
    } catch {
      /* ignore */
    }
    apply();
  });
  toolbar.append(toolbarTitle, autoLabel, modes, resetButton);

  const tabs = document.createElement("div");
  tabs.className = "dash-tabs";
  tabs.id = "dashTabs";
  tabs.hidden = true;

  const surface = document.createElement("div");
  surface.className = "dash-surface";
  surface.id = "dashSurface";

  const sizer = document.createElement("div");
  sizer.className = "dash-sizer";
  const emptyEl = document.createElement("div");
  emptyEl.className = "dash-empty";

  const dock = document.createElement("div");
  dock.className = "dash-blocks";
  const dockLabel = document.createElement("button");
  dockLabel.type = "button";
  dockLabel.className = "dash-blocks-button";
  dockLabel.title = "Показать или убрать блоки рабочей области";
  const dockChips = document.createElement("div");
  dockChips.className = "dash-blocks-panel";
  dockChips.hidden = true;
  const dockHint = document.createElement("span");
  dockHint.className = "dash-dock-hint";
  dockHint.textContent = "Клик — показать/убрать · перетащите блок на рабочую область";
  dockChips.append(dockHint);
  dock.append(dockLabel, dockChips);
  let blocksOpen = false;
  let blocksDragging = false;
  const setBlocksOpen = (open) => {
    blocksOpen = open;
    dockChips.hidden = !open;
    dockLabel.classList.toggle("is-open", open);
  };
  dockLabel.addEventListener("click", () => setBlocksOpen(!blocksOpen));
  document.addEventListener("pointerdown", (event) => {
    if (!blocksOpen || blocksDragging) return;
    if (dock.contains(event.target)) return;
    setBlocksOpen(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && blocksOpen) setBlocksOpen(false);
  });

  view.classList.remove("training-grid");
  view.classList.add("dash-enabled");
  view.append(toolbar, tabs, surface);
  toolbar.insertBefore(dock, resetButton);

  /* Каждая карточка получает ручку перетаскивания, ресайз и оконный заголовок. */
  for (const d of defs) {
    d.el.dataset.dashBlock = d.id;
    d.el.classList.add("dash-card");

    const cardToolbar = d.el.querySelector(".card-toolbar");
    if (cardToolbar) {
      const grip = document.createElement("span");
      grip.className = "dash-grip";
      grip.textContent = "⠿";
      grip.title =
        state.mode === "grid" && state.auto
          ? "Перетащить: поменять блоки местами"
          : "Перетащить блок";
      grip.setAttribute("role", "button");
      grip.tabIndex = 0;
      grip.addEventListener("pointerdown", (event) => onGripDown(event, d));
      cardToolbar.prepend(grip);
    }

    const resize = document.createElement("div");
    resize.className = "dash-resize";
    resize.title = "Изменить размер";
    resize.addEventListener("pointerdown", (event) => startResize(event, d));
    d.el.appendChild(resize);

    const winbar = document.createElement("div");
    winbar.className = "dash-winbar";
    const winTitle = document.createElement("span");
    winTitle.className = "dash-win-title";
    winTitle.textContent = d.title;
    const winActions = document.createElement("span");
    winActions.className = "dash-win-actions";
    const minButton = document.createElement("button");
    minButton.type = "button";
    minButton.dataset.win = "min";
    minButton.title = "Свернуть в вкладку";
    minButton.textContent = "—";
    const closeButton = document.createElement("button");
    closeButton.type = "button";
    closeButton.dataset.win = "close";
    closeButton.title = "Убрать с экрана";
    closeButton.textContent = "×";
    winActions.append(minButton, closeButton);
    winbar.append(winTitle, winActions);
    winbar.addEventListener("pointerdown", (event) => {
      if (event.target.closest("[data-win]")) return;
      startMove(event, d);
    });
    winbar.addEventListener("click", (event) => {
      const button = event.target.closest("[data-win]");
      if (!button) return;
      event.stopPropagation();
      if (button.dataset.win === "min") minimizeBlock(d.id);
      else closeBlock(d.id);
    });
    d.el.prepend(winbar);

    d.el.addEventListener(
      "pointerdown",
      () => {
        if (state.mode !== "windows" || state.minimized.includes(d.id)) return;
        if (activeId !== d.id) {
          activeId = d.id;
          zTop += 1;
          syncZ();
          renderTabs();
        }
      },
      true,
    );

    surface.appendChild(d.el);
  }
  surface.append(emptyEl, sizer);

  collapseBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    analysisCard.classList.toggle("dash-collapsed");
    collapseBtn.title = analysisCard.classList.contains("dash-collapsed")
      ? "Развернуть блок"
      : "Свернуть блок";
    refreshCharts();
  });

  autoBox.addEventListener("change", () => setAuto(autoBox.checked));

  /* ── Переключение режимов ── */
  function setAuto(on) {
    if (state.auto === on) return;
    if (!on) captureGeo();
    state.auto = on;
    save();
    apply();
  }

  function setMode(mode) {
    if (state.mode === mode) return;
    if (state.mode === "grid" && state.auto) captureGeo();
    state.mode = mode;
    const visible = visibleIds();
    if (!visible.includes(activeId)) activeId = visible[0] || state.order[0];
    save();
    apply();
  }

  /* ── Применение состояния к DOM ── */
  function apply() {
    const isWindows = state.mode === "windows";
    surface.className =
      "dash-surface " + (isWindows ? "is-windows" : state.auto ? "is-fit" : "is-free");
    tabs.hidden = !isWindows;
    autoBox.checked = state.auto;
    for (const [mode, button] of Object.entries(modeButtons)) {
      button.classList.toggle("selected", state.mode === mode);
      button.setAttribute("aria-pressed", String(state.mode === mode));
    }

    const open = visibleIds();
    if (!open.includes(activeId)) {
      activeId = open[0] || defs.find((d) => !state.hidden.includes(d.id))?.id || null;
    }

    for (const d of defs) {
      const hidden =
        state.hidden.includes(d.id) || (isWindows && state.minimized.includes(d.id));
      d.el.classList.toggle("dash-hidden", hidden);
      d.el.classList.toggle("dash-window", isWindows);
      d.el.style.order = String(state.order.indexOf(d.id));
      d.el.style.position = "";
      d.el.style.left = "";
      d.el.style.top = "";
      d.el.style.width = "";
      d.el.style.height = "";
      d.el.style.zIndex = "";
    }

    if (isWindows) {
      if (state.auto) tileWindows();
      applyGeo();
      syncZ();
    } else if (state.auto) {
      const geo = buildAutoGeo();
      if (geo) {
        Object.assign(state.geo, geo);
        applyGeo();
      }
    } else {
      ensureGeo();
      applyGeo();
      updateSizer();
    }

    updateEmpty();
    renderTabs();
    renderDock();
    refreshCharts();
  }

  function visibleIds() {
    return defs
      .filter(
        (d) =>
          !state.hidden.includes(d.id) &&
          !(state.mode === "windows" && state.minimized.includes(d.id)),
      )
      .map((d) => d.id);
  }

  function applyGeo() {
    for (const d of defs) {
      if (state.hidden.includes(d.id)) continue;
      if (state.mode === "windows" && state.minimized.includes(d.id)) continue;
      const g = state.geo[d.id];
      if (!g) continue;
      d.el.style.position = "absolute";
      d.el.style.left = `${g.x}px`;
      d.el.style.top = `${g.y}px`;
      d.el.style.width = `${g.w}px`;
      d.el.style.height = `${g.h}px`;
      d.el.classList.toggle("dash-tight", g.h < 380 || g.w < 380);
      d.el.classList.toggle("dash-cramped", g.h < 340);
    }
  }

  /* ── Адаптивная раскладка по весам ── */
  function buildAutoGeo() {
    const rect = surface.getBoundingClientRect();
    const W = Math.round(rect.width);
    const H = Math.round(rect.height);
    if (W < 80 || H < 80) return null;

    const gap = 11;
    const visible = visibleIds();
    if (!visible.length) return null;

    const byRole = {};
    for (const id of visible) byRole[state.roles[id]] = id;
    const weights = state.weights;
    const sum = (ids) => ids.reduce((total, id) => total + weights[id], 0);
    const total = sum(visible);
    if (total <= 0) return null;

    const geo = {};
    const rightId = byRole.right;
    let left = { x: 0, y: 0, w: W, h: H };

    if (rightId) {
      const leftIds = visible.filter((id) => id !== rightId);
      const leftMin = leftIds.length
        ? leftIds.reduce((total, id) => total + MIN_PX[id].w, 0) + gap * Math.max(0, leftIds.length - 1)
        : 0;
      const rightMin = Math.min(MIN_PX[rightId].w, W);
      let rightW = leftIds.length ? Math.round(((W - gap) * weights[rightId]) / total) : W;
      if (rightMin + leftMin + (leftIds.length ? gap : 0) <= W) {
        rightW = clamp(rightW, rightMin, Math.max(0, W - leftMin));
      }
      geo[rightId] = { x: W - rightW, y: 0, w: rightW, h: H };
      left = { x: 0, y: 0, w: Math.max(0, W - rightW - gap), h: H };
    }

    const topId = byRole.leftTop;
    const bottomIds = [byRole.bottomLeft, byRole.bottomRight].filter(Boolean);

    const placeRow = (ids, box) => {
      if (!ids.length) return;
      if (ids.length === 1) {
        geo[ids[0]] = { x: box.x, y: box.y, w: box.w, h: box.h };
        return;
      }
      const rowTotal = sum(ids);
      const gapsTotal = gap * (ids.length - 1);
      const minSum = ids.reduce((total, id) => total + MIN_PX[id].w, 0) + gapsTotal;
      let x = box.x;
      if (box.w >= minSum) {
        const widths = ids.map((id) =>
          Math.max(MIN_PX[id].w, Math.round(((box.w - gapsTotal) * weights[id]) / rowTotal)),
        );
        let excess = widths.reduce((a, b) => a + b, 0) + gapsTotal - box.w;
        while (excess > 0) {
          const flexTotal = ids.reduce((total, id, i) => total + (widths[i] > MIN_PX[id].w ? weights[id] : 0), 0);
          if (flexTotal <= 0) break;
          let changed = false;
          ids.forEach((id, i) => {
            if (widths[i] <= MIN_PX[id].w || excess <= 0) return;
            const cut = Math.min(widths[i] - MIN_PX[id].w, Math.ceil((excess * weights[id]) / flexTotal));
            if (cut > 0) {
              widths[i] -= cut;
              excess -= cut;
              changed = true;
            }
          });
          if (!changed) break;
        }
        ids.forEach((id, index) => {
          geo[id] = { x, y: box.y, w: widths[index], h: box.h };
          x += widths[index] + gap;
        });
      } else {
        ids.forEach((id, index) => {
          const width =
            index === ids.length - 1
              ? box.x + box.w - x
              : Math.round(((box.w - gapsTotal) * weights[id]) / rowTotal);
          geo[id] = { x, y: box.y, w: Math.max(0, width), h: box.h };
          x += width + gap;
        });
      }
    };

    if (left.w > 0) {
      if (topId && bottomIds.length) {
        const leftTotal = weights[topId] + sum(bottomIds);
        const minTop = Math.min(MIN_PX[topId].h, H);
        const minBottom = Math.min(...bottomIds.map((id) => MIN_PX[id].h));
        const usable = H - gap;
        let topH;
        if (minTop + minBottom <= usable) {
          topH = clamp(Math.round((usable * weights[topId]) / leftTotal), minTop, usable - minBottom);
        } else {
          topH = Math.max(1, Math.round((usable * weights[topId]) / leftTotal));
        }
        geo[topId] = { x: left.x, y: 0, w: left.w, h: topH };
        placeRow(bottomIds, { x: left.x, y: topH + gap, w: left.w, h: Math.max(0, H - topH - gap) });
      } else if (topId) {
        geo[topId] = { x: left.x, y: 0, w: left.w, h: H };
      } else if (bottomIds.length) {
        placeRow(bottomIds, left);
      }
    }

    return geo;
  }

  function ensureGeo() {
    const missing = defs.filter((d) => !state.geo[d.id]);
    if (!missing.length) return;
    const auto = buildAutoGeo();
    if (auto) {
      for (const id of allIds) {
        if (!state.geo[id] && auto[id]) state.geo[id] = auto[id];
      }
    }
    const rect = surface.getBoundingClientRect();
    const W = rect.width || 1000;
    const H = rect.height || 640;
    let index = 0;
    for (const d of missing) {
      if (state.geo[d.id]) continue;
      const width = Math.max(MIN_PX[d.id].w, Math.round(W * 0.42));
      const height = Math.max(MIN_PX[d.id].h, Math.round(H * 0.32));
      state.geo[d.id] = {
        x: Math.round((index % 2) * (width + 12)),
        y: Math.round(Math.floor(index / 2) * (height + 12)),
        w: width,
        h: height,
      };
      index += 1;
    }
  }

  function captureGeo() {
    const rect = surface.getBoundingClientRect();
    if (rect.width < 20) return;
    for (const d of defs) {
      if (state.hidden.includes(d.id)) continue;
      if (state.mode === "windows" && state.minimized.includes(d.id)) continue;
      const box = d.el.getBoundingClientRect();
      if (box.width < 5 || box.height < 5) continue;
      state.geo[d.id] = {
        x: Math.round(box.left - rect.left),
        y: Math.round(box.top - rect.top),
        w: Math.round(box.width),
        h: Math.round(box.height),
      };
    }
  }

  /* ── Оконный режим ── */
  function tileWindows() {
    const rect = surface.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 80) return;
    const open = visibleIds();
    if (!open.length) return;
    const cols = open.length <= 1 ? 1 : open.length <= 4 ? 2 : 3;
    const rows = Math.ceil(open.length / cols);
    const gap = 10;
    const pad = 6;
    const w = Math.max(220, (rect.width - pad * 2 - gap * (cols - 1)) / cols);
    const h = Math.max(150, (rect.height - pad * 2 - gap * (rows - 1)) / rows);
    open.forEach((id, index) => {
      const col = index % cols;
      const row = Math.floor(index / cols);
      state.geo[id] = {
        x: Math.round(pad + col * (w + gap)),
        y: Math.round(pad + row * (h + gap)),
        w: Math.round(w),
        h: Math.round(h),
      };
    });
  }

  function syncZ() {
    if (state.mode !== "windows") return;
    for (const d of defs) {
      if (state.hidden.includes(d.id) || state.minimized.includes(d.id)) continue;
      d.el.style.zIndex =
        d.id === activeId
          ? String(zTop + 1)
          : String(10 + state.order.indexOf(d.id));
    }
  }

  function updateSizer() {
    if (state.mode !== "grid" || state.auto) return;
    let maxX = 0;
    let maxY = 0;
    for (const d of defs) {
      if (state.hidden.includes(d.id)) continue;
      const g = state.geo[d.id];
      if (!g) continue;
      maxX = Math.max(maxX, g.x + g.w);
      maxY = Math.max(maxY, g.y + g.h);
    }
    sizer.style.width = `${Math.max(surface.clientWidth, maxX + 14)}px`;
    sizer.style.height = `${Math.max(surface.clientHeight, maxY + 14)}px`;
  }

  function updateEmpty() {
    const anyVisible = visibleIds().length > 0;
    emptyEl.classList.toggle("is-on", !anyVisible);
    emptyEl.textContent =
      state.mode === "windows" && defs.some((d) => state.minimized.includes(d.id))
        ? "Все окна свёрнуты — выберите вкладку сверху или верните блок с нижней панели."
        : "Все блоки убраны — верните их с нижней панели.";
  }

  function renderTabs() {
    tabs.innerHTML = "";
    if (state.mode !== "windows") return;
    const list = state.order
      .map((id) => byId[id])
      .filter((d) => d && !state.hidden.includes(d.id));
    for (const d of list) {
      const minimized = state.minimized.includes(d.id);
      const button = document.createElement("button");
      button.type = "button";
      button.className =
        "dash-tab" +
        (d.id === activeId && !minimized ? " active" : "") +
        (minimized ? " min" : "");
      button.title = `${minimized ? "Развернуть" : "Показать"} «${d.title}»`;
      const icon = document.createElement("span");
      icon.className = "dash-tab-icon";
      icon.textContent = d.icon;
      const label = document.createElement("span");
      label.textContent = d.title;
      button.append(icon, label);
      button.addEventListener("click", () => focusBlock(d.id));
      tabs.appendChild(button);
    }
    if (!list.length) {
      const note = document.createElement("span");
      note.className = "dash-dock-hint";
      note.textContent = "Нет открытых окон";
      tabs.appendChild(note);
    }
  }

  function renderDock() {
    dockChips.innerHTML = "";
    let visibleCount = 0;
    for (const id of state.order) {
      const d = byId[id];
      if (!d) continue;
      const off =
        state.hidden.includes(id) || (state.mode === "windows" && state.minimized.includes(id));
      if (!off) visibleCount += 1;
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "dash-chip" + (off ? " is-off" : "");
      chip.draggable = true;
      chip.title = `${off ? "Вернуть блок" : "Убрать блок"} · можно перетащить на рабочую область`;
      const dot = document.createElement("span");
      dot.className = "dash-dot";
      const label = document.createElement("span");
      label.textContent = d.title;
      const stateIcon = document.createElement("span");
      stateIcon.className = "dash-chip-state";
      stateIcon.textContent = off ? "＋" : "✓";
      chip.append(dot, label, stateIcon);
      chip.addEventListener("click", () => toggleBlock(id));
      chip.addEventListener("dragstart", (event) => {
        blocksDragging = true;
        event.dataTransfer.setData("application/x-mlvis-block", id);
        event.dataTransfer.effectAllowed = "copy";
      });
      chip.addEventListener("dragend", () => {
        blocksDragging = false;
      });
      dockChips.appendChild(chip);
    }
    dockLabel.textContent = `Блоки ${visibleCount}/${state.order.length}`;
    dockChips.append(dockHint);
  }

  /* ── Видимость блоков и вкладки ── */
  function nextVisible(exclude) {
    return (
      defs
        .filter(
          (d) =>
            d.id !== exclude &&
            !state.hidden.includes(d.id) &&
            !state.minimized.includes(d.id),
        )
        .map((d) => d.id)[0] || null
    );
  }

  function showBlock(id) {
    state.hidden = state.hidden.filter((value) => value !== id);
    state.minimized = state.minimized.filter((value) => value !== id);
    activeId = id;
    save();
    apply();
  }

  function hideBlock(id) {
    if (!state.hidden.includes(id)) state.hidden.push(id);
    state.minimized = state.minimized.filter((value) => value !== id);
    if (activeId === id) activeId = nextVisible(id);
    save();
    apply();
  }

  function toggleBlock(id) {
    if (state.hidden.includes(id)) showBlock(id);
    else if (state.mode === "windows" && state.minimized.includes(id)) focusBlock(id);
    else hideBlock(id);
  }

  function focusBlock(id) {
    state.hidden = state.hidden.filter((value) => value !== id);
    state.minimized = state.minimized.filter((value) => value !== id);
    activeId = id;
    zTop += 1;
    save();
    apply();
  }

  function minimizeBlock(id) {
    if (!state.minimized.includes(id)) state.minimized.push(id);
    if (activeId === id) activeId = nextVisible(id);
    save();
    apply();
  }

  function closeBlock(id) {
    if (!state.hidden.includes(id)) state.hidden.push(id);
    state.minimized = state.minimized.filter((value) => value !== id);
    if (activeId === id) activeId = nextVisible(id);
    save();
    apply();
  }

  function swapSlots(first, second) {
    const role = state.roles[first];
    state.roles[first] = state.roles[second];
    state.roles[second] = role;
    const weight = state.weights[first];
    state.weights[first] = state.weights[second];
    state.weights[second] = weight;
  }

  /* ── Перетаскивание и ресайз ── */
  function onGripDown(event, d) {
    if (event.button !== 0) return;
    if (state.mode === "grid" && state.auto) startRoleDrag(event, d);
    else startMove(event, d);
  }

  function startRoleDrag(event, d) {
    event.preventDefault();
    event.stopPropagation();
    const startX = event.clientX;
    const startY = event.clientY;
    let moved = false;
    let targetId = null;
    document.body.classList.add("dash-dragging");

    const clearTarget = () => {
      for (const item of defs) item.el.classList.remove("dash-drop-target");
    };

    const onMove = (event) => {
      if (!moved && Math.hypot(event.clientX - startX, event.clientY - startY) < 6) return;
      if (!moved) {
        moved = true;
        d.el.classList.add("dash-lifted");
      }
      const under = document.elementFromPoint(event.clientX, event.clientY);
      const card = under && under.closest ? under.closest("[data-dash-block]") : null;
      const nextTarget =
        card && card !== d.el && !state.hidden.includes(card.dataset.dashBlock)
          ? card.dataset.dashBlock
          : null;
      if (nextTarget !== targetId) {
        clearTarget();
        targetId = nextTarget;
        if (targetId && byId[targetId]) byId[targetId].el.classList.add("dash-drop-target");
      }
    };

    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      document.body.classList.remove("dash-dragging");
      clearTarget();
      d.el.classList.remove("dash-lifted");
      if (moved && targetId && byId[targetId]) {
        swapSlots(d.id, targetId);
        save();
        apply();
      }
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }

  function startMove(event, d) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    if (state.auto) {
      captureGeo();
      state.auto = false;
      autoBox.checked = false;
      save();
    }
    ensureGeo();
    const g = state.geo[d.id];
    if (!g) return;
    if (state.mode === "windows") {
      activeId = d.id;
      zTop += 1;
      syncZ();
      renderTabs();
    }
    const startX = event.clientX;
    const startY = event.clientY;
    const originX = g.x;
    const originY = g.y;
    document.body.classList.add("dash-dragging");

    const onMove = (event) => {
      let x = originX + event.clientX - startX;
      let y = originY + event.clientY - startY;
      if (state.mode === "windows") {
        x = clamp(x, 0, Math.max(0, surface.clientWidth - g.w));
        y = clamp(y, 0, Math.max(0, surface.clientHeight - g.h));
      } else {
        x = Math.max(0, x);
        y = Math.max(0, y);
      }
      g.x = Math.round(x);
      g.y = Math.round(y);
      d.el.style.left = `${g.x}px`;
      d.el.style.top = `${g.y}px`;
      if (state.mode === "grid") updateSizer();
    };

    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      document.body.classList.remove("dash-dragging");
      save();
      apply();
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }

  function applyWeightFactor(id, factor, baseWeights) {
    const visible = visibleIds();
    if (!visible.includes(id)) return;
    const total = visible.reduce((sum, key) => sum + baseWeights[key], 0);
    const base = baseWeights[id];
    if (total <= 0 || base <= 0) return;
    const others = visible.filter((key) => key !== id);
    const minOthers = others.reduce((sum, key) => sum + MIN_WEIGHT[key], 0);
    const target = clamp(base * factor, MIN_WEIGHT[id], Math.max(MIN_WEIGHT[id], total - minOthers));
    const restOld = total - base;
    const restNew = total - target;
    if (restOld <= 0) return;
    for (const key of others) {
      state.weights[key] = Math.max(
        MIN_WEIGHT[key],
        (baseWeights[key] * restNew) / restOld,
      );
    }
    state.weights[id] = target;
    const geo = buildAutoGeo();
    if (geo) {
      Object.assign(state.geo, geo);
      applyGeo();
    }
  }

  function startResize(event, d) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    const fit = state.mode === "grid" && state.auto;
    const startX = event.clientX;
    const startY = event.clientY;
    let baseWeights = null;
    let box = null;
    let startW = MIN_PX[d.id].w;
    let startH = MIN_PX[d.id].h;
    if (fit) {
      box = d.el.getBoundingClientRect();
      baseWeights = { ...state.weights };
    } else {
      if (state.auto) {
        state.auto = false;
        autoBox.checked = false;
      }
      ensureGeo();
      const startGeo = state.geo[d.id];
      if (startGeo) {
        startW = startGeo.w;
        startH = startGeo.h;
      }
    }
    document.body.classList.add("dash-dragging");

    const onMove = (event) => {
      const dx = event.clientX - startX;
      const dy = event.clientY - startY;
      if (fit) {
        if (!box || box.width < 5 || box.height < 5) return;
        const area =
          ((box.width + dx) * (box.height + dy)) / (box.width * box.height);
        const factor = clamp(Math.pow(Math.max(0.08, area), 0.9), 0.15, 6);
        applyWeightFactor(d.id, factor, baseWeights);
        return;
      }
      const g = state.geo[d.id];
      if (!g) return;
      g.w = Math.max(MIN_PX[d.id].w, Math.round(startW + dx));
      g.h = Math.max(MIN_PX[d.id].h, Math.round(startH + dy));
      if (state.mode === "windows") {
        g.w = Math.min(g.w, Math.max(MIN_PX[d.id].w, surface.clientWidth - g.x));
        g.h = Math.min(g.h, Math.max(MIN_PX[d.id].h, surface.clientHeight - g.y));
      }
      d.el.style.width = `${g.w}px`;
      d.el.style.height = `${g.h}px`;
      if (state.mode === "grid") updateSizer();
    };

    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      document.body.classList.remove("dash-dragging");
      save();
      apply();
    };

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  }

  /* ── Панель блоков: перетаскивание на рабочую область ── */
  surface.addEventListener("dragover", (event) => {
    if (!Array.from(event.dataTransfer?.types || []).includes("application/x-mlvis-block")) {
      return;
    }
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
    surface.classList.add("dash-drop");
  });
  surface.addEventListener("dragleave", (event) => {
    if (!surface.contains(event.relatedTarget)) surface.classList.remove("dash-drop");
  });
  surface.addEventListener("drop", (event) => {
    const id = event.dataTransfer.getData("application/x-mlvis-block");
    if (!id || !byId[id]) return;
    event.preventDefault();
    surface.classList.remove("dash-drop");

    const under = document.elementFromPoint(event.clientX, event.clientY);
    const target = under && under.closest ? under.closest("[data-dash-block]") : null;
    const targetId =
      target && target.dataset.dashBlock !== id && !state.hidden.includes(target.dataset.dashBlock)
        ? target.dataset.dashBlock
        : null;

    state.hidden = state.hidden.filter((value) => value !== id);
    state.minimized = state.minimized.filter((value) => value !== id);
    activeId = id;

    if (state.mode === "grid" && state.auto) {
      if (targetId) swapSlots(id, targetId);
    } else {
      if (state.mode === "windows" && state.auto) {
        state.auto = false;
        autoBox.checked = false;
      }
      ensureGeo();
      const rect = surface.getBoundingClientRect();
      const g = state.geo[id] || { w: 400, h: 300 };
      g.x = Math.max(0, Math.round(event.clientX - rect.left + surface.scrollLeft - 70));
      g.y = Math.max(0, Math.round(event.clientY - rect.top + surface.scrollTop - 16));
      state.geo[id] = g;
    }
    save();
    apply();
  });

  /* ── Перерисовка графиков после изменения геометрии ── */
  let refreshQueued = false;
  let selfResize = false;
  function refreshCharts() {
    if (refreshQueued) return;
    refreshQueued = true;
    requestAnimationFrame(() => {
      refreshQueued = false;
      selfResize = true;
      window.dispatchEvent(new Event("resize"));
      selfResize = false;
    });
  }

  let layoutFrame = 0;
  function scheduleLayout() {
    if (layoutFrame) return;
    layoutFrame = requestAnimationFrame(() => {
      layoutFrame = 0;
      if (!view.classList.contains("active")) return;
      if (state.mode === "windows" && state.auto) {
        tileWindows();
        applyGeo();
        syncZ();
        refreshCharts();
      } else if (state.mode === "grid" && state.auto) {
        const geo = buildAutoGeo();
        if (geo) {
          Object.assign(state.geo, geo);
          applyGeo();
          refreshCharts();
        }
      } else if (state.mode === "grid" && !state.auto) {
        updateSizer();
      }
    });
  }

  window.addEventListener("resize", () => {
    if (selfResize) return;
    scheduleLayout();
  });
  new ResizeObserver(() => {
    if (!view.classList.contains("active")) return;
    scheduleLayout();
  }).observe(surface);
  new MutationObserver(() => {
    if (!view.classList.contains("active")) return;
    requestAnimationFrame(() => {
      if (state.mode === "windows" && state.auto) {
        tileWindows();
        applyGeo();
        syncZ();
      } else if (state.mode === "grid" && state.auto) {
        const geo = buildAutoGeo();
        if (geo) {
          Object.assign(state.geo, geo);
          applyGeo();
        }
      }
      refreshCharts();
    });
  }).observe(view, { attributes: true, attributeFilter: ["class"] });

  /* ── Старт ── */
  apply();
  requestAnimationFrame(() => {
    apply();
    refreshCharts();
  });
})();
