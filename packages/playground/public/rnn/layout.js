// ============================================================
// layout.js — композиция экрана: какие панели показывать и где они стоят
// ============================================================
// Модуль чистый: без DOM, только расчёты. Поэтому его можно проверить тестами.
// Принцип: панели занимают место по содержимому, таблица центрируется в
// своей колонке, а свободное место уходит промежуткам и растягиваемым
// блокам (кривым) — пустоты под таблицей не остаётся.

export const CELL = {
  minW: 20,
  maxW: 130,
  minH: 15,
  maxH: 64, // насколько высокой может быть ячейка, прежде чем это уже не таблица
  gap: 14,
  sideMin: 220,
  sideMax: 360,
  titleH: 17, // строка заголовка панели
  headerH: 16, // строка подписей столбцов
  labelW: 46,
};

/** Размер ячейки по содержимому: ячейка не растягивается и не сжимается. */
export function fitCell(availW, availH, rows, cols, opts = {}) {
  const minW = opts.minW ?? CELL.minW;
  const maxW = opts.maxW ?? CELL.maxW;
  const minH = opts.minH ?? CELL.minH;
  const maxH = opts.maxH ?? CELL.maxH;
  const cellW = Math.max(minW, Math.min(maxW, availW / Math.max(1, cols)));
  const cellH = Math.max(minH, Math.min(maxH, availH / Math.max(1, rows)));
  return { cellW, cellH };
}

/**
 * Раскладка панелей. Панели с side='main' занимают левую колонку, с side='side'
 * — правую. Высота ячейки считается так, чтобы основная колонка заняла всю
 * высоту; свободное место уходит промежуткам, а в правой колонке — растягиваемым
 * блокам (кривым).
 */
export function composePanels(panels, area) {
  const main = panels.filter((p) => p.side !== "side");
  const side = panels.filter((p) => p.side === "side");
  const hasSide = side.length > 0;
  const sideW = hasSide
    ? Math.max(CELL.sideMin, Math.min(CELL.sideMax, Math.round(area.w * 0.3)))
    : 0;
  const mainW = area.w - (hasSide ? sideW + CELL.gap : 0);

  const placed = [];
  // Подбор высоты ячейки для колонки: сначала считаем, потом, если не
  // помещается даже минимальная ячейка, отказываемся от необязательных панелей.
  const fit = (list) => {
    let keep = [...list];
    for (let guard = 0; guard < 100; guard++) {
      const rows = keep.reduce((sum, p) => sum + p.rows, 0);
      const fixed =
        keep.length * (CELL.titleH + CELL.headerH) + Math.max(0, keep.length - 1) * CELL.gap;
      const cellH = Math.max(
        CELL.minH,
        Math.min(CELL.maxH, rows > 0 ? (area.h - fixed) / rows : CELL.minH),
      );
      const total = rows * cellH + fixed;
      if (total <= area.h + 0.5) return { keep, cellH };
      const victim = [...keep].reverse().find((p) => p.optional);
      if (!victim) return { keep, cellH };
      keep = keep.filter((p) => p !== victim);
    }
    return { keep, cellH: CELL.minH };
  };

  const stack = (list, x, width) => {
    if (!list.length) return;
    const { keep, cellH } = fit(list);
    const natural = keep.reduce((sum, p) => sum + p.rows * cellH + CELL.titleH + CELL.headerH, 0);
    const room = area.h - natural;
    const gaps = keep.length > 1 ? Math.max(CELL.gap, Math.min(CELL.gap * 2.5, room / (keep.length - 1))) : 0;
    let y = area.y;
    for (const panel of keep) {
      const h = panel.rows * cellH + CELL.titleH + CELL.headerH;
      placed.push({
        ...panel,
        x,
        y,
        w: width,
        h,
        cellW: Math.min(
          CELL.maxW,
          Math.max(CELL.minW, (width - CELL.labelW) / Math.max(1, panel.cols)),
        ),
        cellH,
      });
      y += h + gaps;
    }
    // Растягиваемый блок (кривая) забирает остаток высоты колонки.
    const last = placed[placed.length - 1];
    const lastPanel = keep[keep.length - 1];
    if (last && lastPanel && lastPanel.stretch) {
      last.h += Math.max(0, area.h - (last.y + last.h - area.y));
    }
  };

  stack(main, area.x, mainW);
  if (hasSide) stack(side, area.x + mainW + CELL.gap, sideW);

  const cellH = main.length ? fit(main).cellH : fit(side).cellH;
  return { panels: placed, cellW: CELL.maxW, cellH, mainW, sideW, area };
}

/** Панель и ячейка под точкой. */
export function hitPanel(layout, x, y) {
  for (const panel of layout.panels) {
    if (x < panel.x || x > panel.x + panel.w) continue;
    if (y < panel.y || y > panel.y + panel.h) continue;
    const gridX = panel.x + CELL.labelW + gridOffset(panel);
    const gridY = panel.y + CELL.titleH + CELL.headerH;
    const col = Math.floor((x - gridX) / panel.cellW);
    const row = Math.floor((y - gridY) / panel.cellH);
    const inside = col >= 0 && col < panel.cols && row >= 0 && row < panel.rows;
    return { panel, row: inside ? row : null, col: inside ? col : null, inside };
  }
  return null;
}

/** Отступ таблицы внутри панели: короткая таблица центрируется по ширине. */
export function gridOffset(panel) {
  const tableW = panel.cellW * panel.cols;
  const free = panel.w - CELL.labelW - tableW;
  return free > 0 ? free / 2 : 0;
}

/** Числовые ячейки панели в координатах холста (для подсветки). */
export function cellRect(panel, row, col) {
  return {
    x: panel.x + CELL.labelW + gridOffset(panel) + col * panel.cellW,
    y: panel.y + CELL.titleH + CELL.headerH + row * panel.cellH,
    w: panel.cellW,
    h: panel.cellH,
  };
}
