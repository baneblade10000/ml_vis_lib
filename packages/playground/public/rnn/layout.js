// ============================================================
// layout.js — композиция экрана: какие панели показывать и где они стоят
// ============================================================
// Модуль чистый: без DOM, только расчёты. Поэтому его можно проверить тестами.
// Принцип: у каждой панели есть своё содержимое (строки и столбцы), и размер
// панели задаётся содержимым, а не растягивается на весь экран. Лишнее место
// уходит на соседние панели, а не на пустые рамки.

export const CELL = {
  minW: 22,
  maxW: 116,
  minH: 15,
  maxH: 40,
  gap: 16,
  sideMin: 210,
  sideMax: 330,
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
 * — правую. Размер ячейки общий для колонки и ограничен сверху и снизу: блок
 * не растягивается. Если содержимое не помещается, ячейка сжимается, затем
 * уходят необязательные панели. Свободное место распределяется промежутками.
 */
export function composePanels(panels, area) {
  const main = panels.filter((p) => p.side !== "side");
  const side = panels.filter((p) => p.side === "side");
  const hasSide = side.length > 0;
  const sideW = hasSide
    ? Math.max(CELL.sideMin, Math.min(CELL.sideMax, Math.round(area.w * 0.3)))
    : 0;
  const mainW = area.w - (hasSide ? sideW + CELL.gap : 0);
  const mainRows = main.reduce((m, p) => Math.max(m, p.rows), 1);
  const mainCols = main.reduce((m, p) => Math.max(m, p.cols), 1);

  // Ячейка считается по ширине без колонки подписей.
  const cell = fitCell(mainW - CELL.labelW, area.h, mainRows, mainCols);

  const heights = (list) =>
    list.reduce((sum, p) => sum + p.rows * cell.cellH + CELL.titleH + CELL.headerH, 0) +
    Math.max(0, list.length - 1) * CELL.gap;

  // Сначала сжимаем ячейку, потом отказываемся от необязательных панелей.
  const kept = { main: [...main], side: [...side] };
  for (let guard = 0; guard < 300; guard++) {
    if (heights(kept.main) <= area.h && heights(kept.side) <= area.h) break;
    if (cell.cellH > CELL.minH) {
      cell.cellH = Math.max(CELL.minH, cell.cellH - 1);
      continue;
    }
    const victim = [...kept.main, ...kept.side].reverse().find((p) => p.optional);
    if (!victim) break;
    if (kept.main.includes(victim)) kept.main = kept.main.filter((p) => p !== victim);
    else kept.side = kept.side.filter((p) => p !== victim);
  }

  const placed = [];
  const stack = (list, x, width) => {
    const natural = list.reduce((sum, p) => sum + p.rows * cell.cellH + CELL.titleH + CELL.headerH, 0);
    const room = area.h - natural;
    const gaps =
      list.length > 1 ? Math.max(CELL.gap, Math.min(CELL.gap * 3, room / (list.length - 1))) : 0;
    let y = area.y;
    for (const panel of list) {
      const h = panel.rows * cell.cellH + CELL.headerH;
      placed.push({
        ...panel,
        x,
        y,
        w: width,
        h,
        cellW: Math.min(
          cell.cellW,
          Math.max(CELL.minW, (width - CELL.labelW) / Math.max(1, panel.cols)),
        ),
        cellH: cell.cellH,
      });
      y += h + gaps;
    }
  };
  stack(kept.main, area.x, mainW);
  if (hasSide) stack(kept.side, area.x + mainW + CELL.gap, sideW);

  return { panels: placed, cellW: cell.cellW, cellH: cell.cellH, mainW, sideW, area };
}

/** Панель и ячейка под точкой. */
export function hitPanel(layout, x, y) {
  for (const panel of layout.panels) {
    if (x < panel.x || x > panel.x + panel.w) continue;
    if (y < panel.y || y > panel.y + panel.h) continue;
    const gridX = panel.x + CELL.labelW;
    const gridY = panel.y + CELL.titleH + CELL.headerH;
    const col = Math.floor((x - gridX) / panel.cellW);
    const row = Math.floor((y - gridY) / panel.cellH);
    const inside = col >= 0 && col < panel.cols && row >= 0 && row < panel.rows;
    return { panel, row: inside ? row : null, col: inside ? col : null, inside };
  }
  return null;
}

/** Числовые ячейки панели в координатах холста (для подсветки). */
export function cellRect(panel, row, col) {
  return {
    x: panel.x + CELL.labelW + col * panel.cellW,
    y: panel.y + CELL.titleH + CELL.headerH + row * panel.cellH,
    w: panel.cellW,
    h: panel.cellH,
  };
}
