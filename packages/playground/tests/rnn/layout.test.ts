// Тесты раскладки экрана: панели не растягиваются, ничего не вылезает,
// попадание курсора находит нужную ячейку.
import { describe, expect, it } from "vitest";
import { composePanels, hitPanel, fitCell, CELL } from "../../public/rnn/layout.js";
import { buildPanels } from "../../public/rnn/views.js";
import { RecurrentEngine, DEFAULT_CONFIG } from "../../public/rnn/engine.js";

const area = { x: 0, y: 0, w: 1200, h: 700 };

function panels(...list) {
  return list.map((p) => ({ kind: "matrix", get: () => 0, color: "signed", ...p }));
}

describe("размер ячейки", () => {
  it("ячейка не растягивается выше предела", () => {
    const { cellH } = fitCell(1000, 600, 2, 2);
    expect(cellH).toBeLessThanOrEqual(CELL.maxH);
  });

  it("ячейка не сжимается ниже предела", () => {
    const { cellW } = fitCell(40, 600, 2, 40);
    expect(cellW).toBeGreaterThanOrEqual(CELL.minW);
  });

  it("ячейка не шире предела, даже когда места хватает", () => {
    const { cellW } = fitCell(1000, 600, 4, 8);
    expect(cellW).toBeLessThanOrEqual(CELL.maxW);
    expect(cellW).toBe(125);
  });
});

describe("композиция панелей", () => {
  it("панели не вылезают за область", () => {
    const layout = composePanels(
      panels(
        { id: "a", rows: 12, cols: 12, side: "main" },
        { id: "b", rows: 8, cols: 2, side: "side" },
      ),
      area,
    );
    for (const p of layout.panels) {
      expect(p.x).toBeGreaterThanOrEqual(area.x - 1);
      expect(p.y).toBeGreaterThanOrEqual(area.y - 1);
      expect(p.x + p.w).toBeLessThanOrEqual(area.x + area.w + 1);
      expect(p.y + p.h).toBeLessThanOrEqual(area.y + area.h + 1);
    }
  });

  it("строки не растягиваются: у таблицы из двух строк ячейка не выше предела", () => {
    const layout = composePanels(panels({ id: "a", rows: 2, cols: 4, side: "main" }), area);
    const panel = layout.panels[0];
    expect(panel.cellH).toBeLessThanOrEqual(CELL.maxH);
    expect(panel.h).toBeLessThan(area.h);
  });

  it("узкая боковая колонка не съедает основную", () => {
    const layout = composePanels(
      panels(
        { id: "a", rows: 12, cols: 12, side: "main" },
        { id: "b", rows: 8, cols: 2, side: "side" },
      ),
      area,
    );
    const main = layout.panels.find((p) => p.id === "a");
    const side = layout.panels.find((p) => p.id === "b");
    expect(main.w).toBeGreaterThan(side.w);
    expect(main.x + main.w).toBeLessThanOrEqual(side.x + 1);
  });

  it("при нехватке места необязательные панели уходят", () => {
    const layout = composePanels(
      panels(
        { id: "a", rows: 40, cols: 10, side: "main" },
        { id: "b", rows: 40, cols: 10, side: "main", optional: true },
      ),
      { x: 0, y: 0, w: 600, h: 200 },
    );
    expect(layout.panels.length).toBeLessThan(2);
  });
});

describe("попадание курсора", () => {
  const layout = composePanels(
    panels(
      { id: "a", rows: 10, cols: 5, side: "main" },
      { id: "b", rows: 4, cols: 2, side: "side" },
    ),
    area,
  );

  it("находит панель, строку и столбец", () => {
    const panel = layout.panels.find((p) => p.id === "a");
    const hit = hitPanel(layout, panel.x + CELL.labelW + panel.cellW * 2.5, panel.y + CELL.headerH + panel.cellH * 3.5);
    expect(hit).not.toBeNull();
    expect(hit.panel.id).toBe("a");
    expect(hit.row).toBe(3);
    expect(hit.col).toBe(2);
    expect(hit.inside).toBe(true);
  });

  it("вне панелей попадания нет", () => {
    expect(hitPanel(layout, area.x - 10, area.y - 10)).toBeNull();
  });

  it("заголовок панели не считается ячейкой", () => {
    const panel = layout.panels.find((p) => p.id === "a");
    const hit = hitPanel(layout, panel.x + CELL.labelW + 5, panel.y + 2);
    expect(hit).not.toBeNull();
    expect(hit.inside).toBe(false);
  });
});

describe("содержимое экрана", () => {
  const engine = new RecurrentEngine({ ...DEFAULT_CONFIG, cell: "lstm", task: "delay", hidden: 8, seqLen: 10, lag: 4, bptt: 10 });
  engine.inspect();
  const M = new Proxy({}, { get: (_t, key) => String(key) });
  const ctx = { engine, last: engine.last, M, step: 0, showMemory: true };

  it("в ленте строки — это шаги, а столбцы — нейроны", () => {
    const built = buildPanels("tape", ctx);
    const state = built.find((p) => p.id === "state");
    expect(state.rows).toBe(engine.last.states.length);
    expect(state.cols).toBe(engine.dims.H);
    expect(state.axis).toBe("steps");
  });

  it("в воротах строки — шаги, столбцы — ворота", () => {
    const built = buildPanels("gates", ctx);
    const gates = built.find((p) => p.id === "gates");
    expect(gates.rows).toBe(engine.last.states.length);
    expect(gates.cols).toBe(4);
    expect(gates.colLabels).toEqual(["f", "i", "g", "o"]);
  });

  it("у LSTM рядом с состоянием есть состояние ячейки", () => {
    const built = buildPanels("tape", ctx);
    expect(built.some((p) => p.id === "cell")).toBe(true);
  });

  it("в метриках одна строка на шаг и шесть величин", () => {
    const built = buildPanels("metrics", ctx);
    const metrics = built.find((p) => p.id === "metrics");
    expect(metrics.rows).toBe(engine.last.states.length);
    expect(metrics.cols).toBe(6);
  });

  it("векторы показывают значения выбранного шага", () => {
    const built = buildPanels("vectors", { ...ctx, step: 2 });
    const vec = built.find((p) => p.id === "vecH");
    expect(vec.rows).toBe(engine.dims.H);
    expect(vec.get(0, 0)).toBeCloseTo(engine.last.states[2].h[0], 12);
  });

  it("панели каждого вида собираются без ошибок", () => {
    for (const mode of ["tape", "gates", "wxh", "whh", "metrics", "vectors", "curves"]) {
      const built = buildPanels(mode, ctx);
      expect(built.length, mode).toBeGreaterThan(0);
      for (const p of built) {
        if (p.kind === "curve") continue;
        expect(typeof p.get(0, 0), `${mode}/${p.id}`).not.toBe("undefined");
      }
    }
  });
});
