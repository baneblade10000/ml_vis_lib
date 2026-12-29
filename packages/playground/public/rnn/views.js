// ============================================================
// views.js — содержание экрана: какие таблицы показывать в каждом виде
// ============================================================
// Правило: в одном виде нет двух панелей с одними и теми же числами.
// Основная колонка несёт главные таблицы (состояние, ворота, веса, метрики),
// боковая — то, чего в основной нет: символы и ответы, вероятности выхода,
// кривые. Инспектор справа (в DOM) объясняет, а не повторяет таблицы.

import { gateNames } from "./engine.js";

/** Панель вероятностей выхода для выбранного шага. */
function outputPanel(last, step, M, side = "side") {
  const s = last.states[Math.max(0, Math.min(last.states.length - 1, step))];
  const vocab = last.sample.vocab;
  const pairs = vocab
    .map((sym, i) => ({ sym, p: s.probs[i], target: s.target === i }))
    .sort((a, b) => b.p - a.p)
    .slice(0, Math.min(8, vocab.length));
  return {
    id: "out",
    kind: "matrix",
    title: M.panelOutput,
    side,
    rows: pairs.length,
    cols: 1,
    rowLabels: pairs.map((p) => (p.target ? `● ${p.sym}` : p.sym)),
    colLabels: ["p"],
    get: (r) => pairs[r].p,
    color: (r) => (pairs[r].target ? "target" : "plain"),
    digits: 3,
  };
}

/** Кривая влияния первого символа на состояние. Забирает свободное место. */
function influencePanel(last, M, side = "side") {
  return {
    id: "influence",
    kind: "curve",
    curve: "influence",
    title: M.panelInfluence,
    side,
    rows: last.influence.length,
    cols: 1,
    stretch: true,
  };
}

/** Кривые обучения: потеря, точность, норма градиента. */
function curvesPanel(engine, M, side = "side") {
  return {
    id: "curves",
    kind: "curve",
    curve: "training",
    title: M.panelCurves,
    side,
    rows: 40,
    cols: 1,
    stretch: true,
  };
}

/** Текстовая подсказка: как читать текущий вид. */
function notesPanel(lines, M, title) {
  return {
    id: "notes",
    kind: "text",
    title,
    side: "side",
    align: "left",
    rows: lines.length,
    cols: 1,
    rowLabels: lines.map((_, i) => `${i + 1}`),
    colLabels: [""],
    get: (r) => lines[r],
    mark: () => "plain",
  };
}

/**
 * Поток градиента через время: норма производной по скрытому состоянию и по
 * каждому вороту. Показывает, где градиент затухает.
 */
function gradientPanel(last, M, gateKeys, side = "main") {
  const cols = ["‖∂L/∂h‖", ...gateKeys.map((k) => `∂L/∂${k}`)];
  return {
    id: "gradient",
    kind: "matrix",
    title: M.panelGradient,
    side,
    axis: "steps",
    rows: last.states.length,
    cols: cols.length,
    rowLabels: last.states.map((s) => `t${s.t}`),
    colLabels: cols,
    get: (r, c) => {
      if (c === 0) return last.dhMag[r];
      const perGate = last.dGateMag[r];
      const arr = perGate ? perGate[gateKeys[c - 1]] : null;
      if (!arr) return NaN;
      let sum = 0;
      for (let j = 0; j < arr.length; j++) sum += arr[j] * arr[j];
      return Math.sqrt(sum);
    },
    color: "signed",
    digits: 3,
  };
}

/**
 * Собирает панели для вида. Возвращает массив описаний: что показывать и
 * откуда брать числа.
 */
export function buildPanels(mode, ctx) {
  const { engine, last, M, step } = ctx;
  if (!last) return [];
  const states = last.states;
  const T = states.length;
  const H = states[0].h.length;
  const X = engine.inSize;
  const G = engine.dims.G;
  const gates = gateNames(engine.config.cell);
  const vocab = last.sample.vocab;
  const stepLab = states.map((s) => `t${s.t}`);
  const gateKeys = Object.keys(states[0].gates).filter((k) => k !== "c");

  if (mode === "tape") {
    const panels = [
      {
        id: "state",
        kind: "matrix",
        title: M.panelState,
        side: "main",
        axis: "steps",
        rows: T,
        cols: H,
        rowLabels: stepLab,
        colLabels: Array.from({ length: H }, (_, j) => `h${j}`),
        get: (r, c) => states[r].h[c],
        color: "signed",
        digits: 2,
      },
      gradientPanel(last, M, gateKeys),
      {
        id: "io",
        kind: "text",
        title: M.panelIo,
        side: "side",
        axis: "steps",
        rows: T,
        cols: 3,
        rowLabels: stepLab,
        colLabels: [M.colInput, M.colTarget, M.colAnswer],
        get: (r, c) =>
          c === 0
            ? last.sample.inputSymbols[r] ?? ""
            : c === 1
              ? last.sample.targetSymbols[r] ?? "·"
              : vocab[states[r].pred] ?? "",
        mark: (r, c) =>
          c === 2 && last.sample.mask[r] > 0
            ? states[r].pred === states[r].target
              ? "good"
              : "bad"
            : "plain",
      },
      outputPanel(last, step, M),
      influencePanel(last, M),
    ];
    if (engine.config.cell === "lstm" && ctx.showMemory) {
      panels.splice(1, 0, {
        id: "cell",
        kind: "matrix",
        title: M.panelCell,
        side: "main",
        axis: "steps",
        rows: T,
        cols: H,
        rowLabels: stepLab,
        colLabels: Array.from({ length: H }, (_, j) => `c${j}`),
        get: (r, c) => states[r].c[c],
        color: "signed",
        digits: 2,
        optional: true,
      });
    }
    return panels;
  }

  if (mode === "gates") {
    return [
      {
        id: "gates",
        kind: "matrix",
        title: M.panelGates,
        side: "main",
        axis: "steps",
        rows: T,
        cols: gateKeys.length,
        rowLabels: stepLab,
        colLabels: gateKeys,
        get: (r, c) => {
          const arr = states[r].gates[gateKeys[c]];
          let mean = 0;
          for (let j = 0; j < arr.length; j++) mean += arr[j];
          return mean / arr.length;
        },
        color: (r, c, v) => (gateKeys[c] === "g" ? "signed" : "gate"),
        digits: 2,
      },
      gradientPanel(last, M, gateKeys),
      {
        id: "memory",
        kind: "matrix",
        title: M.panelMemory,
        side: "side",
        axis: "steps",
        rows: T,
        cols: 2,
        rowLabels: stepLab,
        colLabels: ["‖c‖", "среднее"],
        get: (r, c) => {
          const cc = states[r].c;
          if (c === 0) {
            let s = 0;
            for (let j = 0; j < cc.length; j++) s += cc[j] * cc[j];
            return Math.sqrt(s);
          }
          let sum = 0;
          for (let j = 0; j < cc.length; j++) sum += cc[j];
          return sum / cc.length;
        },
        color: "signed",
        digits: 3,
      },
      outputPanel(last, step, M),
      influencePanel(last, M),
    ];
  }

  if (mode === "wxh" || mode === "whh") {
    const recurrent = mode === "whh";
    const m = engine.matrix(recurrent ? "Whh" : "Wxh");
    const cols = recurrent ? m.cols : X;
    const colLabels = recurrent
      ? Array.from({ length: cols }, (_, j) => `h${j}`)
      : vocab.map((v) => v);
    const panels = [];
    for (let g = 0; g < G; g++) {
      panels.push({
        id: `${recurrent ? "whh" : "wxh"}-${gates[g]}`,
        kind: "matrix",
        title: `${recurrent ? M.panelWhh : M.panelWxh}: ${gates[g]}`,
        side: "main",
        rows: H,
        cols,
        rowLabels: Array.from({ length: H }, (_, j) => `h${j}`),
        colLabels,
        get: (r, c) => m.data[(g * H + r) * m.cols + c],
        color: "signed",
        digits: 2,
        optional: g > 0,
      });
    }
    const out = engine.matrix("Why");
    panels.push({
      id: "outw",
      kind: "matrix",
      title: M.panelOutW,
      side: "side",
      rows: out.rows,
      cols: out.cols,
      rowLabels: Array.from({ length: out.rows }, (_, j) => `y${j}`),
      colLabels: Array.from({ length: out.cols }, (_, j) => `h${j}`),
      get: (r, c) => out.data[r * out.cols + c],
      color: "signed",
      digits: 2,
    });
    if (recurrent) {
      const bias = engine.matrix("bh");
      panels.push({
        id: "bias",
        kind: "matrix",
        title: M.panelBias,
        side: "side",
        rows: H,
        cols: G,
        rowLabels: Array.from({ length: H }, (_, j) => `h${j}`),
        colLabels: gates,
        get: (r, c) => bias.data[c * H + r],
        color: "signed",
        digits: 3,
      });
    }
    panels.push(
      notesPanel(
        [
          "строка — скрытый нейрон",
          recurrent
            ? "столбец — предыдущий нейрон"
            : "столбец — символ на входе",
          `блоки строк — ворота: ${gates.join(", ")}`,
          "знак веса — знак влияния",
          "большой вес — сильная связь",
          "цвет: синий — минус, голубой — плюс",
          "у W_hh диагональ — продолжение",
          "собственного состояния нейрона",
          "смещения b — постоянные добавки",
          "смещение забывания держит память",
        ],
        M,
        M.panelHowToRead,
      ),
    );
    return panels;
  }

  if (mode === "metrics") {
    return [
      {
        id: "metrics",
        kind: "matrix",
        title: M.panelMetrics,
        side: "main",
        axis: "steps",
        rows: T,
        cols: 6,
        rowLabels: stepLab,
        colLabels: [M.metricLoss, "p(цель)", "‖∂L/∂h‖", "‖h‖", "‖c‖", "влияние"],
        get: (r, c) => {
          const s = states[r];
          if (c === 0) return s.loss;
          if (c === 1) return s.probs[s.target];
          if (c === 2) return last.dhMag[r];
          if (c === 3) {
            let sum = 0;
            for (let j = 0; j < s.h.length; j++) sum += s.h[j] * s.h[j];
            return Math.sqrt(sum);
          }
          if (c === 4) {
            let sum = 0;
            for (let j = 0; j < s.c.length; j++) sum += s.c[j] * s.c[j];
            return Math.sqrt(sum);
          }
          return last.influence[r];
        },
        color: (r, c, v) => (c === 0 ? "loss" : "signed"),
        digits: 3,
      },
      outputPanel(last, step, M),
      curvesPanel(engine, M),
    ];
  }

  if (mode === "vectors") {
    const s = states[Math.max(0, Math.min(T - 1, step))];
    const panels = [
      {
        id: "vecH",
        kind: "matrix",
        title: `${M.vectorH} · ${M.inspectorStep} ${s.t}`,
        side: "main",
        rows: H,
        cols: 1,
        rowLabels: Array.from({ length: H }, (_, j) => `h${j}`),
        colLabels: ["значение"],
        get: (r) => s.h[r],
        color: "signed",
        digits: 3,
      },
    ];
    if (engine.config.cell === "lstm" && ctx.showMemory) {
      panels.push({
        id: "vecC",
        kind: "matrix",
        title: `${M.vectorC} · ${M.inspectorStep} ${s.t}`,
        side: "main",
        rows: H,
        cols: 1,
        rowLabels: Array.from({ length: H }, (_, j) => `c${j}`),
        colLabels: ["значение"],
        get: (r) => s.c[r],
        color: "signed",
        digits: 3,
        optional: true,
      });
    }
    panels.push({
      id: "gatesStep",
      kind: "matrix",
      title: `${M.gates} · ${M.inspectorStep} ${s.t}`,
      side: "side",
      rows: gateKeys.length,
      cols: 1,
      rowLabels: gateKeys,
      colLabels: ["среднее"],
      get: (r) => {
        const arr = s.gates[gateKeys[r]];
        let mean = 0;
        for (let j = 0; j < arr.length; j++) mean += arr[j];
        return mean / arr.length;
      },
      color: (r, c, v) => (gateKeys[r] === "g" ? "signed" : "gate"),
      digits: 3,
    });
    panels.push(outputPanel(last, step, M));
    panels.push(influencePanel(last, M));
    return panels;
  }

  // curves
  const recent = Math.min(12, engine.histLoss.length);
  const from = engine.histLoss.length - recent;
  return [
    curvesPanel(engine, M, "main"),
    {
      id: "last",
      kind: "matrix",
      title: M.panelLast,
      side: "side",
      rows: Math.max(1, recent),
      cols: 4,
      rowLabels: Array.from({ length: recent }, (_, i) => `${from + i}`),
      colLabels: [M.metricLoss, M.statusAcc, "‖g‖", "lr"],
      get: (r, c) => {
        const i = from + r;
        if (i < 0 || i >= engine.histLoss.length) return NaN;
        if (c === 0) return engine.histLoss[i];
        if (c === 1) return engine.histAcc[i];
        if (c === 2) return engine.histGrad[i] ?? NaN;
        return engine.currentLr();
      },
      color: (r, c, v) => (c === 0 ? "loss" : "signed"),
      digits: 4,
    },
    outputPanel(last, step, M),
  ];
}
