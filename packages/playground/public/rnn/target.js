// ============================================================
// target.js — что предложить в меню под тем, что стоит под курсором
// ============================================================
// Модуль чистый: на входе — панель и ячейка, на выходе — список объяснений.
// Так связь «что под курсором → что объяснить» можно проверить тестом.

/** Ключ объяснения для ячейки памяти: РНС, LSTM или GRU. */
export function cellExplanation(cell) {
  if (cell === "lstm") return "cellLstm";
  if (cell === "gru") return "cellGru";
  return "cellRnn";
}

/** Ключ объяснения для задачи. */
export function taskExplanation(task) {
  return {
    delay: "taskDelay",
    parity: "taskParity",
    first: "taskFirst",
    counter: "taskCounter",
    language: "taskLanguage",
  }[task];
}

/** Ключ объяснения для конкретного ворот: f, i, o, z, r. */
export function gateExplanation(gate) {
  return {
    f: "gateForget",
    i: "gateInput",
    o: "gateOutput",
    z: "gateUpdate",
    r: "gateReset",
    g: "gates",
  }[gate] ?? "gates";
}

/**
 * Подсказки для меню по панели под курсором.
 * hit — результат hitPanel: { panel, row, col } либо null.
 */
export function explanationTarget(hit, ctx) {
  const { M, cell, task } = ctx;
  const cellKey = cellExplanation(cell);
  const taskKey = taskExplanation(task);
  if (!hit || !hit.panel) {
    return { title: null, keys: [cellKey, "hiddenState", "vanish", taskKey, "adam"] };
  }
  const p = hit.panel;
  const col = hit.col;
  switch (p.id) {
    case "state":
      return { title: M.panelState, keys: [cellKey, "hiddenState", "vanish", "horizon"] };
    case "cell":
      return { title: M.panelCell, keys: [cellKey, "cellState", "forgetBias"] };
    case "io":
      return { title: M.panelIo, keys: [taskKey, "mask", "softmax"] };
    case "out":
    case "outw":
    case "outb":
      return { title: M.panelOutput, keys: ["softmax", "mask"] };
    case "gates": {
      const gate = col !== null && p.colLabels ? String(p.colLabels[col]) : null;
      return {
        title: gate ? `${M.panelGates}: ${gate}` : M.panelGates,
        keys: [gateExplanation(gate), "gates", cellKey],
      };
    }
    case "gradient":
      return { title: M.panelGradient, keys: ["vanish", "bptt", "window", "clip"] };
    case "memory":
      return { title: M.panelMemory, keys: ["cellState", "horizon", "forgetBias"] };
    case "influence":
      return { title: M.panelInfluence, keys: ["horizon", "vanish"] };
    case "curves":
      return { title: M.panelCurves, keys: ["adam", "schedule", "clip"] };
    case "last":
      return { title: M.panelLast, keys: ["adam", "schedule", "clip"] };
    case "bias":
      return { title: M.panelBias, keys: [cellKey, "forgetBias"] };
    case "vecH":
      return { title: M.vectorH, keys: ["hiddenState", cellKey] };
    case "vecC":
      return { title: M.vectorC, keys: ["cellState", "forgetBias"] };
    case "gatesStep":
      return { title: M.gates, keys: ["gates", cellKey] };
    case "metrics":
      return { title: M.panelMetrics, keys: ["vanish", "clip", "mask"] };
    default:
      if (p.id.startsWith("wxh-")) return { title: M.panelWxh, keys: ["wxh", cellKey, "adam"] };
      if (p.id.startsWith("whh-")) return { title: M.panelWhh, keys: ["whh", "vanish", cellKey] };
      return { title: null, keys: [cellKey, "hiddenState"] };
  }
}
