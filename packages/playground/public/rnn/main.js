// ============================================================
// main.js — «Рекуррентные сети: числа и блоки»
// ============================================================
// Один экран: слева управление, по центру числовые таблицы, справа числа и
// объяснения. Верхних вкладок нет: виды и объяснения открывает меню правой
// кнопки; список объяснений привязан к тому, под чем стоит курсор.

import { MESSAGES, EXPLANATIONS, EXPLANATION_TITLES, FORMULAS, EXPLANATION_KEYS } from "./i18n.js";
import {
  RecurrentEngine,
  DEFAULT_CONFIG,
  TASK_DESCRIPTIONS,
  vocabOf,
  gateLabels,
  memoryChannelLabel,
} from "./engine.js";
import { drawView, hitPanel } from "./draw.js";
import { explanationTarget as targetFor } from "./target.js";

const embedded = document.documentElement.classList.contains("embedded");
const $ = (id) => document.getElementById(id);

let locale = "ru";
let M = { ...MESSAGES.ru, locale: "ru" };
const engine = new RecurrentEngine(DEFAULT_CONFIG);

let mode = "tape";
let selectedStep = 0;
let focus = null; // { panelId, row, col } — что выбрано на холсте
let layout = null; // последняя раскладка панелей
let inspectorView = "numbers"; // numbers | explanation
let explanationKey = "cellLstm";
let builtExplanation = null; // для какого ключа собрано объяснение
let playing = false;
let stepsPerFrame = 2;
let showNumbers = true;
let showMemory = true;
let showHighlight = true;
let lastPaint = 0;
let lastFrame = 0;
let lastHeaderStep = -1;

const MODES = [
  { id: "tape", labelKey: "modeTape" },
  { id: "gates", labelKey: "modeGates" },
  { id: "wxh", labelKey: "modeWxh" },
  { id: "whh", labelKey: "modeWhh" },
  { id: "metrics", labelKey: "modeMetrics" },
  { id: "vectors", labelKey: "modeVectors" },
  { id: "curves", labelKey: "modeCurves" },
];

const PRESETS = {
  vanish: {
    cell: "rnn", task: "delay", hidden: 12, seqLen: 12, lag: 6, bptt: 12,
    lr: 0.01, clip: 0, optimizer: "sgd", activation: "tanh", forgetBias: 0, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
  lstm: {
    cell: "lstm", task: "delay", hidden: 12, seqLen: 12, lag: 6, bptt: 12,
    lr: 0.01, clip: 1, optimizer: "adam", activation: "tanh", forgetBias: 1, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
  gru: {
    cell: "gru", task: "first", hidden: 12, seqLen: 14, lag: 6, bptt: 14,
    lr: 0.01, clip: 1, optimizer: "adam", activation: "tanh", forgetBias: 0, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
  counter: {
    cell: "lstm", task: "counter", hidden: 12, seqLen: 14, lag: 5, bptt: 14,
    lr: 0.015, clip: 1, optimizer: "adam", activation: "tanh", forgetBias: 1, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
  language: {
    cell: "lstm", task: "language", hidden: 24, seqLen: 24, lag: 5, bptt: 24,
    lr: 0.015, clip: 1, optimizer: "adam", activation: "tanh", forgetBias: 1, seed: 7,
    batch: 1, weightDecay: 0, gradNoise: 0, lrSchedule: "constant",
  },
};
let activePreset = "lstm";

const PARAMS = [
  { key: "hidden", type: "range", min: 2, max: 48, step: 2, digits: 0, rebuild: true },
  { key: "seqLen", type: "range", min: 4, max: 24, step: 1, digits: 0, rebuild: true },
  { key: "lag", type: "range", min: 1, max: 20, step: 1, digits: 0, rebuild: true },
  { key: "bptt", type: "range", min: 1, max: 24, step: 1, digits: 0, rebuild: true },
  { key: "lr", type: "log", min: -4, max: -0.3, step: 0.05, digits: 4 },
  { key: "clip", type: "range", min: 0, max: 5, step: 0.25, digits: 2 },
  { key: "batch", type: "range", min: 1, max: 16, step: 1, digits: 0 },
  { key: "weightDecay", type: "number", min: 0, max: 0.5, step: 0.01, digits: 3 },
  { key: "gradNoise", type: "number", min: 0, max: 0.05, step: 0.001, digits: 4 },
  { key: "scheduleSteps", type: "number", min: 50, max: 3000, step: 50, digits: 0 },
  { key: "forgetBias", type: "number", min: 0, max: 2, step: 0.5, digits: 1 },
  { key: "seed", type: "number", min: 0, max: 99999, step: 1, digits: 0, rebuild: true },
  { key: "optimizer", type: "select", options: ["adam", "sgd"] },
  { key: "activation", type: "select", options: ["tanh", "relu"] },
  { key: "lrSchedule", type: "select", options: ["constant", "cosine"] },
];

// ===================== Локализация =====================

function setLocale(next) {
  locale = next;
  M = { ...MESSAGES[next], locale: next };
  document.documentElement.lang = next;
  document.querySelectorAll("[data-lang]").forEach((b) => b.classList.toggle("active", b.dataset.lang === next));
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n;
    if (M[key]) el.textContent = M[key];
  });
  buildPresets();
  buildSegments();
  buildParams();
  buildDisplayChecks();
  syncRunControls();
  postHeader(true);
  paint();
}

// ===================== Панели управления =====================

function buildPresets() {
  const box = $("presetList");
  box.innerHTML = "";
  for (const p of M.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn" + (activePreset === p.id ? " active" : "");
    btn.textContent = p.label;
    btn.addEventListener("click", () => applyPreset(p.id));
    box.append(btn);
  }
}

function buildSegments() {
  const cells = $("cellChips");
  cells.innerHTML = "";
  for (const key of ["rnn", "lstm", "gru"]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "seg-btn" + (engine.config.cell === key ? " active" : "");
    b.textContent = M.cells[key];
    b.addEventListener("click", () => {
      activePreset = null;
      engine.setConfig({ cell: key });
      afterModelChange();
    });
    cells.append(b);
  }
  const tasks = $("taskChips");
  tasks.innerHTML = "";
  for (const key of ["delay", "parity", "first", "counter", "language"]) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "seg-btn" + (engine.config.task === key ? " active" : "");
    b.textContent = M.tasks[key];
    b.addEventListener("click", () => {
      activePreset = null;
      engine.setConfig({ task: key });
      afterModelChange();
    });
    tasks.append(b);
  }
  $("taskDesc").textContent = TASK_DESCRIPTIONS[engine.config.task][locale];
}

function paramLabel(key) {
  const names = {
    hidden: M.hidden, seqLen: M.seqLen, lag: M.lag, bptt: M.bptt, lr: M.lr,
    clip: M.clip, batch: M.batch, weightDecay: M.weightDecay, gradNoise: M.gradNoise,
    scheduleSteps: M.scheduleSteps, forgetBias: M.forgetBias, seed: M.seed,
    optimizer: M.optimizer, activation: M.activation, lrSchedule: M.schedule,
  };
  return names[key] || key;
}

function paramValue(key, def) {
  const v = engine.config[key];
  if (def.type === "log") return Number(v).toFixed(def.digits);
  if (def.type === "range" || def.type === "number") return Number(v).toFixed(def.digits);
  if (key === "lrSchedule") return v === "cosine" ? M.cosine : M.constant;
  return String(v);
}

function buildParams() {
  const box = $("params");
  box.innerHTML = "";
  for (const def of PARAMS) {
    const wrap = document.createElement("div");
    wrap.className = "param";
    const label = document.createElement("label");
    const name = document.createElement("span");
    name.textContent = paramLabel(def.key);
    const value = document.createElement("b");
    value.textContent = paramValue(def.key, def);
    label.append(name, value);
    wrap.append(label);

    if (def.type === "select") {
      const sel = document.createElement("select");
      for (const opt of def.options) {
        const o = document.createElement("option");
        o.value = opt;
        o.textContent = opt === "constant" ? M.constant : opt === "cosine" ? M.cosine : opt;
        sel.append(o);
      }
      sel.value = engine.config[def.key];
      sel.addEventListener("change", () => {
        activePreset = null;
        engine.setConfig({ [def.key]: sel.value });
        afterModelChange();
      });
      wrap.append(sel);
    } else if (def.type === "number") {
      const num = document.createElement("input");
      num.type = "number";
      num.min = String(def.min);
      num.max = String(def.max);
      num.step = String(def.step);
      num.value = String(engine.config[def.key]);
      num.addEventListener("change", () => {
        const v = Math.max(def.min, Math.min(def.max, Number(num.value) || 0));
        activePreset = null;
        engine.setConfig({ [def.key]: v });
        afterModelChange();
      });
      wrap.append(num);
    } else {
      const range = document.createElement("input");
      range.type = "range";
      range.min = String(def.min);
      range.max = String(def.max);
      range.step = String(def.step);
      const current = def.type === "log" ? Math.log10(engine.config[def.key]) : engine.config[def.key];
      range.value = String(current);
      range.addEventListener("input", () => {
        const raw = Number(range.value);
        const v = def.type === "log" ? Math.pow(10, raw) : raw;
        activePreset = null;
        engine.setConfig({ [def.key]: v });
        value.textContent = paramValue(def.key, def);
        if (def.rebuild) afterModelChange();
        else {
          engine.inspect();
          paint();
        }
      });
      wrap.append(range);
    }
    box.append(wrap);
  }
}

function buildDisplayChecks() {
  const box = $("displayChecks");
  box.innerHTML = "";
  const items = [
    { key: "showNumbers", label: M.showNumbers, get: () => showNumbers, set: (v) => { showNumbers = v; } },
    { key: "showMemory", label: M.showMemory, get: () => showMemory, set: (v) => { showMemory = v; } },
    { key: "showHighlight", label: M.showHighlight, get: () => showHighlight, set: (v) => { showHighlight = v; } },
  ];
  for (const item of items) {
    const label = document.createElement("label");
    label.className = "check";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = item.get();
    input.addEventListener("change", () => {
      item.set(input.checked);
      paint();
    });
    const span = document.createElement("span");
    span.textContent = item.label;
    label.append(input, span);
    box.append(label);
  }
}

function syncRunControls() {
  const box = $("runParams");
  box.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "param";
  const label = document.createElement("label");
  const name = document.createElement("span");
  name.textContent = M.stepsPerFrame;
  const value = document.createElement("b");
  value.textContent = String(stepsPerFrame);
  label.append(name, value);
  const range = document.createElement("input");
  range.type = "range";
  range.min = "1";
  range.max = "20";
  range.step = "1";
  range.value = String(stepsPerFrame);
  range.addEventListener("input", () => {
    stepsPerFrame = Number(range.value);
    value.textContent = String(stepsPerFrame);
  });
  wrap.append(label, range);
  box.append(wrap);
  $("btnRun").textContent = playing ? M.pause : M.run;
}

function afterModelChange() {
  buildPresets();
  buildSegments();
  buildParams();
  engine.inspect();
  selectedStep = 0;
  focus = null;
  paint();
}

function applyPreset(id) {
  activePreset = id;
  Object.assign(engine.config, PRESETS[id]);
  engine.config = { ...engine.config };
  engine.reset();
  selectedStep = 0;
  focus = null;
  buildPresets();
  buildSegments();
  buildParams();
  engine.inspect();
  paint();
}

// ===================== Отрисовка =====================

function postHeader(force = false) {
  if (!embedded || (!force && lastHeaderStep === engine.step)) return;
  lastHeaderStep = engine.step;
  window.parent.postMessage(
    {
      type: "ml-vis:header",
      title: M.title,
      badge: `${M.cells[engine.config.cell]} · ${M.statusStep} ${engine.step}`,
    },
    "*",
  );
}

function fmt(v, digits = 3) {
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 0.001) return v.toExponential(1);
  return v.toFixed(digits);
}

function paintStatus(last) {
  $("badgeStep").innerHTML = `${M.statusStep} <b>${engine.step}</b>`;
  $("badgeCell").textContent = M.cells[engine.config.cell];
  const modeLabel = MODES.find((m) => m.id === mode);
  $("badgeMode").textContent = modeLabel ? M[modeLabel.labelKey] : "";
  if (!last) {
    $("badgeLoss").textContent = `${M.statusLoss} —`;
    $("badgeAcc").textContent = `${M.statusAcc} —`;
    $("badgeNorm").textContent = `${M.statusNorm} —`;
    $("badgeHorizon").textContent = `${M.statusHorizon} —`;
    $("badgeVanish").textContent = `${M.statusVanish} —`;
    return;
  }
  $("badgeLoss").innerHTML = `${M.statusLoss} <b>${fmt(last.loss)}</b>`;
  $("badgeAcc").innerHTML = `${M.statusAcc} <b>${Math.round(last.acc * 100)}%</b>`;
  $("badgeNorm").innerHTML = `${M.statusNorm} <b>${fmt(last.gradNorm, 4)}</b>`;
  const infl = last.influence;
  const base = infl[0] || 1;
  let horizon = 0;
  for (let t = 0; t < infl.length; t++) if (infl[t] > base * 0.05) horizon = t;
  $("badgeHorizon").innerHTML = `${M.statusHorizon} <b>${horizon}</b>`;
  let vanish = 0;
  for (let t = 0; t < last.dhMag.length; t++) if (last.dhMag[t] < 1e-4) vanish++;
  const pct = Math.round((vanish / Math.max(1, last.dhMag.length)) * 100);
  const vb = $("badgeVanish");
  vb.innerHTML = `${M.statusVanish} <b>${pct}%</b>`;
  vb.classList.toggle("warn", pct > 40);
  vb.classList.toggle("good", pct <= 10);
  postHeader();
}

/** Простое описание текущего шага — без терминов. */
function plainSummary(last, step) {
  const s = last.states[step];
  const parts = [];
  parts.push(`${M.summaryInput}: ${last.sample.inputSymbols[step] ?? "—"}.`);
  if (last.sample.mask[step] > 0) {
    const ok = s.pred === s.target;
    parts.push(`${M.summaryWait}: ${last.sample.targetSymbols[step] ?? "—"}; ${M.summaryAnswer}: ${last.sample.vocab[s.pred] ?? "—"} — ${ok ? M.summaryRight : M.summaryWrong}.`);
  } else {
    parts.push(M.summaryNoTarget);
  }
  const taskText = {
    delay: M.summaryDelay,
    parity: M.summaryParity,
    first: M.summaryFirst,
    counter: M.summaryCounter,
    language: M.summaryLanguage,
  }[engine.config.task];
  if (taskText) parts.push(taskText);
  const base = last.influence[0] || 1;
  const ratio = last.influence[step] / base;
  if (ratio > 0.5) parts.push(M.summaryKeeps);
  else if (ratio < 0.05) parts.push(M.summaryForgets);
  else parts.push(M.summaryWeak);
  return parts.join(" ");
}

/** Числа выбранного шага: векторы h и c, ворота, выход, метрики. */
function paintNumbers() {
  const body = $("inspectorBody");
  const last = engine.last;
  $("inspTitle").textContent = M.inspector;
  if (!last) {
    $("inspBadge").textContent = "—";
    body.innerHTML = `<p class="plain">${M.statusNoData}</p>`;
    return;
  }
  const T = last.states.length;
  const step = Math.max(0, Math.min(T - 1, selectedStep));
  const s = last.states[step];
  $("inspBadge").textContent = `${M.inspectorStep} ${step}`;

  const section = (title) => {
    const sec = document.createElement("div");
    sec.className = "insp-section";
    const h = document.createElement("h3");
    h.textContent = title;
    sec.append(h);
    body.append(sec);
    return sec;
  };
  const kv = (parent, key, value) => {
    const row = document.createElement("div");
    row.className = "kv";
    const a = document.createElement("span");
    a.textContent = key;
    const b = document.createElement("b");
    b.textContent = value;
    row.append(a, b);
    parent.append(row);
  };
  const vector = (parent, values, prefix) => {
    const grid = document.createElement("div");
    grid.className = "num-grid";
    values.forEach((v, j) => {
      const cell = document.createElement("div");
      cell.className = "num-cell";
      cell.textContent = fmt(v, 3);
      const tag = document.createElement("span");
      tag.textContent = `${prefix}${j}`;
      cell.append(tag);
      grid.append(cell);
    });
    parent.append(grid);
  };

  body.innerHTML = "";
  const plain = section(M.summaryTitle);
  const p = document.createElement("p");
  p.className = "plain";
  p.textContent = plainSummary(last, step);
  plain.append(p);

  const hSec = section(M.vectorH);
  vector(hSec, s.h, "h");
  const cSec = section(M.vectorC);
  vector(cSec, s.c, "c");

  const gSec = section(M.gates);
  const gl = gateLabels(engine.config.cell, locale);
  for (const [key, arr] of Object.entries(s.gates)) {
    if (key === "c") continue;
    let mean = 0;
    for (let j = 0; j < arr.length; j++) mean += arr[j];
    kv(gSec, gl[key] || key, fmt(mean / arr.length, 3));
  }
  kv(gSec, memoryChannelLabel(engine.config.cell, locale), fmt(Math.sqrt(s.c.reduce((a, v) => a + v * v, 0)), 3));

  const oSec = section(M.output);
  const vocab = last.sample.vocab;
  const pairs = vocab
    .map((sym, i) => ({ sym, p: s.probs[i], target: s.target === i }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 8);
  for (const item of pairs) {
    const row = document.createElement("div");
    row.className = "prob-row";
    const name = document.createElement("span");
    name.className = "prob-name";
    name.textContent = item.target ? `● ${item.sym}` : item.sym;
    const val = document.createElement("span");
    val.className = "prob-val";
    val.textContent = `${Math.round(item.p * 100)}%`;
    row.append(name, val);
    oSec.append(row);
  }

  const mSec = section(`${M.inspectorStep} ${step}`);
  kv(mSec, M.summaryInput, last.sample.inputSymbols[step] ?? "—");
  kv(mSec, M.metricTarget, last.sample.targetSymbols[step] ?? "—");
  kv(mSec, M.metricLoss, fmt(s.loss, 4));
  kv(mSec, M.metricDh, fmt(last.dhMag[step], 5));
  kv(mSec, M.influence, fmt(last.influence[step], 3));
  kv(mSec, M.bptt, last.bpttStart > 0 ? `${last.bpttStart}…${T - 1}` : `${T} (весь)`);
}

/** Объяснение: текст, формула и список всех объяснений. */
function paintExplanation() {
  const body = $("inspectorBody");
  const dict = EXPLANATIONS[locale];
  $("inspTitle").textContent = M.explanation;
  $("inspBadge").textContent = "";
  // Блок объяснения перестраивается только при смене темы: иначе кнопки
  // рассыпаются между кадрами и по ним нельзя нажать.
  if (builtExplanation === explanationKey) return;
  builtExplanation = explanationKey;

  body.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "expl";
  const h = document.createElement("h4");
  h.textContent = explanationTitle(explanationKey);
  wrap.append(h);
  const text = document.createElement("div");
  text.textContent = dict[explanationKey] || "";
  wrap.append(text);
  if (FORMULAS[explanationKey]) {
    const f = document.createElement("code");
    f.className = "formula";
    f.textContent = FORMULAS[explanationKey];
    wrap.append(f);
  }
  body.append(wrap);

  const list = document.createElement("div");
  list.className = "expl-list";
  for (const key of EXPLANATION_KEYS) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "expl-btn" + (key === explanationKey ? " active" : "");
    b.dataset.explanation = key;
    b.textContent = explanationTitle(key);
    list.append(b);
  }
  body.append(list);
}

function explanationTitle(key) {
  return (EXPLANATION_TITLES[locale] || EXPLANATION_TITLES.ru)[key] || key;
}

function paint() {
  const last = engine.last;
  paintStatus(last);
  layout = drawView($("cvMain"), {
    mode,
    engine,
    last,
    step: selectedStep,
    locale,
    M,
    showNumbers,
    showMemory,
    showHighlight,
    focus: showHighlight === false ? null : focus,
  });
  if (inspectorView === "explanation") paintExplanation();
  else paintNumbers();
}

// ===================== Меню правой кнопки =====================

/** Какие объяснения относятся к тому, что под курсором. */
function explanationTarget(hit) {
  return targetFor(hit, { M, cell: engine.config.cell, task: engine.config.task });
}

function menuItem(label, onClick, active = false) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "ctx-item" + (active ? " active" : "");
  b.textContent = label;
  b.addEventListener("click", () => {
    closeMenu();
    onClick();
  });
  return b;
}

function menuGroup(title) {
  const g = document.createElement("div");
  g.className = "ctx-group";
  g.textContent = title;
  return g;
}

function menuSeparator() {
  const sep = document.createElement("div");
  sep.className = "ctx-sep";
  return sep;
}

function openMenu(x, y, hit) {
  const menu = $("ctxMenu");
  menu.innerHTML = "";
  menu.append(menuGroup(M.menuShow));
  for (const m of MODES) {
    menu.append(menuItem(M[m.labelKey], () => setMode(m.id), mode === m.id));
  }
  menu.append(menuSeparator());

  const target = explanationTarget(hit);
  menu.append(menuGroup(target.title ? `${M.menuExplainTarget} ${target.title}` : M.menuExplain));
  for (const key of target.keys) {
    if (!EXPLANATION_KEYS.includes(key)) continue;
    menu.append(menuItem(explanationTitle(key), () => {
      explanationKey = key;
      inspectorView = "explanation";
      builtExplanation = null;
      paint();
    }));
  }
  menu.append(menuItem(M.menuAllExplanations, () => {
    inspectorView = "explanation";
    builtExplanation = null;
    paint();
  }));

  menu.append(menuSeparator());
  menu.append(menuGroup(M.menuNumbers));
  menu.append(menuItem(M.menuCopyStep, () => copyStepNumbers()));
  menu.append(menuItem(M.menuCopyMatrix, () => copyTable(hit)));

  menu.append(menuSeparator());
  menu.append(menuGroup(M.menuActions));
  if (hit && hit.panel && hit.panel.axis === "steps" && hit.row !== null) {
    menu.append(menuItem(M.menuPin, () => {
      selectedStep = hit.row;
      focus = { panelId: hit.panel.id, row: hit.row, col: hit.col };
      paint();
    }));
  }
  menu.append(menuItem(M.menuUnpin, () => {
    selectedStep = 0;
    focus = null;
    paint();
  }));
  menu.append(menuItem(M.menuReset, () => {
    engine.reset();
    engine.inspect();
    focus = null;
    paint();
  }));
  menu.append(menuItem(M.menuExport, () => exportModel()));
  menu.append(menuItem(M.menuImport, () => importModel()));

  menu.hidden = false;
  const wrap = $("canvasWrap").getBoundingClientRect();
  const w = menu.offsetWidth;
  const h = menu.offsetHeight;
  menu.style.left = `${Math.min(Math.max(4, x), Math.max(4, wrap.width - w - 4))}px`;
  menu.style.top = `${Math.min(Math.max(4, y), Math.max(4, wrap.height - h - 4))}px`;
}

function closeMenu() {
  $("ctxMenu").hidden = true;
}

function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text);
}

function copyStepNumbers() {
  const last = engine.last;
  if (!last) return;
  const s = last.states[Math.max(0, Math.min(last.states.length - 1, selectedStep))];
  const payload = {
    step: s.t,
    input: last.sample.inputSymbols[s.t],
    target: last.sample.targetSymbols[s.t],
    loss: s.loss,
    h: Array.from(s.h),
    c: Array.from(s.c),
    gates: Object.fromEntries(Object.entries(s.gates).map(([k, v]) => [k, Array.from(v)])),
    probabilities: Array.from(s.probs),
    dhNorm: last.dhMag[s.t],
    influence: last.influence[s.t],
  };
  copyText(JSON.stringify(payload, null, 2));
}

function copyTable(hit) {
  const last = engine.last;
  if (!last) return;
  const panel = hit && hit.panel;
  const rows = [];
  if (panel && panel.kind === "matrix" || panel && panel.kind === "text") {
    rows.push(["", ...(panel.colLabels ?? [])].map(String));
    for (let r = 0; r < panel.rows; r++) {
      const label = panel.rowLabels ? String(panel.rowLabels[r]) : String(r);
      const values = [];
      for (let c = 0; c < panel.cols; c++) {
        const v = panel.get(r, c);
        values.push(typeof v === "number" ? v.toFixed(6) : String(v));
      }
      rows.push([label, ...values]);
    }
  } else {
    rows.push(["шаг", ...last.states.map((s) => `t${s.t}`)]);
    rows.push(["потеря", ...last.states.map((s) => s.loss.toFixed(6))]);
    rows.push(["предсказание", ...last.states.map((s) => s.pred)]);
    rows.push(["цель", ...last.states.map((s) => s.target)]);
    rows.push(["dL/dh", ...last.dhMag.map((v) => v.toExponential(4))]);
  }
  copyText(rows.map((r) => r.join("\t")).join("\n"));
}

function exportModel() {
  const blob = new Blob([JSON.stringify(engine.exportModel())], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `rnn-${engine.config.cell}-${engine.step}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function importModel() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".json,application/json";
  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        engine.importModel(JSON.parse(String(reader.result)));
        buildSegments();
        buildParams();
        engine.inspect();
        paint();
      } catch (err) {
        window.parent.postMessage({ type: "ml-vis:toast", text: String(err) }, "*");
      }
    };
    reader.readAsText(file);
  });
  input.click();
}

// ===================== Виды и шаги =====================

function setMode(next) {
  mode = next;
  focus = null;
  paint();
}

function stepCount() {
  return engine.last ? engine.last.states.length : 0;
}

// ===================== События =====================

$("langSwitch").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-lang]");
  if (btn) setLocale(btn.dataset.lang);
});

$("btnRun").addEventListener("click", () => {
  playing = !playing;
  $("btnRun").textContent = playing ? M.pause : M.run;
  if (playing) lastFrame = performance.now();
});
$("btnStep").addEventListener("click", () => {
  playing = false;
  $("btnRun").textContent = M.run;
  engine.trainOne();
  paint();
});
$("btnReset").addEventListener("click", () => {
  playing = false;
  $("btnRun").textContent = M.run;
  engine.reset();
  engine.inspect();
  focus = null;
  paint();
});

const canvas = $("cvMain");
canvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const hit = layout ? hitPanel(layout, x, y) : null;
  if (hit && hit.inside && hit.panel.axis === "steps") selectedStep = hit.row;
  focus = hit && hit.inside ? { panelId: hit.panel.id, row: hit.row, col: hit.col } : null;
  openMenu(x, y, hit);
  paint();
});
canvas.addEventListener("click", (e) => {
  const rect = canvas.getBoundingClientRect();
  const hit = layout ? hitPanel(layout, e.clientX - rect.left, e.clientY - rect.top) : null;
  if (!hit || !hit.inside) return;
  if (hit.panel.axis === "steps") selectedStep = hit.row;
  focus = { panelId: hit.panel.id, row: hit.row, col: hit.col };
  paint();
});
document.addEventListener("click", (e) => {
  if (!$("ctxMenu").hidden && !e.target.closest(".ctx-menu")) closeMenu();
});
// Кнопки объяснений: делегирование, поэтому перестройка панели им не мешает.
$("inspectorBody").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-explanation]");
  if (!btn) return;
  explanationKey = btn.dataset.explanation;
  inspectorView = "explanation";
  builtExplanation = null;
  paint();
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
  if (e.code === "Space") {
    e.preventDefault();
    playing = !playing;
    $("btnRun").textContent = playing ? M.pause : M.run;
    if (playing) lastFrame = performance.now();
    return;
  }
  const n = Number(e.key);
  if (n >= 1 && n <= MODES.length) {
    setMode(MODES[n - 1].id);
    return;
  }
  if (e.key === "f" || e.key === "F" || e.key === "а" || e.key === "А") {
    inspectorView = inspectorView === "explanation" ? "numbers" : "explanation";
    builtExplanation = null;
    paint();
    return;
  }
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    const total = stepCount();
    if (!total) return;
    selectedStep = (selectedStep + (e.key === "ArrowRight" ? 1 : -1) + total) % total;
    paint();
  }
});
window.addEventListener("resize", () => paint());

if (embedded) {
  window.addEventListener("message", (e) => {
    if (e.origin !== location.origin || e.source !== window.parent) return;
    const msg = e.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "ml-vis:tab") {
      const found = MODES.find((m) => m.id === msg.id);
      if (found) setMode(found.id);
    }
  });
}

function loop(now) {
  if (playing) {
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    for (let i = 0; i < stepsPerFrame; i++) engine.trainOne();
  }
  if (now - lastPaint > 60) {
    lastPaint = now;
    paint();
  }
  requestAnimationFrame(loop);
}

// Первый кадр: немного обучаем модель, чтобы числа и графики были не пустыми.
setLocale("ru");

const query = location.search || "";
const modeParam = /[?&]mode=([a-z]+)/.exec(query);
if (modeParam && MODES.some((m) => m.id === modeParam[1])) mode = modeParam[1];
const explainParam = /[?&]explain=([a-zA-Z]+)/.exec(query);
if (explainParam && EXPLANATION_KEYS.includes(explainParam[1])) {
  explanationKey = explainParam[1];
  inspectorView = "explanation";
}

for (let i = 0; i < 40; i++) engine.trainOne();
engine.inspect();
paint();
requestAnimationFrame(loop);