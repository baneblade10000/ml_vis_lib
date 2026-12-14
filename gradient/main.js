/* Градиентные методы на тестовых поверхностях.
   Цвет — только из public/tokens.css: DOM берёт токены из style.css, canvas —
   из palette.js; каждая траектория ссылается на один из общих --nn-class-*. */

'use strict';

import { token, tokenRgb, rgba, rgbCss, mix } from './palette.js';

const $ = id => document.getElementById(id);

/* ---------- Поверхности ---------- */

const SURFACES = {
  rosenbrock: {
    name: 'Розенброк',
    formula: 'f(x, y) = (1 − x)² + 100·(y − x²)²',
    dom: [-2, -1, 2, 3],
    log: true,
    start: [-1.8, 2.4],
    minima: [[1, 1]],
    f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
    g: (x, y) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)],
  },
  rastrigin: {
    name: 'Растригин',
    formula: 'f(x, y) = 20 + x² + y² − 10·(cos 2πx + cos 2πy)',
    dom: [-5.12, -5.12, 5.12, 5.12],
    start: [4.1, 4.6],
    mesh: 400, // частая сетка 3D: период колебаний здесь 1, обычной не хватает
    minima: [[0, 0]],
    f: (x, y) => 20 + x * x + y * y - 10 * (Math.cos(2 * Math.PI * x) + Math.cos(2 * Math.PI * y)),
    g: (x, y) => [2 * x + 20 * Math.PI * Math.sin(2 * Math.PI * x),
                  2 * y + 20 * Math.PI * Math.sin(2 * Math.PI * y)],
  },
  ackley: {
    name: 'Экли',
    formula: 'f = −20·e^(−0.2·r) − e^((cos 2πx + cos 2πy)/2) + e + 20,   r = √((x² + y²)/2)',
    dom: [-5, -5, 5, 5],
    start: [2.7, -3.5],
    minima: [[0, 0]],
    f: (x, y) => {
      const r = Math.sqrt((x * x + y * y) / 2);
      return -20 * Math.exp(-0.2 * r) - Math.exp((Math.cos(2 * Math.PI * x) + Math.cos(2 * Math.PI * y)) / 2) + Math.E + 20;
    },
    g: (x, y) => {
      const r = Math.sqrt((x * x + y * y) / 2);
      const e1 = r > 1e-12 ? 2 * x * Math.exp(-0.2 * r) / r : 0;
      const e2 = r > 1e-12 ? 2 * y * Math.exp(-0.2 * r) / r : 0;
      const w = Math.exp((Math.cos(2 * Math.PI * x) + Math.cos(2 * Math.PI * y)) / 2);
      return [e1 + Math.PI * Math.sin(2 * Math.PI * x) * w, e2 + Math.PI * Math.sin(2 * Math.PI * y) * w];
    },
  },
  himmelblau: {
    name: 'Химмельблау',
    formula: 'f(x, y) = (x² + y − 11)² + (x + y² − 7)²',
    dom: [-5, -5, 5, 5],
    log: true,
    start: [0, -4],
    minima: [[3, 2], [-2.805, 3.131], [-3.779, -3.283], [3.584, -1.848]],
    f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
    g: (x, y) => [4 * x * (x * x + y - 11) + 2 * (x + y * y - 7),
                  2 * (x * x + y - 11) + 4 * y * (x + y * y - 7)],
  },
  goldstein: {
    name: 'Гольдштейн–Прайс',
    formula: 'f(x, y) = [1 + (x + y + 1)²·(19 − 14x + 3x² − 14y + 6xy + 3y²)]·[30 + (2x − 3y)²·(18 − 32x + 12x² + 48y − 36xy + 27y²)]',
    dom: [-2, -2, 2, 2],
    log: true,
    start: [0.2, 0.2],
    minima: [[0, -1]],
    f: (x, y) => {
      const A = 1 + (x + y + 1) ** 2 * (19 - 14 * x + 3 * x * x - 14 * y + 6 * x * y + 3 * y * y);
      const B = 30 + (2 * x - 3 * y) ** 2 * (18 - 32 * x + 12 * x * x + 48 * y - 36 * x * y + 27 * y * y);
      return A * B;
    },
    // f = A·B, поэтому ∇f = B·∇A + A·∇B.
    g: (x, y) => {
      const u = x + y + 1, v = 2 * x - 3 * y;
      const a = 19 - 14 * x + 3 * x * x - 14 * y + 6 * x * y + 3 * y * y;
      const b = 18 - 32 * x + 12 * x * x + 48 * y - 36 * x * y + 27 * y * y;
      const A = 1 + u * u * a, B = 30 + v * v * b;
      const ax = -14 + 6 * (x + y), bx = -32 + 24 * x - 36 * y, by = 48 - 36 * x + 54 * y;
      const Ax = 2 * u * a + u * u * ax;
      const Bx = 4 * v * b + v * v * bx, By = -6 * v * b + v * v * by;
      return [B * Ax + A * Bx, B * Ax + A * By];
    },
  },
  saddle: {
    name: 'x² − y²',
    formula: 'f(x, y) = x² − y²',
    dom: [-2, -2, 2, 2],
    log: false,
    start: [1.4, 0.7],
    minima: [],
    f: (x, y) => x * x - y * y,
    g: (x, y) => [2 * x, -2 * y],
  },
};

/* ---------- Методы ---------- */

const METHODS = [
  {
    id: 'sgd', name: 'Gradient descent', cls: 'm-sgd', dash: [],
    params: [
      { key: 'lr', label: 'скорость η', kind: 'log', options: [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1], def: 0.001 },
      { key: 'momentum', label: 'моментум μ', kind: 'lin', options: [0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99], def: 0 },
    ],
  },
  {
    id: 'adagrad', name: 'Adagrad', cls: 'm-adagrad', dash: [],
    params: [
      { key: 'lr', label: 'скорость η', kind: 'log', options: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1], def: 0.3 },
      { key: 'eps', label: 'ε', kind: 'log', options: [1e-10, 1e-8, 1e-7, 1e-6, 1e-4, 1e-2], def: 1e-8 },
    ],
  },
  {
    id: 'rmsprop', name: 'RMSProp', cls: 'm-rmsprop', dash: [],
    params: [
      { key: 'lr', label: 'скорость η', kind: 'log', options: [0.0001, 0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.3], def: 0.02 },
      { key: 'rho', label: 'коэффициент ρ', kind: 'lin', options: [0.8, 0.85, 0.9, 0.95, 0.99, 0.999], def: 0.9 },
      { key: 'eps', label: 'ε', kind: 'log', options: [1e-10, 1e-8, 1e-7, 1e-6, 1e-4, 1e-2], def: 1e-8 },
    ],
  },
  {
    id: 'adadelta', name: 'Adadelta', cls: 'm-adadelta', dash:[],
    params: [
      { key: 'speed', label: 'множитель скорости', kind: 'lin', options: [0.1, 0.25, 0.5, 1, 1.5, 2, 3], def: 1 },
      { key: 'rho', label: 'коэффициент ρ', kind: 'lin', options: [0.8, 0.85, 0.9, 0.95, 0.99, 0.999], def: 0.95 },
      { key: 'eps', label: 'ε', kind: 'log', options: [1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-2], def: 1e-6 },
    ],
  },
  {
    id: 'adam', name: 'Adam', cls: 'm-adam', dash:[],
    params: [
      { key: 'lr', label: 'скорость η', kind: 'log', options: [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3], def: 0.05 },
      { key: 'beta1', label: 'β₁', kind: 'lin', options: [0.5, 0.7, 0.8, 0.9, 0.95, 0.99], def: 0.9 },
      { key: 'beta2', label: 'β₂', kind: 'lin', options: [0.9, 0.95, 0.99, 0.999, 0.9999], def: 0.999 },
      { key: 'eps', label: 'ε', kind: 'log', options: [1e-10, 1e-8, 1e-7, 1e-6, 1e-4, 1e-2], def: 1e-8 },
    ],
  },
];


const RUN_COLORS = [
  '--nn-class-2', '--nn-class-6', '--nn-class-3', '--nn-class-5',
  '--nn-class-10', '--nn-class-7', '--nn-class-8', '--nn-class-1',
];
const SIGMA_OPTIONS = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3];
const STORAGE_KEY = 'gradient-playground:runs:v1';
const MAX_RUNS = RUN_COLORS.length;
let runSequence = 0;

function methodById(id) {
  return METHODS.find(m => m.id === id) || METHODS[0];
}

function defaultParams(m) {
  return Object.fromEntries(m.params.map(p => [p.key, p.def]));
}

function createRun(methodId = 'sgd', start = SURFACES.rosenbrock.start, colorIndex = 0) {
  const m = methodById(methodId);
  return {
    id: `run-${Date.now().toString(36)}-${++runSequence}`,
    name: m.name,
    method: m.id,
    color: RUN_COLORS[colorIndex % RUN_COLORS.length],
    start: start.slice(),
    sigma: 0,
    params: defaultParams(m),
    st: initState(m, start[0], start[1]),
  };
}

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function noisyGrad(S, x, y, sigma) {
  const [gx, gy] = S.g(x, y);
  if (sigma > 0) {
    const n = Math.hypot(gx, gy);
    if (n > 0) return [gx + randn() * sigma * n, gy + randn() * sigma * n];
  }
  return [gx, gy];
}

/* Один шаг метода. Возвращает [x, y] — новую точку. */
function stepOf(id, st, p, gx, gy) {
  switch (id) {
    case 'sgd': {
      st.vx = p.momentum * st.vx - p.lr * gx;
      st.vy = p.momentum * st.vy - p.lr * gy;
      return [st.x + st.vx, st.y + st.vy];
    }
    case 'adagrad': {
      st.Gx += gx * gx; st.Gy += gy * gy;
      return [st.x - p.lr * gx / (Math.sqrt(st.Gx) + p.eps),
              st.y - p.lr * gy / (Math.sqrt(st.Gy) + p.eps)];
    }
    case 'rmsprop': {
      st.Ex = p.rho * st.Ex + (1 - p.rho) * gx * gx;
      st.Ey = p.rho * st.Ey + (1 - p.rho) * gy * gy;
      return [st.x - p.lr * gx / (Math.sqrt(st.Ex) + p.eps),
              st.y - p.lr * gy / (Math.sqrt(st.Ey) + p.eps)];
    }
    case 'adadelta': {
      st.Egx = p.rho * st.Egx + (1 - p.rho) * gx * gx;
      st.Egy = p.rho * st.Egy + (1 - p.rho) * gy * gy;
      const dx = -Math.sqrt(st.Edx + p.eps) / Math.sqrt(st.Egx + p.eps) * gx * p.speed;
      const dy = -Math.sqrt(st.Edy + p.eps) / Math.sqrt(st.Egy + p.eps) * gy * p.speed;
      st.Edx = p.rho * st.Edx + (1 - p.rho) * dx * dx;
      st.Edy = p.rho * st.Edy + (1 - p.rho) * dy * dy;
      return [st.x + dx, st.y + dy];
    }
    case 'adam': {
      st.t++;
      st.mx = p.beta1 * st.mx + (1 - p.beta1) * gx;
      st.my = p.beta1 * st.my + (1 - p.beta1) * gy;
      st.vx = p.beta2 * st.vx + (1 - p.beta2) * gx * gx;
      st.vy = p.beta2 * st.vy + (1 - p.beta2) * gy * gy;
      const c1 = 1 - Math.pow(p.beta1, st.t), c2 = 1 - Math.pow(p.beta2, st.t);
      return [st.x - p.lr * (st.mx / c1) / (Math.sqrt(st.vx / c2) + p.eps),
              st.y - p.lr * (st.my / c1) / (Math.sqrt(st.vy / c2) + p.eps)];
    }
  }
}

function initState(m, sx, sy) {
  const st = { x: sx, y: sy, vx: 0, vy: 0, t: 0, Gx: 0, Gy: 0, Ex: 0, Ey: 0,
               Egx: 0, Egy: 0, Edx: 0, Edy: 0, mx: 0, my: 0,
               path: [[sx, sy]], fh: [], status: 'run' };
  return st;
}

/* ---------- Глобальное состояние ---------- */

const state = {
  viewMode: '2d', // '2d' | '3d'
  cam3d: {
    yaw: -0.65,
    pitch: 0.8,
    zoom: 1.6,
  },
  surface: 'rosenbrock',
  S: SURFACES.rosenbrock,
  runs: [],
  selectedRunId: null,
  allSelected: false,
  running: false,
  steps: 0,
  maxSteps: 200,
  perFrame: 1,
};

function selectedRun() {
  return state.runs.find(run => run.id === state.selectedRunId) || state.runs[0];
}

function isRunSelected(run) {
  return state.allSelected || run.id === state.selectedRunId;
}

// Траектории, которым задаёт старт клик по карте.
function targetRuns() {
  return state.allSelected ? state.runs : [selectedRun()];
}

function normalizeRunNames() {
  const counts = {};
  for (const run of state.runs) {
    const name = methodById(run.method).name;
    counts[name] = (counts[name] || 0) + 1;
    run.name = counts[name] > 1 ? `${name} ${counts[name]}` : name;
  }
}

function saveMemory() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      version: 1,
      surface: state.surface,
      maxSteps: state.maxSteps,
      perFrame: state.perFrame,
      selectedRunId: state.selectedRunId,
      allSelected: state.allSelected,
      runs: state.runs,
    }));
  } catch {
    // Переполнение или запрет хранилища не должны останавливать вычисления.
  }
}

let memoryTimer = 0;
function scheduleMemory() {
  if (memoryTimer) return;
  memoryTimer = setTimeout(() => {
    memoryTimer = 0;
    saveMemory();
  }, 250);
}

function restoreRun(raw, index) {
  if (!raw || !METHODS.some(m => m.id === raw.method)) return null;
  if (!Array.isArray(raw.start) || !raw.start.every(Number.isFinite)) return null;
  const run = createRun(raw.method, raw.start, index);
  if (typeof raw.id === 'string') run.id = raw.id;
  run.color = RUN_COLORS.includes(raw.color) ? raw.color : RUN_COLORS[index % RUN_COLORS.length];
  run.sigma = SIGMA_OPTIONS.includes(raw.sigma) ? raw.sigma : 0;
  const m = methodById(run.method);
  for (const p of m.params) {
    if (p.options.includes(raw.params?.[p.key])) run.params[p.key] = raw.params[p.key];
  }
  if (raw.st && Array.isArray(raw.st.path) && Array.isArray(raw.st.fh)) {
    const st = initState(m, run.start[0], run.start[1]);
    for (const key of ['x', 'y', 'vx', 'vy', 't', 'Gx', 'Gy', 'Ex', 'Ey', 'Egx', 'Egy', 'Edx', 'Edy', 'mx', 'my']) {
      if (Number.isFinite(raw.st[key])) st[key] = raw.st[key];
    }
    st.path = raw.st.path.slice(0, state.maxSteps + 1).map(point =>
      Array.isArray(point) && point.length >= 2
        ? [Number.isFinite(point[0]) ? point[0] : NaN, Number.isFinite(point[1]) ? point[1] : NaN]
        : [NaN, NaN]
    );
    if (!st.path.length) st.path = [run.start.slice()];
    st.fh = raw.st.fh.slice(0, st.path.length - 1).map(v => Number.isFinite(v) ? v : NaN);
    st.status = Object.hasOwn(STATUS_RU, raw.st.status) ? raw.st.status : 'run';
    run.st = st;
  }
  return run;
}

function loadMemory() {
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
  } catch {
    saved = null;
  }
  if (saved?.version === 1 && Array.isArray(saved.runs)) {
    if (Object.hasOwn(SURFACES, saved.surface)) {
      state.surface = saved.surface;
      state.S = SURFACES[saved.surface];
    }
    if ([200, 500, 1000, 2000, 5000, 10000].includes(saved.maxSteps)) state.maxSteps = saved.maxSteps;
    if ([1, 2, 5, 10, 25, 50, 100].includes(saved.perFrame)) state.perFrame = saved.perFrame;
    state.runs = saved.runs.slice(0, MAX_RUNS).map(restoreRun).filter(Boolean);
    state.selectedRunId = saved.selectedRunId;
    state.allSelected = saved.allSelected === true;
  }
  if (!state.runs.length) {
    state.runs = [createRun('sgd', state.S.start, 0), createRun('adam', state.S.start, 1)];
  }
  normalizeRunNames();
  if (!state.runs.some(run => run.id === state.selectedRunId)) state.selectedRunId = state.runs[0].id;
  state.steps = Math.max(0, ...state.runs.map(run => run.st.path.length - 1));
}

// Холсты — в CSS-пикселях, физический запас умножаем на плотность экрана:
// иначе растянутая карта и линии выглядят мыльными/пиксельными.
const DPR = Math.min(2, window.devicePixelRatio || 1);
const W = 760, H = 760, N = 760;   // поле; N — samples карты на сторону
let LW = 620, LH = 315;            // график потерь; пересчитывается под размер карточки

function makeCtx(cv, w, h) {
  cv.width = Math.round(w * DPR);
  cv.height = Math.round(h * DPR);
  const ctx = cv.getContext('2d');
  ctx.scale(DPR, DPR);
  return ctx;
}

const cvField = $('cvField'), fctx = makeCtx(cvField, W, H);
const cvLoss = $('cvLoss');
let lctx = makeCtx(cvLoss, LW, LH);

// График потерь рисуется под текущую ширину карточки, чтобы увеличенный
// оставался чётким; в раскрытом виде занимает почти весь экран по высоте.
function resizeLoss() {
  const w = Math.round(cvLoss.clientWidth);
  if (!w) return;
  LW = w;
  LH = lossCard.classList.contains('expanded') ? Math.max(200, window.innerHeight - 100) : Math.round(w * 315 / 620);
  cvLoss.width = Math.round(LW * DPR);
  cvLoss.height = Math.round(LH * DPR);
  lctx = cvLoss.getContext('2d');
  lctx.setTransform(DPR, 0, 0, DPR, 0, 0);
}

function setLossExpanded(on) {
  lossCard.classList.toggle('expanded', on);
  lossExpand.textContent = on ? '⤡' : '⤢';
  lossExpand.title = on ? 'Свернуть' : 'Развернуть';
  resizeLoss();
  drawLoss();
}
const staticCv = document.createElement('canvas'); // подложка: карта + изолинии
const sctx = makeCtx(staticCv, W, H);

/* ---------- Карта значений и подложка ---------- */

let gridVals = null;

function buildGrid() {
  const S = state.S, [xmin, ymin, xmax, ymax] = S.dom;
  const vals = new Float64Array(N * N);
  for (let iy = 0; iy < N; iy++) {
    const wy = ymax - (ymax - ymin) * iy / (N - 1);
    for (let ix = 0; ix < N; ix++) {
      const wx = xmin + (xmax - xmin) * ix / (N - 1);
      const v = S.f(wx, wy);
      vals[iy * N + ix] = Number.isFinite(v) ? v : NaN;
    }
  }
  gridVals = vals;
}

function paletteRange(t) {
  // t = 0 (минимум) → 1 (максимум): тёмно-синий → акцент → почти белый.
  const dark = tokenRgb('--nn-accent-hover');
  const acc = tokenRgb('--nn-accent');
  const light = tokenRgb('--nn-surface-muted');
  if (t < 0.35) return mix(dark, acc, t / 0.35);
  if (t < 0.75) return mix(acc, light, (t - 0.35) / 0.4);
  // Белый конец последовательной шкалы — ноль числовой шкалы (--scale-zero).
  return mix(light, tokenRgb('--scale-zero'), (t - 0.75) / 0.25);
}

function buildStatic() {
  buildGrid();
  const S = state.S, [xmin, ymin, xmax, ymax] = S.dom;
  let fmin = Infinity, fmax = -Infinity;
  for (let i = 0; i < gridVals.length; i++) {
    const v = gridVals[i];
    if (Number.isFinite(v)) { if (v < fmin) fmin = v; if (v > fmax) fmax = v; }
  }
  state.fmin = fmin; state.fmax = fmax;

  // Карта цвета в offscreen N×N (узел сетки = CSS-пиксель), затем на W×H.
  // Для лог-шкалы сдвигаем значения на «пол» floor: иначе при fmin = 0
  // почти вся карта уходит в светлый конец шкалы.
  const img = sctx.createImageData(N, N);
  const floor = Math.max((fmax - fmin) * 1e-3, 1e-9);
  const lo = S.log ? Math.log(floor) : fmin;
  const hi = S.log ? Math.log(fmax - fmin + floor) : fmax;
  const span = hi - lo;
  for (let i = 0; i < N * N; i++) {
    const v = gridVals[i];
    let c;
    if (!Number.isFinite(v)) c = tokenRgb('--nn-surface-muted');
    // На лог-шкале значение сначала переводится в log(f − fmin + floor).
    else c = paletteRange(span > 0 ? ((S.log ? Math.log(v - fmin + floor) : v) - lo) / span : 0);
    const o = i * 4;
    img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
  }
  const small = document.createElement('canvas');
  small.width = N; small.height = N;
  small.getContext('2d').putImageData(img, 0, 0);

  sctx.imageSmoothingEnabled = true;
  sctx.clearRect(0, 0, W, H);
  sctx.drawImage(small, 0, 0, W, H);

  // Изолинии (marching squares).
  const levels = [];
  if (S.log) {
    for (let k = 1; k <= 10; k++) levels.push(Math.exp(lo + span * k / 11) - floor + fmin);
  } else {
    for (let k = 0; k <= 12; k++) levels.push(fmin + (fmax - fmin) * k / 12);
  }
  sctx.lineWidth = 1 * DPR;
  sctx.strokeStyle = rgba(tokenRgb('--scale-zero'), 0.5);
  sctx.beginPath();
  for (const lv of levels) {
    marchingSquares(gridVals, lv, (x1, y1, x2, y2) => {
      // координаты ячейки (в индексах) → пиксели; ось y в сетке идёт сверху вниз
      sctx.moveTo(x1 / (N - 1) * W, y1 / (N - 1) * H);
      sctx.lineTo(x2 / (N - 1) * W, y2 / (N - 1) * H);
    });
  }
  sctx.stroke();

  // Отметки минимумов.
  for (const [mx, my] of S.minima) {
    const [px, py] = toPx(mx, my);
    sctx.strokeStyle = rgba(tokenRgb('--nn-crimson'), 0.9);
    sctx.lineWidth = 1.5 * DPR;
    sctx.beginPath();
    sctx.moveTo(px - 6, py); sctx.lineTo(px + 6, py);
    sctx.moveTo(px, py - 6); sctx.lineTo(px, py + 6);
    sctx.stroke();
  }
}

/* Отрисовка отрезков изолиний: значения в узлах сетки, ось y сверху вниз. */
function marchingSquares(vals, level, emit) {
  const at = (ix, iy) => vals[iy * N + ix];
  for (let iy = 0; iy < N - 1; iy++) {
    for (let ix = 0; ix < N - 1; ix++) {
      const v0 = at(ix, iy), v1 = at(ix + 1, iy), v2 = at(ix + 1, iy + 1), v3 = at(ix, iy + 1);
      if (!Number.isFinite(v0) || !Number.isFinite(v1) || !Number.isFinite(v2) || !Number.isFinite(v3)) continue;
      const c0 = v0 > level, c1 = v1 > level, c2 = v2 > level, c3 = v3 > level;
      const idx = c0 | (c1 << 1) | (c2 << 2) | (c3 << 3);
      if (idx === 0 || idx === 15) continue;
      const lerpH = (a, va, b, vb) => a + (level - va) / (vb - va) * (b - a);
      // точки на рёбрах: верхнее (v0-v1), правое (v1-v2), нижнее (v3-v2), левое (v0-v3)
      const top = [ix + (level - v0) / (v1 - v0), iy];
      const right = [ix + 1, iy + (level - v1) / (v2 - v1)];
      const bottom = [ix + (level - v3) / (v2 - v3), iy + 1];
      const left = [ix, iy + (level - v0) / (v3 - v0)];
      const segs = {
        1:  [left, top],    2:  [top, right],   3:  [left, right],
        4:  [right, bottom],5:  [left, top, right, bottom], 6:  [top, bottom],
        7:  [left, bottom], 8:  [left, bottom], 9:  [top, bottom],
        10: [left, top, right, bottom], 11: [right, bottom],
        12: [left, right],  13: [top, right],  14: [left, top],
      }[idx];
      for (let s = 0; s + 1 < segs.length; s += 2) {
        emit(segs[s][0], segs[s][1], segs[s + 1][0], segs[s + 1][1]);
      }
    }
  }
}

/* ---------- Координаты ---------- */

function toPx(x, y) {
  const [xmin, ymin, xmax, ymax] = state.S.dom;
  return [(x - xmin) / (xmax - xmin) * W, (ymax - y) / (ymax - ymin) * H];
}
function toWorld(px, py) {
  const [xmin, ymin, xmax, ymax] = state.S.dom;
  return [xmin + px / W * (xmax - xmin), ymax - py / H * (ymax - ymin)];
}

/* ---------- Шаг оптимизации ---------- */

function anyRunning() {
  return state.runs.some(run => run.st.status === 'run');
}

function advance(nSteps) {
  const S = state.S;
  const [xmin, ymin, xmax, ymax] = S.dom;
  const box = 4 * Math.max(xmax - xmin, ymax - ymin);
  let did = false;
  for (let k = 0; k < nSteps; k++) {
    if (!anyRunning()) break;
    for (const run of state.runs) {
      const st = run.st;
      if (st.status !== 'run') continue;
      const [gx, gy] = noisyGrad(S, st.x, st.y, run.sigma);
      const [nx, ny] = stepOf(run.method, st, run.params, gx, gy);
      st.x = nx; st.y = ny;
      const fv = S.f(nx, ny);
      st.fh.push(Number.isFinite(fv) ? fv : NaN);
      st.path.push([nx, ny]);
      did = true;
      if (!Number.isFinite(nx) || !Number.isFinite(ny) || Math.abs(nx) > box || Math.abs(ny) > box) {
        st.status = 'div';
      } else if (Math.max(Math.abs(gx), Math.abs(gy)) < 1e-7 && run.sigma === 0) {
        st.status = 'done';
      } else if (st.path.length - 1 >= state.maxSteps) {
        st.status = 'max';
      }
    }
    state.steps = Math.max(0, ...state.runs.map(run => run.st.path.length - 1));
  }
  if (did) scheduleMemory();
  return did;
}

/* ---------- Отрисовка поля ---------- */

function colorOf(run) {
  return token(run.color);
}
const cv3d = $('cv3d');
const ctx3d = cv3d ? makeCtx(cv3d, W, H) : null;

// Нормализация высоты z в диапазон [-0.6, 0.8] для красивого отображения в 3D-кубе
function normZ(v, fmin, fmax, isLog) {
  if (!Number.isFinite(v)) return 0.8;
  if (isLog) {
    const floor = Math.max((fmax - fmin) * 1e-3, 1e-9);
    const lo = Math.log(floor);
    const hi = Math.log(fmax - fmin + floor);
    const t = hi > lo ? (Math.log(Math.max(0, v - fmin) + floor) - lo) / (hi - lo) : 0;
    return -0.5 + t * 1.25;
  }
  const vmax = Math.max(Math.abs(fmin), Math.abs(fmax)) || 1;
  return Math.max(-0.75, Math.min(0.75, (v / vmax) * 0.75));
}

// 3D -> 2D проекция с перспективой
function project3D(nx, ny, nz) {
  const { yaw, pitch, zoom } = state.cam3d;
  // Вращение вокруг вертикальной оси Z
  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const x1 = nx * cosY - ny * sinY;
  const y1 = nx * sinY + ny * cosY;

  // Наклон камеры (pitch)
  const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
  const y2 = y1 * cosP - nz * sinP;
  const z2 = y1 * sinP + nz * cosP;

  const fov = 3.2;
  const scale = (W * 0.42 * zoom) / (fov + y2 * 0.45);
  return {
    px: W / 2 + x1 * scale,
    py: H / 2 - z2 * scale,
    depth: y2 // глубина для сортировки полигонов (алгоритм художника)
  };
}

// Траектория, обрезанная по квадрату области определения: точки за его
// пределами не рисуются, линия доходит до границы и продолжается, если
// траектория вернулась внутрь. Возвращает список полилиний в координатах поля.
function clipPathToDom(path, dom) {
  const [xmin, ymin, xmax, ymax] = dom;
  const inside = ([x, y]) => x >= xmin && x <= xmax && y >= ymin && y <= ymax;
  // Отрезок a→b, обрезанный по квадрату (Лианг–Барски); null, если вне квадрата
  const clipSeg = (a, b) => {
    let t0 = 0, t1 = 1;
    const dx = b[0] - a[0], dy = b[1] - a[1];
    for (const [p, q] of [[-dx, a[0] - xmin], [dx, xmax - a[0]], [-dy, a[1] - ymin], [dy, ymax - a[1]]]) {
      if (p === 0) { if (q < 0) return null; continue; }
      const t = q / p;
      if (p < 0) t0 = Math.max(t0, t);
      else t1 = Math.min(t1, t);
      if (t0 > t1) return null;
    }
    return [[a[0] + t0 * dx, a[1] + t0 * dy], [a[0] + t1 * dx, a[1] + t1 * dy]];
  };
  const lines = [];
  let cur = inside(path[0]) ? [path[0]] : null;
  for (let i = 1; i < path.length; i++) {
    if (inside(path[i])) {
      if (cur) cur.push(path[i]);
      else {
        const seg = clipSeg(path[i - 1], path[i]);
        cur = seg ? [seg[0], path[i]] : [path[i]];
      }
    } else if (cur) {
      const seg = clipSeg(path[i - 1], path[i]);
      if (seg) cur.push(seg[1]);
      lines.push(cur);
      cur = null;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

function draw3DSurface() {
  if (!ctx3d || !gridVals) return;
  const S = state.S;
  const [xmin, ymin, xmax, ymax] = S.dom;
  const fmin = state.fmin, fmax = state.fmax;

  ctx3d.clearRect(0, 0, W, H);
  // Фон области построения — --nn-border-strong (самый тёмный из нейтральных
  // токенов): белая верхушка поверхности и линии куба читаются на нём отчётливо.
  ctx3d.fillStyle = token('--nn-border-strong');
  ctx3d.fillRect(0, 0, W, H);

  // 1. Сетка оснований и оси координатного куба (как в Desmos 3D)
    const boxCorners = Array.of(
    Array.of(-1, -1, -0.55), Array.of(1, -1, -0.55), Array.of(1, 1, -0.55), Array.of(-1, 1, -0.55),
    Array.of(-1, -1,  0.8),  Array.of(1, -1,  0.8),  Array.of(1, 1,  0.8),  Array.of(-1, 1,  0.8)
  ).map(([x, y, z]) => project3D(x, y, z));


    const edges = Array.of(
    Array.of(0, 1), Array.of(1, 2), Array.of(2, 3), Array.of(3, 0),
    Array.of(0, 4), Array.of(1, 5), Array.of(2, 6), Array.of(3, 7)
  );

  ctx3d.strokeStyle = token('--nn-border-strong');
  ctx3d.lineWidth = 1 * DPR;
  ctx3d.beginPath();
  for (const [a, b] of edges) {
    ctx3d.moveTo(boxCorners[a].px, boxCorners[a].py);
    ctx3d.lineTo(boxCorners[b].px, boxCorners[b].py);
  }
  ctx3d.stroke();

  // Подписи осей X, Y, Z
  ctx3d.fillStyle = token('--nn-text-muted');
  ctx3d.font = '600 11px Inter, system-ui, sans-serif';
  const lblX = project3D(1.12, -1, -0.55);
  const lblY = project3D(-1, 1.12, -0.55);
  const lblZ = project3D(-1, -1, 0.92);
  ctx3d.fillText(`x (${xmax})`, lblX.px, lblX.py);
  ctx3d.fillText(`y (${ymax})`, lblY.px, lblY.py);
  ctx3d.fillText('f(x, y)', lblZ.px - 14, lblZ.py);

  // 2. Построение сетки полигонов поверхности (шаг M×M для плавного FPS)
  const M = S.mesh || 192;
  const pts = Array.from({ length: M }, () => new Array(M));
  const vals = Array.from({ length: M }, () => new Float64Array(M));

  for (let iy = 0; iy < M; iy++) {
    const ty = iy / (M - 1);
    const wy = ymax - (ymax - ymin) * ty;
    const ny = 1 - 2 * ty;
    for (let ix = 0; ix < M; ix++) {
      const tx = ix / (M - 1);
      const wx = xmin + (xmax - xmin) * tx;
      const nx = -1 + 2 * tx;
      const v = S.f(wx, wy);
      vals[iy][ix] = v;
      const nz = normZ(v, fmin, fmax, S.log);
      pts[iy][ix] = project3D(nx, ny, nz);
    }
  }

  // Собираем квадраты сетки и сортируем от дальних к ближним
  const quads = [];
  const floor = Math.max((fmax - fmin) * 1e-3, 1e-9);
  const lo = S.log ? Math.log(floor) : fmin;
  const hi = S.log ? Math.log(fmax - fmin + floor) : fmax;
  const span = hi - lo;

  for (let iy = 0; iy < M - 1; iy++) {
    for (let ix = 0; ix < M - 1; ix++) {
      const p0 = pts[iy][ix], p1 = pts[iy][ix + 1], p2 = pts[iy + 1][ix + 1], p3 = pts[iy + 1][ix];
      const vAvg = (vals[iy][ix] + vals[iy][ix + 1] + vals[iy + 1][ix + 1] + vals[iy + 1][ix]) * 0.25;
      if (!Number.isFinite(vAvg)) continue;

      const rgb = paletteRange(span > 0 ? ((S.log ? Math.log(Math.max(0, vAvg - fmin) + floor) : vAvg) - lo) / span : 0);

      quads.push({
        p0, p1, p2, p3,
        depth: (p0.depth + p1.depth + p2.depth + p3.depth) * 0.25,
        color: rgbCss(rgb)
      });
    }
  }

  quads.sort((a, b) => b.depth - a.depth);

  for (const q of quads) {
    ctx3d.fillStyle = q.color;
    ctx3d.beginPath();
    ctx3d.moveTo(q.p0.px, q.p0.py);
    ctx3d.lineTo(q.p1.px, q.p1.py);
    ctx3d.lineTo(q.p2.px, q.p2.py);
    ctx3d.lineTo(q.p3.px, q.p3.py);
    ctx3d.fill();
  }

  // 3. Отрисовка минимумов на 3D-поверхности
  for (const [mx, my] of S.minima) {
    const nx = -1 + 2 * (mx - xmin) / (xmax - xmin);
    const ny = -1 + 2 * (my - ymin) / (ymax - ymin);
    const nz = normZ(S.f(mx, my), fmin, fmax, S.log);
    const p = project3D(nx, ny, nz);
    ctx3d.strokeStyle = token('--nn-crimson');
    ctx3d.lineWidth = 2 * DPR;
    ctx3d.beginPath();
    ctx3d.moveTo(p.px - 6 * DPR, p.py); ctx3d.lineTo(p.px + 6 * DPR, p.py);
    ctx3d.moveTo(p.px, p.py - 6 * DPR); ctx3d.lineTo(p.px, p.py + 6 * DPR);
    ctx3d.stroke();
  }

  // 4. Отрисовка независимых 3D-траекторий
  for (const run of state.runs) {
    const st = run.st;
    const col = colorOf(run);

    ctx3d.strokeStyle = col;
    ctx3d.lineWidth = 3 * DPR;
    ctx3d.setLineDash(methodById(run.method).dash);
    // За пределами квадрата траектория не рисуется
    const clipped = clipPathToDom(st.path, S.dom);
    const to3D = ([wx, wy]) => project3D(
      -1 + 2 * (wx - xmin) / (xmax - xmin),
      -1 + 2 * (wy - ymin) / (ymax - ymin),
      normZ(S.f(wx, wy), fmin, fmax, S.log) + 0.015 // чуть приподнимаем над сеткой
    );

    ctx3d.beginPath();
    for (const line of clipped) {
      const first = to3D(line[0]);
      ctx3d.moveTo(first.px, first.py);
      for (let i = 1; i < line.length; i++) {
        const p = to3D(line[i]);
        ctx3d.lineTo(p.px, p.py);
      }
    }
    ctx3d.stroke();
    ctx3d.setLineDash([]);

    // Текущая точка («шарик» на поверхности)
    const lastLine = clipped[clipped.length - 1];
    const lastP = lastLine ? to3D(lastLine[lastLine.length - 1]) : null;
    if (lastP && lastLine === clipped[clipped.length - 1] && lastLine[lastLine.length - 1] === st.path[st.path.length - 1]) {
      ctx3d.beginPath();
      ctx3d.arc(lastP.px, lastP.py, 5.5 * DPR, 0, Math.PI * 2);
      ctx3d.fillStyle = col;
      ctx3d.fill();
      ctx3d.lineWidth = 1.8 * DPR;
      ctx3d.strokeStyle = token('--nn-surface');
      ctx3d.stroke();
    }
  }
}
function drawField() {
  if (state.viewMode === '3d') {
    draw3DSurface();
    $('iterBadge').textContent = `шаг ${Math.min(state.steps, state.maxSteps)} / ${state.maxSteps}`;
    return;
  }
  fctx.drawImage(staticCv, 0, 0, W, H);

  // Независимые траектории с собственными стартами и текущими точками.
  for (const run of state.runs) {
    const st = run.st;
    const col = colorOf(run);
    fctx.strokeStyle = col;
    fctx.lineWidth = isRunSelected(run) ? 3 * DPR : 2.4 * DPR;
    fctx.globalAlpha = 1;
    fctx.setLineDash(methodById(run.method).dash);
    fctx.lineJoin = 'round';
    // За пределами квадрата траектория не рисуется
    const clipped = clipPathToDom(st.path, state.S.dom);
    fctx.beginPath();
    for (const line of clipped) {
      let [px, py] = toPx(line[0][0], line[0][1]);
      fctx.moveTo(px, py);
      for (let i = 1; i < line.length; i++) {
        [px, py] = toPx(line[i][0], line[i][1]);
        fctx.lineTo(px, py);
      }
    }
    fctx.stroke();
    fctx.setLineDash([]);

    // Шарик — только пока текущая точка внутри квадрата
    const lastPt = st.path[st.path.length - 1];
    if (lastPt[0] >= state.S.dom[0] && lastPt[0] <= state.S.dom[2] &&
        lastPt[1] >= state.S.dom[1] && lastPt[1] <= state.S.dom[3]) {
      const [px, py] = toPx(lastPt[0], lastPt[1]);
      fctx.beginPath();
      fctx.arc(px, py, 4.5 * DPR, 0, 2 * Math.PI);
      fctx.fillStyle = st.status === 'run' ? col : token('--nn-surface');
      fctx.fill();
      fctx.lineWidth = 1.8 * DPR;
      fctx.strokeStyle = col;
      fctx.stroke();
    }

    const [sx, sy] = toPx(run.start[0], run.start[1]);
    fctx.beginPath();
    fctx.arc(sx, sy, 6 * DPR, 0, 2 * Math.PI);
    fctx.fillStyle = token('--nn-surface');
    fctx.fill();
    fctx.lineWidth = 2 * DPR;
    fctx.strokeStyle = col;
    fctx.stroke();
  }

  $('iterBadge').textContent = `шаг ${Math.min(state.steps, state.maxSteps)} / ${state.maxSteps}`;
}

/* ---------- График потерь ---------- */

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const sup = n => String(n).split('').map(ch => SUP[ch] || ch).join('');

/* «Красивый» шаг делений оси: 1/2/5 × 10^k, чтобы уложиться в ~n делений. */
function niceStep(span, n = 4) {
  const raw = span / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

/* Подпись деления: обычное число, крайние порядки — мантисса × 10^k. */
function fmtTick(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e-3 && a < 1e4) return String(parseFloat(v.toPrecision(3)));
  const e = Math.floor(Math.log10(a));
  const mant = parseFloat((v / 10 ** e).toFixed(2));
  return `${mant}·10${sup(e)}`;
}

function drawLoss() {
  if (!state.S) return;
  const pad = { l: 46, r: 10, t: 10, b: 22 };
  lctx.clearRect(0, 0, LW, LH);
  lctx.fillStyle = token('--nn-surface');
  lctx.fillRect(0, 0, LW, LH);

  // Общий диапазон по всем включённым траекториям, линейная шкала от нуля.
  let lo = Infinity, hi = -Infinity;
  for (const run of state.runs) {
    for (const v of run.st.fh) {
      if (Number.isFinite(v)) {
        if (v < lo) lo = v; if (v > hi) hi = v;
      }
    }
  }
  if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
  if (lo >= 0) lo = 0; else if (hi <= 0) hi = 0;
  if (hi - lo <= 0) hi = lo + 1;
  const dStep = niceStep(hi - lo);
  lo = Math.floor(lo / dStep) * dStep;
  hi = Math.ceil(hi / dStep) * dStep;

  const x0 = pad.l, x1 = LW - pad.r, y0 = pad.t, y1 = LH - pad.b;
  const toX = i => x0 + (x1 - x0) * i / state.maxSteps;
  const toY = v => y1 - (v - lo) / (hi - lo) * (y1 - y0);

  // сетка: круглые деления
  lctx.font = '10px Inter, system-ui, sans-serif';
  lctx.textAlign = 'right';
  lctx.textBaseline = 'middle';
  const n = Math.round((hi - lo) / dStep);
  for (let k = 0; k <= n; k++) {
    const v = lo + k * dStep, py = toY(v);
    lctx.strokeStyle = token('--nn-border');
    lctx.beginPath(); lctx.moveTo(x0, py); lctx.lineTo(x1, py); lctx.stroke();
    lctx.fillStyle = token('--nn-text-muted');
    lctx.fillText(fmtTick(v), x0 - 5, py);
  }
  // ось y
  lctx.strokeStyle = token('--nn-border-strong');
  lctx.beginPath(); lctx.moveTo(x0, y0); lctx.lineTo(x0, y1); lctx.stroke();
  // ось x
  lctx.strokeStyle = token('--nn-border-strong');
  lctx.beginPath(); lctx.moveTo(x0, y1); lctx.lineTo(x1, y1); lctx.stroke();
  lctx.textAlign = 'center'; lctx.textBaseline = 'top';
  lctx.fillStyle = token('--nn-text-muted');
  const nx = 5;
  for (let k = 0; k <= nx; k++) {
    const i = Math.round(state.maxSteps * k / nx);
    lctx.fillText(String(i), toX(i), y1 + 4);
  }
  lctx.fillText('шаг', (x0 + x1) / 2, y1 + 13);

  // Линии траекторий.
  for (const run of state.runs) {
    const fh = run.st.fh;
    if (fh.length === 0) continue;
    lctx.strokeStyle = colorOf(run);
    lctx.lineWidth = 2.2;
    lctx.setLineDash(methodById(run.method).dash);
    lctx.beginPath();
    let started = false;
    for (let i = 0; i < fh.length; i++) {
      const v = fh[i];
      if (!Number.isFinite(v)) continue;
      const px = toX(i + 1), py = toY(v);
      if (!started) { lctx.moveTo(px, py); started = true; } else lctx.lineTo(px, py);
    }
    lctx.stroke();
    lctx.setLineDash([]);
  }
}

/* ---------- Таблица состояния ---------- */

const STATUS_RU = { run: 'идёт', done: 'сошёлся', div: 'разошёлся', max: 'стоп (макс. шагов)' };
const STATUS_CLS = { run: 'st-run', done: 'st-done', div: 'st-div', max: 'st-max' };
const fmt = (v, d = 4) => Number.isFinite(v) ? v.toPrecision(d) : '—';

function updateTable() {
  const host = $('statusList');
  if (!host) return;
  host.replaceChildren();
  for (const run of state.runs) {
    const st = run.st;
    const fv = state.S.f(st.x, st.y);
    const item = document.createElement('button');
    item.type = 'button';
    item.className = 'status-item' + (isRunSelected(run) ? ' selected' : '');
    item.dataset.runId = run.id;
    item.style.setProperty('--m', `var(${run.color})`);
    item.innerHTML = `
      <span class="status-item-title"><i class="m-dot"></i><b>${run.name}</b><span>${st.path.length - 1} шаг.</span></span>
      <span class="status-item-meta"><span>f = ${fmt(fv)}</span><span class="${STATUS_CLS[st.status]}">${STATUS_RU[st.status]}</span></span>
    `;
    host.appendChild(item);
  }
  renderStepsDrawer();
}

function renderStepsDrawer() {
  const drawer = $('stepsDrawer');
  const tbody = $('stepsTableBody');
  if (!drawer || !drawer.classList.contains('open') || !tbody) return;

  const run = selectedRun();
  if (!run) return;
  const st = run.st;
  const totalSteps = st.path.length - 1;
  if ($('stepsDrawerTitle')) $('stepsDrawerTitle').textContent = `Шаги: ${run.name}`;
  if ($('stepsDrawerBadge')) $('stepsDrawerBadge').textContent = `${totalSteps} шагов`;

  tbody.innerHTML = '';
  for (let i = 0; i < st.path.length; i++) {
    const [px, py] = st.path[i];
    const fv = i === 0 ? state.S.f(px, py) : st.fh[i - 1];
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td style="color:var(--nn-text-muted);font-weight:600">${i}</td>
      <td class="num">${fmt(px, 4)}</td>
      <td class="num">${fmt(py, 4)}</td>
      <td class="num"><b>${fmt(fv, 5)}</b></td>
    `;
    tbody.appendChild(tr);
  }
}

/* ---------- Управление ---------- */

const lossCard = cvLoss?.closest('.card') || null;
const lossExpand = $('btnLossExpand');
if (lossCard && lossExpand) {
  lossExpand.addEventListener('click', () => setLossExpanded(!lossCard.classList.contains('expanded')));
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && lossCard.classList.contains('expanded')) setLossExpanded(false);
  });
  window.addEventListener('resize', () => {
    resizeLoss();
    drawLoss();
  });
}


function resetRun(run, keepStart = true) {
  if (!keepStart) run.start = state.S.start.slice();
  run.st = initState(methodById(run.method), run.start[0], run.start[1]);
}

function refreshView() {
  state.steps = Math.max(0, ...state.runs.map(run => run.st.path.length - 1));
  drawField();
  drawLoss();
  updateTable();
  syncLegend();
  scheduleMemory();
}

function resetAll(keepStart = true) {
  for (const run of state.runs) resetRun(run, keepStart);
  refreshView();
}

function setRunning(on) {
  state.running = on;
  $('btnRun').textContent = on ? '⏸ Пауза' : '▶ Пуск';
  scheduleMemory();
}

function frame() {
  if (state.running) {
    const did = advance(state.perFrame);
    if (!did || !anyRunning()) setRunning(false);
    refreshView();
  }
  requestAnimationFrame(frame);
}

/* ---------- Параметры: связка слайдер ↔ поле ---------- */

function fmtParam(kind, v) {
  if (kind === 'log') {
    const e = Math.floor(Math.log10(v));
    const mant = v / 10 ** e;
    return (Math.abs(mant - 1) < 1e-9 || Math.abs(mant - 10) < 1e-9) ? `1e${e}` : v.toPrecision(2);
  }
  return String(Math.round(v * 1000) / 1000);
}

function renderLegend() {
  const host = $('legend');
  host.replaceChildren();
  const all = document.createElement('button');
  all.type = 'button';
  all.className = 'item all';
  all.dataset.runId = 'all';
  all.textContent = 'Все';
  host.appendChild(all);
  for (const run of state.runs) {
    const item = document.createElement('button');
    item.type = 'button';
    item.className = 'item';
    item.dataset.runId = run.id;
    item.style.setProperty('--m', `var(${run.color})`);
    item.textContent = run.name;
    host.appendChild(item);
  }
  syncLegend();
}

function syncLegend() {
  document.querySelectorAll('.legend .item').forEach(el => {
    if (el.dataset.runId === 'all') {
      el.classList.toggle('selected', state.allSelected);
      el.setAttribute('aria-pressed', String(state.allSelected));
      return;
    }
    const run = state.runs.find(item => item.id === el.dataset.runId);
    el.classList.toggle('selected', isRunSelected(run));
    el.setAttribute('aria-pressed', String(isRunSelected(run)));
  });
  document.querySelectorAll('.run-card').forEach(card => {
    const run = state.runs.find(item => item.id === card.dataset.runId);
    if (!run) return;
    card.querySelector('.run-summary > span').textContent = `${run.st.path.length - 1} шаг.`;
  });
}

function selectRun(id) {
  if (id === 'all') {
    state.allSelected = true;
  } else {
    if (!state.runs.some(run => run.id === id)) return;
    state.allSelected = false;
    state.selectedRunId = id;
  }
  document.querySelectorAll('.run-card').forEach(card => {
    const selected = isRunSelected(state.runs.find(run => run.id === card.dataset.runId));
    card.classList.toggle('selected', selected);
    if (selected && !state.allSelected) card.open = true;
  });
  syncLegend();
  refreshView();
}

function bindParam(run, p, wrap) {
  const group = document.createElement('div');
  group.className = 'param-group';
  const label = document.createElement('span');
  label.className = 'label';
  label.textContent = p.label;
  group.appendChild(label);

  const select = document.createElement('select');
  select.className = 'param-select';
  select.dataset.param = p.key;
  for (const val of p.options) {
    const opt = document.createElement('option');
    opt.value = String(val);
    opt.textContent = fmtParam(p.kind, val);
    opt.selected = val === run.params[p.key];
    select.appendChild(opt);
  }
  select.addEventListener('change', () => {
    run.params[p.key] = parseFloat(select.value);
    setRunning(false);
    resetRun(run);
    refreshView();
  });
  group.appendChild(select);
  wrap.appendChild(group);
}

function buildTrajectoryCards() {
  const host = $('trajectories');
  const firstBuild = !host.querySelector('.run-card');
  const openIds = new Set([...host.querySelectorAll('.run-card')].filter(card => card.open).map(card => card.dataset.runId));
  host.replaceChildren();

  for (const run of state.runs) {
    const m = methodById(run.method);
    const card = document.createElement('details');
    card.className = 'run-card' + (isRunSelected(run) ? ' selected' : '');
    card.dataset.runId = run.id;
    card.open = openIds.has(run.id) || (firstBuild && run.id === state.selectedRunId);
    card.style.setProperty('--m', `var(${run.color})`);
    card.addEventListener('toggle', () => {
      if (card.open && state.selectedRunId !== run.id) selectRun(run.id);
    });

    const summary = document.createElement('summary');
    summary.className = 'run-summary';
    summary.innerHTML = `<i class="m-dot"></i><b>${run.name}</b><span>${`${run.st.path.length - 1} шаг.`}</span>`;
    card.appendChild(summary);

    const body = document.createElement('div');
    body.className = 'run-body';
    card.appendChild(body);

    const methodGroup = document.createElement('div');
    methodGroup.className = 'param-group';
    methodGroup.innerHTML = '<span class="label">Метод</span>';
    const methodSelect = document.createElement('select');
    methodSelect.className = 'param-select run-method';
    for (const method of METHODS) {
      const option = document.createElement('option');
      option.value = method.id;
      option.textContent = method.name;
      option.selected = method.id === run.method;
      methodSelect.appendChild(option);
    }
    methodSelect.addEventListener('change', () => {
      run.method = methodSelect.value;
      run.params = defaultParams(methodById(run.method));
      setRunning(false);
      resetRun(run);
      normalizeRunNames();
      buildTrajectoryCards();
      renderLegend();
      refreshView();
    });
    methodGroup.appendChild(methodSelect);
    body.appendChild(methodGroup);

    const params = document.createElement('div');
    params.className = 'method-params-box';
    for (const p of m.params) bindParam(run, p, params);
    body.appendChild(params);

    const startGroup = document.createElement('div');
    startGroup.className = 'param-group run-start';
    startGroup.innerHTML = '<span class="label">Стартовая точка (x, y)</span>';
    const startRow = document.createElement('div');
    startRow.className = 'param-row';
    const startInputs = run.start.map((value, axis) => {
      const input = document.createElement('input');
      input.type = 'text';
      input.className = 'param-input';
      input.dataset.axis = String(axis);
      input.value = fmt(value, 4);
      input.setAttribute('aria-label', axis === 0 ? 'Старт x' : 'Старт y');
      input.addEventListener('change', () => {
        const values = startInputs.map(el => parseFloat(String(el.value).replace(',', '.')));
        if (!values.every(Number.isFinite)) return;
        run.start = values;
        setRunning(false);
        resetRun(run);
        refreshView();
      });
      startRow.appendChild(input);
      return input;
    });
    startGroup.appendChild(startRow);
    body.appendChild(startGroup);

    const sigmaGroup = document.createElement('div');
    sigmaGroup.className = 'param-group';
    sigmaGroup.innerHTML = '<span class="label">Шум градиента (доля от |∇f|)</span>';
    const sigma = document.createElement('select');
    sigma.className = 'param-select run-sigma';
    for (const value of SIGMA_OPTIONS) {
      const option = document.createElement('option');
      option.value = String(value);
      option.textContent = value === 0 ? '0 — точный градиент' : String(value);
      option.selected = value === run.sigma;
      sigma.appendChild(option);
    }
    sigma.addEventListener('change', () => {
      run.sigma = parseFloat(sigma.value);
      setRunning(false);
      resetRun(run);
      refreshView();
    });
    sigmaGroup.appendChild(sigma);
    body.appendChild(sigmaGroup);

    const actions = document.createElement('div');
    actions.className = 'run-actions';
    const colorButton = document.createElement('button');
    colorButton.type = 'button';
    colorButton.className = 'btn';
    colorButton.textContent = 'Цвет';
    colorButton.addEventListener('click', () => {
      const index = RUN_COLORS.indexOf(run.color);
      run.color = RUN_COLORS[(index + 1) % RUN_COLORS.length];
      buildTrajectoryCards();
      renderLegend();
      refreshView();
    });
    const duplicateButton = document.createElement('button');
    duplicateButton.type = 'button';
    duplicateButton.className = 'btn';
    duplicateButton.textContent = 'Копировать';
    duplicateButton.disabled = state.runs.length >= MAX_RUNS;
    duplicateButton.addEventListener('click', () => {
      const copy = createRun(run.method, run.start, state.runs.length);
      copy.params = { ...run.params };
      copy.sigma = run.sigma;
      state.runs.splice(state.runs.indexOf(run) + 1, 0, copy);
      state.selectedRunId = copy.id;
      normalizeRunNames();
      buildTrajectoryCards();
      renderLegend();
      refreshView();
    });
    const removeButton = document.createElement('button');
    removeButton.type = 'button';
    removeButton.className = 'btn run-remove';
    removeButton.textContent = 'Удалить';
    removeButton.disabled = state.runs.length === 1;
    removeButton.addEventListener('click', () => {
      setRunning(false);
      state.runs = state.runs.filter(item => item.id !== run.id);
      if (state.selectedRunId === run.id) state.selectedRunId = state.runs[0].id;
      normalizeRunNames();
      buildTrajectoryCards();
      renderLegend();
      refreshView();
    });
    actions.append(colorButton, duplicateButton, removeButton);
    body.appendChild(actions);
    host.appendChild(card);
  }

  $('btnAddRun').disabled = state.runs.length >= MAX_RUNS;
}


function buildSurfaceChips() {
  const host = $('surfaceChips');
  for (const [id, S] of Object.entries(SURFACES)) {
    const chip = document.createElement('span');
    chip.className = 'chip' + (id === state.surface ? ' active' : '');
    chip.textContent = S.name;
    chip.addEventListener('click', () => {
      if (state.surface === id) return;
      state.surface = id;
      state.S = S;
      host.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
      chip.classList.add('active');
      $('formula').textContent = S.formula;
      buildStatic();
      resetAll(false);
      buildTrajectoryCards();
      setRunning(false);
    });
    host.appendChild(chip);
  }
  $('formula').textContent = state.S.formula;
}

function initControls() {
  const perFrameEl = $('perFrameSel');
  perFrameEl.value = String(state.perFrame);
  perFrameEl.addEventListener('change', () => {
    state.perFrame = parseInt(perFrameEl.value, 10) || 1;
    scheduleMemory();
  });

  const maxStepsEl = $('maxSteps');
  maxStepsEl.value = String(state.maxSteps);
  maxStepsEl.addEventListener('change', () => {
    state.maxSteps = parseInt(maxStepsEl.value, 10) || 200;
    for (const run of state.runs) {
      const st = run.st;
      if (st.status === 'max' && st.path.length - 1 < state.maxSteps) st.status = 'run';
      if (st.status === 'run' && st.path.length - 1 >= state.maxSteps) st.status = 'max';
    }
    refreshView();
  });

  if (cvField) {
    cvField.addEventListener('click', e => {
      const rect = cvField.getBoundingClientRect();
      const px = ((e.clientX - rect.left) * W) / rect.width;
      const py = ((e.clientY - rect.top) * H) / rect.height;
      const [wx, wy] = toWorld(px, py);
      for (const run of targetRuns()) {
        run.start = [wx, wy];
        setRunning(false);
        resetRun(run);
      }
      buildTrajectoryCards();
      refreshView();
    });
  }

  $('btnAddRun').addEventListener('click', () => {
    if (state.runs.length >= MAX_RUNS) return;
    const method = METHODS[state.runs.length % METHODS.length];
    const run = createRun(method.id, state.S.start, state.runs.length);
    state.runs.push(run);
    state.selectedRunId = run.id;
    state.allSelected = false;
    normalizeRunNames();
    buildTrajectoryCards();
    renderLegend();
    refreshView();
  });

  $('statusList').addEventListener('click', event => {
    const item = event.target.closest('.status-item');
    if (item) selectRun(item.dataset.runId);
  });

  $('legend').addEventListener('click', event => {
    const item = event.target.closest('.item');
    if (item) selectRun(item.dataset.runId);
  });

  if ($('btnRun')) {
    $('btnRun').addEventListener('click', () => {
      if (!anyRunning()) resetAll(true);
      setRunning(!state.running);
    });
  }

  if ($('btnStep')) {
    $('btnStep').addEventListener('click', () => {
      setRunning(false);
      advance(1);
      refreshView();
    });
  }

  if ($('btnReset')) {
    $('btnReset').addEventListener('click', () => {
      setRunning(false);
      resetAll(true);
    });
  }

  if ($('btnRandom')) {
    $('btnRandom').addEventListener('click', () => {
      setRunning(false);
      const [xmin, ymin, xmax, ymax] = state.S.dom;
      const w = xmax - xmin;
      const h = ymax - ymin;
      const start = [
        xmin + w * (0.1 + 0.8 * Math.random()),
        ymin + h * (0.1 + 0.8 * Math.random())
      ];
      for (const run of state.runs) {
        run.start = start.slice();
        resetRun(run);
      }
      buildTrajectoryCards();
      refreshView();
    });
  }

  // Выезжающая панель со списком шагов
  const stepsDrawer = $('stepsDrawer');
  const stepsOverlay = $('stepsOverlay');

  const closeSteps = () => {
    if (!stepsDrawer || !stepsOverlay) return;
    stepsDrawer.classList.remove('open');
    stepsOverlay.classList.remove('open');
    stepsDrawer.setAttribute('aria-hidden', 'true');
  };

  const openSteps = () => {
    if (!stepsDrawer || !stepsOverlay) return;
    stepsDrawer.classList.add('open');
    stepsOverlay.classList.add('open');
    stepsDrawer.setAttribute('aria-hidden', 'false');
    renderStepsDrawer();
  };

  if ($('btnStepsDrawer')) $('btnStepsDrawer').addEventListener('click', openSteps);
  if ($('stepsClose')) $('stepsClose').addEventListener('click', closeSteps);
  if (stepsOverlay) stepsOverlay.addEventListener('click', closeSteps);

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && stepsDrawer?.classList.contains('open')) closeSteps();
  });
   const viewChips = $('viewModeChips');
  if (viewChips && cvField && cv3d) {
    viewChips.addEventListener('click', e => {
      const chip = e.target.closest('.chip');
      if (!chip) return;
      const mode = chip.dataset.view;
      if (state.viewMode === mode) return;
      state.viewMode = mode;

      viewChips.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
      chip.classList.add('active');

      cvField.style.display = mode === '2d' ? 'block' : 'none';
      cv3d.style.display    = mode === '3d' ? 'block' : 'none';
      drawField();
    });
  }

  // Вращение и масштабирование 3D-поверхности (как в Desmos 3D)
  if (cv3d) {
    let dragging3d = false;
    let lastX = 0, lastY = 0;

    cv3d.addEventListener('mousedown', e => {
      dragging3d = true;
      lastX = e.clientX;
      lastY = e.clientY;
      cv3d.style.cursor = 'grabbing';
    });

    window.addEventListener('mousemove', e => {
      if (!dragging3d) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;

      state.cam3d.yaw += dx * 0.008;
      state.cam3d.pitch = Math.max(-1.2, Math.min(1.4, state.cam3d.pitch + dy * 0.008));
      if (state.viewMode === '3d' && !state.running) drawField();
    });

    window.addEventListener('mouseup', () => {
      if (!dragging3d) return;
      dragging3d = false;
      cv3d.style.cursor = 'grab';
    });

    cv3d.addEventListener('wheel', e => {
      e.preventDefault();
      const factor = Math.exp(-e.deltaY * 0.0012);
      state.cam3d.zoom = Math.max(1.0, Math.min(4, state.cam3d.zoom * factor));
      if (state.viewMode === '3d' && !state.running) drawField();
    }, { passive: false });
  }
}



function init() {
  loadMemory();
  buildSurfaceChips();
  buildTrajectoryCards();
  renderLegend();
  initControls();
  buildStatic();
  refreshView();
  window.addEventListener('pagehide', saveMemory);
  requestAnimationFrame(frame);
}

init();
