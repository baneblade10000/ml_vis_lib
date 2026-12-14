// ============================================================
// WNN Playground — Windowed nearest neighbour
// Классификация точки сетями из wnn_nn.py: одна сеть на класс, маски-окна
// P_i, плоскости проекций и нормы выходов сетей по классам.
// ============================================================
import { WNN, wnnClassify } from './wnn.js';
import { createCamera, dataBounds, drawScene, gridStep, gridTicks, AXIS_LABELS } from './scene3d.js';
import { classColor, token, tokenRgb, rgba } from './palette.js';

const $ = id => document.getElementById(id);
const AXES = ['x₁', 'x₂', 'x₃'];

// Окна-проекции P_i: по умолчанию все активны, пользователь может отключать.
const MASKS = [
  { p: [1, 1, 0], on: true },
  { p: [0, 1, 1], on: true },
  { p: [1, 0, 1], on: true },
];

const DEFAULT_CLASSES = [
  { n: 40, mean: [-2, -2, -2], variance: [0.36, 0.36, 0.36] },
  { n: 40, mean: [0, 2, 0], variance: [0.36, 0.36, 0.36] },
  { n: 40, mean: [2, -2, 2], variance: [0.36, 0.36, 0.36] },
];

const state = {
  nClasses: 3,
  // Конфиги всех 10 классов; лишние существуют, но скрыты и не участвуют.
  classes: [],
  X: [], y: [],        // обучающая выборка
  classX: [],          // точки каждого класса (матрицы x_train для сетей)
  networks: [],        // по одной сети WNN на класс
  point: null,         // точка для классификации
  result: null,        // выход wnnClassify
  isolate: false,      // показывать только ближайшие из каждого класса
  cam: createCamera(),
  bounds: null,
};

// ---------- хелперы ----------
function parseNum(raw) {
  if (raw == null) return { v: NaN, pending: true };
  const s = String(raw).replace(',', '.').trim();
  if (s === '' || s === '-' || s === '.' || s === '-.' ||
      s === '0.' || s === '-0.' || s === '+.' || s === '+') {
    return { v: NaN, pending: true };
  }
  const v = parseFloat(s);
  return { v, pending: false };
}

function fmtCell(v) {
  if (v == null || isNaN(v)) return '';
  return String(Math.round(v * 1000) / 1000);
}

// Стандартное нормальное: преобразование Бокса — Мюллера.
function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function paintRange(slider) {
  slider.style.setProperty('--range-progress', `${((slider.value - slider.min) / (slider.max - slider.min)) * 100}%`);
}

function downloadCsv(name, text) {
  const blob = new Blob([text], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ---------- параметры классов ----------
function makeClassParams(i) {
  if (DEFAULT_CLASSES[i]) return { ...DEFAULT_CLASSES[i] };
  const m = () => +(Math.random() * 6 - 3).toFixed(1);
  const v = () => +(0.16 + Math.random() * 0.5).toFixed(2);
  return {
    n: 30,
    mean: [m(), m(), m()],
    variance: [v(), v(), v()],
  };
}

state.classes = Array.from({ length: 10 }, (_, i) => makeClassParams(i));

/**
 * Блоки параметров классов: размер выборки, мат. ожидание и дисперсия по
 * каждой оси. Любое изменение перегенерирует выборку.
 */
const classInputRefs = [];

function buildClassControls() {
  const box = $('classParams');
  box.innerHTML = '';

  state.classes.forEach((cp, c) => {
    const block = document.createElement('div');
    block.className = 'class-block';
    block.dataset.class = c;
    block.style.setProperty('--cls', classColor(c));
    if (c >= state.nClasses) block.hidden = true;

    const head = document.createElement('div');
    head.className = 'class-head';
    head.innerHTML = `<i></i> Класс ${c + 1}`;
    block.appendChild(head);

    const group = (label) => {
      const g = document.createElement('div');
      g.className = 'param-group';
      const l = document.createElement('span');
      l.className = 'label';
      l.textContent = label;
      g.appendChild(l);
      block.appendChild(g);
      return g;
    };

    // Размер выборки: слайдер 1–100.
    const gN = group('Элементов в выборке');
    const rowN = document.createElement('div');
    rowN.className = 'param-row';
    rowN.innerHTML = `
      <input type="range" min="1" max="100" step="1" value="${cp.n}">
      <input type="number" inputmode="numeric" class="param-input" min="1" max="100" step="1" value="${cp.n}">`;
    gN.appendChild(rowN);

    // Мат. ожидание и дисперсия по осям x₁ x₂ x₃.
    const coords = (label, key, step) => {
      const g = group(label);
      const row = document.createElement('div');
      row.className = 'coord-row';
      row.innerHTML = `<span class="coord-label">x₁ x₂ x₃</span>` + AXES.map((_, d) =>
        `<input type="number" inputmode="decimal" class="param-input" step="${step}" value="${cp[key][d]}">`
      ).join('');
      g.appendChild(row);
      const inputs = [...row.querySelectorAll('input')];
      inputs.forEach((inp, d) => {
        inp.oninput = () => {
          const { v } = parseNum(inp.value);
          if (!isNaN(v)) {
            cp[key][d] = key === 'variance' ? Math.max(0.0001, v) : v;
            requestRegen();
          }
        };
        inp.onblur = () => {
          const { v } = parseNum(inp.value);
          if (isNaN(v)) inp.value = fmtCell(cp[key][d]);
          else {
            cp[key][d] = key === 'variance' ? Math.max(0.0001, v) : v;
            inp.value = fmtCell(cp[key][d]);
            requestRegen();
          }
        };
      });
      return inputs;
    };

    const meanInputs = coords('Мат. ожидание', 'mean', 0.1);
    const varianceInputs = coords('Дисперсия', 'variance', 0.05);

    const bindPair = (row, key) => {
      const [slider, num] = row.querySelectorAll('input');
      const apply = (v) => {
        const min = +slider.min, max = +slider.max, step = +slider.step || 1;
        let x = Math.min(max, Math.max(min, v));
        x = Number((Math.round(x / step) * step).toFixed(2));
        cp[key] = x;
        slider.value = x;
        num.value = x;
        paintRange(slider);
        requestRegen();
      };
      slider.oninput = () => apply(+slider.value);
      num.oninput = () => {
        const { v } = parseNum(num.value);
        if (!isNaN(v)) apply(v);
      };
      num.onblur = () => { num.value = cp[key]; paintRange(slider); };
      paintRange(slider);
      return slider;
    };
    bindPair(rowN, 'n');

    classInputRefs[c] = { mean: meanInputs, variance: varianceInputs };
    box.appendChild(block);
  });
}

// «Пересоздать»: случайные мат. ожидания и дисперсии у всех классов.
function randomizeClassParams() {
  for (let c = 0; c < 10; c++) {
    const cp = state.classes[c];
    cp.mean = [0, 1, 2].map(() => +(Math.random() * 6 - 3).toFixed(1));
    cp.variance = [0, 1, 2].map(() => +(0.16 + Math.random() * 0.5).toFixed(2));
    const refs = classInputRefs[c];
    if (!refs) continue;
    cp.mean.forEach((v, d) => { refs.mean[d].value = fmtCell(v); });
    cp.variance.forEach((v, d) => { refs.variance[d].value = fmtCell(v); });
  }
}

// ---------- генерация выборки ----------
// Выборка каждого класса — нормальное распределение со своими мат. ожиданием
// и дисперсией по осям; разброс данных целиком задаётся дисперсией.
function generate() {
  state.X = [];
  state.y = [];
  state.classX = [];
  state.networks = [];

  for (let c = 0; c < state.nClasses; c++) {
    const cp = state.classes[c];
    const pts = [];
    for (let i = 0; i < cp.n; i++) {
      const p = [0, 1, 2].map(d =>
        cp.mean[d] + Math.sqrt(Math.max(0, cp.variance[d])) * randn()
      );
      pts.push(p);
      state.X.push(p);
      state.y.push(c);
    }
    state.classX.push(pts);
    // Одна сеть WNN на класс: вес первого слоя — матрица x_train класса.
    state.networks.push(new WNN(pts));
  }

  state.bounds = dataBounds(state.X, state.point ? [state.point] : []);
}

function rebuildNetworks() {
  // После правок точек построчно: собираем матрицы x_train заново.
  state.classX = Array.from({ length: state.nClasses }, () => []);
  for (let i = 0; i < state.X.length; i++) {
    if (state.y[i] < state.nClasses) state.classX[state.y[i]].push(state.X[i]);
  }
  state.networks = state.classX.map(pts => new WNN(pts));
}

// Перегенерация на изменение параметров — не чаще кадра.
let regenQueued = false;
function requestRegen() {
  if (regenQueued) return;
  regenQueued = true;
  requestAnimationFrame(() => {
    regenQueued = false;
    regenerate();
  });
}

function regenerate() {
  generate();
  classify();
  renderAll();
  renderDataTable();
}

// ---------- точка для классификации ----------
function randomPoint() {
  if (!state.X.length) return;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const p of state.X) {
    for (let d = 0; d < 3; d++) {
      if (p[d] < lo[d]) lo[d] = p[d];
      if (p[d] > hi[d]) hi[d] = p[d];
    }
  }
  state.point = [0, 1, 2].map(d => +(lo[d] + Math.random() * (hi[d] - lo[d])).toFixed(3));
  AXES.forEach((_, d) => { $(`px${d + 1}`).value = fmtCell(state.point[d]); });
  classify();
  renderAll();
  renderDataTable();
}

function pointFromCoords() {
  const p = [0, 1, 2].map(d => parseNum($(`px${d + 1}`).value));
  let ok = true;
  p.forEach((r, d) => {
    const inp = $(`px${d + 1}`);
    inp.classList.toggle('invalid', r.pending || isNaN(r.v));
    if (r.pending || isNaN(r.v)) ok = false;
  });
  if (!ok) return;
  state.point = p.map(r => r.v);
  classify();
  renderAll();
}

// ---------- классификация WNN ----------
function activeMasks() {
  return MASKS.filter(m => m.on);
}

function classify() {
  state.bounds = dataBounds(state.X, state.point ? [state.point] : []);
  if (!state.point || !state.networks.length || !activeMasks().length) {
    state.result = null;
    return;
  }
  // Тензор [маска][класс] и норма выходов по окнам для каждого класса.
  state.result = wnnClassify(state.networks, activeMasks(), state.point);
}

// ---------- 3D-сцена ----------
const sceneCv = $('scene3d');
const sceneCtx = sceneCv.getContext('2d');

function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.getBoundingClientRect();
  const w = Math.max(60, Math.round(rect.width));
  const h = Math.max(60, Math.round(rect.height));
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  return { w, h, dpr };
}

// Точки для 3D: в режиме «только ближайшие» остаются точки, победившие
// хотя бы в одном активном окне, и сама точка классификации.
function scenePoints() {
  const pts = [];
  if (!state.isolate) {
    for (let i = 0; i < state.X.length; i++) {
      pts.push({ p: state.X[i], color: classColor(state.y[i]) });
    }
    return pts;
  }
  if (!state.result) return pts;
  const chosen = new Set();
  activeMasks().forEach((m, mi) => {
    state.result.windowNearest[mi].forEach((idx, c) => {
      if (idx < 0) return;
      const p = state.classX[c][idx];
      chosen.add(state.X.indexOf(p));
    });
  });
  for (const i of chosen) {
    if (i >= 0) pts.push({ p: state.X[i], color: classColor(state.y[i]), r: 5.2 });
  }
  return pts;
}

function render3D() {
  const { w, h, dpr } = fitCanvas(sceneCv);
  drawScene(sceneCtx, w, h, dpr, state.cam, state.bounds, scenePoints(), state.point, AXES);
}

// Перетаскивание — вращение, колесо — масштаб, двойной клик — сброс.
let dragging = false;
let dragFrom = null;

sceneCv.addEventListener('mousedown', e => {
  dragging = true;
  dragFrom = { x: e.clientX, y: e.clientY, yaw: state.cam.yaw, pitch: state.cam.pitch };
  sceneCv.classList.add('dragging');
});
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  const dx = e.clientX - dragFrom.x;
  const dy = e.clientY - dragFrom.y;
  // Инвертированное по горизонтали вращение: сцена следует за курсором.
  state.cam.yaw = dragFrom.yaw - dx * 0.008;
  state.cam.pitch = Math.min(1.35, Math.max(-1.35, dragFrom.pitch + dy * 0.008));
  render3D();
});
window.addEventListener('mouseup', () => {
  dragging = false;
  sceneCv.classList.remove('dragging');
});
sceneCv.addEventListener('wheel', e => {
  e.preventDefault();
  state.cam.zoom = Math.min(3.5, Math.max(0.35, state.cam.zoom * Math.exp(-e.deltaY * 0.0012)));
  render3D();
}, { passive: false });
sceneCv.addEventListener('dblclick', () => {
  state.cam = createCamera();
  render3D();
});

$('btnResetCam').onclick = () => {
  state.cam = createCamera();
  render3D();
};

// ---------- плоскости проекций ----------
// По одной плоскости на каждую активную маску: проекция обучающих точек и
// точки классификации на координаты окна; линиями соединена точка с одной
// ближайшей точкой каждого класса в этом окне.
const planeCards = MASKS.map((m, i) => {
  const card = document.createElement('div');
  card.className = 'card plane-card';
  const dims = [0, 1, 2].filter(d => m.p[d]);
  const title = document.createElement('div');
  title.className = 'plane-title';
  title.innerHTML = `Проекция <code>(${m.p.join(', ')})</code> <span class="muted">${AXES[dims[0]]}, ${AXES[dims[1]]}</span>`;
  card.appendChild(title);
  const cv = document.createElement('canvas');
  card.appendChild(cv);
  $('planes').appendChild(card);
  return { card, cv, dims, maskIndex: i };
});

function planeRange(dims) {
  const src = [...state.X, ...(state.point ? [state.point] : [])];
  const lo = [Infinity, Infinity];
  const hi = [-Infinity, -Infinity];
  for (const p of src) {
    dims.forEach((d, k) => {
      if (p[d] < lo[k]) lo[k] = p[d];
      if (p[d] > hi[k]) hi[k] = p[d];
    });
  }
  return [lo, hi].map(bound => bound.map((v, k) => {
    if (!Number.isFinite(v)) return k ? 1 : -1;
    return v;
  }));
}

function renderPlanes() {
  const masks = activeMasks();
  planeCards.forEach(pc => {
    const mask = MASKS[pc.maskIndex];
    pc.card.hidden = !mask.on;
    if (!mask.on || !state.X.length) return;

    const { w, h, dpr } = fitCanvas(pc.cv);
    const ctx = pc.cv.getContext('2d');
    ctx.clearRect(0, 0, w * dpr, h * dpr);

    const dims = pc.dims;
    const [lo, hi] = planeRange(dims);
    dims.forEach((d, k) => {
      const pad = (hi[k] - lo[k]) * 0.06;
      lo[k] -= pad;
      hi[k] += pad;
    });
    // Ноль всегда в кадре: оси координат должны пересекаться в (0, 0).
    const step = gridStep(state.bounds);
    dims.forEach((_, k) => {
      lo[k] = Math.min(lo[k], -step * 0.4);
      hi[k] = Math.max(hi[k], step * 0.4);
    });
    const pad = 18 * dpr;
    const sx = (w * dpr - 2 * pad) / (hi[0] - lo[0] || 1);
    const sy = (h * dpr - 2 * pad) / (hi[1] - lo[1] || 1);
    const px = p => pad + (p[0] - lo[0]) * sx;
    const py = p => h * dpr - pad - (p[1] - lo[1]) * sy;
    const proj = p => ({ x: px([p[dims[0]], p[dims[1]]]), y: py([p[dims[0]], p[dims[1]]]) });

    // Сетка единого масштаба (общий шаг с 3D-сценой) по делениям осей.
    const fontBase = getComputedStyle(document.documentElement).getPropertyValue('--nn-font') || 'sans-serif';
    ctx.font = `${11 * dpr}px ${fontBase}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.strokeStyle = rgba(tokenRgb('--nn-text-muted'), 0.28);
    ctx.fillStyle = rgba(tokenRgb('--nn-text-secondary'), 0.85);
    ctx.lineWidth = 1 * dpr;
    for (const v of gridTicks(lo[0], hi[0], step)) {
      const x = px([v, 0]);
      ctx.beginPath();
      ctx.moveTo(x, pad);
      ctx.lineTo(x, h * dpr - pad);
      ctx.stroke();
    }
    for (const v of gridTicks(lo[1], hi[1], step)) {
      const y = py([0, v]);
      ctx.beginPath();
      ctx.moveTo(pad, y);
      ctx.lineTo(w * dpr - pad, y);
      ctx.stroke();
    }

    // Оси координат через (0, 0): линия, деления, подписи значений.
    const x0 = px([0, 0]);
    const y0 = py([0, 0]);
    ctx.strokeStyle = rgba(tokenRgb('--nn-text-secondary'), 0.9);
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    ctx.moveTo(pad, y0);
    ctx.lineTo(w * dpr - pad, y0);
    ctx.moveTo(x0, pad);
    ctx.lineTo(x0, h * dpr - pad);
    ctx.stroke();

    for (const v of gridTicks(lo[0], hi[0], step)) {
      if (v === 0) continue;
      const x = px([v, 0]);
      ctx.strokeStyle = rgba(tokenRgb('--nn-text-secondary'), 0.9);
      ctx.beginPath();
      ctx.moveTo(x, y0 - 3 * dpr);
      ctx.lineTo(x, y0 + 3 * dpr);
      ctx.stroke();
      ctx.fillText(String(v), x, y0 + 11 * dpr);
    }
    for (const v of gridTicks(lo[1], hi[1], step)) {
      if (v === 0) continue;
      const y = py([0, v]);
      ctx.strokeStyle = rgba(tokenRgb('--nn-text-secondary'), 0.9);
      ctx.beginPath();
      ctx.moveTo(x0 - 3 * dpr, y);
      ctx.lineTo(x0 + 3 * dpr, y);
      ctx.stroke();
      ctx.fillText(String(v), x0 - 14 * dpr, y);
    }

    // Подписи осей: у правого конца горизонтальной и у верха вертикальной.
    ctx.fillStyle = token('--nn-text-secondary');
    ctx.font = `600 ${12 * dpr}px ${fontBase}`;
    ctx.textAlign = 'right';
    ctx.fillText(AXES[dims[0]], w * dpr - pad - 4 * dpr, y0 - 10 * dpr);
    ctx.textAlign = 'left';
    ctx.fillText(AXES[dims[1]], x0 + 10 * dpr, pad + 8 * dpr);

    // Точки: в режиме «только ближайшие» остаются победители окон.
    const maskPos = masks.indexOf(mask);
    const nearestIdx = state.result ? state.result.windowNearest[maskPos] : null;
    const drawPoint = (p, c, big) => {
      const t = proj(p);
      const r = (big ? 5.2 : 3.6) * dpr;
      ctx.fillStyle = classColor(c);
      ctx.strokeStyle = rgba(tokenRgb('--nn-surface'), 0.8);
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.arc(t.x, t.y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    };

    if (state.isolate && nearestIdx) {
      nearestIdx.forEach((idx, c) => {
        if (idx < 0) return;
        drawPoint(state.classX[c][idx], c, true);
      });
    } else {
      for (let i = 0; i < state.X.length; i++) drawPoint(state.X[i], state.y[i], false);
    }

    // Линии к одной ближайшей точке каждого класса в этом окне.
    if (state.point && nearestIdx) {
      const t = proj(state.point);
      nearestIdx.forEach((idx, c) => {
        if (idx < 0) return;
        const n = proj(state.classX[c][idx]);
        ctx.strokeStyle = classColor(c, 0.85);
        ctx.lineWidth = 1.6 * dpr;
        ctx.setLineDash([6 * dpr, 4 * dpr]);
        ctx.beginPath();
        ctx.moveTo(t.x, t.y);
        ctx.lineTo(n.x, n.y);
        ctx.stroke();
        ctx.setLineDash([]);
        drawPoint(state.classX[c][idx], c, true);
      });

      // Точка классификации — тёмный ромб.
      const r = 6.5 * dpr;
      ctx.fillStyle = token('--nn-text');
      ctx.strokeStyle = token('--nn-surface');
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      ctx.moveTo(t.x, t.y - r);
      ctx.lineTo(t.x + r, t.y);
      ctx.lineTo(t.x, t.y + r);
      ctx.lineTo(t.x - r, t.y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
  });
}

// ---------- панель расстояний ----------
function renderDistances() {
  const tensorBox = $('tensorBox');
  const vectorBox = $('distVector');
  vectorBox.innerHTML = '';

  if (!state.point) {
    tensorBox.innerHTML = '<p class="hint" style="margin:0">Создайте точку для классификации — случайную или по координатам.</p>';
    return;
  }
  const masks = activeMasks();
  if (!masks.length || !state.result) {
    tensorBox.innerHTML = '<p class="hint" style="margin:0">Все окна-проекции отключены — включите хотя бы одну, чтобы прогнать точку через сети.</p>';
    return;
  }

  // Тензор выходов сетей [маска × класс]: элемент — relu(max-pooling).
  // Панель — узкий столбик, поэтому значения идут одним вертикальным списком:
  // блок первого окна, под ним второго, третьего, затем нормы.
  const r = state.result;
  const rows = vals => state.classes.slice(0, state.nClasses).map((_, c) =>
    `<div class="out-row"><span style="color:${classColor(c)}">Класс ${c + 1}</span><b>${vals(c)}</b></div>`
  ).join('');
  let html = '';
  masks.forEach((m, mi) => {
    html += `<div class="out-block"><div class="out-head">Окно <code>(${m.p.join(', ')})</code></div>${rows(c => r.tensor[mi][c].toFixed(3))}</div>`;
  });
  const max = Math.max(...r.scores.slice(0, state.nClasses));
  html += `<div class="out-block"><div class="out-head">Норма ‖T‖ = √(Σ Tᵢ²)</div>` +
    rows(c => r.scores[c].toFixed(3) === max.toFixed(3) ? `<u>${r.scores[c].toFixed(3)}</u>` : r.scores[c].toFixed(3)) +
    '</div><p class="hint" style="margin:8px 0 0">Класс — по максимуму нормы (подчёркнуто).</p>';
  tensorBox.innerHTML = html;

  const pred = document.createElement('span');
  pred.className = 'prediction';
  pred.innerHTML = `Предсказанный класс: <span style="color:${classColor(r.predicted)}">${r.predicted + 1}</span>`;
  vectorBox.appendChild(pred);
}

// ---------- общий рендер ----------
function renderAll() {
  render3D();
  renderPlanes();
  renderDistances();
  renderTargetInfo();
}

function renderTargetInfo() {
  const el = $('targetInfo');
  if (!state.point) {
    el.textContent = 'Точка для классификации ещё не создана.';
    return;
  }
  const pred = state.result
    ? `предсказанный класс: ${state.result.predicted + 1}`
    : 'точка не классифицирована (нет активных окон)';
  el.innerHTML = `Точка для классификации: (${state.point.map(v => fmtCell(v)).join(', ')}) · ${pred}`;
}

// ---------- вкладка данных ----------
function rebuildClassFilter() {
  const sel = $('filterClass');
  const current = sel.value;
  sel.innerHTML = '<option value="all">все</option>' +
    [...Array(state.nClasses)].map((_, c) => `<option value="${c}">только ${c + 1}</option>`).join('');
  if ([...sel.options].some(o => o.value === current)) sel.value = current;
}

function renderDataTable() {
  const tbody = $('dataBody');
  if (!tbody) return;
  const filter = $('filterClass').value || 'all';
  const q = ($('searchX').value || '').trim();

  tbody.innerHTML = '';
  let shown = 0;
  for (let i = 0; i < state.X.length; i++) {
    if (filter !== 'all' && String(state.y[i]) !== filter) continue;
    if (q) {
      const s = state.X[i].map(v => v.toFixed(3)).join(' ');
      if (!s.includes(q)) continue;
    }
    shown++;
    const tr = document.createElement('tr');

    const tdIdx = document.createElement('td');
    tdIdx.className = 'muted';
    tdIdx.textContent = i + 1;
    tr.appendChild(tdIdx);

    const tdClass = document.createElement('td');
    const tag = document.createElement('span');
    tag.className = 'class-tag';
    tag.style.setProperty('--cls', classColor(state.y[i]));
    tag.innerHTML = `<i></i> ${state.y[i] + 1}`;
    tdClass.appendChild(tag);
    tr.appendChild(tdClass);

    for (let d = 0; d < 3; d++) {
      const td = document.createElement('td');
      const inp = document.createElement('input');
      inp.className = 'cell-input';
      inp.type = 'text';
      inp.inputMode = 'decimal';
      inp.value = fmtCell(state.X[i][d]);
      const commit = () => {
        const { v } = parseNum(inp.value);
        if (isNaN(v)) {
          inp.value = fmtCell(state.X[i][d]);
          inp.classList.remove('invalid');
          return;
        }
        state.X[i][d] = v;
        inp.value = fmtCell(v);
        inp.classList.remove('invalid');
        rebuildNetworks();
        classify();
        renderAll();
      };
      inp.oninput = () => {
        const { v, pending } = parseNum(inp.value);
        if (pending || isNaN(v)) inp.classList.add('invalid');
        else {
          inp.classList.remove('invalid');
          state.X[i][d] = v;
        }
      };
      inp.onblur = commit;
      td.appendChild(inp);
      tr.appendChild(td);
    }

    const tdDel = document.createElement('td');
    const del = document.createElement('button');
    del.className = 'row-del';
    del.textContent = '×';
    del.title = 'Удалить строку';
    del.onclick = () => {
      state.X.splice(i, 1);
      state.y.splice(i, 1);
      rebuildNetworks();
      classify();
      renderAll();
      renderDataTable();
    };
    tdDel.appendChild(del);
    tr.appendChild(tdDel);

    tbody.appendChild(tr);
  }

  if (!shown) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted" style="text-align:center;padding:20px">Нет строк по фильтру</td></tr>';
  }
  $('dataCount').textContent = `${shown} / ${state.X.length}`;
}

$('filterClass').onchange = renderDataTable;
$('searchX').oninput = renderDataTable;
// Сбросить = пересоздать выборку со случайными параметрами классов.
$('btnResetData').onclick = () => {
  randomizeClassParams();
  regenerate();
};
$('btnExportData').onclick = () => {
  const rows = [['x1', 'x2', 'x3', 'y']].concat(
    state.X.map((p, i) => p.map(v => fmtCell(v)).concat([state.y[i] + 1]))
  );
  downloadCsv('wnn-train.csv', rows.map(r => r.join(',')).join('\n'));
};

// ---------- вкладка данных: строки ----------
// Пределы для новой строки — текущие границы данных (или 0, если пусто).
function dataRange() {
  const lo = [0, 0, 0];
  const hi = [1, 1, 1];
  if (state.X.length) {
    for (let d = 0; d < 3; d++) {
      lo[d] = Infinity;
      hi[d] = -Infinity;
      for (const p of state.X) {
        if (p[d] < lo[d]) lo[d] = p[d];
        if (p[d] > hi[d]) hi[d] = p[d];
      }
    }
  }
  return { lo, hi };
}

$('btnAddRow').onclick = () => {
  const { lo, hi } = dataRange();
  const p = [0, 1, 2].map(d => +(lo[d] + Math.random() * (hi[d] - lo[d])).toFixed(3));
  state.X.push(p);
  state.y.push(Math.floor(Math.random() * Math.max(1, state.nClasses)));
  rebuildNetworks();
  classify();
  renderAll();
  renderDataTable();
  const last = $('dataBody').lastElementChild;
  if (last) {
    last.classList.add('row-flash');
    last.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }
};

// Удаление всех строк — в два клика: первый «взводит» кнопку, второй удаляет.
let clearArmed = null;

function disarmClear() {
  if (clearArmed) clearTimeout(clearArmed);
  clearArmed = null;
  const btn = $('btnClearRows');
  btn.textContent = 'Удалить все строки';
  btn.classList.remove('primary');
}

$('btnClearRows').onclick = () => {
  if (!state.X.length) return;
  const btn = $('btnClearRows');
  if (!clearArmed) {
    btn.textContent = 'Точно удалить?';
    btn.classList.add('primary');
    clearArmed = setTimeout(disarmClear, 3000);
    return;
  }
  disarmClear();
  state.X = [];
  state.y = [];
  state.point = null;
  rebuildNetworks();
  classify();
  renderAll();
  renderDataTable();
};

// ---------- вкладка данных: импорт CSV ----------
// Ожидается x1,x2,x3(,y); достаточно двух числовых колонок — недостающие
// координаты заполняются нулями. Последняя нечисловая (или целочисленная)
// колонка становится меткой класса.
$('csvInput').onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const lines = String(reader.result).replace(/\r/g, '').split('\n')
      .map(l => l.trim()).filter(Boolean);
    if (!lines.length) return;

    const cells = lines.map(l => l.split(/[,;\t]/).map(p => p.trim()));
    let start = 0;
    const head = cells[0].map(v => v.toLowerCase());
    if (head.some(v => isNaN(parseFloat(v)))) start = 1;

    const rawX = [];
    const labels = [];
    for (let i = start; i < cells.length; i++) {
      const nums = cells[i].map(v => parseFloat(v.replace(',', '.')));
      const numeric = nums.filter(v => isFinite(v));
      if (numeric.length < 2) continue;
      const p = [0, 1, 2].map(d => isFinite(nums[d]) ? nums[d] : 0);
      rawX.push(p);
      const last = cells[i][cells[i].length - 1];
      const asNum = parseFloat(last.replace(',', '.'));
      labels.push(Number.isInteger(asNum) ? asNum : NaN);
    }
    if (!rawX.length) { alert('Не удалось распознать CSV. Ожидается: x1,x2,x3(,y)'); return; }

    // Метки: целые значения → классы 0..k-1; без меток все точки — класс 1.
    const known = labels.filter(v => !isNaN(v));
    const distinct = [...new Set(known)].sort((a, b) => a - b);
    state.y = labels.map(v => {
      const idx = distinct.indexOf(v);
      return idx < 0 ? 0 : idx;
    });
    const k = Math.max(1, distinct.length || 1);
    state.X = rawX;
    state.nClasses = Math.min(10, Math.max(1, k));
    $('nClasses').value = state.nClasses;
    $('nClassesNum').value = state.nClasses;
    paintRange($('nClasses'));
    document.querySelectorAll('#classParams .class-block').forEach(b => {
      b.hidden = +b.dataset.class >= state.nClasses;
    });

    rebuildNetworks();
    classify();
    renderAll();
    rebuildClassFilter();
    renderDataTable();
  };
  reader.readAsText(file, 'utf-8');
  e.target.value = '';
};

// ---------- вкладка данных: описательная статистика ----------
function renderStats() {
  const tbody = $('statsBody');
  const balanceEl = $('statsBalance');
  const badgeEl = $('statsBadge');
  if (!tbody) return;
  tbody.innerHTML = '';

  const n = state.X.length;
  badgeEl.textContent = `${n} точек · 3D`;
  if (!n) {
    balanceEl.textContent = 'Нет данных';
    tbody.innerHTML = '<tr><td colspan="8" class="muted" style="text-align:center;padding:16px">Нет данных</td></tr>';
    return;
  }

  const counts = new Array(state.nClasses).fill(0);
  for (const c of state.y) counts[c]++;
  balanceEl.innerHTML = 'Классы: ' + counts.map((cnt, c) =>
    `<span style="color:${classColor(c)};font-weight:600">${c + 1} → ${cnt} (${((cnt / n) * 100).toFixed(1)}%)</span>`
  ).join(' · ');

  for (let d = 0; d < 3; d++) {
    const vals = state.X.map(row => row[d]).filter(v => !isNaN(v)).sort((a, b) => a - b);
    const cnt = vals.length;
    const miss = n - cnt;
    let meanStr = '—', stdStr = '—', minStr = '—', medStr = '—', maxStr = '—';
    if (cnt) {
      const mean = vals.reduce((a, b) => a + b, 0) / cnt;
      const variance = vals.reduce((a, v) => a + (v - mean) ** 2, 0) / cnt;
      const med = cnt % 2 ? vals[(cnt - 1) / 2] : (vals[cnt / 2 - 1] + vals[cnt / 2]) / 2;
      meanStr = mean.toFixed(3);
      stdStr = Math.sqrt(variance).toFixed(3);
      minStr = vals[0].toFixed(3);
      medStr = med.toFixed(3);
      maxStr = vals[cnt - 1].toFixed(3);
    }
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><b>${AXES[d]}</b></td>
      <td>${cnt}</td>
      <td class="${miss > 0 ? 'bad' : 'muted'}">${miss} (${((miss / n) * 100).toFixed(1)}%)</td>
      <td>${meanStr}</td>
      <td>${stdStr}</td>
      <td>${minStr}</td>
      <td><b>${medStr}</b></td>
      <td>${maxStr}</td>`;
    tbody.appendChild(tr);
  }
}

const statsDrawer = $('statsDrawer');
const statsOverlay = $('statsOverlay');
$('btnOpenStats').onclick = () => {
  renderStats();
  statsDrawer.classList.add('open');
  statsOverlay.classList.add('open');
  statsDrawer.setAttribute('aria-hidden', 'false');
};
const closeStats = () => {
  statsDrawer.classList.remove('open');
  statsOverlay.classList.remove('open');
  statsDrawer.setAttribute('aria-hidden', 'true');
};
$('statsClose').onclick = closeStats;
statsOverlay.onclick = closeStats;
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && statsDrawer.classList.contains('open')) closeStats();
});

// ---------- вкладки ----------
const TAB_PANELS = {
  viz: 'tabViz', data: 'tabData',
};

// При открытии из каталога (#embedded) вкладки живут в его шапке, и выбранная
// приходит сюда сообщением; своя строка вкладок — для отдельного открытия.
function selectTab(which) {
  const panel = TAB_PANELS[which];
  if (!panel) return;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === which));
  for (const id of Object.values(TAB_PANELS)) $(id).style.display = 'none';
  $(panel).style.display = 'grid';

  if (which === 'data') { rebuildClassFilter(); renderDataTable(); }
  if (which === 'viz') renderAll();
}

document.querySelectorAll('.tab').forEach(tab => {
  tab.onclick = () => selectTab(tab.dataset.tab);
});

window.addEventListener('message', (e) => {
  if (e.origin === location.origin && e.data?.type === 'ml-vis:tab') selectTab(e.data.id);
});

// ---------- маски и кнопки ----------
$('maskChips').addEventListener('click', e => {
  const chip = e.target.closest('.chip');
  if (!chip) return;
  const mask = MASKS[+chip.dataset.mask];
  mask.on = !mask.on;
  chip.classList.toggle('active', mask.on);
  classify();
  renderAll();
});

$('btnIsolate').onclick = () => {
  state.isolate = !state.isolate;
  $('btnIsolate').classList.toggle('primary', state.isolate);
  render3D();
  renderPlanes();
};

$('btnRandomPoint').onclick = randomPoint;
$('btnPointFromCoords').onclick = pointFromCoords;
// Пересоздать: случайные параметры классов + новая выборка по ним.
$('btnRegen').onclick = () => {
  randomizeClassParams();
  regenerate();
};

// Количество классов: слайдер + число.
function bindNClasses() {
  const slider = $('nClasses');
  const num = $('nClassesNum');
  const apply = v => {
    const x = Math.min(10, Math.max(2, Math.round(v) || 2));
    state.nClasses = x;
    slider.value = x;
    num.value = x;
    paintRange(slider);
    document.querySelectorAll('#classParams .class-block').forEach(b => {
      b.hidden = +b.dataset.class >= x;
    });
    requestRegen();
  };
  slider.oninput = () => apply(+slider.value);
  num.oninput = () => {
    const { v } = parseNum(num.value);
    if (!isNaN(v)) apply(v);
  };
  num.onblur = () => { num.value = state.nClasses; paintRange(slider); };
}

// Холсты меняются вместе с окном — перерисовка.
window.addEventListener('resize', () => {
  syncSide();
  render3D();
  renderPlanes();
});

// Квадрат сцены той же высоты, что левый столбик с параметрами, — но не шире
// того, что влезает: сцена + колонка проекций (треть сцены) + панель выходов.
// Если столбик выше, он ужимается до стороны квадрата и прокручивается сам.
const sideCard = document.querySelector('#tabViz > .card');
const vizMain = document.querySelector('.viz-main');
const DIST_MIN_WIDTH = 210;
function syncSide() {
  const avail = vizMain.getBoundingClientRect().width;
  if (!avail) return;
  sideCard.style.maxHeight = '';
  sideCard.style.overflowY = '';
  // В одну колонку (та же граница, что у .app) квадрат просто во всю ширину.
  if (!window.matchMedia('(min-width: 1201px)').matches) {
    setSide(Math.round(avail));
    return;
  }
  // scrollHeight не зависит от max-height, поэтому цикла здесь нет.
  const natural = sideCard.scrollHeight + 2;
  if (!natural) return;
  const fits = Math.floor((avail - DIST_MIN_WIDTH - 24 + 102 / 3) * 0.75);
  // До 30 px неточности не стоит прокрутки в столбике: панель выходов ужмётся.
  const side = natural - fits < 30 ? natural : Math.max(420, Math.min(Math.round(natural), fits));
  setSide(side);
  if (side < natural) {
    sideCard.style.maxHeight = `${side}px`;
    sideCard.style.overflowY = 'auto';
  }
}
// Задать сторону квадрата и сразу перерисовать холсты под новый размер: иначе
// остаётся рисунок, сделанный под прежний, больший холст.
function setSide(side) {
  if (side === parseFloat(vizMain.style.getPropertyValue('--side'))) return;
  vizMain.style.setProperty('--side', `${side}px`);
  if (state.bounds) { render3D(); renderPlanes(); }
}
new ResizeObserver(syncSide).observe(sideCard);
new ResizeObserver(syncSide).observe(vizMain);

// ---------- старт ----------
buildClassControls();
bindNClasses();
generate();
randomPoint();
renderAll();
