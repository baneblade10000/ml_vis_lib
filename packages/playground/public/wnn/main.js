// ============================================================
// WNN Playground — Windowed nearest neighbour
// Классификация точки сетями из wnn_nn.py: одна сеть на класс, маски-окна
// P_i, плоскости проекций и вектор расстояний до классов.
// ============================================================
import { WNN, wnnClassify } from './wnn.js';
import { createCamera, dataBounds, drawScene, AXIS_LABELS } from './scene3d.js';
import { classColor } from './palette.js';

const $ = id => document.getElementById(id);
const AXES = ['x₁', 'x₂', 'x₃'];

// Окна-маски P_i: по умолчанию все активны, пользователь может отключать.
const MASKS = [
  { p: [1, 1, 0], on: true },
  { p: [0, 1, 1], on: true },
  { p: [1, 0, 1], on: true },
];

const DEFAULT_CLASSES = [
  { n: 40, noise: 0.05, mean: [-2, -2, -2], variance: [0.36, 0.36, 0.36] },
  { n: 40, noise: 0.05, mean: [0, 2, 0], variance: [0.36, 0.36, 0.36] },
  { n: 40, noise: 0.05, mean: [2, -2, 2], variance: [0.36, 0.36, 0.36] },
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
  TABLE: { X: [], y: [] },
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
    noise: 0.05,
    mean: [m(), m(), m()],
    variance: [v(), v(), v()],
  };
}

state.classes = Array.from({ length: 10 }, (_, i) => makeClassParams(i));

/**
 * Блоки параметров классов: размер выборки, шум, мат. ожидание и дисперсия
 * по каждой оси. Любое изменение перегенерирует выборку.
 */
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

    // Шум данных: слайдер 0–0.4.
    const gNoise = group('Шум данных');
    const rowNoise = document.createElement('div');
    rowNoise.className = 'param-row';
    rowNoise.innerHTML = `
      <input type="range" min="0" max="0.4" step="0.01" value="${cp.noise}">
      <input type="number" inputmode="decimal" class="param-input" min="0" max="0.4" step="0.01" value="${cp.noise}">`;
    gNoise.appendChild(rowNoise);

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
    };

    coords('Мат. ожидание', 'mean', 0.1);
    coords('Дисперсия', 'variance', 0.05);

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
    };
    bindPair(rowN, 'n');
    bindPair(rowNoise, 'noise');

    box.appendChild(block);
  });
}

// ---------- генерация выборки ----------
// Выборка каждого класса — нормальное распределение со своими мат. ожиданием
// и дисперсией по осям; шум добавляет равномерный разброс к координатам.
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
        cp.mean[d] + Math.sqrt(Math.max(0, cp.variance[d])) * randn() +
        (Math.random() * 2 - 1) * cp.noise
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
  // Тензор [маска][класс], RMS по окнам и вектор расстояний до классов.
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
  state.cam.yaw = dragFrom.yaw + dx * 0.008;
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
  title.innerHTML = `Окно P<sub>${i + 1}</sub> <code>(${m.p.join(', ')})</code> <span class="muted">проекция ${AXES[dims[0]]}, ${AXES[dims[1]]}</span>`;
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
      const pad = (hi[k] - lo[k]) * 0.1;
      lo[k] -= pad;
      hi[k] += pad;
    });
    const pad = 34 * dpr;
    const sx = (w * dpr - 2 * pad) / (hi[0] - lo[0] || 1);
    const sy = (h * dpr - 2 * pad) / (hi[1] - lo[1] || 1);
    const px = p => pad + (p[0] - lo[0]) * sx;
    const py = p => h * dpr - pad - (p[1] - lo[1]) * sy;
    const proj = p => ({ x: px([p[dims[0]], p[dims[1]]]), y: py([p[dims[0]], p[dims[1]]]) });

    // Сетка по делениям осей.
    const fontBase = getComputedStyle(document.documentElement).getPropertyValue('--nn-font') || 'sans-serif';
    ctx.font = `${11 * dpr}px ${fontBase}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const ticks = (a, b) => {
      const span = b - a;
      const step = span > 8 ? 2 : span > 3 ? 1 : span > 1.2 ? 0.5 : 0.25;
      const out = [];
      for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(v);
      return out;
    };
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    ctx.fillStyle = 'rgba(100, 116, 139, 0.85)';
    ctx.lineWidth = 1 * dpr;
    for (const v of ticks(lo[0], hi[0])) {
      const x = px([v, 0]);
      ctx.beginPath();
      ctx.moveTo(x, pad);
      ctx.lineTo(x, h * dpr - pad);
      ctx.stroke();
      ctx.fillText(String(Math.round(v * 100) / 100), x, h * dpr - pad + 10 * dpr);
    }
    for (const v of ticks(lo[1], hi[1])) {
      const y = py([0, v]);
      ctx.beginPath();
      ctx.moveTo(pad, y);
      ctx.lineTo(w * dpr - pad, y);
      ctx.stroke();
      ctx.fillText(String(Math.round(v * 100) / 100), pad - 12 * dpr, y);
    }

    // Подписи осей.
    ctx.fillStyle = 'rgba(51, 65, 85, 1)';
    ctx.font = `600 ${12 * dpr}px ${fontBase}`;
    ctx.textAlign = 'right';
    ctx.fillText(AXES[dims[0]], w * dpr - pad, h * dpr - pad + 18 * dpr);
    ctx.textAlign = 'left';
    ctx.fillText(AXES[dims[1]], pad - 24 * dpr, pad - 12 * dpr);

    // Точки: в режиме «только ближайшие» остаются победители окон.
    const maskPos = masks.indexOf(mask);
    const nearestIdx = state.result ? state.result.windowNearest[maskPos] : null;
    const drawPoint = (p, c, big) => {
      const t = proj(p);
      const r = (big ? 5.2 : 3.6) * dpr;
      ctx.fillStyle = classColor(c);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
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
      ctx.fillStyle = '#0f172a';
      ctx.strokeStyle = '#ffffff';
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
  const hint = $('distHint');
  vectorBox.innerHTML = '';

  if (!state.point) {
    tensorBox.innerHTML = '<p class="hint" style="margin:0">Создайте точку для классификации — случайную или по координатам.</p>';
    hint.textContent = '';
    return;
  }
  const masks = activeMasks();
  if (!masks.length || !state.result) {
    tensorBox.innerHTML = '<p class="hint" style="margin:0">Все окна-маски отключены — включите хотя бы одну, чтобы прогнать точку через сети.</p>';
    hint.textContent = '';
    return;
  }

  // Тензор выходов сетей [маска × класс]: элемент — relu(max-pooling).
  const r = state.result;
  let html = '<table class="dist-table"><thead><tr><th>Маска</th>';
  for (let c = 0; c < state.nClasses; c++) {
    html += `<th style="color:${classColor(c)}">Класс ${c + 1}</th>`;
  }
  html += '</tr></thead><tbody>';
  masks.forEach((m, mi) => {
    const idx = MASKS.indexOf(m);
    html += `<tr><th>P<sub>${idx + 1}</sub> = (${m.p.join(', ')})</th>`;
    for (let c = 0; c < state.nClasses; c++) {
      html += `<td>${r.tensor[mi][c].toFixed(3)}</td>`;
    }
    html += '</tr>';
  });
  html += '</tbody></table>';
  const rms = [...Array(state.nClasses)].map((_, c) =>
    `<span style="color:${classColor(c)};font-weight:600">Класс ${c + 1} = ${r.scores[c].toFixed(3)}</span>`
  ).join(', ');
  html += `<div class="tensor-head">Среднеквадратичное значение (RMS) выходов по окнам: ${rms}</div>`;
  tensorBox.innerHTML = html;

  // Вектор расстояний до классов (RMS по окнам); класс — по минимуму.
  for (let c = 0; c < state.nClasses; c++) {
    const chip = document.createElement('span');
    chip.className = 'dist-chip' + (c === r.predicted ? ' win' : '');
    chip.style.setProperty('--cls', classColor(c));
    chip.innerHTML = `<i style="background:${classColor(c)}"></i> Класс ${c + 1}: ${r.distances[c].toFixed(3)}`;
    vectorBox.appendChild(chip);
  }
  const pred = document.createElement('span');
  pred.className = 'prediction';
  pred.innerHTML = `Предсказанный класс: <span style="color:${classColor(r.predicted)}">${r.predicted + 1}</span>`;
  vectorBox.appendChild(pred);

  hint.textContent = 'Расстояние класса — среднеквадратичное по окнам расстояний до ближайшей точки класса: ' +
    '½⟨x_test⊙P, x_test⟩ − max_k(⟨x_test⊙P, x_k⟩ − ½⟨x_k, P x_k⟩). ' +
    'Чем больше выход сети, тем ближе точка, поэтому минимум расстояния совпадает с максимумом близости.';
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
$('btnResetData').onclick = regenerate;
$('btnExportData').onclick = () => {
  const rows = [['x1', 'x2', 'x3', 'y']].concat(
    state.X.map((p, i) => p.map(v => fmtCell(v)).concat([state.y[i] + 1]))
  );
  downloadCsv('wnn-train.csv', rows.map(r => r.join(',')).join('\n'));
};

// ---------- вкладка: создание табличных данных ----------
function genTable() {
  const rows = Math.min(2000, Math.max(10, Math.round(+$('tRows').value || 100)));
  const feats = Math.min(6, Math.max(2, Math.round(+$('tFeats').value || 3)));
  const nClasses = Math.min(10, Math.max(2, Math.round(+$('tClasses').value || 3)));
  const noise = Math.min(0.4, Math.max(0, parseNum($('tNoise').value).v || 0));

  $('tRows').value = rows;
  $('tFeats').value = feats;
  $('tClasses').value = nClasses;
  $('tNoise').value = noise;

  const centers = Array.from({ length: nClasses }, () =>
    Array.from({ length: feats }, () => +(Math.random() * 5 - 2.5).toFixed(2))
  );
  const sigmas = Array.from({ length: nClasses }, () =>
    Array.from({ length: feats }, () => +(0.3 + Math.random() * 0.5).toFixed(2))
  );

  state.TABLE.X = [];
  state.TABLE.y = [];
  for (let i = 0; i < rows; i++) {
    const c = i % nClasses;
    const p = Array.from({ length: feats }, (_, d) =>
      +(centers[c][d] + sigmas[c][d] * randn() + (Math.random() * 2 - 1) * noise).toFixed(3)
    );
    state.TABLE.X.push(p);
    state.TABLE.y.push(c);
  }
  renderTableTab();
}

// Табличные данные без пропусков: пустая или нечисловая ячейка откатывается.
function renderTableTab() {
  const head = $('tHead');
  const tbody = $('tBody');
  const { X, y } = state.TABLE;
  const feats = X.length ? X[0].length : 3;

  head.innerHTML = '<tr><th>#</th>' +
    AXES.concat(Array.from({ length: Math.max(0, feats - 3) }, (_, i) => `x${i + 4}`))
      .slice(0, feats).map(a => `<th>${a}</th>`).join('') +
    '<th>Класс</th><th></th></tr>';

  tbody.innerHTML = '';
  X.forEach((row, i) => {
    const tr = document.createElement('tr');

    const tdIdx = document.createElement('td');
    tdIdx.className = 'muted';
    tdIdx.textContent = i + 1;
    tr.appendChild(tdIdx);

    row.forEach((val, d) => {
      const td = document.createElement('td');
      const inp = document.createElement('input');
      inp.className = 'cell-input';
      inp.type = 'text';
      inp.inputMode = 'decimal';
      inp.value = fmtCell(val);
      inp.oninput = () => {
        const { v } = parseNum(inp.value);
        inp.classList.toggle('invalid', isNaN(v));
        if (!isNaN(v)) state.TABLE.X[i][d] = v;
      };
      inp.onblur = () => {
        const { v } = parseNum(inp.value);
        if (isNaN(v)) {
          // Пропуски не допускаются: возврат к прежнему значению.
          inp.value = fmtCell(state.TABLE.X[i][d]);
          inp.classList.remove('invalid');
        } else {
          state.TABLE.X[i][d] = v;
          inp.value = fmtCell(v);
          inp.classList.remove('invalid');
        }
      };
      td.appendChild(inp);
      tr.appendChild(td);
    });

    const tdClass = document.createElement('td');
    const tag = document.createElement('span');
    tag.className = 'class-tag';
    tag.style.setProperty('--cls', classColor(y[i]));
    tag.innerHTML = `<i></i> ${y[i] + 1}`;
    tdClass.appendChild(tag);
    tr.appendChild(tdClass);

    const tdDel = document.createElement('td');
    const del = document.createElement('button');
    del.className = 'row-del';
    del.textContent = '×';
    del.title = 'Удалить строку';
    del.onclick = () => {
      state.TABLE.X.splice(i, 1);
      state.TABLE.y.splice(i, 1);
      renderTableTab();
    };
    tdDel.appendChild(del);
    tr.appendChild(tdDel);

    tbody.appendChild(tr);
  });

  $('tCount').textContent = `${X.length} строк · пропусков: 0`;
}

$('btnGenTable').onclick = genTable;
$('btnAddTableRow').onclick = () => {
  if (!state.TABLE.X.length) genTable();
  const feats = state.TABLE.X[0].length;
  const row = Array.from({ length: feats }, () => +(Math.random() * 5 - 2.5).toFixed(3));
  state.TABLE.X.push(row);
  state.TABLE.y.push(Math.floor(Math.random() * Math.min(state.nClasses, 10)));
  renderTableTab();
  const last = $('tBody').lastElementChild;
  if (last) {
    last.classList.add('row-flash');
    last.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }
};
$('btnExportTable').onclick = () => {
  const { X, y } = state.TABLE;
  if (!X.length) genTable();
  const feats = state.TABLE.X[0].length;
  const rows = [Array.from({ length: feats }, (_, d) => `x${d + 1}`).concat(['y'])].concat(
    state.TABLE.X.map((p, i) => p.map(v => fmtCell(v)).concat([state.TABLE.y[i] + 1]))
  );
  downloadCsv('wnn-table.csv', rows.map(r => r.join(',')).join('\n'));
};

// ---------- вкладки ----------
const TAB_PANELS = {
  viz: 'tabViz', data: 'tabData', edit: 'tabEdit',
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
  if (which === 'edit') {
    if (!state.TABLE.X.length) genTable();
    else renderTableTab();
  }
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
$('btnRegen').onclick = regenerate;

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
  render3D();
  renderPlanes();
});

// ---------- старт ----------
buildClassControls();
bindNClasses();
generate();
randomPoint();
renderAll();
