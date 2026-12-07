/* Автоэнкодеры и VAE: распределения на плоскости.
   Математика (смеси гауссиан, сети, Adam) — в model.js, плоскость — в
   plane.js. Цвет — только из public/tokens.css: DOM берёт токены из style.css,
   canvas — из palette.js; своего цвета у страницы нет. */

import {
  SHAPE_IDS, mulberry32, shapeMixture, sampleMixture, samplePrior,
  densityGrid, massLevels, mixtureDensity,
  createModel, trainStep, encode, decode, evaluate, pointKL,
} from './model.js';
import { createScene, drawSceneFrame, drawSphere, drawEllipsoid } from './scene.js';
import { token, tokenRgb, rgba, font } from './palette.js';
import {
  createPlane, createLine, drawLineFrame, drawDensityLine,
  drawBackground, drawGrid, drawHeat, drawContours, drawCircle,
  drawEllipse, drawArrow, drawDot, drawRing, drawDiamond, drawLabel, clipToPlane, DASH,
} from './plane.js';

const $ = id => document.getElementById(id);

/* ---------- Параметры страницы ---------- */

const RANGE = 4;               // обе плоскости — [−4, 4]², в одном масштабе
const DATA_GRID = 192;         // сетка плотности p(x): карта и изолинии
const LATENT_GRID = 88;        // сетка плотности кодов
const LINE_GRID = 256;        // сетка плотности кодов на прямой
const HEAT_POINTS = 224;       // сколько точек участвует в плотности кодов
const MASS_FRACTIONS = [0.5, 0.9, 0.99];
const HIT_SAMPLES = 300;       // сэмплов априора в доле попаданий
const BATCH = 128;
const TRAIN_BUDGET_MS = 10;    // время обучения на кадр
const FIRST_RUN_STEPS = 4000;
const EXTRA_STEPS = 1000;
const ELLIPSE_POINTS = 160;    // сколько эллипсов q(z|x) рисуется
// Сглаживание плотности кодов: у AE код — точка, у VAE к σ² добавляется полоса.
const KDE_BANDWIDTH = { ae: 0.15, vae: 0.05 };
// Плотность стандартной нормальной на плоскости там, где кончаются 99% и 50%
// массы: от неё отсчитывается оттенок карты кодов.
const PRIOR_LEVELS = { lo: 0.01 / (2 * Math.PI), hi: 0.5 / (2 * Math.PI) };
// Вершина стандартной нормальной на прямой: её высота — масштаб обеих кривых.
const PRIOR_PEAK = 1 / Math.sqrt(2 * Math.PI);
const LATENT_SUP = { 1: '¹', 2: '²', 3: '³' };
const LINE_LANES = 8;         // дорожек под осью: на них разложены коды

const SHAPES = {
  blobs: {
    name: 'Кластеры',
    info: 'Пять анизотропных гауссиан: четыре по углам, одна в центре. Обычная двумерная плотность без пустот.',
  },
  ring: {
    name: 'Кольцо',
    info: 'Гауссианы вдоль окружности радиуса 2, радиальная толщина σ = 0.2. Одномерное многообразие с дырой в центре.',
  },
  moons: {
    name: 'Луны',
    info: 'Две вложенные полудуги с шумом σ = 0.16. Одномерное многообразие: непрерывный декодер не может оставить пустоту между дугами.',
  },
  spiral: {
    name: 'Спираль',
    info: 'Спираль Архимеда, 2¼ витка, шум σ = 0.13. Длинное одномерное многообразие, которое не заполняет плоскость.',
  },
};

const state = {
  shape: 'blobs',
  n: 800,
  seed: 20241204,
  mix: null,
  X: null,
  grid: null,
  levels: [],     // [{ mass, level }] — изолинии p(x)
  levelData: 0,   // внешний контур, область 99% массы — «область данных»
  selected: -1,   // закреплённая кликом точка, общая для обеих моделей
  hover: -1,      // точка под курсором
  tab: 'ae',
};

const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d).replace('-', '−') : '—');
const fmtPair = (a, b, d = 2) => `(${fmt(a, d)}, ${fmt(b, d)})`;
/** Координаты dim-мерного вектора: строка i массива coords (dim значений на точку). */
const fmtVec = (coords, i, dim) => `(${Array.from(coords.subarray(i * dim, (i + 1) * dim), v => fmt(v)).join(', ')})`;
const row = (coords, i, dim) => Array.from(coords.subarray(i * dim, (i + 1) * dim));
/** Единичное направление, вдоль которого расходятся подписи 1σ, 2σ, 3σ выбранного эллипсоида. */
const SIGMA_DIR = (() => {
  const v = [0.6, 0.6, 0.53];
  const n = Math.hypot(...v);
  return v.map(x => x / n);
})();
// Пока модель не построена, наведение на скрытую плоскость ищет точку в пустоте.
const NO_CODES = new Float64Array(0);

/* ---------- Выборка и её плотность ---------- */

function regenerateDataset(newSeed = true) {
  if (newSeed) state.seed = Math.floor(Math.random() * 2 ** 31);
  state.mix = shapeMixture(state.shape);
  state.X = sampleMixture(state.mix, state.n, mulberry32(state.seed));
  state.grid = densityGrid(state.mix, RANGE, DATA_GRID);
  state.levels = massLevels(state.mix, MASS_FRACTIONS, { rng: mulberry32(12345) });
  state.levelData = state.levels[state.levels.length - 1].level;
  state.selected = -1;
  state.hover = -1;
  for (const wb of workbenches) resetModel(wb);
  dataDirty = true;
}

/* ---------- Рабочее место модели (AE или VAE) ---------- */

const workbenches = [];
const WORKBENCHES = {};
let dataDirty = true;

function selectHtml(id, options, current) {
  return `<select id="${id}" class="param-select">` +
    options.map(v => `<option value="${v}"${v === current ? ' selected' : ''}>${v}</option>`).join('') +
    '</select>';
}

const LEGEND_DATA = `
  <div class="legend">
    <span class="item"><i class="sw sw-dot"></i>точка x</span>
    <span class="item"><i class="sw sw-ring sw-recon"></i>восстановление x̂</span>
    <span class="item"><i class="sw sw-diamond"></i>сэмпл из априора</span>
    <span class="item"><i class="sw sw-dot sw-selected"></i>выбранная точка</span>
    <span class="item"><i class="sw sw-line"></i>50% · 90% · 99% массы p(x)</span>
  </div>`;

const LEGEND_LATENT = (isVae, k) => `
  <div class="legend">
    <span class="item"><i class="sw sw-dot"></i>код z</span>
    <span class="item"><i class="sw sw-dash"></i>априор N(0, I): 1σ, 2σ, 3σ</span>
    ${isVae ? '<span class="item"><i class="sw sw-ring sw-q"></i>q(z|x), 1σ</span>' : ''}
    <span class="item"><i class="sw sw-diamond"></i>сэмпл из априора</span>
    <span class="item" id="${k}-legendHeat"><i class="sw sw-fill"></i>плотность кодов</span>
  </div>`;

/** Подписи, зависящие от размерности кода; вызывается после смены параметра. */
function renderLatentTexts(wb) {
  const dim = wb.params.latent;
  const vae = wb.kind === 'vae';
  wb.els.latentTitle.textContent = `Скрытое пространство z ∈ ℝ${LATENT_SUP[dim]}`;
  // В ℝ³ карты плотности нет: сцена показывает только точки, сферы и эллипсоиды.
  wb.els.legendHeat.style.display = dim === 3 ? 'none' : '';
  wb.els.btnView.hidden = dim !== 3;
  wb.planeLatent.canvas.classList.toggle('scene', dim === 3);
  const click = 'Клик по пустому месту декодирует произвольное z.';
  wb.els.latentHint.textContent = dim === 3
    ? (vae
        ? 'Тонкие эллипсоиды — q(z|x) всех точек (1σ); у выбранной — 1σ, 2σ и 3σ. Плотность кодов в ℝ³ не рисуется.'
        : 'Код каждой точки — точка; распределение кодов никак не связано с априором N(0, I). Плотность кодов в ℝ³ не рисуется.')
      + ' Вращайте сцену мышью, колесо — масштаб. Клик по пустому месту декодирует произвольное z: оно берётся из плоскости через нуль, параллельной экрану.'
    : dim === 1
      ? (vae
          ? 'Отрезки под осью — интервалы μ(x) ± σ(x); у выбранной — 1σ, 2σ и 3σ. Пунктир — плотность априора, заливка — плотность кодов.'
          : 'Код каждой точки — точка на дорожках под осью; распределение кодов никак не связано с априором N(0, I). Пунктир — плотность априора, заливка — плотность кодов.')
        + ' ' + click
      : (vae
          ? 'Тонкие эллипсы — q(z|x) всех точек (1σ); у выбранной — 1σ, 2σ и 3σ. ' + click
          : 'Код каждой точки — точка; распределение кодов никак не связано с априором N(0, I). ' + click);
}

function buildWorkbench(wb) {
  const k = wb.kind;
  const vae = wb.kind === 'vae';
  const p = wb.params;
  wb.host.innerHTML = `
  <div class="controls">
    <div class="card">
      <h2>Модель и обучение</h2>
      <p class="arch" id="${k}-arch"></p>
      <div class="param-group">
        <span class="label">Размерность кода z</span>
        ${selectHtml(`${k}-latent`, [1, 2, 3], p.latent)}
      </div>
      <div class="param-group">
        <span class="label">Скрытых слоёв (у каждого из E и D)</span>
        ${selectHtml(`${k}-depth`, [2, 3, 4], p.depth)}
      </div>
      <div class="param-group">
        <span class="label">Нейронов в скрытых слоях</span>
        ${selectHtml(`${k}-hidden`, [16, 32, 64, 128], p.hidden)}
      </div>
      <div class="param-group">
        <span class="label">Скорость обучения</span>
        ${selectHtml(`${k}-lr`, [0.003, 0.01, 0.03], p.lr)}
      </div>
      ${vae ? `
      <div class="param-group">
        <span class="label">Шум декодера σₓ</span>
        ${selectHtml(`${k}-sigmaX`, [0.05, 0.1, 0.2, 0.3, 0.5, 1], p.sigmaX)}
      </div>
      <div class="param-group">
        <span class="label">Вес KL-слагаемого β</span>
        ${selectHtml(`${k}-beta`, [0.3, 1, 3, 10], p.beta)}
      </div>` : ''}
      <p class="hint formula">${vae
        ? 'L(x) = ½‖x − x̂‖² / σₓ² + β·KL(q(z|x) ‖ N(0, I)), где z ~ q(z|x)'
        : 'L(x) = ½‖x − x̂‖²: код z детерминирован, скрытое пространство ничем не упорядочено'}</p>
      <div class="btn-row">
        <button class="btn primary" id="${k}-btnRun">⏸ Пауза</button>
        <button class="btn" id="${k}-btnReset">Сброс</button>
      </div>
      <p class="hint status" id="${k}-status"></p>
    </div>

    <div class="card">
      <h2>Генерация из априора</h2>
      <div class="param-group">
        <span class="label">Сэмплов z ~ N(0, I)</span>
        ${selectHtml(`${k}-nSamples`, [20, 40, 100], wb.nSamples)}
      </div>
      <button class="btn accent wide" id="${k}-btnResample">◆ Новые сэмплы</button>
      <p class="hint">Ромбы на скрытой плоскости — сэмплы из априора; на плоскости данных — их образы D(z).</p>
    </div>

    <div class="card">
      <h2>Слои</h2>
      <label class="check"><input type="checkbox" id="${k}-layRecon" checked> Восстановления x̂(x)</label>
      ${vae ? `<label class="check"><input type="checkbox" id="${k}-layEllipses" checked> Эллипсы q(z|x)</label>` : ''}
      <label class="check"><input type="checkbox" id="${k}-layGrid"> Сетка декодера (образ сетки z)</label>
      <label class="check"><input type="checkbox" id="${k}-layHeat" checked> Плотности</label>
      <button class="btn wide" id="${k}-btnView" hidden>↺ Сброс вида</button>
    </div>
  </div>

  <div class="plots">
    <div class="card">
      <div class="plot-title">
        <span>Пространство данных x ∈ ℝ²</span>
        <span class="badge" id="${k}-badgeData"></span>
      </div>
      <canvas id="${k}-cvData" class="plane"></canvas>
      ${LEGEND_DATA}
      <p class="hint">Наведите на точку или кликните: стрелка ведёт к её восстановлению x̂ = D(E(x)); клик закрепляет выбор.</p>
    </div>

    <div class="card">
      <div class="plot-title latent-title">
        <span id="${k}-latentTitle"></span>
        <span class="badge" id="${k}-badgeLatent">${vae ? 'q(z|x) = N(μ(x), σ²(x))' : 'z = E(x)'}</span>
      </div>
      <canvas id="${k}-cvLatent" class="plane"></canvas>
      ${LEGEND_LATENT(vae, k)}
      <p class="hint" id="${k}-latentHint"></p>
    </div>

    <div class="side">
      <div class="card">
        <div class="plot-title">
          <span>Ошибка обучения</span>
          <span class="badge">лог. шкала</span>
        </div>
        <canvas id="${k}-cvLoss" class="chart"></canvas>
      </div>
      <div class="card">
        <h2>Показатели</h2>
        <div id="${k}-stats"></div>
        <p class="hint">«В области данных» — доля сэмплов априора (из ${HIT_SAMPLES}), чей образ D(z) лежит внутри внешнего контура, то есть в области 99% массы p(x).</p>
        <hr>
        <h2>${vae ? 'Выбранная точка и её распределение' : 'Выбранная точка'}</h2>
        <div id="${k}-point"></div>
      </div>
    </div>
  </div>`;

  wb.els = {};
  for (const id of ['arch', 'status', 'badgeData', 'badgeLatent', 'stats', 'point', 'latentTitle', 'latentHint', 'legendHeat', 'btnView']) {
    wb.els[id] = $(`${k}-${id}`);
  }
  wb.planeData = createPlane($(`${k}-cvData`), { r: RANGE, axisLabels: ['x₁', 'x₂'] });
  wb.planeLatent = createPlane($(`${k}-cvLatent`), { r: RANGE, axisLabels: ['z₁', 'z₂'] });
  // Та же плоскость [−4, 4]³ на том же холсте — для кода размерности 3,
  // и прямая [−4, 4] — для размерности 1.
  wb.sceneLatent = createScene($(`${k}-cvLatent`), { r: RANGE });
  wb.lineLatent = createLine($(`${k}-cvLatent`), { r: RANGE });
  wb.els.cvLoss = $(`${k}-cvLoss`);
  renderLatentTexts(wb);
}

function renderArch(wb) {
  const h = wb.params.hidden;
  const d = wb.params.depth;
  // Два слоя — двумя плашками; больше — одной «128 × 4», чтобы строка не разъезжалась.
  const pill = text => `<span class="arrow">→</span><b>${text}</b>`;
  const hidden = d === 2 ? pill(h) + pill(h) : pill(`${h} × ${d}`);
  const z = `z ∈ ℝ${LATENT_SUP[wb.params.latent]}`;
  const code = wb.kind === 'vae' ? 'μ(x), σ(x)' : z;
  wb.els.arch.innerHTML =
    `<span class="arch-row"><span class="arch-name">E:</span><span>x ∈ ℝ²</span>${hidden}<span class="arrow">→</span><span>${code}</span></span>` +
    `<span class="arch-row"><span class="arch-name">D:</span><span>${z}</span>${hidden}<span class="arrow">→</span><span>x̂ = D(z)</span></span>`;
}

function createWorkbench(kind, host) {
  const wb = {
    kind,
    host,
    params: { latent: 2, depth: 2, hidden: 32, lr: 0.01, sigmaX: 0.3, beta: 1 },
    nSamples: 40,
    layers: { recon: true, ellipses: true, grid: false, heat: true },
    model: null,
    running: false,
    maxSteps: FIRST_RUN_STEPS,
    history: { mse: [], kl: [], loss: [] },
    ema: { recon: 0, kl: 0, ready: false },
    // Сэмплы априора, зонд декодера и всё, что считается по текущей модели.
    samples: null,
    hitSamples: null,
    probe: null,        // закреплённый кликом z
    hoverProbe: null,   // z под курсором
    view: null,
    latentGrid: new Float64Array(LATENT_GRID * LATENT_GRID),
    latentLine: new Float64Array(LINE_GRID),
    stats: null,
    heatDirty: true,
    heatTime: 0,
    statsDirty: true,
    statsTime: 0,
    dirty: true,
    els: {},
  };
  buildWorkbench(wb);
  renderArch(wb);
  bindWorkbench(wb);
  return wb;
}

/** Вес восстановления 1/σₓ² (у AE — единица). */
function reconWeight(wb) {
  return wb.kind === 'vae' ? 1 / (wb.params.sigmaX ** 2) : 1;
}

function resetModel(wb) {
  wb.model = createModel({
    kind: wb.kind,
    hidden: wb.params.hidden,
    depth: wb.params.depth,
    latent: wb.params.latent,
    seed: (state.seed * 2 + (wb.kind === 'vae' ? 1 : 0)) >>> 0,
  });
  wb.maxSteps = FIRST_RUN_STEPS;
  wb.history = { mse: [], kl: [], loss: [] };
  wb.ema = { recon: 0, kl: 0, ready: false };
  wb.running = true;
  wb.probe = null;
  wb.hoverProbe = null;
  wb.hitSamples = samplePrior(HIT_SAMPLES, mulberry32(state.seed ^ 0x5bd1e995), wb.params.latent);
  resample(wb);
  wb.view = null;
  wb.stats = null;
  wb.heatDirty = true;
  wb.statsDirty = true;
  wb.dirty = true;
  renderStatus(wb);
}

/** Новые сэмплы из априора N(0, I) — показываются на обеих плоскостях. */
function resample(wb) {
  wb.samples = samplePrior(wb.nSamples, mulberry32(Math.floor(Math.random() * 2 ** 31)), wb.params.latent);
  wb.dirty = true;
}

/** Строка состояния под кнопками: шаг и режим обучения. */
function statusText(wb) {
  const step = wb.model ? wb.model.step : 0;
  return wb.running
    ? `шаг ${step} / ${wb.maxSteps} · идёт обучение`
    : step >= wb.maxSteps
      ? `шаг ${step} · обучение остановлено`
      : `шаг ${step} / ${wb.maxSteps} · пауза`;
}

function renderStatus(wb) {
  wb.els.status.textContent = statusText(wb);
  const finished = wb.model.step >= wb.maxSteps;
  $(`${wb.kind}-btnRun`).textContent = wb.running
    ? '⏸ Пауза'
    : finished ? `▶ Ещё ${EXTRA_STEPS} шагов` : '▶ Продолжить';
}

function bindWorkbench(wb) {
  const k = wb.kind;
  const onParam = key => {
    $(`${k}-${key}`).addEventListener('change', e => {
      wb.params[key] = Number(e.target.value);
      if (key === 'hidden' || key === 'depth' || key === 'latent') renderArch(wb);
      if (key === 'latent') renderLatentTexts(wb);
      resetModel(wb);
    });
  };
  onParam('latent');
  onParam('depth');
  onParam('hidden');
  onParam('lr');
  if (wb.kind === 'vae') {
    onParam('sigmaX');
    onParam('beta');
  }
  $(`${k}-btnRun`).addEventListener('click', () => {
    if (wb.running) {
      wb.running = false;
    } else {
      if (wb.model.step >= wb.maxSteps) wb.maxSteps += EXTRA_STEPS;
      wb.running = true;
    }
    wb.statsDirty = true;
    wb.heatDirty = true;
    wb.dirty = true;
    renderStatus(wb);
  });
  $(`${k}-btnReset`).addEventListener('click', () => resetModel(wb));
  $(`${k}-nSamples`).addEventListener('change', e => {
    wb.nSamples = Number(e.target.value);
    resample(wb);
  });
  $(`${k}-btnResample`).addEventListener('click', () => resample(wb));
  const layer = (id, key) => {
    $(`${k}-${id}`).addEventListener('change', e => {
      wb.layers[key] = e.target.checked;
      wb.dirty = true;
    });
  };
  layer('layRecon', 'recon');
  if (wb.kind === 'vae') layer('layEllipses', 'ellipses');
  layer('layGrid', 'grid');
  layer('layHeat', 'heat');
  $(`${k}-btnView`).addEventListener('click', () => {
    wb.sceneLatent.reset();
    wb.dirty = true;
  });
  const is3d = () => wb.params.latent === 3;
  bindPlane(wb, wb.planeData, 'data');
  bindPlane(wb, wb.planeLatent, 'latent', () => wb.params.latent !== 3);
  bindScene(wb, is3d);
}

/* ---------- Обучение ---------- */

function trainSlice(wb) {
  const p = wb.params;
  const w = reconWeight(wb);
  const beta = wb.kind === 'vae' ? p.beta : 0;
  const t0 = performance.now();
  const hist = wb.history;
  while (wb.running) {
    const out = trainStep(wb.model, state.X, state.n, { lr: p.lr, w, beta, batch: BATCH });
    // Скользящее среднее по мини-батчам; точка истории — каждые 10 шагов.
    const e = wb.ema;
    e.recon = e.ready ? e.recon * 0.9 + out.recon * 0.1 : out.recon;
    e.kl = e.ready ? e.kl * 0.9 + out.kl * 0.1 : out.kl;
    e.ready = true;
    if (wb.model.step % 10 === 0) {
      hist.mse.push(2 * e.recon);
      hist.kl.push(e.kl);
      hist.loss.push(w * e.recon + beta * e.kl);
    }
    if (wb.model.step >= wb.maxSteps) {
      wb.running = false;
      wb.statsDirty = true;
      wb.heatDirty = true;
      renderStatus(wb);
    }
    if (performance.now() - t0 > TRAIN_BUDGET_MS) break;
  }
}

/* ---------- Всё, что считается по текущей модели ---------- */

function refreshView(wb) {
  const n = state.n;
  // Буферы предыдущего кадра используются заново, пока не сменится выборка.
  const prev = wb.view ?? {};
  const view = encode(wb.model, state.X, n, prev);
  view.xh = decode(wb.model, view.mu, n, prev.xh);
  view.sampleX = decode(wb.model, wb.samples, wb.nSamples, prev.sampleX);
  const probe = wb.hoverProbe ?? wb.probe;
  if (probe) view.probeX = decode(wb.model, probe, 1, prev.probeX);
  wb.view = view;
  return view;
}

/** Плотность кодов на скрытой плоскости: смесь q(z|x) по точкам выборки. */
function computeLatentHeat(wb) {
  const n = LATENT_GRID;
  const vals = wb.latentGrid;
  const { mu, sigma } = wb.view;
  const count = state.n;
  const stride = Math.max(1, Math.ceil(count / HEAT_POINTS));
  const band = KDE_BANDWIDTH[wb.kind] ** 2;
  // Точка участвует как гауссиана с дисперсией σ² + band.
  const used = Math.ceil(count / stride);
  const amp = new Float64Array(used);
  const inv = new Float64Array(2 * used);
  const cx = new Float64Array(used);
  const cy = new Float64Array(used);
  for (let j = 0, i = 0; i < count; i += stride, j++) {
    const v0 = (sigma[2 * i] || 0) ** 2 + band;
    const v1 = (sigma[2 * i + 1] || 0) ** 2 + band;
    amp[j] = 1 / (2 * Math.PI * Math.sqrt(v0 * v1));
    inv[2 * j] = 1 / (2 * v0);
    inv[2 * j + 1] = 1 / (2 * v1);
    cx[j] = mu[2 * i];
    cy[j] = mu[2 * i + 1];
  }
  for (let iy = 0; iy < n; iy++) {
    const y = RANGE - 2 * RANGE * iy / (n - 1);
    for (let ix = 0; ix < n; ix++) {
      const x = -RANGE + 2 * RANGE * ix / (n - 1);
      let p = 0;
      for (let j = 0; j < used; j++) {
        const dx = x - cx[j];
        const dy = y - cy[j];
        p += amp[j] * Math.exp(-(inv[2 * j] * dx * dx + inv[2 * j + 1] * dy * dy));
      }
      vals[iy * n + ix] = p / used;
    }
  }
}

/** Плотность кодов на прямой: смесь q(z|x) по точкам выборки. */
function computeLatentLine(wb) {
  const n = LINE_GRID;
  const vals = wb.latentLine;
  const { mu, sigma } = wb.view;
  const count = state.n;
  const stride = Math.max(1, Math.ceil(count / HEAT_POINTS));
  const band = KDE_BANDWIDTH[wb.kind] ** 2;
  const used = Math.ceil(count / stride);
  const amp = new Float64Array(used);
  const inv = new Float64Array(used);
  const cx = new Float64Array(used);
  for (let j = 0, i = 0; i < count; i += stride, j++) {
    const v = (sigma[i] || 0) ** 2 + band;
    amp[j] = 1 / Math.sqrt(2 * Math.PI * v);
    inv[j] = 1 / (2 * v);
    cx[j] = mu[i];
  }
  for (let ix = 0; ix < n; ix++) {
    const x = -RANGE + 2 * RANGE * ix / (n - 1);
    let p = 0;
    for (let j = 0; j < used; j++) {
      const dx = x - cx[j];
      p += amp[j] * Math.exp(-inv[j] * dx * dx);
    }
    vals[ix] = p / used;
  }
}

function refreshStats(wb) {
  const p = wb.params;
  const w = reconWeight(wb);
  const beta = wb.kind === 'vae' ? p.beta : 0;
  const ev = evaluate(wb.model, state.X, state.n, { w, beta });
  const X = decode(wb.model, wb.hitSamples, HIT_SAMPLES);
  let hit = 0;
  for (let i = 0; i < HIT_SAMPLES; i++) {
    if (mixtureDensity(state.mix, X[2 * i], X[2 * i + 1]) >= state.levelData) hit++;
  }
  wb.stats = { ...ev, hit: hit / HIT_SAMPLES };
  renderStats(wb);
}

/* ---------- Рисование ---------- */

function highlighted() {
  return state.hover >= 0 ? state.hover : state.selected;
}

/** Образ сетки [−3, 3]² в плоскости z₁z₂ (при d = 3 — сечение z₃ = 0) под декодером — на плоскости данных. */
function drawDecoderGrid(wb, pl) {
  const { ctx } = pl;
  const G = 3;
  const STEPS = 48;
  const m = STEPS + 1;
  const d = wb.model.latent;
  const Z = new Float64Array(d * m);
  const X = new Float64Array(2 * m);
  clipToPlane(pl);
  const stroke = rgba(tokenRgb('--nn-accent'), 0.45);
  ctx.lineWidth = 1;
  if (d === 1) {
    // Кривая D(z), z ∈ [−3, 3]; точки на ней — целые z.
    for (let i = 0; i < m; i++) Z[i] = -G + 2 * G * i / STEPS;
    decode(wb.model, Z, m, X);
    ctx.strokeStyle = stroke;
    ctx.beginPath();
    for (let i = 0; i < m; i++) {
      const [qx, qy] = pl.px(X[2 * i], X[2 * i + 1]);
      if (i === 0) ctx.moveTo(qx, qy);
      else ctx.lineTo(qx, qy);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    for (let g = -G; g <= G; g++) {
      const [qx, qy] = pl.px(X[2 * (g + G) * STEPS / (2 * G)], X[2 * (g + G) * STEPS / (2 * G) + 1]);
      drawDot(pl, qx, qy, 2.5, token('--nn-accent'));
    }
    ctx.restore();
    return;
  }
  ctx.strokeStyle = stroke;
  ctx.beginPath();
  for (let g = -G; g <= G; g++) {
    for (let i = 0; i <= STEPS; i++) {
      const t = -G + 2 * G * i / STEPS;
      Z[d * i] = g;
      Z[d * i + 1] = t;
    }
    decode(wb.model, Z, m, X);
    for (let i = 0; i < m; i++) {
      const [qx, qy] = pl.px(X[2 * i], X[2 * i + 1]);
      if (i === 0) ctx.moveTo(qx, qy);
      else ctx.lineTo(qx, qy);
    }
    for (let i = 0; i <= STEPS; i++) {
      Z[d * i + 1] = g;
      Z[d * i] = -G + 2 * G * i / STEPS;
    }
    decode(wb.model, Z, m, X);
    for (let i = 0; i < m; i++) {
      const [qx, qy] = pl.px(X[2 * i], X[2 * i + 1]);
      if (i === 0) ctx.moveTo(qx, qy);
      else ctx.lineTo(qx, qy);
    }
  }
  ctx.stroke();
  ctx.restore();
}

/** Сэмплы априора и зонд декодера на обеих плоскостях. */
function drawSamples(wb, pl, coords, stroke) {
  const s = wb.nSamples;
  const size = pl.size;
  const d = wb.model.latent;
  for (let i = 0; i < s; i++) {
    const [qx, qy] = d === 1 ? [pl.px(coords[i])[0], pl.axis - 8] : project(pl, coords, i, d);
    if (qx < -8 || qy < -8 || qx > size + 8 || qy > size + 8) continue;
    drawDiamond(pl, qx, qy, 4.5, token('--nn-green'), stroke);
  }
}

/** Строка i массива coords (d значений на точку) → CSS-пиксели плоскости или сцены. */
function project(pl, coords, i, d, lane = null) {
  if (d === 1) return pl.px(coords[i], lane);
  return d === 2
    ? pl.px(coords[2 * i], coords[2 * i + 1])
    : pl.px(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]);
}

function drawProbe(wb, pl, coords, badge, label) {
  const probe = wb.hoverProbe ?? wb.probe;
  if (!probe) return false;
  const [qx, qy] = project(pl, probe, 0, probe.length);
  drawRing(pl, qx, qy, 5.5, token('--nn-accent-hover'), 1.8);
  drawDot(pl, qx, qy, 1.5, token('--nn-accent-hover'));
  if (badge) {
    // Зонд плоскости — массив [x, y] из plane.world(), сцены — Float64Array.
    const z = probe.length === 2 ? fmtPair(probe[0], probe[1]) : fmtVec(probe, 0, probe.length);
    wb.els.badgeLatent.textContent = `${label} = ${z}, D(z) = ${fmtPair(wb.view.probeX[0], wb.view.probeX[1])}`;
  }
  return true;
}

function drawDataPlane(wb) {
  const pl = wb.planeData;
  pl.fit();
  const X = state.X;
  const n = state.n;
  const v = wb.view;
  const hl = highlighted();
  drawBackground(pl);
  if (wb.layers.heat) {
    drawHeat(pl, state.grid, DATA_GRID, { lo: state.levels[2].level, hi: state.levels[0].level });
  }
  drawGrid(pl);
  if (wb.layers.heat) {
    drawContours(pl, state.grid, DATA_GRID, state.levels.map(l => l.level), {
      color: tokenRgb('--scale-negative'), alpha: 0.75, width: 1,
    });
  }
  if (wb.layers.grid) drawDecoderGrid(wb, pl);

  if (wb.layers.recon) {
    const ring = rgba(tokenRgb('--scale-positive'), 0.5);
    for (let i = 0; i < n; i++) {
      if (i === hl) continue;
      const [qx, qy] = pl.px(v.xh[2 * i], v.xh[2 * i + 1]);
      drawRing(pl, qx, qy, 2.2, ring, 1);
    }
  }
  const dot = rgba(tokenRgb('--nn-text'), 0.5);
  for (let i = 0; i < n; i++) {
    if (i === hl) continue;
    const [qx, qy] = pl.px(X[2 * i], X[2 * i + 1]);
    drawDot(pl, qx, qy, 2, dot);
  }
  drawSamples(wb, pl, v.sampleX, token('--nn-surface'));
  drawProbe(wb, pl, v.probeX, false);
  if (hl >= 0) {
    const recon = tokenRgb('--scale-positive');
    drawArrow(pl, X[2 * hl], X[2 * hl + 1], v.xh[2 * hl], v.xh[2 * hl + 1], { color: recon, width: 1.8 });
    const [hx, hy] = pl.px(X[2 * hl], X[2 * hl + 1]);
    const [rx, ry] = pl.px(v.xh[2 * hl], v.xh[2 * hl + 1]);
    drawRing(pl, rx, ry, 5.5, token('--scale-positive'), 2);
    drawDot(pl, hx, hy, 5, token('--nn-yellow'), { stroke: token('--nn-yellow-ink'), width: 1.6 });
  }
}

function drawLatentPlane(wb) {
  const pl = wb.planeLatent;
  pl.fit();
  const v = wb.view;
  const n = state.n;
  const hl = highlighted();
  const vae = wb.kind === 'vae';
  const accent = tokenRgb('--nn-accent');
  drawBackground(pl);
  if (wb.layers.heat) drawHeat(pl, wb.latentGrid, LATENT_GRID, PRIOR_LEVELS);
  drawGrid(pl);

  // Априор N(0, I): окружности 1σ, 2σ, 3σ.
  for (let s = 1; s <= 3; s++) {
    drawCircle(pl, 0, 0, s, { color: accent, alpha: 0.8, width: 1.2, dash: DASH });
  }
  // Подписи окружностей — по диагонали влево-вверх, где нет имени оси.
  for (let s = 1; s <= 3; s++) {
    const [qx, qy] = pl.px(-s / Math.SQRT2, s / Math.SQRT2);
    drawLabel(pl, `${s}σ`, qx - 3, qy - 3, { color: token('--nn-accent'), align: 'right', baseline: 'bottom' });
  }

  // Эллипсы q(z|x) всех точек — 1σ.
  if (vae && wb.layers.ellipses) {
    const stride = Math.max(1, Math.ceil(n / ELLIPSE_POINTS));
    for (let i = 0; i < n; i += stride) {
      if (i === hl) continue;
      drawEllipse(pl, v.mu[2 * i], v.mu[2 * i + 1], v.sigma[2 * i], v.sigma[2 * i + 1], { color: accent, alpha: 0.18, width: 1 });
    }
  }

  const dot = rgba(tokenRgb('--nn-text'), 0.5);
  for (let i = 0; i < n; i++) {
    if (i === hl) continue;
    const [qx, qy] = pl.px(v.mu[2 * i], v.mu[2 * i + 1]);
    drawDot(pl, qx, qy, 2, dot);
  }
  drawSamples(wb, pl, wb.samples, token('--nn-surface'));

  if (hl >= 0) {
    const ink = tokenRgb('--nn-yellow-ink');
    if (vae) {
      drawEllipse(pl, v.mu[2 * hl], v.mu[2 * hl + 1], v.sigma[2 * hl], v.sigma[2 * hl + 1], {
        color: ink, width: 1.8, fill: rgba(tokenRgb('--nn-yellow'), 0.35),
      });
      drawEllipse(pl, v.mu[2 * hl], v.mu[2 * hl + 1], 2 * v.sigma[2 * hl], 2 * v.sigma[2 * hl + 1], { color: ink, width: 1.3, dash: DASH });
      drawEllipse(pl, v.mu[2 * hl], v.mu[2 * hl + 1], 3 * v.sigma[2 * hl], 3 * v.sigma[2 * hl + 1], { color: ink, width: 1, dash: DASH });
      // Подписи разнесены по углам, чтобы не накладываться при малых σ.
      for (let s = 1; s <= 3; s++) {
        const ang = 0.35 * s;
        const [qx, qy] = pl.px(
          v.mu[2 * hl] + s * v.sigma[2 * hl] * Math.cos(ang),
          v.mu[2 * hl + 1] + s * v.sigma[2 * hl + 1] * Math.sin(ang),
        );
        drawLabel(pl, `${s}σ`, qx + 3, qy, { color: token('--nn-yellow-ink'), align: 'left' });
      }
    }
    const [qx, qy] = pl.px(v.mu[2 * hl], v.mu[2 * hl + 1]);
    drawDot(pl, qx, qy, 5, token('--nn-yellow'), { stroke: ink, width: 1.6 });
  }
  if (!drawProbe(wb, pl, wb.hoverProbe ?? wb.probe, true, 'z')) {
    wb.els.badgeLatent.textContent = vae ? 'q(z|x) = N(μ(x), σ²(x))' : 'z = E(x)';
  }
}

/** Отрезок [mu − k·sigma, mu + k·sigma] на дорожке lane. */
function drawInterval(line, mu, sigma, k, lane, { color, alpha = 1, width = 1, dash = null }) {
  const { ctx } = line;
  const [ax] = line.px(mu - k * sigma, lane);
  const [bx] = line.px(mu + k * sigma, lane);
  const y = Math.round(line.px(mu, lane)[1]) + 0.5;
  ctx.save();
  ctx.strokeStyle = rgba(color, alpha);
  ctx.lineWidth = width;
  ctx.setLineDash(dash ?? []);
  ctx.beginPath();
  ctx.moveTo(ax, y);
  ctx.lineTo(bx, y);
  ctx.stroke();
  ctx.restore();
}

/** Скрытое пространство ℝ¹: прямая z₁, плотности априора и кодов, коды и сэмплы. */
function drawLatentLine(wb) {
  const ln = wb.lineLatent;
  ln.fit();
  const v = wb.view;
  const n = state.n;
  const hl = highlighted();
  const vae = wb.kind === 'vae';
  const accent = tokenRgb('--nn-accent');
  const { ctx } = ln;
  drawBackground(ln);
  // Априор N(0, 1): пунктирная кривая и интервалы ±1σ, ±2σ, ±3σ.
  const prior = new Float64Array(LINE_GRID);
  for (let i = 0; i < LINE_GRID; i++) {
    const z = -RANGE + 2 * RANGE * i / (LINE_GRID - 1);
    prior[i] = PRIOR_PEAK * Math.exp(-0.5 * z * z);
  }
  // Обе кривые — в одном масштабе, по большей из двух вершин: у VAE плотность
  // кодов бывает выше пика априора, и иначе она обрезалась бы плоскими верхами.
  const showHeat = wb.layers.heat;
  let peak = PRIOR_PEAK;
  if (showHeat) {
    for (let i = 0; i < LINE_GRID; i++) peak = Math.max(peak, wb.latentLine[i]);
  }
  if (showHeat) {
    drawDensityLine(ln, wb.latentLine, LINE_GRID, peak, { color: tokenRgb('--scale-negative'), alpha: 0.38, fill: true });
  }
  drawDensityLine(ln, prior, LINE_GRID, peak, { color: accent, alpha: 0.8, dash: DASH });
  drawLineFrame(ln);

  // Коды разложены по дорожкам под осью; у VAE на дорожке — интервал μ ± σ.
  const dot = rgba(tokenRgb('--nn-text'), 0.5);
  const stride = Math.max(1, Math.ceil(n / ELLIPSE_POINTS));
  for (let i = 0; i < n; i++) {
    if (i === hl) continue;
    const lane = i % LINE_LANES;
    if (vae && wb.layers.ellipses && i % stride === 0) {
      drawInterval(ln, v.mu[i], v.sigma[i], 1, lane, { color: accent, alpha: 0.18 });
    }
    const [qx, qy] = ln.px(v.mu[i], lane);
    drawDot(ln, qx, qy, 1.6, dot);
  }
  drawSamples(wb, ln, wb.samples, token('--nn-surface'));

  if (hl >= 0) {
    const ink = tokenRgb('--nn-yellow-ink');
    // Выбранная точка — на своей дорожке; 2σ и 3σ — дорожками выше.
    const lane = Math.max(2, hl % LINE_LANES);
    if (vae) {
      drawInterval(ln, v.mu[hl], v.sigma[hl], 1, lane, { color: ink, width: 1.8 });
      drawInterval(ln, v.mu[hl], v.sigma[hl], 2, lane - 1, { color: ink, width: 1.3, dash: DASH });
      drawInterval(ln, v.mu[hl], v.sigma[hl], 3, lane - 2, { color: ink, width: 1, dash: DASH });
      for (let k = 1; k <= 3; k++) {
        const [qx, qy] = ln.px(v.mu[hl] + k * v.sigma[hl], lane - k + 1);
        drawLabel(ln, `${k}σ`, qx + 3, qy, { color: token('--nn-yellow-ink'), align: 'left' });
      }
    }
    const [qx, qy] = ln.px(v.mu[hl], lane);
    drawDot(ln, qx, qy, 5, token('--nn-yellow'), { stroke: ink, width: 1.6 });
  }
  if (!drawProbe(wb, ln, wb.hoverProbe ?? wb.probe, true, 'z')) {
    wb.els.badgeLatent.textContent = vae ? 'q(z|x) = N(μ(x), σ²(x))' : 'z = E(x)';
  }
}

/** Скрытое пространство ℝ³: сферы априора, коды, эллипсоиды q(z|x) и сэмплы. */
function drawLatentScene(wb) {
  const sc = wb.sceneLatent;
  sc.fit();
  const v = wb.view;
  const n = state.n;
  const hl = highlighted();
  const vae = wb.kind === 'vae';
  const accent = tokenRgb('--nn-accent');
  drawBackground(sc);
  drawSceneFrame(sc);
  // Априор N(0, I₃): сферы 1σ, 2σ, 3σ; в ортографической проекции — окружности.
  for (let s = 1; s <= 3; s++) {
    drawSphere(sc, s, { color: accent, alpha: 0.8, width: 1.2, dash: DASH });
  }
  // Подписи сфер — по диагонали влево-вверх: там нет ни одной оси.
  const c = sc.size / 2;
  for (let s = 1; s <= 3; s++) {
    const q = s * sc.k / Math.SQRT2;
    drawLabel(sc, `${s}σ`, c - q - 3, c - q - 3, { color: token('--nn-accent'), align: 'right', baseline: 'bottom' });
  }

  // Всё, у чего есть глубина, рисуется по порядку: дальнее раньше ближнего.
  const items = [];
  const add = (depth, draw) => items.push({ depth, draw });
  const at = i => sc.px(v.mu[3 * i], v.mu[3 * i + 1], v.mu[3 * i + 2]);
  if (vae && wb.layers.ellipses) {
    const stride = Math.max(1, Math.ceil(n / ELLIPSE_POINTS));
    for (let i = 0; i < n; i += stride) {
      if (i === hl) continue;
      const center = row(v.mu, i, 3);
      const sigma = row(v.sigma, i, 3);
      const [, , depth] = at(i);
      add(depth, () => drawEllipsoid(sc, center, sigma, { color: accent, alpha: 0.18, width: 1 }));
    }
  }
  const dot = rgba(tokenRgb('--nn-text'), 0.5);
  for (let i = 0; i < n; i++) {
    if (i === hl) continue;
    const [px, py, depth] = at(i);
    add(depth, () => drawDot(sc, px, py, 2, dot));
  }
  const s = wb.nSamples;
  const size = sc.size;
  for (let i = 0; i < s; i++) {
    const [px, py, depth] = project(sc, wb.samples, i, 3);
    add(depth, () => {
      if (px < -8 || py < -8 || px > size + 8 || py > size + 8) return;
      drawDiamond(sc, px, py, 4.5, token('--nn-green'), token('--nn-surface'));
    });
  }
  items.sort((a, b) => a.depth - b.depth);
  for (const it of items) it.draw();

  if (hl >= 0) {
    const ink = tokenRgb('--nn-yellow-ink');
    const center = row(v.mu, hl, 3);
    const semi = k => row(v.sigma, hl, 3).map(sig => k * sig);
    if (vae) {
      drawEllipsoid(sc, center, semi(1), { color: ink, width: 1.8, fill: rgba(tokenRgb('--nn-yellow'), 0.35) });
      drawEllipsoid(sc, center, semi(2), { color: ink, width: 1.3, dash: DASH });
      drawEllipsoid(sc, center, semi(3), { color: ink, width: 1, dash: DASH });
      // Подписи расходятся вдоль одного направления, чтобы не накладываться при малых σ.
      for (let k = 1; k <= 3; k++) {
        const [px, py] = sc.px(...center.map((c, j) => c + k * v.sigma[3 * hl + j] * SIGMA_DIR[j]));
        drawLabel(sc, `${k}σ`, px + 3, py, { color: token('--nn-yellow-ink'), align: 'left' });
      }
    }
    const [px, py] = at(hl);
    drawDot(sc, px, py, 5, token('--nn-yellow'), { stroke: ink, width: 1.6 });
  }
  if (!drawProbe(wb, sc, wb.hoverProbe ?? wb.probe, true, 'z')) {
    wb.els.badgeLatent.textContent = vae ? 'q(z|x) = N(μ(x), σ²(x))' : 'z = E(x)';
  }
}

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const sup = n => String(n).split('').map(ch => SUP[ch] || ch).join('');
const pow10 = k => `10${sup(k)}`;

/** Холст графика под CSS-размер и плотность пикселей; размеры в CSS-пикселях. */
function fitChart(cv) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = cv.clientWidth;
  const h = cv.clientHeight;
  const pw = Math.round(w * dpr);
  const ph = Math.round(h * dpr);
  if (cv.width !== pw || cv.height !== ph) {
    cv.width = pw;
    cv.height = ph;
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawLossChart(wb) {
  const { ctx, w, h } = fitChart(wb.els.cvLoss);
  if (w < 60) return;
  const vae = wb.kind === 'vae';
  const series = [{ label: 'MSE', values: wb.history.mse, color: tokenRgb('--nn-accent') }];
  if (vae) {
    series.push({ label: 'KL', values: wb.history.kl, color: tokenRgb('--nn-crimson') });
    series.push({ label: '½MSE/σₓ² + β·KL', values: wb.history.loss, color: tokenRgb('--nn-text-secondary') });
  }
  const pad = { l: 54, r: 14, t: 26, b: 26 };
  ctx.fillStyle = token('--nn-bg');
  ctx.fillRect(0, 0, w, h);

  const len = series[0].values.length;
  if (len < 2) {
    ctx.fillStyle = token('--nn-text-muted');
    ctx.font = font(12);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('График появится после первых шагов обучения', w / 2, h / 2);
    return;
  }

  // Логарифмическая ось y по всем положительным значениям.
  let lo = Infinity;
  let hi = -Infinity;
  for (const s of series) {
    for (const v of s.values) {
      if (v > 0) {
        const t = Math.log10(v);
        if (t < lo) lo = t;
        if (t > hi) hi = t;
      }
    }
  }
  if (hi - lo < 0.5) {
    const c = (hi + lo) / 2;
    lo = c - 0.5;
    hi = c + 0.5;
  }
  const x0 = pad.l;
  const x1 = w - pad.r;
  const y0 = pad.t;
  const y1 = h - pad.b;
  const toX = i => x0 + (x1 - x0) * i / (len - 1);
  const toY = v => y1 - (Math.log10(v) - lo) / (hi - lo) * (y1 - y0);

  // Сетка и подписи: целые декады по y, шаги по x.
  ctx.font = font(11);
  ctx.fillStyle = token('--nn-text-muted');
  ctx.strokeStyle = token('--nn-border');
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let k = Math.ceil(lo); k <= Math.floor(hi); k++) {
    const y = Math.round(toY(10 ** k)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x1, y);
    ctx.stroke();
    ctx.fillText(pow10(k), x0 - 6, y);
  }
  // Шаг делений — «красивый» и такой, чтобы подписи не находили друг на друга.
  const maxStep = len * 10;
  const raw = maxStep / Math.max(2, Math.floor((x1 - x0) / 52));
  const pow = 10 ** Math.floor(Math.log10(raw));
  const base = raw / pow;
  const tick = (base <= 1 ? 1 : base <= 2 ? 2 : base <= 5 ? 5 : 10) * pow;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let s = 0; s <= maxStep; s += tick) {
    const x = Math.round(x0 + (x1 - x0) * s / maxStep) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y1);
    ctx.stroke();
    ctx.fillText(String(s), x, y1 + 6);
  }
  // Легенда — в одну строку над графиком.
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.font = font(11, '600');
  let lx = x0;
  for (const s of series) {
    ctx.fillStyle = rgbOf(s.color);
    ctx.fillText(s.label, lx, y0 - 12);
    lx += ctx.measureText(s.label).width + 18;
  }

  // Линии.
  for (const s of series) {
    ctx.strokeStyle = rgbOf(s.color);
    ctx.lineWidth = 1.8;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < s.values.length; i++) {
      if (!(s.values[i] > 0)) continue;
      const x = toX(i);
      const y = toY(s.values[i]);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
  }
}

function rgbOf(c) {
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
}

function renderStats(wb) {
  const s = wb.stats;
  const vae = wb.kind === 'vae';
  const rows = [
    ['Шаг обучения', String(wb.model.step)],
    ['MSE восстановления ‖x − x̂‖²', fmt(s?.mse, 4)],
  ];
  if (vae) {
    rows.push(['KL(q(z|x) ‖ N(0, I)) на точку, нат', fmt(s?.kl, 3)]);
    rows.push(['Среднее σ', fmt(s?.sigma, 3)]);
    rows.push(['Целевая функция ½MSE/σₓ² + β·KL', fmt(s?.loss, 3)]);
  }
  rows.push(['Сэмплы априора в области данных', s ? `${Math.round(s.hit * 100)}%` : '—']);
  wb.els.stats.innerHTML = rows.map(([k, v]) => `<div class="stat-row"><span>${k}</span><b>${v}</b></div>`).join('');
  wb.els.badgeData.textContent = `N = ${state.n} · в области данных ${s ? Math.round(s.hit * 100) + '%' : '—'}`;
}

function renderPoint(wb) {
  const hl = highlighted();
  const v = wb.view;
  const vae = wb.kind === 'vae';
  if (hl < 0) {
    wb.els.point.innerHTML = '<p class="hint">Наведите курсор на точку данных или её код — здесь появятся координаты; клик закрепляет выбор.</p>';
    return;
  }
  const X = state.X;
  const d = wb.model.latent;
  const dist = Math.hypot(v.xh[2 * hl] - X[2 * hl], v.xh[2 * hl + 1] - X[2 * hl + 1]);
  const rows = [
    ['x', fmtPair(X[2 * hl], X[2 * hl + 1])],
    [vae ? 'μ(x)' : 'z = E(x)', fmtVec(v.mu, hl, d)],
  ];
  if (vae) rows.push(['σ(x)', fmtVec(v.sigma, hl, d)]);
  rows.push(['x̂ = D(z)', fmtPair(v.xh[2 * hl], v.xh[2 * hl + 1])]);
  rows.push(['‖x − x̂‖', fmt(dist, 3)]);
  if (vae) {
    rows.push(['KL(q(z|x) ‖ N(0, I))', `${fmt(pointKL(wb.model, v.mu, v.sigma, hl), 2)} нат`]);
  }
  wb.els.point.innerHTML = rows.map(([k, v]) => `<div class="stat-row"><span>${k}</span><b>${v}</b></div>`).join('');
}

function renderWorkbench(wb) {
  refreshView(wb);
  const t = performance.now();
  if (wb.params.latent !== 3 && (wb.heatDirty || (wb.running && t - wb.heatTime > 150))) {
    if (wb.params.latent === 1) computeLatentLine(wb);
    else computeLatentHeat(wb);
    wb.heatDirty = false;
    wb.heatTime = t;
  }
  if (wb.statsDirty || (wb.running && t - wb.statsTime > 250)) {
    refreshStats(wb);
    wb.statsDirty = false;
    wb.statsTime = t;
  }
  drawDataPlane(wb);
  if (wb.params.latent === 3) drawLatentScene(wb);
  else if (wb.params.latent === 1) drawLatentLine(wb);
  else drawLatentPlane(wb);
  drawLossChart(wb);
  renderPoint(wb);
  wb.els.status.textContent = statusText(wb);
}

/* ---------- Взаимодействие с плоскостями ---------- */

/** Индекс ближайшей к курсору точки массива coords (d значений на точку) или −1, если дальше maxPx. */
function nearestIndex(plane, coords, n, px, py, maxPx, dim = 2) {
  let best = -1;
  let bestD = maxPx * maxPx;
  for (let i = 0; i < n; i++) {
    const [qx, qy] = project(plane, coords, i, dim, i % LINE_LANES);
    const dist2 = (qx - px) ** 2 + (qy - py) ** 2;
    if (dist2 < bestD) {
      bestD = dist2;
      best = i;
    }
  }
  return best;
}

function bindPlane(wb, plane, which, enabled = () => true) {
  const cv = plane.canvas;
  // На скрытой прямой (размерность 1) точки разложены по дорожкам: их позиции
  // и обратное преобразование знает только прямая, а не плоскость.
  const latentView = () => (wb.params.latent === 1 ? wb.lineLatent : plane);
  const pick = e => {
    const rect = cv.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const idx = which === 'data'
      ? nearestIndex(plane, state.X, state.n, px, py, 12)
      : nearestIndex(wb.params.latent === 1 ? wb.lineLatent : plane, wb.view ? wb.view.mu : NO_CODES, state.n, px, py, 10, wb.params.latent);
    return { px, py, idx };
  };
  cv.addEventListener('pointermove', e => {
    if (!enabled()) return;
    const { px, py, idx } = pick(e);
    if (which === 'latent') wb.hoverProbe = idx < 0 ? latentView().world(px, py) : null;
    state.hover = idx;
    wb.dirty = true;
  });
  cv.addEventListener('pointerleave', () => {
    if (!enabled()) return;
    state.hover = -1;
    wb.hoverProbe = null;
    wb.dirty = true;
  });
  cv.addEventListener('click', e => {
    if (!enabled()) return;
    const { px, py, idx } = pick(e);
    if (idx >= 0) {
      state.selected = idx;
    } else if (which === 'latent') {
      const view = latentView();
      const z = view.world(px, py);
      const [qx, qy] = view.px(z[0], z[1]);
      const [ox, oy] = wb.probe ? view.px(wb.probe[0], wb.probe[1]) : [-100, -100];
      // Повторный клик по закреплённому зонду снимает его.
      wb.probe = (qx - ox) ** 2 + (qy - oy) ** 2 < 64 ? null : z;
    } else {
      state.selected = -1;
    }
    wb.dirty = true;
  });
}

/** Скрытое пространство ℝ³: перетаскивание вращает камеру, колесо — масштаб. */
function bindScene(wb, enabled) {
  const sc = wb.sceneLatent;
  const cv = sc.canvas;
  let drag = null;         // { x, y, moved } — текущее перетаскивание
  let dragged = false;     // закончили перетаскиванием: клик не выбирать
  const local = e => {
    const rect = cv.getBoundingClientRect();
    return { px: e.clientX - rect.left, py: e.clientY - rect.top };
  };
  cv.addEventListener('pointerdown', e => {
    if (!enabled()) return;
    drag = { x: e.clientX, y: e.clientY, moved: false };
    dragged = false;
    cv.setPointerCapture(e.pointerId);
    cv.classList.add('dragging');
  });
  cv.addEventListener('pointermove', e => {
    if (!enabled()) return;
    if (drag) {
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      if (drag.moved || Math.hypot(dx, dy) > 3) {
        drag.moved = true;
        sc.rotate(dx, dy);
        drag.x = e.clientX;
        drag.y = e.clientY;
      }
      state.hover = -1;
      wb.hoverProbe = null;
      wb.dirty = true;
      return;
    }
    const { px, py } = local(e);
    const idx = nearestIndex(sc, wb.view ? wb.view.mu : NO_CODES, state.n, px, py, 10, 3);
    wb.hoverProbe = idx < 0 ? sc.world(px, py) : null;
    state.hover = idx;
    wb.dirty = true;
  });
  const release = () => {
    if (!drag) return;
    dragged = drag.moved;
    drag = null;
    cv.classList.remove('dragging');
  };
  cv.addEventListener('pointerup', release);
  cv.addEventListener('pointercancel', release);
  cv.addEventListener('pointerleave', () => {
    if (!enabled() || drag) return;
    state.hover = -1;
    wb.hoverProbe = null;
    wb.dirty = true;
  });
  cv.addEventListener('click', e => {
    if (!enabled()) return;
    const { px, py } = local(e);
    const idx = nearestIndex(sc, wb.view ? wb.view.mu : NO_CODES, state.n, px, py, 10, 3);
    if (idx >= 0) {
      state.selected = idx;
    } else if (dragged) {
      return;
    } else {
      const z = sc.world(px, py);
      const [qx, qy] = sc.px(...z);
      const [ox, oy] = wb.probe ? sc.px(...wb.probe) : [-100, -100];
      // Повторный клик по закреплённому зонду снимает его.
      wb.probe = (qx - ox) ** 2 + (qy - oy) ** 2 < 64 ? null : z;
    }
    wb.dirty = true;
  });
  cv.addEventListener('wheel', e => {
    if (!enabled()) return;
    e.preventDefault();
    sc.zoomBy(Math.exp(-e.deltaY * 0.001));
    wb.dirty = true;
  }, { passive: false });
}

/* ---------- Вкладка данных ---------- */

let dataPlane = null;

function drawDataTab() {
  const pl = dataPlane;
  pl.fit();
  drawBackground(pl);
  drawHeat(pl, state.grid, DATA_GRID, { lo: state.levels[2].level, hi: state.levels[0].level });
  drawGrid(pl);
  drawContours(pl, state.grid, DATA_GRID, state.levels.map(l => l.level), {
    color: tokenRgb('--scale-negative'), alpha: 0.75, width: 1,
  });
  const dot = rgba(tokenRgb('--nn-text'), 0.5);
  for (let i = 0; i < state.n; i++) {
    const [qx, qy] = pl.px(state.X[2 * i], state.X[2 * i + 1]);
    drawDot(pl, qx, qy, 2.2, dot);
  }
  $('dataBadge').textContent = `N = ${state.n} · ${state.mix.k} компонент`;
}

function buildShapeChips() {
  const host = $('shapeChips');
  for (const id of SHAPE_IDS) {
    const chip = document.createElement('span');
    chip.className = 'chip' + (id === state.shape ? ' active' : '');
    chip.textContent = SHAPES[id].name;
    chip.addEventListener('click', () => {
      if (state.shape === id) return;
      state.shape = id;
      host.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
      chip.classList.add('active');
      $('shapeInfo').textContent = SHAPES[id].info;
      regenerateDataset();
    });
    host.appendChild(chip);
  }
  $('shapeInfo').textContent = SHAPES[state.shape].info;
}

/* ---------- Вкладки ---------- */

const TAB_PANELS = { data: 'tabData', ae: 'tabAe', vae: 'tabVae' };

// При открытии из каталога (#embedded) вкладки живут в его шапке, и выбранная
// приходит сюда сообщением; своя строка вкладок — для отдельного открытия.
function selectTab(which) {
  const panel = TAB_PANELS[which];
  if (!panel) return;
  state.tab = which;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === which));
  for (const id of Object.values(TAB_PANELS)) $(id).style.display = 'none';
  $(panel).style.display = 'grid';
  state.hover = -1;
  for (const wb of workbenches) {
    wb.hoverProbe = null;
    wb.dirty = true;
    wb.statsDirty = true;
    wb.heatDirty = true;
  }
  dataDirty = true;
}

function markAllDirty() {
  for (const wb of workbenches) wb.dirty = true;
  dataDirty = true;
}

/* ---------- Цикл ---------- */

function frame() {
  // Следующий кадр планируется до работы: ошибка в кадре не останавливает цикл.
  requestAnimationFrame(frame);
  // Обе модели учатся одновременно, даже когда одна из вкладок скрыта.
  for (const wb of workbenches) {
    if (!wb.running) continue;
    trainSlice(wb);
    wb.dirty = true;
  }
  const wb = WORKBENCHES[state.tab];
  if (wb) {
    if (wb.dirty) {
      renderWorkbench(wb);
      wb.dirty = false;
    }
  } else if (dataDirty) {
    drawDataTab();
    dataDirty = false;
  }
}

function init() {
  buildShapeChips();
  dataPlane = createPlane($('cvData'), { r: RANGE, axisLabels: ['x₁', 'x₂'] });

  const slider = $('nPoints');
  const num = $('nPointsNum');
  const applyN = v => {
    const x = Math.min(2000, Math.max(200, Math.round(v / 100) * 100 || 800));
    if (x !== state.n) {
      state.n = x;
      regenerateDataset(false);
    }
    slider.value = x;
    num.value = x;
  };
  slider.addEventListener('input', () => applyN(Number(slider.value)));
  num.addEventListener('change', () => applyN(Number(num.value.replace(',', '.'))));
  $('btnRegen').addEventListener('click', () => regenerateDataset());

  for (const kind of ['ae', 'vae']) {
    const wb = createWorkbench(kind, $(kind === 'ae' ? 'tabAe' : 'tabVae'));
    workbenches.push(wb);
    WORKBENCHES[kind] = wb;
  }
  regenerateDataset(false);

  document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => selectTab(tab.dataset.tab));
  });
  window.addEventListener('message', e => {
    if (e.origin === location.origin && e.data?.type === 'ml-vis:tab') selectTab(e.data.id);
  });
  window.addEventListener('resize', markAllDirty);
  document.fonts.ready.then(markAllDirty);

  selectTab('ae');
  requestAnimationFrame(frame);
}

init();
