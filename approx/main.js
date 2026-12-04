import {
  ACTIVATIONS, TARGETS, MAX_NEURONS, createModel, createRng, makeSamples, levelAt, barChart, knobPoint,
  modelRmse, solveWeights, greedyModel, addBestNeuron, createAdam, trainStep, runLr,
  sortByShift,
} from './approx.js';
import { token, tokenRgb, neuronRgb } from './palette.js';
import { heroScales, drawHero, drawNeuronPlot, drawPreview, drawLineChart } from './draw.js';

const $ = id => document.getElementById(id);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const fmt = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
const fmtError = v => v.toFixed(v < 0.01 ? 4 : 3);

const GRID_POINTS = 480;      // точек на кривых главного графика
const START_NEURONS = 8;
const V_MAX = 6;              // предел веса при ручной правке
const RUN_EPOCHS = 2000;      // эпох в одном запуске обучения
const EPOCHS_PER_FRAME = 8;
// Крутизна — логарифмический ползунок 0…100: k = 1.5…12.
const STEEP_MIN = 1.5, STEEP_MAX = 12;
const steepOfSlider = t => STEEP_MIN * Math.pow(STEEP_MAX / STEEP_MIN, t / 100);
const sliderOfSteep = k => Math.round(100 * Math.log(k / STEEP_MIN) / Math.log(STEEP_MAX / STEEP_MIN));
const STEEP_HINT = 'Аргумент активации u = k·(x − c): чем больше k, тем круче и уже «столбик».';
const STEEP_HINT_RELU = 'Для ReLU крутизна не меняет форму: она входит в вес нейрона (v·k).';
const STEEP_HINT_HEAVISIDE = 'Ступенька Хевисайда уже предельна: крутизна ни на что не влияет, резкость картинки задаёт число нейронов.';
// Активации, у которых аргумент k·(x − c) не влияет на форму: ползунок крутизны не нужен.
const STEEP_FIXED = { relu: STEEP_HINT_RELU, heaviside: STEEP_HINT_HEAVISIDE };

const state = {
  targetId: 'sin',
  count: 200,
  noise: 0,
  seed: 1,
  xs: new Float64Array(0),   // выборка: через неё сеть видит кривую
  ys: new Float64Array(0),
  yRange: [-1, 1],
  activation: 'sigmoid',
  steepness: 6,
  lr: 0.05,
  model: createModel(),
  order: [],        // индексы нейронов слева направо по сдвигу; карточки построены в этом порядке
  greedyCurve: [],  // RMSE жадной конструкции после n нейронов, n = 0…MAX_NEURONS
  loss: [],         // RMSE по эпохам обучения
  training: null,   // { opt, epoch, running, best: { error, params } } — идёт или на паузе
  reveal: null,     // сколько столбиков показано в пошаговой сборке; null — все
  selected: null,   // индекс нейрона, за который тянут или который выбрали кликом
  hover: null,      // индекс нейрона под курсором
  holdCards: false, // в карточке крутят ползунок: карточки не перестраиваются
  dataDirty: false, // выборку нужно перечитать перед отрисовкой
  scales: null,     // шкалы главного графика с последней отрисовки — для попадания мышью
  knobs: [],
  shown: 0,
};

const currentTarget = () => TARGETS.find(t => t.id === state.targetId);
const currentRmse = () => modelRmse(state.model, state.xs, state.ys, state.activation, state.steepness);

function plural(n, one, few, many) {
  const mod10 = n % 10, mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}

// Размах по y — по целевой кривой с запасом. Постоянен, пока не сменились данные,
// чтобы график не дёргался при правках.
function targetRange(target) {
  let lo = 0, hi = 0;
  for (let p = 0; p <= 400; p++) {
    const y = target.f(target.domain[0] + ((target.domain[1] - target.domain[0]) * p) / 400);
    lo = Math.min(lo, y);
    hi = Math.max(hi, y);
  }
  const pad = (hi - lo) * 0.35 || 1;
  return [lo - pad, hi + pad];
}

// ---------- Конструкция ----------

function dropTraining() {
  state.training = null;
  state.loss = [];
}

// Кривая для диаграммы: та же жадная процедура с нуля до MAX_NEURONS.
function replayGreedy() {
  const curve = [];
  greedyModel(MAX_NEURONS, state.xs, state.ys, state.activation, state.steepness,
    currentTarget().domain, (n, error) => { curve[n] = error; });
  state.greedyCurve = curve;
}

// Жадная конструкция заново: столько же нейронов, каждый следующий — в максимум ошибки.
function rebuildConstruction() {
  stopAll();
  dropTraining();
  state.model = greedyModel(state.model.neurons.length, state.xs, state.ys, state.activation,
    state.steepness, currentTarget().domain);
  state.selected = null;
  state.hover = null;
  replayGreedy();
}

function resample() {
  state.dataDirty = false;
  const target = currentTarget();
  const { xs, ys } = makeSamples(target, state.count, state.noise, createRng(state.seed));
  state.xs = xs;
  state.ys = ys;
  state.yRange = targetRange(target);
  rebuildConstruction();
}

// Смена активации или крутизны при тех же сдвигах: веса пересчитываются точно.
function refitWeights() {
  stopAll();
  dropTraining();
  solveWeights(state.model, state.xs, state.ys, state.activation, state.steepness);
  replayGreedy();
}

function addNeuron() {
  if (state.model.neurons.length >= MAX_NEURONS) return;
  stopAll();
  dropTraining();
  addBestNeuron(state.model, state.xs, state.ys, state.activation, state.steepness, currentTarget().domain);
  state.selected = null;
  requestRender();
}

function removeNeuron() {
  if (!state.model.neurons.length) return;
  stopAll();
  dropTraining();
  state.model.neurons.pop();
  solveWeights(state.model, state.xs, state.ys, state.activation, state.steepness);
  state.selected = null;
  state.hover = null;
  requestRender();
}

// Ручная правка — ползунком или кружком: обучение сбрасывается, веса остальных нейронов не меняются.
function manualEdit() {
  stopAll();
  dropTraining();
}

// ---------- Обучение: запуски Adam с удержанием лучшей точки ----------

function snapshot(model) {
  return { neurons: model.neurons.map(neuron => ({ c: neuron.c, v: neuron.v })), bias: model.bias };
}

function restore(model, params) {
  model.neurons.forEach((neuron, i) => Object.assign(neuron, params.neurons[i]));
  model.bias = params.bias;
}

function toggleTraining() {
  const t = state.training;
  if (t && t.running) {
    stopTraining();
    requestRender();
    return;
  }
  stopReveal();
  if (!t) {
    // Новый запуск с вершины learning rate; кривая ошибки продолжает общую ось эпох.
    // Стартовая точка — первый кандидат в лучшие: запуск не может ухудшить приближение.
    state.training = {
      opt: createAdam(state.model),
      epoch: 0,
      running: true,
      best: { error: currentRmse(), params: snapshot(state.model) },
    };
  } else {
    t.running = true;
  }
  requestAnimationFrame(trainFrame);
}

function trainFrame() {
  const t = state.training;
  if (!t || !t.running) return;
  const domain = currentTarget().domain;
  for (let i = 0; i < EPOCHS_PER_FRAME && t.epoch < RUN_EPOCHS; i++) {
    trainStep(state.model, state.xs, state.ys, state.activation, state.steepness, t.opt,
      runLr(state.lr, t.epoch, RUN_EPOCHS), domain);
    t.epoch++;
    const error = currentRmse();
    state.loss.push(error);
    if (!t.best || error < t.best.error) t.best = { error, params: snapshot(state.model) };
  }
  if (t.epoch >= RUN_EPOCHS) stopTraining();
  else requestAnimationFrame(trainFrame);
  requestRender();
}

// Останов — пауза или конец запуска: модель возвращается в лучшую точку запуска.
// Перезапуск начинается с большого learning rate и уводит модель из оптимума, так что
// без этого «Обучить» мог бы ухудшить уже сошедшееся приближение.
function stopTraining() {
  const t = state.training;
  if (!t) return;
  t.running = false;
  if (t.best) restore(state.model, t.best.params);
  const error = currentRmse();
  if (state.loss[state.loss.length - 1] !== error) state.loss.push(error);
  if (t.epoch >= RUN_EPOCHS) state.training = null;
}

// ---------- Пошаговая сборка: столбики ложатся друг на друга слева направо ----------

let revealTimer = null;

function toggleReveal() {
  const n = state.model.neurons.length;
  if (state.reveal !== null) {
    stopReveal();
    return;
  }
  if (!n) return;
  stopTraining();
  const step = () => {
    if (state.reveal >= n) {
      revealTimer = null;
      state.reveal = null;
    } else {
      state.reveal += 1;
      revealTimer = setTimeout(step, state.reveal >= n ? 900 : 450);
    }
    requestRender();
  };
  state.reveal = 0;
  revealTimer = setTimeout(step, 450);
  requestRender();
}

function stopReveal() {
  if (revealTimer !== null) clearTimeout(revealTimer);
  revealTimer = null;
  if (state.reveal === null) return;
  state.reveal = null;
  requestRender();
}

function stopAll() {
  stopTraining();
  stopReveal();
}

// ---------- Отрисовка ----------

let pending = false;
function requestRender() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    render();
  });
}

// Canvas под devicePixelRatio: рисовка идёт в CSS-пикселях.
function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(canvas.clientWidth)), h = Math.max(1, Math.round(canvas.clientHeight));
  const width = Math.round(w * dpr), height = Math.round(h * dpr);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function denseGrid(domain, count) {
  const xs = new Float64Array(count);
  for (let p = 0; p < count; p++) xs[p] = domain[0] + ((domain[1] - domain[0]) * p) / (count - 1);
  return xs;
}

// Всё, что нужно главному графику: нейроны слева направо, их активации, кружки.
function heroView() {
  const target = currentTarget();
  const { activation, steepness, order } = state;
  const neurons = order.map(i => state.model.neurons[i]);
  const grid = denseGrid(target.domain, GRID_POINTS);
  const shown = state.reveal === null ? neurons.length : Math.min(state.reveal, neurons.length);

  // Клетки столбиков по x (см. barChart); кружок хвата стоит на гладком верхе
  // столбика — уровне конструкции после этого нейрона (knobPoint).
  const geometry = barChart(neurons, state.model.bias, activation, steepness, target.domain);
  const focused = state.selected ?? state.hover;
  const colors = neuronRgb(order.length);
  return {
    domain: target.domain,
    yRange: state.yRange,
    grid,
    target: Float64Array.from(grid, x => target.f(x)),
    samples: { xs: state.xs, ys: state.ys },
    bias: state.model.bias,
    activation,
    steepness,
    shown,
    neurons: neurons.map((neuron, rank) => ({ c: neuron.c, v: neuron.v, rgb: colors[rank] })),
    bars: geometry.slice(0, shown).map((bar, rank) => ({ ...bar, rgb: colors[rank] })),
    startLevel: geometry.length ? geometry[0].base : state.model.bias,
    // В пошаговой сборке подсвечен только что прибывший нейрон.
    highlight: state.reveal > 0 ? shown - 1 : state.reveal === null && focused !== null ? order.indexOf(focused) : null,
    knobs: neurons.slice(0, shown).map((neuron, rank) =>
      knobPoint(neurons, rank, state.model.bias, activation, steepness, target.domain)),
  };
}

function buildCards() {
  const grid = $('neuronGrid');
  const domain = currentTarget().domain;
  const colors = neuronRgb(state.order.length);
  grid.innerHTML = '';
  state.order.forEach((index, rank) => {
    const rgb = colors[rank];
    const card = document.createElement('div');
    card.className = 'neuron-card';
    card.dataset.index = index;
    card.rgb = rgb;
    card.style.setProperty('--approx-neuron', `rgb(${rgb.r}, ${rgb.g}, ${rgb.b})`);

    const head = document.createElement('div');
    head.className = 'neuron-head';
    head.innerHTML = `<span class="neuron-dot"></span><b>Нейрон ${rank + 1}</b>`;
    const canvas = document.createElement('canvas');
    canvas.className = 'neuron-cv';

    card.append(head, canvas);
    card.append(slider('Сдвиг c', 'shift-range', domain[0], domain[1]));
    card.append(slider('Вес v', 'weight-range', -V_MAX, V_MAX));
    grid.appendChild(card);
  });
  $('neuronEmpty').style.display = state.order.length ? 'none' : '';
}

function slider(name, className, min, max) {
  const label = document.createElement('label');
  label.className = 'neuron-slider';
  const input = document.createElement('input');
  input.type = 'range';
  input.className = className;
  input.min = min;
  input.max = max;
  input.step = 0.01;
  const output = document.createElement('output');
  label.append(name, input, output);
  return label;
}

function updateCard(card) {
  const neuron = state.model.neurons[Number(card.dataset.index)];
  const [shift, weight] = card.querySelectorAll('input');
  const [shiftOut, weightOut] = card.querySelectorAll('output');
  // Ползунок, который крутят прямо сейчас, не трогаем: иначе он дёрнется под курсором.
  if (!state.holdCards || document.activeElement !== shift) shift.value = neuron.c;
  if (!state.holdCards || document.activeElement !== weight) weight.value = clamp(neuron.v, -V_MAX, V_MAX);
  shiftOut.textContent = fmt(neuron.c);
  weightOut.textContent = fmt(neuron.v);

  const canvas = card.querySelector('canvas');
  if (canvas.clientWidth) {
    const { ctx, w, h } = fitCanvas(canvas);
    drawNeuronPlot(ctx, w, h, neuron, card.rgb, state.activation, state.steepness,
      currentTarget().domain, state.yRange);
  }
  card.classList.toggle('selected', Number(card.dataset.index) === state.selected);
  card.classList.toggle('hover', Number(card.dataset.index) === state.hover);
}

function drawCharts() {
  const n = state.model.neurons.length;
  const count = fitCanvas($('cvChartCount'));
  drawLineChart(count.ctx, count.w, count.h, [
    { label: 'жадная конструкция', values: state.greedyCurve, color: token('--nn-accent'), points: true, last: false },
  ], {
    xLabel: 'нейронов',
    xCount: MAX_NEURONS + 1,
    marks: [{ x: n, y: currentRmse(), color: token('--nn-crimson'), rgb: tokenRgb('--nn-crimson'), label: 'сейчас' }],
  });

  const loss = fitCanvas($('cvChartLoss'));
  drawLineChart(loss.ctx, loss.w, loss.h,
    state.loss.length > 1 ? [{ label: 'RMSE', values: state.loss, color: token('--nn-accent') }] : [],
    { xLabel: 'эпоха', empty: 'Нажмите «Обучить»: кривая появится здесь' });
}

function updateStats() {
  const n = state.model.neurons.length;
  const error = currentRmse();
  const training = state.training;
  $('neuronCount').textContent = n;
  $('stParams').textContent = 2 * n + 1;
  $('stRmse').textContent = fmtError(error);
  $('stGreedy').textContent = state.greedyCurve[n] === undefined ? '—' : fmtError(state.greedyCurve[n]);
  $('heroBadge').textContent = `${n} ${plural(n, 'нейрон', 'нейрона', 'нейронов')} · RMSE ${fmtError(error)}`;
  $('btnAddNeuron').disabled = n >= MAX_NEURONS;
  $('btnRemoveNeuron').disabled = n === 0;
  $('btnReveal').disabled = n === 0;
  $('btnReveal').textContent = state.reveal !== null ? '⏸ Остановить' : '▶ Собрать по шагам';
  $('btnTrain').textContent = training && training.running ? '⏸ Пауза'
    : training ? '▶ Продолжить обучение' : '▶ Обучить сдвиги и веса';
}

function renderData() {
  const preview = $('cvDataPreview');
  if (!preview.clientWidth) return;
  const { ctx, w, h } = fitCanvas(preview);
  drawPreview(ctx, w, h, currentTarget(), { xs: state.xs, ys: state.ys }, state.yRange);
}

function renderViz() {
  // Пока в карточке крутят ползунок, порядок не меняется: перестройка унесла бы ползунок из-под курсора.
  const order = sortByShift(state.model.neurons);
  if (!state.holdCards && order.join() !== state.order.join()) {
    state.order = order;
    buildCards();
  }

  const view = heroView();
  const hero = $('cvHero');
  if (hero.clientWidth) {
    const { ctx, w, h } = fitCanvas(hero);
    state.scales = heroScales(w, h, view);
    state.knobs = view.knobs;
    state.shown = view.shown;
    drawHero(ctx, w, h, view);
  }
  for (const card of $('neuronGrid').children) updateCard(card);
  drawCharts();
  updateStats();
}

function render() {
  if (state.dataDirty) resample();
  if ($('tabViz').style.display === 'none') renderData();
  else renderViz();
}

// ---------- Кружки на главном графике: тянуть — менять сдвиг и вес ----------

const hero = $('cvHero');
let drag = null; // { index, offsetX, offsetY } — в единицах графика

function pointerPos(event) {
  const rect = hero.getBoundingClientRect();
  return { px: event.clientX - rect.left, py: event.clientY - rect.top };
}

// Ближайший кружок нейрона не дальше 14 px от курсора.
function knobAt(event) {
  const { scales, knobs, shown, order } = state;
  if (!scales) return null;
  const { px, py } = pointerPos(event);
  const { box } = scales;
  let best = null;
  knobs.forEach((knob, rank) => {
    if (rank >= shown) return;
    const ky = Math.max(box.y, Math.min(box.y + box.h, scales.yAt(knob.y)));
    const dist = Math.hypot(scales.xAt(knob.x) - px, ky - py);
    if (dist <= 14 && (!best || dist < best.dist)) best = { index: order[rank], dist };
  });
  return best;
}

function applyDrag(event) {
  const { scales } = state;
  const { px, py } = pointerPos(event);
  const neuron = state.model.neurons[drag.index];
  const domain = currentTarget().domain;
  const { activation, steepness } = state;
  neuron.c = clamp(scales.xOf(px) - drag.offsetX, domain[0], domain[1]);
  // Кружок следует за курсором: вес подбирается так, чтобы верх столбика в точке
  // хвата совпал с курсором. База — уровень конструкции без этого нейрона: его
  // вклад входит и в базу (левый хвост), и в столбик, поэтому делим на phi целиком.
  const sorted = state.model.neurons.slice().sort((a, b) => a.c - b.c);
  const rank = sorted.indexOf(neuron);
  const rest = sorted.filter(other => other !== neuron);
  const knob = knobPoint(sorted, rank, state.model.bias, activation, steepness, domain);
  const base = levelAt(rest, rank, knob.x, state.model.bias, activation, steepness);
  neuron.v = clamp((scales.yOf(py) - drag.offsetY - base) / (knob.phi || 1e-9), -V_MAX, V_MAX);
  requestRender();
}

function setHover(index) {
  if (index === state.hover) return;
  state.hover = index;
  requestRender();
}

hero.addEventListener('pointerdown', event => {
  if (state.reveal !== null) return;
  const hit = knobAt(event);
  if (!hit) return;
  manualEdit();
  const { px, py } = pointerPos(event);
  const knob = state.knobs[state.order.indexOf(hit.index)];
  drag = {
    index: hit.index,
    offsetX: state.scales.xOf(px) - state.model.neurons[hit.index].c,
    offsetY: state.scales.yOf(py) - knob.y,
  };
  state.selected = hit.index;
  state.hover = null;
  hero.setPointerCapture(event.pointerId);
  hero.style.cursor = 'grabbing';
  requestRender();
});

hero.addEventListener('pointermove', event => {
  if (drag) {
    applyDrag(event);
    return;
  }
  const hit = state.reveal === null ? knobAt(event) : null;
  hero.style.cursor = hit ? 'grab' : 'default';
  setHover(hit ? hit.index : null);
});

function endDrag() {
  if (!drag) return;
  drag = null;
  hero.style.cursor = 'default';
  requestRender();
}
hero.addEventListener('pointerup', endDrag);
hero.addEventListener('pointercancel', endDrag);
hero.addEventListener('pointerleave', () => {
  if (!drag) setHover(null);
});

// ---------- Карточки нейронов ----------

const grid = $('neuronGrid');

grid.addEventListener('input', event => {
  const card = event.target.closest('.neuron-card');
  if (!card) return;
  manualEdit();
  state.holdCards = true;
  const neuron = state.model.neurons[Number(card.dataset.index)];
  if (event.target.classList.contains('shift-range')) neuron.c = parseFloat(event.target.value);
  else neuron.v = parseFloat(event.target.value);
  requestRender();
});

grid.addEventListener('change', () => {
  state.holdCards = false;
  requestRender();
});

grid.addEventListener('pointerover', event => {
  const card = event.target.closest('.neuron-card');
  setHover(card ? Number(card.dataset.index) : null);
});

grid.addEventListener('pointerout', event => {
  const to = event.relatedTarget;
  if (!to || !to.closest('.neuron-card')) setHover(null);
});

grid.addEventListener('click', event => {
  const card = event.target.closest('.neuron-card');
  if (!card || event.target.closest('input')) return;
  const index = Number(card.dataset.index);
  state.selected = state.selected === index ? null : index;
  requestRender();
});

// ---------- Панель управления ----------

$('btnAddNeuron').onclick = addNeuron;
$('btnRemoveNeuron').onclick = removeNeuron;
$('btnReset').onclick = () => { rebuildConstruction(); requestRender(); };
$('btnTrain').onclick = toggleTraining;
$('btnReveal').onclick = toggleReveal;

function setSteepness(k) {
  state.steepness = k;
  $('steepRange').value = sliderOfSteep(k);
  $('steepLabel').textContent = k.toFixed(1);
  $('steepNum').value = k.toFixed(1);
}

$('steepRange').oninput = () => {
  setSteepness(steepOfSlider(Number($('steepRange').value)));
  refitWeights();
  requestRender();
};

$('steepNum').onchange = () => {
  let k = parseFloat($('steepNum').value.replace(',', '.'));
  if (isNaN(k)) k = state.steepness;
  setSteepness(clamp(k, STEEP_MIN, STEEP_MAX));
  refitWeights();
  requestRender();
};

$('actSelect').onchange = event => {
  state.activation = event.target.value;
  $('steepRange').disabled = state.activation in STEEP_FIXED;
  $('steepHint').textContent = STEEP_FIXED[state.activation] ?? STEEP_HINT;
  refitWeights();
  requestRender();
};

$('lrNum').onchange = () => {
  let lr = parseFloat($('lrNum').value.replace(',', '.'));
  if (isNaN(lr)) lr = state.lr;
  state.lr = clamp(lr, 0.001, 1);
  $('lrNum').value = state.lr;
};

// ---------- Данные ----------

function dataChanged() {
  state.dataDirty = true;
  requestRender();
}

function renderTargetChips() {
  const box = $('targetChips');
  box.innerHTML = '';
  for (const target of TARGETS) {
    const chip = document.createElement('span');
    chip.className = 'chip' + (target.id === state.targetId ? ' active' : '');
    chip.dataset.target = target.id;
    chip.textContent = target.name;
    box.appendChild(chip);
  }
}

$('targetChips').onclick = event => {
  const chip = event.target.closest('.chip');
  if (!chip || chip.dataset.target === state.targetId) return;
  state.targetId = chip.dataset.target;
  renderTargetChips();
  dataChanged();
};

// Ползунок с полем числа рядом; onCommit вызывается после каждого изменения.
function bindControl(id, key, decimals, onCommit) {
  const slider = $(id), num = $(id + 'Num');
  const commit = () => {
    num.value = state[key].toFixed(decimals);
    onCommit();
  };
  slider.oninput = () => {
    state[key] = parseFloat(slider.value);
    commit();
  };
  num.onchange = () => {
    let v = parseFloat(num.value.replace(',', '.'));
    if (isNaN(v)) v = state[key];
    v = clamp(v, Number(slider.min), Number(slider.max));
    state[key] = v;
    slider.value = v;
    commit();
  };
}

bindControl('count', 'count', 0, dataChanged);
bindControl('noise', 'noise', 2, dataChanged);

$('btnResample').onclick = () => {
  state.seed = (Math.random() * 2 ** 31) | 0;
  dataChanged();
};

// ---------- вкладки ----------
const TAB_PANELS = {
  viz: 'tabViz', data: 'tabData',
};

// При открытии из каталога (#embedded) вкладки живут в его шапке, и выбранная
// приходит сюда сообщением; своя строка вкладок — для отдельного открытия.
function selectTab(which) {
  const panel = TAB_PANELS[which];
  if (!panel) return;
  document.querySelectorAll('.tab').forEach(tab => tab.classList.toggle('active', tab.dataset.tab === which));
  for (const id of Object.values(TAB_PANELS)) $(id).style.display = 'none';
  $(panel).style.display = 'grid';
  requestRender();
}

document.querySelectorAll('.tab').forEach(tab => {
  tab.onclick = () => selectTab(tab.dataset.tab);
});

window.addEventListener('message', (e) => {
  if (e.origin === location.origin && e.data?.type === 'ml-vis:tab') selectTab(e.data.id);
});

// Текст на канвасах рисуется шрифтом Inter: после его загрузки — перерисовать.
document.fonts.ready.then(() => requestRender());
window.addEventListener('resize', requestRender);

// ---------- Старт ----------
renderTargetChips();
setSteepness(state.steepness);
// Столько нейронов должна собрать первая конструкция.
state.model.neurons = Array.from({ length: START_NEURONS }, () => ({ c: 0, v: 0 }));
resample();
render();
