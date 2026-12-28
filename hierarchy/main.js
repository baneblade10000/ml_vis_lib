// main.js — страница «Иерархическая классификация»: классы с древовидной
// иерархией, эмбеддинг на сферу S² (иерархический триплет-лосс) и на плоскость
// (иерархическая кросс-энтропия). Обе модели учатся одновременно с бюджетом
// времени на кадр. Вычисления — data.js и model.js, примитивы — scene.js,
// plane.js, cells.js, chart.js; цвет — только токены через palette.js.

import { TAXONOMIES, parseTree, generateDataset, BOX } from './data.js';
import {
  anchorTriplets, buildCap, centroids, createCap, createPlaneModel, createSphereModel,
  embedAll, pathAccuracy, predictPath, resetHead, separability, trainPlaneStep, trainSphereStep,
} from './model.js';
import { buildCells, insidePolygon, polygonArea } from './cells.js';
import {
  bestView, createScene, drawAxisNames, drawCap, drawCubeFrame, drawPoints, drawSceneBackground, drawSphereBall,
  layoutSphereLabels,
} from './scene.js';
import {
  DASH, clipToPlane, createPlane, drawBackground, drawCross, drawDot, drawGrid, drawLabel, drawPolygon, drawRing,
  freeLabelSpot,
} from './plane.js';
import { drawLossChart } from './chart.js';
import { mix, rgbCss, rgba, token, tokenRgb } from './palette.js';

const TRAIN_BUDGET_MS = 8;        // миллисекунд обучения на кадр
const STATS_EVERY_MS = 250;       // пересчёт эмбеддингов, шапочек, ячеек и показателей
const HISTORY_EVERY = 20;         // шагов между точками графика
const HISTORY_WINDOW = 240;       // точек графика
const STEP_BUTTON_STEPS = 20;     // шагов по кнопке «Шаг»
const VIEW_BOX = 4;               // плоскость рисуется в квадрате [-4, 4]²
const HOVER_PX = 12;              // радиус захвата точки курсором
const CAMERA_EASE = 0.08;         // доля поворота к выбранному виду за один пересчёт
const MAX_STEPS_PER_FRAME = 64;  // потолок шагов на кадр: бюджет времени — основной ограничитель

// Цвета серий графика: уровни дерева, чтобы не путать с цветами классов (первые три).
const LEVEL_TOKENS = ['--nn-class-4', '--nn-class-5', '--nn-class-6', '--nn-class-7'];
// Шапочки и ячейки: чем глубже уровень, тем тоньше линия. На сфере классы и
// подклассы залиты в один тон (подкласс лежит на классе и темнее вдвое), у
// листьев — только точки. На плоскости, наоборот, залиты классы: их области
// не пересекаются, а подписи подклассов читаются и так.
const CAP_STYLES = [
  { width: 2, alpha: 0.95, fill: 0.07 },
  { width: 1.5, alpha: 0.85, fill: 0.1 },
  { width: 1.2, alpha: 0.75, fill: 0 },
];
const CELL_STYLES = [
  { width: 2, alpha: 1, fill: 0.13 },
  { width: 1.5, alpha: 0.9, fill: 0 },
  { width: 1.3, alpha: 0.8, fill: 0 },
];

const $ = id => document.getElementById(id);
const randomSeed = () => Math.floor(Math.random() * 2 ** 31);

const state = {
  tab: 'sphere',
  taxonomy: 0,
  flat: false,             // ложь — иерархическая потеря, истина — плоская
  running: true,
  lr: 0.01,
  margin: 0.2,
  dataSeed: 1,
  modelSeed: 1,
  perLeaf: 40,
  spread: 0.4,
  levels: [],              // показываемые уровни, индекс — глубина
  hover: -1,
  selected: -1,
  probe: null,             // закреплённый зонд плоскости [z₁, z₂]
  hoverProbe: null,        // зонд под курсором
  cameraTouched: false,
  step: 0,
};

let hier;
let data;
let ink = [0, 0, 0];
let alarm = [0, 0, 0]; // шапочка, внутри которой оказалась чужая точка
let colors = [];
let fills = [];
let edges = [];
let sphere = null;
let plane = null;
let dataOrder = new Int32Array(0);
let dirty = true;
let historyEvery = HISTORY_EVERY; // шагов между точками графика; растёт, когда окно переполняется
let lastStatsAt = 0;
let lastStatsStep = -1;
let rateStep = 0;
let rateAt = 0;
let rate = 0;

// Радиус обзора куба: в него при любом повороте помещаются рёбра куба [−3, 3]³
// и почти все точки (центры в кубе, шум σ = 0.4 выводит единицы за его пределы).
const DATA_VIEW = 5.4;
// Радиус обзора сферы: вокруг шара остаётся место для подписей классов за обводкой.
const sphereScene = createScene($('sphereCanvas'), { r: 1.28 });
const dataScene = createScene($('dataCanvas'), { r: DATA_VIEW });
// Не 45°: при них два вертикальных ребра куба ложатся на ось x₃.
dataScene.yaw = 0.62;
const planeView = createPlane($('planeCanvas'), { r: VIEW_BOX });

/* ---------- Данные, цвета, модели ---------- */

function newOrder(n) {
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  return order;
}

/** Цвета узлов: верхний класс — цвет палитры, глубже — смеси с чернилами: чем глубже, тем темнее. */
function buildColors() {
  ink = tokenRgb('--nn-text');
  alarm = tokenRgb('--nn-crimson');
  // Идентификаторы идут сверху вниз: цвет родителя уже вычислен.
  colors = [];
  for (const node of hier.nodes) {
    if (node.depth === 0) {
      colors.push(ink);
    } else if (node.depth === 1) {
      const top = hier.nodes[0].children.indexOf(node.id);
      colors.push(tokenRgb(`--nn-class-${(top % 10) + 1}`));
    } else {
      const siblings = hier.nodes[node.parent].children;
      colors.push(mix(colors[node.parent], ink, 0.45 * (siblings.indexOf(node.id) + 1) / (siblings.length + 1)));
    }
  }
  fills = colors.map(rgbCss);
  edges = colors.map(c => rgbCss(mix(c, ink, 0.4)));
}

/** Обе модели с одной инициализацией: плоская и иерархическая потери сравнимы честно. */
function resetModels() {
  const seed = state.modelSeed;
  const sphereModel = createSphereModel(data, hier, seed);
  sphereModel.margin = state.margin;
  sphereModel.flat = state.flat;
  const planeModel = createPlaneModel(data, hier, seed);
  planeModel.flat = state.flat;
  resetHead(planeModel, seed);
  const history = () => ({ steps: [], level: Array.from({ length: hier.depth + 1 }, () => []) });

  sphere = {
    model: sphereModel,
    E: new Float64Array(data.n * 3),
    C: new Float64Array(hier.nodes.length * 3),
    caps: hier.nodes.map(() => createCap()),
    sep: new Float64Array(hier.depth + 1),
    order: newOrder(data.n),
    history: history(),
    loss: NaN,
    level: null,
  };
  plane = {
    model: planeModel,
    E: new Float64Array(data.n * 2),
    cells: [],
    acc: new Float64Array(hier.depth + 1),
    history: history(),
    loss: NaN,
    level: null,
  };

  state.step = 0;
  historyEvery = HISTORY_EVERY;
  state.hover = -1;
  state.selected = -1;
  state.probe = null;
  state.hoverProbe = null;
  state.cameraTouched = false;
  rate = 0;
  rateStep = 0;
  rateAt = performance.now();
  lastStatsStep = -1;
  refreshStats(true);
  dirty = true;
}

/** Новая выборка: те же модели с той же инициализацией, история и выбор — заново. */
function regenerateData() {
  data = generateDataset(hier, { seed: state.dataSeed, perLeaf: state.perLeaf, spread: state.spread });
  dataOrder = newOrder(data.n);
  resetModels();
  renderDataSummary();
}

/** Новая таксономия: дерево, цвета, выборка, модели и вся производная картинка. */
function rebuildAll() {
  hier = parseTree(TAXONOMIES[state.taxonomy]);
  state.levels = new Array(hier.depth + 1).fill(true);
  buildColors();
  regenerateData();
  renderChips();
  renderTree();
}

/* ---------- Обучение ---------- */

function trainStep() {
  const work = trainSphereStep(sphere.model, state.lr);
  sphere.loss = work.loss;
  sphere.level = work.level;
  const last = trainPlaneStep(plane.model, state.lr);
  plane.loss = last.loss;
  plane.level = last.level;
  state.step += 1;
  if (state.step % historyEvery === 0) pushHistory();
}

function pushHistory() {
  for (const view of [sphere, plane]) {
    const { steps, level } = view.history;
    steps.push(state.step);
    for (let d = 1; d <= hier.depth; d++) level[d].push(view.level[d]);
  }
  if (sphere.history.steps.length > HISTORY_WINDOW) thinHistory();
}

/** Окно переполнено: соседние точки усредняются, а шаг сетки удваивается — график продолжает показывать всё обучение. */
function thinHistory() {
  historyEvery *= 2;
  for (const view of [sphere, plane]) {
    const { level } = view.history;
    view.history.steps = view.history.steps.filter((_, i) => i % 2 === 0);
    for (let d = 1; d <= hier.depth; d++) {
      const old = level[d];
      const kept = [];
      for (let i = 0; i + 1 < old.length; i += 2) kept.push((old[i] + old[i + 1]) / 2);
      level[d] = kept;
    }
  }
}

/** Учится, пока не исчерпан бюджет времени на кадр; хотя бы один шаг — всегда. */
function trainSlice(budget) {
  const t0 = performance.now();
  let done = 0;
  do {
    trainStep();
    done += 1;
  } while (done < MAX_STEPS_PER_FRAME && performance.now() - t0 < budget);
}

/** Перерисовывает видимую вкладку: с ней — график и инспектор. */
function render() {
  if (state.tab === 'plane') renderPlane();
  else if (state.tab === 'sphere') renderSphere();
  else renderData();
}

function frame(now) {
  requestAnimationFrame(frame);
  if (state.running) {
    trainSlice(TRAIN_BUDGET_MS);
    dirty = true;
  }
  if (now - lastStatsAt >= STATS_EVERY_MS && state.step !== lastStatsStep) {
    refreshStats(false);
    dirty = true;
  }
  if (dirty) {
    dirty = false;
    render();
  }
}

/* ---------- Показатели ---------- */

function topCentres() {
  const out = [];
  for (const v of hier.nodes[0].children) out.push(sphere.C[3 * v], sphere.C[3 * v + 1], sphere.C[3 * v + 2]);
  return out;
}

function topLeafCounts() {
  return hier.nodes[0].children.map(v => hier.nodes[v].leaves.length);
}

/** Камера сама поворачивается за верхними классами, пока её не тронули руками. */
function aimCamera(snap) {
  if (state.cameraTouched) return;
  const view = bestView(topCentres(), topLeafCounts(), sphereScene.out);
  if (snap) {
    sphereScene.look(view);
    return;
  }
  const pitch = Math.asin(Math.min(1, Math.max(-1, view[2])));
  const yaw = Math.atan2(view[1], view[0]);
  const turn = ((yaw - sphereScene.yaw + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  sphereScene.yaw += CAMERA_EASE * turn;
  sphereScene.pitch += CAMERA_EASE * (pitch - sphereScene.pitch);
}

/** Эмбеддинги всей выборки, шапочки, ячейки, точность и скорость обучения. */
function refreshStats(snap) {
  const now = performance.now();
  rate = 0.5 * rate + 0.5 * (1000 * (state.step - rateStep) / Math.max(1, now - rateAt));
  rateStep = state.step;
  rateAt = now;
  lastStatsAt = now;
  lastStatsStep = state.step;

  embedAll(sphere.model, sphere.E);
  centroids(sphere.model, sphere.E, sphere.C);
  const V = hier.nodes.length;
  for (let v = 1; v < V; v++) buildCap(sphere.caps[v], v, sphere.E, data.member, V, data.n);
  separability(hier, data, sphere.caps, sphere.E, sphere.sep);
  aimCamera(snap);

  embedAll(plane.model, plane.E);
  plane.cells = buildCells(plane.model.cls, plane.model.head, hier, VIEW_BOX);
  pathAccuracy(plane.model, plane.E, plane.acc);

  renderStats();
  dirty = true;
}

const pct = x => `${(100 * x).toFixed(1)} %`;

function renderStats() {
  const row = (label, value) => `<div class="stat-row"><span>${label}</span><b>${value}</b></div>`;
  const common = row('Шаг обучения', state.step) + row('Скорость', `${Math.round(rate)} шагов/с`);
  let title;
  let html;
  let badge;
  if (state.tab === 'plane') {
    title = 'Точность классификатора';
    html = row('Кросс-энтропия', plane.loss.toFixed(3)) + common + '<div class="stat-title">Верный ребёнок на уровне</div>';
    for (let d = 1; d <= hier.depth; d++) {
      html += row(`Уровень ${d}`, state.flat && d < hier.depth ? '—' : pct(plane.acc[d]));
    }
    badge = `весь путь: ${pct(plane.acc[0])}`;
    html += row('Весь путь до листа', pct(plane.acc[0]));
  } else {
    title = 'Разделимость шапочками';
    html = row('Потеря (среднее по якорям)', sphere.loss.toFixed(3)) + common + '<div class="stat-title">Свои — внутри, чужие — снаружи</div>';
    for (let d = 1; d <= hier.depth; d++) html += row(`Уровень ${d}`, state.flat && d < hier.depth ? '—' : pct(sphere.sep[d]));
    const whole = state.flat ? sphere.sep[hier.depth] : sphere.sep[0];
    badge = state.flat ? `листья: ${pct(whole)}` : `вся иерархия: ${pct(whole)}`;
    html += row(state.flat ? 'Листья' : 'Вся иерархия', pct(whole));
  }
  $('statsTitle').textContent = title;
  $('stats').innerHTML = html;
  $('stageBadge').textContent = badge;
}

/* ---------- Отрисовка: сфера ---------- */

function renderSphere() {
  const sc = sphereScene;
  sc.fit();
  drawSceneBackground(sc);
  drawSphereBall(sc);
  const { caps, E } = sphere;
  for (let d = 1; d <= hier.depth; d++) {
    // В плоском режиме потеря знает только листья: шапочки внутренних узлов никто не разделял.
    if (!state.levels[d] || (state.flat && d < hier.depth)) continue;
    const style = CAP_STYLES[state.flat ? 0 : Math.min(d, CAP_STYLES.length) - 1];
    for (const v of hier.byLevel[d - 1]) {
      const cap = caps[v];
      const clean = cap.rOut > cap.rIn;
      drawCap(sc, cap.c, cap.rMid, {
        // Шапочка с чужой точкой внутри — не разделитель; она красная, как ошибки.
        color: clean ? colors[v] : alarm,
        width: style.width,
        // Шапочка размером с полсферы — не «область класса», а её граница: заливка гаснет с ростом радиуса.
        fillAlpha: style.fill * Math.max(0, Math.min(1, 1.6 - cap.rMid)),
        alpha: clean ? style.alpha : style.alpha * 0.75,
        dash: clean ? null : DASH,
      });
    }
  }
  drawPoints(sc, E, data.n, data.leafOf, fills, edges, sphere.order, { hover: state.hover, selected: state.selected, size: 3.1 });
  drawSphereLabels(sc);
  drawChart(sphere.history);
  renderInspector();
}

/** Точка под курсором (или закреплённая) подсвечивает подпись своего листа. */
function focusLeaf() {
  const i = state.hover >= 0 ? state.hover : state.selected;
  return i >= 0 ? data.leafOf[i] : -1;
}

/** Точки узла в пикселях (пары x, y) из общего списка dots — по членству. */
function nodeDots(v, dots) {
  const own = [];
  for (let i = 0; i < data.n; i++) {
    if (data.member[i * hier.nodes.length + v]) own.push(dots[2 * i], dots[2 * i + 1]);
  }
  return own;
}

/**
 * Подписи узлов на сфере (места — layoutSphereLabels в scene.js): рядом со
 * своими точками и так, чтобы не закрывать чужие; узел, прижатый к краю
 * диска (так расходятся верхние классы), — за обводкой сферы напротив своих
 * точек. Подпись листа, вставшая далеко от своих точек или не ближе к ним,
 * чем к чужим, получает выноску. Место раздаётся по приоритету (точка под курсором, затем классы,
 * подклассы, листья).
 */
function drawSphereLabels(sc) {
  const { E, C } = sphere;
  // Точки в пикселях: подпись не должна их закрывать — ни передние, ни бледные тыльные.
  const dots = [];
  for (let i = 0; i < data.n; i++) {
    const [px, py] = sc.px(E[3 * i], E[3 * i + 1], E[3 * i + 2]);
    dots.push(px, py);
  }
  const focus = focusLeaf();
  const items = [];
  for (let d = 1; d <= hier.depth; d++) {
    if (!state.levels[d]) continue;
    for (const v of hier.byLevel[d - 1]) {
      const cap = sphere.caps[v];
      const node = hier.nodes[v];
      const leaf = node.children.length === 0;
      // В плоском режиме шапочки есть только у листьев — как и их подписи.
      if (state.flat && !leaf) continue;
      const fontSize = leaf ? 10 : 11.5;
      // Где на экране узел: центр его точек — у большой шапочки ось может
      // смотреть в противоположную сторону.
      const [cx, cy, pointFront] = sc.px(C[3 * v], C[3 * v + 1], C[3 * v + 2]);
      items.push({
        v,
        cap,
        cx,
        cy,
        rim: pointFront < 0.5,                          // точки прижаты к краю диска
        focus: v === focus,
        leaf,
        // Листья подписываются последними, на какой бы глубине они ни стояли.
        rank: leaf ? 99 : d,
        halfW: (fontSize * 0.62 * node.name.length + 8) / 2,
        halfH: (fontSize + 6) / 2,
        // Лист подписывается и рядом с самими точками; подкласс — при границе своей шапочки.
        own: leaf ? nodeDots(v, dots) : null,
      });
    }
  }
  items.sort((a, b) => a.rank - b.rank || Math.sin(b.cap.rMid) - Math.sin(a.cap.rMid));
  const spots = layoutSphereLabels(sc, items, dots);
  const { ctx } = sc;
  items.forEach((c, j) => {
    const spot = spots[j];
    if (!spot) return;
    if (spot.leader) {
      ctx.strokeStyle = rgba(mix(colors[c.v], ink, 0.3), 0.6);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(spot.leader[0], spot.leader[1]);
      ctx.lineTo(spot.leader[2], spot.leader[3]);
      ctx.stroke();
    }
    drawLabel(sc, hier.nodes[c.v].name, spot.x, spot.y, {
      color: rgbCss(c.leaf ? mix(colors[c.v], ink, 0.3) : colors[c.v]),
      halo: token('--nn-bg'),
      size: hier.nodes[c.v].children.length === 0 ? 10 : 11.5,
      weight: c.leaf ? '600' : '700',
    });
  });
}

/* ---------- Отрисовка: плоскость ---------- */

function renderPlane() {
  const pl = planeView;
  pl.fit();
  drawBackground(pl);
  drawGrid(pl);
  clipToPlane(pl);
  const { cells, E } = plane;
  for (let d = 1; d <= hier.depth; d++) {
    if (!state.levels[d]) continue;
    const style = CELL_STYLES[Math.min(d, CELL_STYLES.length) - 1];
    for (const v of hier.byLevel[d - 1]) {
      const leaf = hier.nodes[v].children.length === 0;
      drawPolygon(pl, cells[v], {
        color: fills[v],
        fillAlpha: style.fill,
        alpha: leaf ? 0.85 : style.alpha,
        width: leaf ? 1 : style.width,
      });
    }
  }
  const inkCss = token('--nn-text');
  const yellow = token('--nn-yellow');
  const yellowInk = token('--nn-yellow-ink');
  for (let i = 0; i < data.n; i++) {
    const [px, py] = pl.px(E[2 * i], E[2 * i + 1]);
    const marked = i === state.selected || i === state.hover;
    drawDot(pl, px, py, 3 + (marked ? 1.2 : 0), i === state.selected ? yellow : fills[data.leafOf[i]], {
      stroke: i === state.selected ? yellowInk : i === state.hover ? inkCss : edges[data.leafOf[i]],
      width: 1,
    });
  }
  drawPlaneLabels(pl);
  const probes = [[state.probe, token('--nn-accent')], [state.hoverProbe, inkCss]];
  for (const [probe, color] of probes) {
    if (!probe) continue;
    const [px, py] = pl.px(probe[0], probe[1]);
    drawCross(pl, px, py, 7, color, 1.8);
    drawRing(pl, px, py, 10, color, 1.2, DASH);
  }
  pl.ctx.restore();
  drawChart(plane.history);
  renderInspector();
}

/**
 * Подписи узлов на плоскости. Название ищет свободное место в своей области:
 * сначала центроид, а если на нём лежат собственные точки (класс обычно
 * собирается как раз там) — у вершины или середины стороны многоугольника,
 * а у крупной области — ещё и в узлах сетки.
 * Подпись, наехавшая на уже поставленную, не рисуется: её видно, наведя
 * курсор на точку.
 */
function drawPlaneLabels(pl) {
  const toPx2 = (pl.size / (2 * pl.r)) ** 2;          // пикселей² на единицу площади
  const { E } = plane;
  const V = hier.nodes.length;
  const focus = focusLeaf();
  const order = [];
  for (const node of hier.nodes) {
    if (node.id === 0) continue;
    const cell = plane.cells[node.id];
    if (cell.length < 3) continue;
    const leaf = node.children.length === 0;
    const area = polygonArea(cell) * toPx2;
    if (node.id !== focus && area < (leaf ? 520 : 1500)) continue;
    order.push({ v: node.id, cell, leaf, depth: node.depth, area });
  }
  order.sort((a, b) => a.depth - b.depth || b.area - a.area);

  const placed = [];
  for (const item of order) {
    const { v, leaf, area, cell } = item;
    const name = hier.nodes[v].name;
    const fontSize = leaf ? 10 : 11.5;
    const halfW = (fontSize * 0.62 * name.length + 8) / 2;
    const halfH = (fontSize + 6) / 2;
    const poly = item.cell.map(([x, y]) => pl.px(x, y));
    const cx = poly.reduce((s, p) => s + p[0], 0) / poly.length;
    const cy = poly.reduce((s, p) => s + p[1], 0) / poly.length;
    // Кандидаты: центроид, вершины и середины сторон, отодвинутые внутрь.
    const candidates = [[cx, cy]];
    const m = poly.length;
    for (let j = 0; j < m; j++) {
      candidates.push(nudge(poly[j], [cx, cy], halfH + 4));
      candidates.push(nudge([(poly[j][0] + poly[(j + 1) % m][0]) / 2, (poly[j][1] + poly[(j + 1) % m][1]) / 2], [cx, cy], halfH + 3));
    }
    // Крупной области — ещё сетка: центроид занят точками, а вершины прижаты
    // к краю холста, и подписи класса может не найтись места.
    if (area > 4000) {
      const step = 3 * halfH;
      const x0 = Math.min(...poly.map(p => p[0]));
      const x1 = Math.max(...poly.map(p => p[0]));
      const y0 = Math.min(...poly.map(p => p[1]));
      const y1 = Math.max(...poly.map(p => p[1]));
      for (let gx = x0 + step / 2; gx < x1; gx += step) {
        for (let gy = y0 + step / 2; gy < y1; gy += step) {
          if (insidePolygon(cell, ...pl.world(gx, gy))) candidates.push([gx, gy]);
        }
      }
    }
    candidates.sort((a, b) => Math.hypot(a[0] - cx, a[1] - cy) - Math.hypot(b[0] - cx, b[1] - cy));

    // Точки узла в пикселях: подпись не должна их закрывать.
    const own = [];
    for (let i = 0; i < data.n; i++) {
      if (!data.member[i * V + v]) continue;
      const [qx, qy] = pl.px(E[2 * i], E[2 * i + 1]);
      own.push(qx, qy);
    }
    const spot = freeLabelSpot(candidates, halfW, halfH, pl.size, own, placed, 4);
    if (!spot) continue;
    placed.push([spot[0], spot[1], halfW, halfH]);
    drawLabel(pl, name, spot[0], spot[1], {
      color: rgbCss(leaf ? mix(colors[v], ink, 0.3) : colors[v]),
      size: fontSize,
      weight: leaf ? '600' : '700',
    });
  }
}

/** Точку p, сдвинутую к центру c на distance пикселей. */
function nudge(p, c, distance) {
  const dx = c[0] - p[0];
  const dy = c[1] - p[1];
  const len = Math.hypot(dx, dy) || 1;
  const t = Math.min(1, distance / len);
  return [p[0] + dx * t, p[1] + dy * t];
}

/* ---------- Отрисовка: признаки ---------- */

function renderData() {
  const sc = dataScene;
  sc.fit();
  drawSceneBackground(sc);
  drawCubeFrame(sc, BOX);
  drawPoints(sc, data.X, data.n, data.leafOf, fills, edges, dataOrder, { hover: state.hover, selected: state.selected, size: 4 });
  drawAxisNames(sc, BOX);
  const i = state.hover >= 0 ? state.hover : state.selected;
  $('dataPoint').innerHTML = i >= 0
    ? `${pointHead(data.leafOf[i])}
       <div class="insp-detail">x = (${data.X[3 * i].toFixed(2)}, ${data.X[3 * i + 1].toFixed(2)}, ${data.X[3 * i + 2].toFixed(2)})</div>`
    : '<div class="insp-empty">Наведите курсор на точку: внизу — её путь по дереву классов. Клик закрепляет выбор.</div>';
}

/* ---------- График ---------- */

function drawChart(history) {
  const used = [];
  for (let d = state.flat ? hier.depth : 1; d <= hier.depth; d++) used.push(d);
  const series = used.map(d => ({ label: `уровень ${d}`, color: tokenRgb(LEVEL_TOKENS[d - 1]), values: history.level[d] }));
  drawLossChart($('lossChart'), history.steps, series, { window: HISTORY_WINDOW });
}

/* ---------- Инспектор ---------- */

function pathHtml(leaf) {
  return hier.nodes[leaf].path
    .map(v => `<span style="color:${rgbCss(mix(colors[v], ink, 0.2))}">${hier.nodes[v].name}</span>`)
    .join('<span class="sep">›</span>');
}

/** Заголовок инспектора: цвет и имя листа, под ними — путь по дереву. */
const pointHead = leaf => `<div class="insp-head"><span class="sw" style="background:${fills[leaf]}"></span><span>${hier.nodes[leaf].name}</span></div>
  <div class="insp-path">${pathHtml(leaf)}</div>`;

/** Сфера: для каждого узла пути — самый дальний свой, ближайший чужой и их зазор. */
function spherePointHtml(i) {
  let html = pointHead(data.leafOf[i]);
  for (const row of anchorTriplets(sphere.E, i, hier, data, state.margin, state.flat)) {
    const gap = row.dNeg - row.dPos;
    html += `<div class="insp-level"><span class="sw" style="background:${fills[row.node]}"></span><span class="name">${hier.nodes[row.node].name}</span>
      <span class="verdict ${row.ok ? 'ok' : 'fail'}">${row.ok ? '✓' : '✗'}</span></div>
      <div class="insp-detail">свои ≤ ${row.dPos.toFixed(2)} · чужие ≥ ${row.dNeg.toFixed(2)} · зазор ${gap.toFixed(2)}</div>`;
  }
  return `${html}<div class="insp-detail muted">Зазор — насколько ближе свои, чем чужие; шапочка отделяет, когда он не меньше m = ${state.margin}.</div>`;
}

/** Плоскость: на каждом уровне — распределение по детям узла; leaf ≥ 0 — истинный лист точки. */
function planePointHtml(zx, zy, leaf) {
  let html = leaf >= 0
    ? pointHead(leaf)
    : `<div class="insp-head"><span>Зонд</span><span class="muted" style="font-weight:400">z = (${zx.toFixed(2)}, ${zy.toFixed(2)})</span></div>`;
  for (const hop of predictPath(plane.model.cls, plane.model.head, hier, zx, zy)) {
    const truth = leaf >= 0 ? hop.children.find(c => hier.nodes[leaf].path.includes(c)) : undefined;
    const right = truth === undefined || truth === hop.children[hop.best];
    const bars = hop.children
      .map((c, k) => `<i style="width:${(100 * hop.probs[k]).toFixed(2)}%;background:${fills[c]}"></i>`)
      .join('');
    // Имена — четыре самых вероятных ребёнка и, если его среди них нет, истинный.
    const ranked = hop.children.map((c, k) => ({ c, p: hop.probs[k] })).sort((a, b) => b.p - a.p);
    const shown = ranked.slice(0, 4);
    const truthRank = ranked.findIndex(r => r.c === truth);
    if (truth !== undefined && truthRank >= shown.length) shown.push(ranked[truthRank]);
    const names = shown.map(({ c, p }) => {
      const cls = c === truth ? 'chosen' : right ? '' : 'wrong';
      return `<span class="${cls}">${hier.nodes[c].name} ${(100 * p).toFixed(p < 0.095 ? 1 : 0)}%</span>`;
    });
    html += `<div class="insp-level"><span class="sw" style="background:${fills[hop.node]}"></span><span class="name">${hier.nodes[hop.node].name}</span>
      ${leaf >= 0 ? `<span class="verdict ${right ? 'ok' : 'fail'}">${right ? '✓' : '✗'}</span>` : ''}</div>
      <div class="bars" style="margin-left:17px">${bars}</div><div class="insp-probs">${names.join('')}</div>`;
  }
  return html;
}

function renderInspector() {
  const box = $('inspector');
  const point = state.hover >= 0 ? state.hover : state.selected;
  if (point >= 0) {
    box.innerHTML = state.tab === 'plane'
      ? planePointHtml(plane.E[2 * point], plane.E[2 * point + 1], data.leafOf[point])
      : spherePointHtml(point);
    return;
  }
  if (state.tab === 'plane') {
    const probe = state.hoverProbe ?? state.probe;
    if (probe) {
      box.innerHTML = planePointHtml(probe[0], probe[1], -1);
      return;
    }
    box.innerHTML = '<div class="insp-empty">Наведите курсор на точку — увидите, как классификатор ведёт её по дереву. Клик по точке закрепляет выбор, клик по свободному месту ставит зонд.</div>';
    return;
  }
  box.innerHTML = '<div class="insp-empty">Наведите курсор на точку: для каждого узла её пути видно, отделяет ли шапочка свои точки от чужих. Клик закрепляет выбор.</div>';
}

/* ---------- Панели управления ---------- */

const chip = (label, active, attrs) => `<button class="chip${active ? ' active' : ''}" ${attrs}>${label}</button>`;

function renderMode() {
  $('modeChips').innerHTML = chip('Плоская', state.flat, 'data-mode="flat"') + chip('Иерархическая', !state.flat, 'data-mode="hier"');
  $('modeHint').textContent = state.flat
    ? 'Плоская потеря видит только листья: на сфере — триплеты между листьями, на плоскости — один softmax по всем. Иерархии в ней нет.'
    : 'Иерархическая потеря различает детей каждого узла: класс отделяется от классов-сиблингов, а внутри него вкладываются подклассы.';
}

function renderChips() {
  const taxonomy = TAXONOMIES.map((spec, i) => chip(spec.name, i === state.taxonomy, `data-taxonomy="${i}" title="${spec.info}"`)).join('');
  $('taxonomyChips').innerHTML = taxonomy;
  $('taxonomyChipsData').innerHTML = taxonomy;
  let levels = '';
  for (let d = 1; d <= hier.depth; d++) levels += chip(`Уровень ${d}`, state.levels[d] && !(state.flat && d < hier.depth), `data-level="${d}"`);
  $('sphereLevels').innerHTML = levels;
  $('planeLevels').innerHTML = levels;
  renderLevelAvailability();
}

/** В плоском режиме потеря знает только листья — уровни выше не существуют. */
function renderLevelAvailability() {
  for (const id of ['sphereLevels', 'planeLevels']) {
    for (const b of $(id).querySelectorAll('.chip')) {
      b.disabled = state.flat && Number(b.dataset.level) < hier.depth;
    }
  }
}

function renderTree() {
  let html = '';
  for (const node of hier.nodes) {
    if (node.depth === 0) continue;
    const pad = `padding-left:${(node.depth - 1) * 14}px`;
    if (node.children.length > 0) {
      html += `<div class="tree-row" style="${pad}"><span class="sw" style="background:${fills[node.id]}"></span><span class="name">${node.name}</span><span class="count">${node.leaves.length}</span></div>`;
    } else {
      // Листья идут одной строкой под родителем.
      const parent = hier.nodes[node.parent];
      if (parent.children[0] === node.id) {
        html += `<div class="tree-leaves" style="${pad}">`;
        html += parent.children.map(v => `<span class="item"><span class="sw" style="background:${fills[v]}"></span>${hier.nodes[v].name}</span>`).join('');
        html += '</div>';
      }
    }
  }
  $('tree').innerHTML = html;
}

function renderLegend() {
  const html = hier.nodes[0].children
    .map(v => `<span class="item"><span class="sw" style="background:${fills[v]}"></span>${hier.nodes[v].name}</span>`)
    .join('');
  $('legend').innerHTML = html;
  $('legendData').innerHTML = html;
}

function renderDataSummary() {
  const summary = `${data.n} точек · ${hier.leaves.length} листьев · глубина ${hier.depth}`;
  $('dataSummary').textContent = summary;
  $('dataBadge').textContent = summary;
  renderLegend();
}

function renderRunButton() {
  $('btnRun').textContent = state.running ? '⏸ Пауза' : '▶ Запустить';
}

/* ---------- Вкладки ---------- */

const STAGE_TITLES = { sphere: 'Эмбеддинг на сфере S²', plane: 'Эмбеддинг на плоскости ℝ²', data: 'Признаки x ∈ ℝ³' };

function selectTab(id) {
  if (!(id in STAGE_TITLES)) return;
  state.tab = id;
  for (const b of document.querySelectorAll('.tab')) b.classList.toggle('active', b.dataset.tab === id);
  $('appData').hidden = id !== 'data';
  $('appViz').hidden = id === 'data';
  for (const el of document.querySelectorAll('[data-view]')) el.hidden = el.dataset.view !== id;
  $('stageTitle').textContent = STAGE_TITLES[id];
  renderStats();
  dirty = true;
}

/* ---------- Курсор на холстах ---------- */

function bindOrbit(canvas, scene, { onDrag, onHover, onLeave, onClick }) {
  let drag = null;
  const local = (e) => {
    const rect = canvas.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  };
  canvas.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY, moved: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (drag) {
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      // Порог отличает вращение от клика.
      if (!drag.moved && Math.hypot(dx, dy) < 3) return;
      drag.moved = true;
      drag.x = e.clientX;
      drag.y = e.clientY;
      scene.rotate(dx, dy);
      canvas.classList.add('dragging');
      onDrag();
      dirty = true;
      return;
    }
    onHover(...local(e));
  });
  const release = (e) => {
    if (!drag) return;
    const moved = drag.moved;
    drag = null;
    canvas.classList.remove('dragging');
    if (!moved) onClick(...local(e));
  };
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('pointercancel', () => {
    drag = null;
    canvas.classList.remove('dragging');
  });
  canvas.addEventListener('pointerleave', () => {
    if (!drag) onLeave();
  });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    scene.zoomBy(Math.exp(-e.deltaY * 0.001));
    onDrag();
    dirty = true;
  }, { passive: false });
}

function bindPlane(canvas, { onHover, onLeave, onClick }) {
  const local = (e) => {
    const rect = canvas.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  };
  canvas.addEventListener('pointermove', (e) => onHover(...local(e)));
  canvas.addEventListener('pointerleave', onLeave);
  canvas.addEventListener('click', (e) => onClick(...local(e)));
}

/** Ближайшая к курсору точка не дальше HOVER_PX пикселей или -1. */
function nearest(scene, P, px, py) {
  let best = -1;
  let bestD = HOVER_PX * HOVER_PX;
  for (let i = 0; i < data.n; i++) {
    const [qx, qy] = scene.px(P[3 * i], P[3 * i + 1], P[3 * i + 2]);
    const d = (qx - px) ** 2 + (qy - py) ** 2;
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  return best;
}

function setHover(i) {
  if (i === state.hover) return;
  state.hover = i;
  dirty = true;
}

function hoverSphere(px, py) {
  setHover(nearest(sphereScene, sphere.E, px, py));
}

function hoverData(px, py) {
  setHover(nearest(dataScene, data.X, px, py));
}

function hoverPlane(px, py) {
  const pl = planeView;
  let best = -1;
  let bestD = HOVER_PX * HOVER_PX;
  for (let i = 0; i < data.n; i++) {
    const [qx, qy] = pl.px(plane.E[2 * i], plane.E[2 * i + 1]);
    const d = (qx - px) ** 2 + (qy - py) ** 2;
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  state.hover = best;
  state.hoverProbe = best < 0 ? pl.world(px, py) : null;
  dirty = true;
}

function clickSphere(px, py) {
  const i = nearest(sphereScene, sphere.E, px, py);
  state.selected = i === state.selected ? -1 : i;
  dirty = true;
}

function clickData(px, py) {
  const i = nearest(dataScene, data.X, px, py);
  state.selected = i === state.selected ? -1 : i;
  dirty = true;
}

function clickPlane(px, py) {
  const pl = planeView;
  hoverPlane(px, py);
  if (state.hover >= 0) {
    state.selected = state.hover === state.selected ? -1 : state.hover;
    state.probe = null;
  } else {
    // Повторный клик по зонду убирает его.
    const [qx, qy] = state.probe ? pl.px(state.probe[0], state.probe[1]) : [-100, -100];
    state.probe = Math.hypot(qx - px, qy - py) < HOVER_PX ? null : pl.world(px, py);
    state.selected = -1;
  }
  dirty = true;
}

/* ---------- События ---------- */

function bindControls() {
  for (const b of document.querySelectorAll('.tab')) b.addEventListener('click', () => selectTab(b.dataset.tab));

  $('modeChips').addEventListener('click', (e) => {
    const b = e.target.closest('.chip');
    if (!b) return;
    state.flat = b.dataset.mode === 'flat';
    renderMode();
    renderChips();
    resetModels();
  });
  $('lr').addEventListener('change', (e) => {
    state.lr = Number(e.target.value);
  });
  $('margin').addEventListener('change', (e) => {
    state.margin = Number(e.target.value);
    sphere.model.margin = state.margin;
    dirty = true;
  });
  $('btnRun').addEventListener('click', () => {
    state.running = !state.running;
    renderRunButton();
  });
  $('btnStep').addEventListener('click', () => {
    for (let k = 0; k < STEP_BUTTON_STEPS; k++) trainStep();
    refreshStats(false);
  });
  $('btnReset').addEventListener('click', () => {
    state.modelSeed = randomSeed();
    resetModels();
  });
  $('btnCamera').addEventListener('click', () => {
    state.cameraTouched = false;
    refreshStats(true);
  });
  for (const id of ['sphereLevels', 'planeLevels']) {
    $(id).addEventListener('click', (e) => {
      const b = e.target.closest('.chip');
      if (!b || b.disabled) return;
      const d = Number(b.dataset.level);
      state.levels[d] = !state.levels[d];
      renderChips();
      dirty = true;
    });
  }
  for (const id of ['taxonomyChips', 'taxonomyChipsData']) {
    $(id).addEventListener('click', (e) => {
      const b = e.target.closest('.chip');
      if (!b) return;
      state.taxonomy = Number(b.dataset.taxonomy);
      rebuildAll();
    });
  }

  // Слайдер и поле ввода показывают одно значение; выборка строится заново с теми же центрами.
  const bindNumber = (sliderId, numberId, key, format) => {
    const slider = $(sliderId);
    const number = $(numberId);
    const apply = (raw) => {
      const value = Number(raw);
      if (!Number.isFinite(value)) return;
      state[key] = Math.min(Number(slider.max), Math.max(Number(slider.min), value));
      slider.value = state[key];
      number.value = format(state[key]);
      regenerateData();
    };
    slider.addEventListener('input', () => apply(slider.value));
    number.addEventListener('change', () => apply(number.value));
  };
  bindNumber('perLeaf', 'perLeafNum', 'perLeaf', String);
  bindNumber('spread', 'spreadNum', 'spread', String);
  $('btnReseed').addEventListener('click', () => {
    state.dataSeed = randomSeed();
    regenerateData();
  });

  bindOrbit($('sphereCanvas'), sphereScene, {
    onDrag: () => {
      state.cameraTouched = true;
    },
    onHover: hoverSphere,
    onLeave: () => setHover(-1),
    onClick: clickSphere,
  });
  bindOrbit($('dataCanvas'), dataScene, {
    onDrag: () => {},
    onHover: hoverData,
    onLeave: () => setHover(-1),
    onClick: clickData,
  });
  bindPlane($('planeCanvas'), {
    onHover: hoverPlane,
    onLeave: () => {
      state.hoverProbe = null;
      setHover(-1);
    },
    onClick: clickPlane,
  });

  // Каталог открывает страницу в iframe и переключает вкладки сообщением.
  window.addEventListener('message', (e) => {
    if (e.origin === location.origin && e.data?.type === 'ml-vis:tab') selectTab(e.data.id);
  });
  window.addEventListener('resize', () => {
    dirty = true;
  });
  document.fonts.ready.then(() => {
    dirty = true;
  });
}

/* ---------- Запуск ---------- */

function init() {
  renderMode();
  rebuildAll();
  renderRunButton();
  bindControls();
  requestAnimationFrame(frame);
}

init();
