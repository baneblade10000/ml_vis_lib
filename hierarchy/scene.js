// scene.js — сфера S² и куб признаков ℝ³ на холсте 2D: ортографическая
// орбитальная камера, шапочки-разделители и точки в порядке глубины.
// Цвета — только через palette.js (public/tokens.css), своих здесь нет.

import { token, tokenRgb, rgba } from './palette.js';
import { drawLabel, freeLabelSpot } from './plane.js';

const PITCH_LIMIT = 1.45;
const ZOOM_MIN = 0.7;
const ZOOM_MAX = 3.2;
/** Сегментов на полную окружность: эллипс не распадается на звенья при любом zoom. */
const SEGMENTS = 96;
const BACK_DASH = [4, 5];
/** Нормали больших окружностей сетки: экватор и два меридиана. */
const GREAT_CIRCLES = [[0, 0, 1], [1, 0, 0], [0, 1, 0]];
/** Отклонение подписи (в радианах) от направления «наружу через центр точек». */
const RIM_TURNS = [0, 0.45, -0.45, 0.9, -0.9];
const CAP_TURNS = [0, 0.6, -0.6, 1.2, -1.2, 1.8, -1.8, 2.4, -2.4, Math.PI];
/** На сколько пикселей подпись может отойти от границы шапочки, если место занято. */
const LABEL_OFFSETS = [0, 18, 36];
/** Подпись листа пробует встать и рядом с самими точками: 12 направлений на каждом из этих расстояний. */
const ADJACENT_TURNS = [0, Math.PI, 0.5, -0.5, 1, -1, 1.5, -1.5, 2, -2, 2.5, -2.5];
const ADJACENT_GAPS = [8, 16, 24, 32, 40, 48, 56, 64];
/** Насколько место рядом с точками «дороже» такого же по удалённости за границей шапочки. */
const ADJACENT_PENALTY = 12;
/** Подпись дальше этого от своих точек получает выноску. */
const LEADER_GAP = 16;

export function createScene(canvas, { r = 1, axisLabels = ['x₁', 'x₂', 'x₃'] } = {}) {
  const ctx = canvas.getContext('2d');
  const scene = {
    canvas,
    ctx,
    r,
    axisLabels,
    size: 0,
    yaw: Math.PI / 4,
    pitch: 0.5,
    zoom: 1,
    // Ортонормальный базис камеры: right и up — экран, out — на зрителя.
    right: [0, 0, 0],
    up: [0, 0, 0],
    out: [0, 0, 0],
    k: 0, // мировых единиц → CSS-пикселей
    depth: null, // буфер глубин точек для раскладки по порядку
    /** Поворот камеры перетаскиванием (dx, dy в CSS-пикселях). */
    rotate(dx, dy) {
      scene.yaw -= dx * 0.01;
      scene.pitch = Math.min(PITCH_LIMIT, Math.max(-PITCH_LIMIT, scene.pitch + dy * 0.01));
    },
    /** Масштаб колесом: factor > 1 приближает. */
    zoomBy(factor) {
      scene.zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, scene.zoom * factor));
    },
    /** Направляет камеру вдоль вектора: он становится осью «на зрителя». */
    look(direction) {
      const len = Math.hypot(direction[0], direction[1], direction[2]) || 1;
      const z = Math.min(1, Math.max(-1, direction[2] / len));
      scene.pitch = Math.min(PITCH_LIMIT, Math.max(-PITCH_LIMIT, Math.asin(z)));
      scene.yaw = Math.atan2(direction[1], direction[0]);
    },
    /** Подгоняет холст под CSS-размер и плотность пикселей; размер в CSS-пикселях. */
    fit() {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const size = Math.max(60, canvas.clientWidth || 60);
      const px = Math.round(size * dpr);
      if (canvas.width !== px || canvas.height !== px) {
        canvas.width = px;
        canvas.height = px;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      scene.size = size;
      scene.k = size / (2 * r) * scene.zoom;
      // Направление на зрителя: yaw вокруг вертикали x₃, подъём на pitch.
      const cp = Math.cos(scene.pitch), sp = Math.sin(scene.pitch);
      const cy = Math.cos(scene.yaw), sy = Math.sin(scene.yaw);
      scene.out = [cp * cy, cp * sy, sp];
      scene.right = [-sy, cy, 0];
      scene.up = [-sp * cy, -sp * sy, cp];
    },
    /** Мировые координаты → CSS-пиксели; depth растёт к зрителю. */
    px(x, y, z) {
      const c = scene.size / 2;
      const d = scene.out;
      return [
        c + scene.k * (scene.right[0] * x + scene.right[1] * y + scene.right[2] * z),
        c - scene.k * (scene.up[0] * x + scene.up[1] * y + scene.up[2] * z),
        d[0] * x + d[1] * y + d[2] * z,
      ];
    },
  };
  return scene;
}

/** Фон сцены: плоскость страницы, на ней сфера и куб читаются как отдельные тела. */
export function drawSceneBackground(scene) {
  const { ctx, size } = scene;
  ctx.fillStyle = token('--nn-bg');
  ctx.fillRect(0, 0, size, size);
}

/** Рамка куба [−box, box]³, оси с делениями. */
export function drawCubeFrame(scene, box) {
  const { ctx } = scene;
  const muted = token('--nn-text-muted');
  ctx.lineWidth = 1;
  ctx.strokeStyle = rgba(tokenRgb('--nn-text-muted'), 0.55);
  ctx.beginPath();
  for (let j = 0; j < 3; j++) {
    for (const a of [-box, box]) {
      for (const b of [-box, box]) {
        const [ax, ay] = scene.px(...axisPoint(j, -box, a, b));
        const [bx, by] = scene.px(...axisPoint(j, box, a, b));
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      }
    }
  }
  ctx.stroke();

  // Оси и деления на них.
  ctx.strokeStyle = rgba(tokenRgb('--nn-text-muted'), 0.9);
  ctx.beginPath();
  for (let j = 0; j < 3; j++) {
    const [ax, ay] = scene.px(...axisPoint(j, -box));
    const [bx, by] = scene.px(...axisPoint(j, box));
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
  }
  ctx.stroke();
  for (let j = 0; j < 3; j++) {
    for (let v = 1 - box; v < box; v++) {
      if (v === 0) continue;
      const [qx, qy] = scene.px(...axisPoint(j, v));
      drawLabel(scene, String(v).replace('-', '−'), qx, qy, { color: muted, size: 9 });
    }
  }
}

/** Имена осей — после точек, с подложкой: их не должно закрывать облако. */
export function drawAxisNames(scene, box) {
  for (let j = 0; j < 3; j++) {
    const [tx, ty] = scene.px(...axisPoint(j, box));
    drawLabel(scene, scene.axisLabels[j], tx, ty - 10, { color: token('--nn-text-secondary'), size: 11 });
  }
}

/** Точка оси j с координатой v; остальные координаты — a и b по порядку. */
function axisPoint(j, v, a = 0, b = 0) {
  const p = [0, 0, 0];
  p[j] = v;
  p[(j + 1) % 3] = a;
  p[(j + 2) % 3] = b;
  return p;
}

/** Ортонормальный базис в плоскости, перпендикулярной единичному c. */
function perpendicular(c) {
  const ax = Math.abs(c[0]), ay = Math.abs(c[1]), az = Math.abs(c[2]);
  const a = ax <= ay && ax <= az ? [1, 0, 0] : ay <= az ? [0, 1, 0] : [0, 0, 1];
  const e1 = [
    a[1] * c[2] - a[2] * c[1],
    a[2] * c[0] - a[0] * c[2],
    a[0] * c[1] - a[1] * c[0],
  ];
  const len = Math.hypot(e1[0], e1[1], e1[2]) || 1;
  for (let j = 0; j < 3; j++) e1[j] /= len;
  const e2 = [
    c[1] * e1[2] - c[2] * e1[1],
    c[2] * e1[0] - c[0] * e1[2],
    c[0] * e1[1] - c[1] * e1[0],
  ];
  return [e1, e2];
}

/**
 * Малая окружность радиуса angle (в радианах) вокруг единичного направления c:
 * u(t) = cos(angle)·c + sin(angle)·(e₁ cos t + e₂ sin t). Возвращает экранные
 * координаты точек и их глубины (передняя полусфера — depth > 0).
 */
function circlePoints(scene, c, angle) {
  const [e1, e2] = perpendicular(c);
  const { right, up, out, k } = scene;
  const centre = scene.size / 2;
  const cr = Math.cos(angle), sr = Math.sin(angle);
  const px = new Float64Array(SEGMENTS);
  const py = new Float64Array(SEGMENTS);
  const depth = new Float64Array(SEGMENTS);
  for (let i = 0; i < SEGMENTS; i++) {
    const t = 2 * Math.PI * i / SEGMENTS;
    const ct = Math.cos(t), st = Math.sin(t);
    const x = cr * c[0] + sr * (e1[0] * ct + e2[0] * st);
    const y = cr * c[1] + sr * (e1[1] * ct + e2[1] * st);
    const z = cr * c[2] + sr * (e1[2] * ct + e2[2] * st);
    px[i] = centre + k * (right[0] * x + right[1] * y + right[2] * z);
    py[i] = centre - k * (up[0] * x + up[1] * y + up[2] * z);
    depth[i] = out[0] * x + out[1] * y + out[2] * z;
  }
  return { px, py, depth };
}

/** Обводит звенья окружности, у которых оба конца удовлетворяют visible. */
function strokeRing(ctx, ring, visible, style, width, dash) {
  const { px, py, depth } = ring;
  const n = depth.length;
  let start = 0;
  for (let i = 0; i < n; i++) {
    if (visible(depth[i]) !== visible(depth[(i + n - 1) % n])) {
      start = i;
      break;
    }
  }
  ctx.save();
  ctx.strokeStyle = style;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.setLineDash(dash ?? []);
  ctx.beginPath();
  let open = false;
  let anyHidden = false;
  for (let s = 0; s <= n; s++) {
    const i = (start + s) % n;
    const on = s < n && visible(depth[i]);
    if (s < n && !on) anyHidden = true;
    if (on) {
      if (open) ctx.lineTo(px[i], py[i]);
      else ctx.moveTo(px[i], py[i]);
      open = true;
    } else {
      open = false;
    }
  }
  // Вся окружность в одной полусфере — звенья замыкаются в полный эллипс.
  if (!anyHidden) ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

function tracePolygon(ctx, ring) {
  const n = ring.depth.length;
  ctx.moveTo(ring.px[0], ring.py[0]);
  for (let i = 1; i < n; i++) ctx.lineTo(ring.px[i], ring.py[i]);
  ctx.closePath();
}

/** Сфера S²: диск, обводка и сетка из трёх больших окружностей; тыльные дуги — пунктиром. */
export function drawSphereBall(scene) {
  const { ctx } = scene;
  const [cx, cy] = scene.px(0, 0, 0);
  const R = scene.k;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.fillStyle = token('--nn-surface');
  ctx.fill();
  const line = tokenRgb('--nn-border');
  for (const normal of GREAT_CIRCLES) {
    const ring = circlePoints(scene, normal, Math.PI / 2);
    strokeRing(ctx, ring, d => d > 0, rgba(line, 0.9), 1, null);
    strokeRing(ctx, ring, d => d <= 0, rgba(line, 0.7), 1, BACK_DASH);
  }
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.strokeStyle = token('--nn-border-strong');
  ctx.lineWidth = 1.25;
  ctx.stroke();
}

/**
 * Шапочка — малая окружность радиуса angle вокруг направления c: разделитель
 * «свой — чужой» одного узла иерархии. Видимая дуга — сплошная, тыльная —
 * пунктиром бледнее; fillAlpha > 0 — заливка видимой части шапочки: области
 * между передней дугой и дугой лимба со стороны оси c.
 */
export function drawCap(scene, c, angle, { color, alpha = 1, width = 1, fillAlpha = 0, dash = null } = {}) {
  const { ctx } = scene;
  const [cx, cy] = scene.px(0, 0, 0);
  const R = scene.k;
  const dir = scene.out;
  const cosToViewer = Math.min(1, Math.max(-1, c[0] * dir[0] + c[1] * dir[1] + c[2] * dir[2]));
  const toViewer = Math.acos(cosToViewer);        // угол от оси шапочки до зрителя
  const ring = circlePoints(scene, c, angle);
  const { px, py, depth } = ring;
  const n = depth.length;
  let hidden = 0;
  for (let i = 0; i < n; i++) if (depth[i] <= 0) hidden += 1;

  if (fillAlpha > 0 && (hidden < n || angle - toViewer > Math.PI / 2)) {
    ctx.save();
    // Видимая полусфера проецируется на диск сферы — за его пределы заливка не выходит.
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.clip();
    ctx.fillStyle = rgba(color, fillAlpha);
    ctx.beginPath();
    if (hidden === n) {
      // Передней дуги нет, но шапочка покрывает весь передний полюс.
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
    } else if (hidden === 0) {
      // Целиком на видимой стороне: эллипс.
      tracePolygon(ctx, ring);
    } else {
      // Пересекает лимб: передняя дуга, замкнутая дугой лимба со стороны оси c.
      let start = 0;
      while (depth[(start + n - 1) % n] > 0 || depth[start] <= 0) start += 1;
      let length = 0;
      while (length < n && depth[(start + length) % n] > 0) length += 1;
      const a = start;
      const b = (start + length - 1) % n;
      const limb = (x, y) => {
        const len = Math.hypot(x - cx, y - cy) || 1;
        return [cx + R * (x - cx) / len, cy + R * (y - cy) / len];
      };
      const [ax, ay] = limb(px[a], py[a]);
      const [bx, by] = limb(px[b], py[b]);
      ctx.moveTo(ax, ay);
      for (let s = 0; s < length; s++) ctx.lineTo(px[(start + s) % n], py[(start + s) % n]);
      ctx.lineTo(bx, by);
      const [ccx, ccy] = scene.px(c[0], c[1], c[2]);
      const angA = Math.atan2(ay - cy, ax - cx);
      const angB = Math.atan2(by - cy, bx - cx);
      const angC = Math.atan2(ccy - cy, ccx - cx);
      const ccw = (from, to) => (to - from + 2 * Math.PI) % (2 * Math.PI);
      // От b к a в сторону возрастания угла, если по этому пути лежит проекция c.
      const via = Math.abs(ccw(angB, angC) + ccw(angC, angA) - ccw(angB, angA)) < 1e-3;
      ctx.arc(cx, cy, R, angB, angA, !via);
    }
    ctx.fill();
    ctx.restore();
  }


  strokeRing(ctx, ring, d => d > 0, rgba(color, alpha), width, dash);
  strokeRing(ctx, ring, d => d <= 0, rgba(color, alpha * 0.35), width, BACK_DASH);
}

/**
 * Облако точек P (строка — тройка x, y, z) в порядке глубины: дальние — тусклее
 * и мельче, ближние — крупнее. fills и edges — цвета заливки и обводки по листу
 * точки; size — радиус ближней точки в CSS-пикселях; order — перестановка
 * индексов, заполняется заново на каждом вызове.
 */
export function drawPoints(scene, P, n, leafOf, fills, edges, order, { hover = -1, selected = -1, size = 3 } = {}) {
  const { ctx } = scene;
  const dir = scene.out;
  if (!scene.depth || scene.depth.length < n) scene.depth = new Float64Array(n);
  const depth = scene.depth;
  for (let i = 0; i < n; i++) {
    depth[i] = dir[0] * P[3 * i] + dir[1] * P[3 * i + 1] + dir[2] * P[3 * i + 2];
    // Точки могут быть не единичными (куб признаков): глубина делится на длину.
    const len = Math.hypot(P[3 * i], P[3 * i + 1], P[3 * i + 2]) || 1;
    depth[i] /= len;
  }
  order.sort((a, b) => depth[a] - depth[b]);

  const ink = token('--nn-text');
  const yellow = token('--nn-yellow');
  const yellowInk = token('--nn-yellow-ink');
  for (let k = 0; k < n; k++) {
    const i = order[k];
    const [px, py] = scene.px(P[3 * i], P[3 * i + 1], P[3 * i + 2]);
    const front = (depth[i] + 1) / 2;             // 0 — тыльный полюс, 1 — передний
    const marked = i === selected || i === hover;
    ctx.globalAlpha = 0.45 + 0.55 * front;
    ctx.beginPath();
    ctx.arc(px, py, size * (0.65 + 0.35 * front) + (marked ? 1.3 : 0), 0, Math.PI * 2);
    ctx.fillStyle = i === selected ? yellow : fills[leafOf[i]];
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = i === selected ? yellowInk : i === hover ? ink : edges[leafOf[i]];
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

/** Вес пары в счёте вида: ∝ exp(−VIEW_SHARP · квадрат её расстояния на экране). */
const VIEW_SHARP = 6;
/** Вид остаётся прежним, пока другой не обгонит его на столько (в том же счёте): до 0.06 расстояние худшей пары меняется на ~2 %, и разницы не видно. */
const VIEW_STICK = 0.06;
/** Тяга к прежнему виду и к небольшому наклону: различают равноценные виды. */
const VIEW_HOME = 0.02;
const VIEW_LEVEL = 0.008;
/** Ближе чем на 20° к полюсу камера не становится: там взгляд по вертикали, и экран теряет ориентацию. */
const VIEW_POLE = Math.cos(20 * Math.PI / 180);

/** Стартовые направления поиска: шесть осей и восемь диагоналей куба. */
const VIEW_SEEDS = [];
for (const a of [-1, 1]) VIEW_SEEDS.push([a, 0, 0], [0, a, 0], [0, 0, a]);
for (const a of [-1, 1]) {
  for (const b of [-1, 1]) {
    for (const c of [-1, 1]) VIEW_SEEDS.push([a, b, c].map(x => x / Math.sqrt(3)));
  }
}

/**
 * Счёт вида v (чем больше, тем лучше) и направление подъёма по сфере — в out.
 * pairs — разности центров классов: { x, y, z, l2 }, l2 — квадрат длины. Пара
 * видна с расстояния l2 − (g·v)²: вид максимизирует кратчайшее из них.
 */
function viewScore(v, pairs, ref) {
  let sum = 0;
  let gx = 0, gy = 0, gz = 0;
  for (const p of pairs) {
    const t = p.x * v[0] + p.y * v[1] + p.z * v[2];
    const w = Math.exp(-VIEW_SHARP * Math.max(0, p.l2 - t * t));
    sum += w;
    gx += w * t * p.x;
    gy += w * t * p.y;
    gz += w * t * p.z;
  }
  // Мягкий минимум квадратов расстояния; производная слагаемого по v — −2·t·g.
  gx *= -2 / sum; gy *= -2 / sum; gz *= -2 / sum;
  let score = -Math.log(sum) / VIEW_SHARP;
  if (ref) {
    const d = v[0] * ref[0] + v[1] * ref[1] + v[2] * ref[2];
    score -= VIEW_HOME * (1 - d * d);
    gx += 2 * VIEW_HOME * d * ref[0];
    gy += 2 * VIEW_HOME * d * ref[1];
    gz += 2 * VIEW_HOME * d * ref[2];
  }
  score -= VIEW_LEVEL * v[2] * v[2];
  gz -= 2 * VIEW_LEVEL * v[2];
  const over = v[2] * v[2] - VIEW_POLE * VIEW_POLE;
  if (over > 0) {
    score -= 4 * over * over;
    gz -= 16 * over * v[2];
  }
  return { score, grad: [gx, gy, gz] };
}

/** Подъём по сфере от start: reach — первый шаг, дальше они убывают до 0.2°. */
function climbView(start, pairs, ref, steps, reach) {
  let v = start;
  for (let i = 0; i < steps; i++) {
    const { grad } = viewScore(v, pairs, ref);
    const along = grad[0] * v[0] + grad[1] * v[1] + grad[2] * v[2];
    const tx = grad[0] - along * v[0];
    const ty = grad[1] - along * v[1];
    const tz = grad[2] - along * v[2];
    const len = Math.hypot(tx, ty, tz);
    if (len < 1e-12) break;
    const step = 0.0035 + reach * Math.pow(1 - i / steps, 2);
    v = [v[0] + step * tx / len, v[1] + step * ty / len, v[2] + step * tz / len];
    const norm = Math.hypot(v[0], v[1], v[2]);
    v = [v[0] / norm, v[1] / norm, v[2] / norm];
  }
  return v;
}

/**
 * Направление, из которого верхние классы видны все сразу и не слипаются:
 * на экране они расставлены так, чтобы кратчайшее расстояние между ними было
 * как можно больше. centres — конкатенация единичных векторов центров верхних
 * узлов; weights — число листьев у каждого класса; previous — прежнее
 * направление взгляда.
 *
 * Кольцо классов ложится на обводку диска, классы вокруг оси — кольцом вокруг
 * неё, скопление в одном полушарии — вокруг своего центра. Переворот взгляда
 * на 180° ничего не меняет в расстояниях, поэтому сторона выбирается отдельно
 * — по листьям. Вид, найденный от прежнего направления, держится, пока другой
 * не обгонит его на VIEW_STICK: равноценные виды не чередуются.
 */
export function bestView(centres, weights = null, previous = null) {
  const count = centres.length / 3;
  if (count < 2) return [0, 0, 1];
  // Нулевое направление — камера ещё не смотрела никуда.
  if (previous && !(previous[0] || previous[1] || previous[2])) previous = null;

  const pairs = [];
  for (let i = 0; i < count; i++) {
    for (let j = i + 1; j < count; j++) {
      const x = centres[3 * i] - centres[3 * j];
      const y = centres[3 * i + 1] - centres[3 * j + 1];
      const z = centres[3 * i + 2] - centres[3 * j + 2];
      const l2 = x * x + y * y + z * z;
      if (l2 > 1e-9) pairs.push({ x, y, z, l2 });
    }
  }
  if (!pairs.length) return previous ? [...previous] : [0, 0, 1];

  let kept = null;
  let best = null;
  // От прежнего взгляда — только доводка (первый шаг 4.5°, всего около 30°):
  // она держит вид в той же долине, а не перебегает в соседнюю. От опорных
  // направлений — полный поиск (первый шаг 10°).
  if (previous) {
    const v = climbView(previous, pairs, previous, 20, 0.08);
    kept = { v, score: viewScore(v, pairs, previous).score };
  }
  for (const seed of VIEW_SEEDS) {
    const v = climbView(seed, pairs, previous, 60, 0.17);
    const score = viewScore(v, pairs, previous).score;
    if (!best || score > best.score) best = { v, score };
  }
  let n = kept && kept.score >= best.score - VIEW_STICK ? kept.v : best.v;

  // Сторона взгляда: спереди остаётся та, где сумма глубин классов с весами
  // листьев больше. Глубина берётся со своим знаком, умноженным на модуль:
  // класс, целиком спрятанный за сферой (глубина −1), хуже, чем два класса
  // чуть за обводкой. Раз выбрав сторону, камера её меняет, только когда
  // другая выигрывает с запасом: иначе она переворачивается взад-вперёд,
  // когда классы проходят через плоскость взгляда.
  if (previous && n[0] * previous[0] + n[1] * previous[1] + n[2] * previous[2] < 0) n = [-n[0], -n[1], -n[2]];
  let front = 0;
  let mass = 0;
  for (let i = 0; i < count; i++) {
    const d = centres[3 * i] * n[0] + centres[3 * i + 1] * n[1] + centres[3 * i + 2] * n[2];
    front += (weights ? weights[i] : 1) * d * Math.abs(d);
    mass += weights ? weights[i] : 1;
  }
  // Запас на переворот: пятая часть класса средней величины, стоящего на оси.
  if (front < (previous ? -0.2 : 0) * mass / count) n = [-n[0], -n[1], -n[2]];
  return n;
}

/**
 * Места для подписи узла, от ближайшего к центру точек (cx, cy) к дальнему:
 * чем ближе подпись к своим точкам, тем меньше шансов принять её за
 * соседскую. Снаружи своей шапочки (ось c, радиус angle); узел у края диска
 * (rim) — и за обводкой сферы напротив своих точек, где прямоугольник
 * подписи не залезает на шар. Листу (own — его точки, пары x, y) доступно и
 * место рядом с самими точками: внутри большой шапочки, до её границы далеко.
 */
export function labelCandidates(scene, c, angle, cx, cy, rim, halfW, halfH, own = null) {
  const { size, k } = scene;
  const ox = cx - size / 2;
  const oy = cy - size / 2;
  const len = Math.hypot(ox, oy);
  const base = Math.atan2(len < 1e-3 ? -1 : oy, len < 1e-3 ? 0 : ox);
  const [ax, ay] = scene.px(c[0], c[1], c[2]);
  const at = turn => [Math.cos(base + turn), Math.sin(base + turn)];
  const alongRim = (ux, uy, extra) => {
    // Расстояние от центра точек до дальней кромки подписи вдоль направления:
    // пересечение луча с окружностью радиуса reach вокруг центра диска.
    const reach = k + 4 + halfW * Math.abs(ux) + halfH * Math.abs(uy) + extra;
    const along = ox * ux + oy * uy;
    const t = -along + Math.sqrt(Math.max(0, along * along - len * len + reach * reach));
    return [cx + ux * t, cy + uy * t];
  };
  const beyondCap = (ux, uy, far) => {
    // Радиус шапочки на экране в сторону подписи: эллипс сплющен, когда его ось смотрит на зрителя.
    const Ux = scene.right[0] * ux - scene.up[0] * uy;
    const Uy = scene.right[1] * ux - scene.up[1] * uy;
    const Uz = scene.right[2] * ux - scene.up[2] * uy;
    const along = Ux * c[0] + Uy * c[1] + Uz * c[2];
    const dist = Math.sin(angle) * k * Math.sqrt(Math.max(0, 1 - along * along)) + halfH + 2 + far;
    return [ax + ux * dist, ay + uy * dist];
  };
  // Три удаления от границы шапочки: ближние заняты — подпись отходит дальше.
  const out = [];
  for (const far of LABEL_OFFSETS) for (const turn of CAP_TURNS) out.push(beyondCap(...at(turn), far));
  if (rim) {
    const turns = [...RIM_TURNS, ...RIM_TURNS.slice(0, 3)];
    // Последние три — второй ряд за обводкой, когда вдоль края места уже нет.
    turns.forEach((turn, j) => out.push(alongRim(...at(turn), j >= RIM_TURNS.length ? 2 * halfH + 6 : 0)));
  }
  const spots = out.map(p => [Math.hypot(p[0] - cx, p[1] - cy), p[0], p[1]]);
  if (own) {
    for (const gap of ADJACENT_GAPS) {
      for (const turn of ADJACENT_TURNS) {
        const [ux, uy] = at(turn);
        spots.push([gap + ADJACENT_PENALTY, cx + ux * gap, cy + uy * gap]);
      }
    }
  }
  // Сортировка устойчива: равные удалённость сохраняют порядок перебора.
  spots.sort((a, b) => a[0] - b[0]);
  return spots.map(([, x, y]) => [x, y]);
}

/** Ближайшая к прямоугольнику подписи точка списка (пары x, y): индекс и расстояние до края (с отступом 3 px). */
function nearestToBox(px, py, halfW, halfH, points) {
  let best = -1;
  let gap = Infinity;
  for (let j = 0; j < points.length; j += 2) {
    const d = Math.hypot(Math.max(0, Math.abs(points[j] - px) - halfW - 3), Math.max(0, Math.abs(points[j + 1] - py) - halfH - 3));
    if (d < gap) {
      gap = d;
      best = j;
    }
  }
  return { best, gap };
}

/** Радиус кластера: расстояние от его центра (cx, cy) до самой дальней своей точки. */
function clusterRadius(own, cx, cy) {
  let r = 0;
  for (let j = 0; j < own.length; j += 2) r = Math.max(r, Math.hypot(own[j] - cx, own[j + 1] - cy));
  return r;
}

/**
 * Выноска подписи листа (px, py): отрезок от края прямоугольника подписи к
 * ближайшей своей точке, не доходя до неё 5 px. Она нужна, когда подпись
 * стоит дальше LEADER_GAP от своих точек либо чужой кластер (clusters)
 * от неё не дальше своего — иначе подпись читается как подпись чужого листа.
 */
function leafLeader(c, px, py, clusters) {
  const { halfW, halfH, own } = c;
  const near = nearestToBox(px, py, halfW, halfH, own);
  if (near.best < 0) return null;
  const ownEdge = Math.hypot(px - c.cx, py - c.cy) - clusterRadius(own, c.cx, c.cy);
  let otherEdge = Infinity;
  for (const w of clusters) {
    if (w.v !== c.v) otherEdge = Math.min(otherEdge, Math.hypot(px - w.cx, py - w.cy) - w.r);
  }
  if (near.gap <= LEADER_GAP && otherEdge >= ownEdge + 6) return null;
  const tx = own[near.best];
  const ty = own[near.best + 1];
  // Ближайшая к точке сторона прямоугольника, расширенного на 3 px.
  const sx = Math.min(px + halfW + 3, Math.max(px - halfW - 3, tx));
  const sy = Math.min(py + halfH + 3, Math.max(py - halfH - 3, ty));
  const len = Math.hypot(tx - sx, ty - sy);
  if (len <= 5) return null;
  return [sx, sy, sx + (tx - sx) * (1 - 5 / len), sy + (ty - sy) * (1 - 5 / len)];
}

/**
 * Раскладка подписей по порядку приоритета: spots[i] — место подписи items[i]
 * ({ x, y, leader — отрезок выноски или null }) либо null. Узел в фокусе
 * подписывается в центре своих точек, закрывая их; класс — там же, если не
 * закрывает точек; остальные — рядом с собой (labelCandidates). points —
 * точки (пары x, y): их подпись не закрывает, как и поставленные раньше
 * подписи. Выноска — только листам (own): название подкласса стоит при
 * границе его шапочки. Подпись, для которой места не нашлось, видна при
 * наведении курсора на точку.
 */
export function layoutSphereLabels(scene, items, points) {
  const { size, k, out } = scene;
  const placed = [];
  // Кластеры листьев: подпись листа, стоящая к чужому кластеру не дальше, чем
  // к своему, получает выноску — иначе она читается как подпись чужого листа.
  const clusters = items.filter(c => c.own).map(c => ({ v: c.v, cx: c.cx, cy: c.cy, r: clusterRadius(c.own, c.cx, c.cy) }));
  return items.map(c => {
    const { cap, halfW, halfH } = c;
    // Передний край шапочки — угол между её осью и направлением на зрителя
    // минус радиус. Ось большой шапочки у лимба смотрит и за край, а сама
    // шапочка видна линзой: подпись нужна, пока перед лимбом есть хоть 5°.
    const toAxis = cap.c[0] * out[0] + cap.c[1] * out[1] + cap.c[2] * out[2];
    const frontEdge = toAxis * Math.cos(cap.rMid) + Math.sqrt(1 - toAxis * toAxis) * Math.sin(cap.rMid);
    // Шапочка меньше подписи либо почти целиком на тыльной стороне — не подписывается.
    if (!c.focus && (frontEdge < 0.09 || cap.rMid * k < (c.leaf ? 7 : 12))) return null;
    let spot;
    if (c.focus) {
      spot = [Math.min(size - halfW - 2, Math.max(halfW + 2, c.cx)), Math.min(size - halfH - 2, Math.max(halfH + 2, c.cy))];
    } else {
      const near = labelCandidates(scene, cap.c, cap.rMid, c.cx, c.cy, c.rim, halfW, halfH, c.own);
      spot = freeLabelSpot(c.rank === 1 ? [[c.cx, c.cy], ...near] : near, halfW, halfH, size, points, placed, 3);
    }
    if (!spot) return null;
    placed.push([spot[0], spot[1], halfW, halfH]);
    const leader = c.own && !c.focus ? leafLeader(c, spot[0], spot[1], clusters) : null;
    return { x: spot[0], y: spot[1], leader };
  });
}
