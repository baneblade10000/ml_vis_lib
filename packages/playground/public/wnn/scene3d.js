// ============================================================
// scene3d.js — 3D-сцена на canvas 2D: орбитальная камера, перспектива,
// куб данных, оси x₁ x₂ x₃ (x₃ — вверх) и точки классов.
// ============================================================

import { token, tokenRgb, rgba } from './palette.js';

export const AXIS_LABELS = ["x₁", "x₂", "x₃"];

export function createCamera() {
  // Камера смотрит вдоль вектора (1, 1, 0.7): экранная плоскость ему
  // перпендикулярна. yaw = 45° (x₁ и x₂ симметричны), pitch = arctan(0.7/√2).
  const v = Math.hypot(1, 1, 0.7);
  return { yaw: Math.PI / 4, pitch: Math.asin(0.7 / v), zoom: 1 };
}

/** Границы данных по трём осям с запасом; ноль всегда внутри — оси из (0,0,0). */
export function dataBounds(points, extra = []) {
  const b = [
    [Infinity, -Infinity],
    [Infinity, -Infinity],
    [Infinity, -Infinity],
  ];
  for (const p of [...points, ...extra]) {
    for (let d = 0; d < 3; d++) {
      if (p[d] < b[d][0]) b[d][0] = p[d];
      if (p[d] > b[d][1]) b[d][1] = p[d];
    }
  }
  for (let d = 0; d < 3; d++) {
    if (!Number.isFinite(b[d][0])) { b[d] = [-1, 1]; continue; }
    if (b[d][1] - b[d][0] < 1e-9) { b[d][0] -= 0.5; b[d][1] += 0.5; }
    b[d][0] = Math.min(b[d][0], 0);
    b[d][1] = Math.max(b[d][1], 0);
    const pad = (b[d][1] - b[d][0]) * 0.12;
    b[d][0] -= pad;
    b[d][1] += pad;
  }
  return b;
}

/**
 * Единый шаг сетки для всех плоскостей проекций и 3D-сцены — по наибольшему
 * размаху осей. Одна шкала во всей визуализации.
 */
export function gridStep(bounds) {
  const span = Math.max(...bounds.map(([lo, hi]) => hi - lo), 1e-9);
  return span > 8 ? 2 : span > 3 ? 1 : span > 1.2 ? 0.5 : 0.25;
}

/** Деления от lo до hi с шагом step, выровненные по кратным step. */
export function gridTicks(lo, hi, step) {
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    out.push(Math.round(v * 100) / 100);
  }
  return out;
}

/**
 * Проекция точки мира в пиксели холста.
 * Координаты центрируются и делятся на один общий масштаб (углы и
 * расстояния между точками не искажаются), затем — орбитальная камера:
 * yaw вокруг вертикали x₃, подъём на pitch; направление взгляда ∥ (1, 1, 0.7),
 * поэтому экранная плоскость перпендикулярна этому вектору. Слабая
 * перспектива. Возвращает { x, y, depth, persp }.
 */
export function makeProjector(cam, bounds, width, height, dpr, baseScale = null) {
  const center = bounds.map(([lo, hi]) => (lo + hi) / 2);
  const half = bounds.map(([lo, hi]) => (hi - lo) / 2);
  const unit = Math.max(half[0], half[1], half[2], 1e-9);
  const cosY = Math.cos(cam.yaw);
  const sinY = Math.sin(cam.yaw);
  const cosP = Math.cos(cam.pitch);
  const sinP = Math.sin(cam.pitch);
  const scale = (baseScale ?? Math.min(width, height) * 0.36) * cam.zoom;
  const cx = width / 2 * dpr;
  const cy = height / 2 * dpr;
  const CAM_DIST = 3.4;

  return (p) => {
    const q = [0, 1, 2].map((d) => (p[d] - center[d]) / unit);
    // a1 — горизонтальная составляющая «от камеры», a2 — вправо на экране.
    const a1 = q[0] * cosY + q[1] * sinY;
    const a2 = -q[0] * sinY + q[1] * cosY;
    const up = -a1 * sinP + q[2] * cosP;
    // depth растёт от камеры: камера стоит в направлении (1, 1, 0.7).
    const depth = -(a1 * cosP + q[2] * sinP);
    const persp = CAM_DIST / (CAM_DIST + depth);
    return {
      x: cx + a2 * scale * persp,
      y: cy - up * scale * persp,
      depth,
      persp,
    };
  };
}

/**
 * Рисует сцену: сетка на плоскости z=0, оси с делениями и подписями x₁ x₂ x₃,
 * точки классов (дальние раньше ближних) и точку классификации ромбом.
 * points: { p, color, r }[]; target — точка классификации.
 */
export function drawScene(ctx, width, height, dpr, cam, bounds, points, target, labels) {
  // Камера по умолчанию придвинута: данные занимают почти весь холст, только
  // дальние углы сетки уходят за край. Масштаб подбирается по самим точкам,
  // чтобы они все оставались в кадре при любой раскладке классов.
  const m = Math.min(width, height) * dpr;
  const unitProject = makeProjector(cam, bounds, width, height, dpr, 1);
  let extX = 0;
  let extY = 0;
  for (const p of [...points, ...(target ? [target] : [])]) {
    const t = unitProject(p);
    extX = Math.max(extX, Math.abs(t.x - width / 2 * dpr));
    extY = Math.max(extY, Math.abs(t.y - height / 2 * dpr));
  }
  const scale = extX && extY ? Math.min(m * 0.46, (m / 2 - m * 0.1) / Math.max(extX, extY)) : m * 0.46;
  const project = makeProjector(cam, bounds, width, height, dpr, scale);
  // Один шаг сетки на все оси и на все плоскости проекций страницы.
  const step = gridStep(bounds);

  ctx.clearRect(0, 0, width * dpr, height * dpr);

  // Сетка на координатной плоскости z = 0 (оси пересекаются в нуле).
  const floor = (p) => project([p[0], p[1], 0]);
  ctx.lineWidth = 1 * dpr;
  ctx.strokeStyle = rgba(tokenRgb('--nn-text-muted'), 0.28);
  for (const v of gridTicks(bounds[0][0], bounds[0][1], step)) {
    const a = floor([v, bounds[1][0], 0]);
    const b = floor([v, bounds[1][1], 0]);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
  for (const v of gridTicks(bounds[1][0], bounds[1][1], step)) {
    const a = floor([bounds[0][0], v, 0]);
    const b = floor([bounds[0][1], v, 0]);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  // Оси выходят из начала координат (0, 0, 0) и тянутся в сторону данных.
  const origin = [0, 0, 0];
  const axisEnds = [0, 1, 2].map((d) => {
    const at = [0, 0, 0];
    at[d] = bounds[d][1] >= 0 ? bounds[d][1] : bounds[d][0];
    return at;
  });
  const tickLists = axisEnds.map((end, d) =>
    gridTicks(Math.min(0, end[d]), Math.max(0, end[d]), step),
  );

  const fontBase = getComputedStyle(document.documentElement)
    .getPropertyValue("--nn-font") || "sans-serif";

  for (let d = 0; d < 3; d++) {
    const a = project(origin);
    const z = project(axisEnds[d]);
    const dx = z.x - a.x;
    const dy = z.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    // Нормаль делений: у вертикальной оси x₃ — вправо, у остальных — вверх.
    const nx = d === 2 ? 1 : uy;
    const ny = d === 2 ? 0 : -ux;

    ctx.strokeStyle = rgba(tokenRgb('--nn-text-secondary'), 0.9);
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(z.x, z.y);
    ctx.stroke();

    ctx.font = `${11 * dpr}px ${fontBase}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const v of tickLists[d]) {
      const at = origin.slice();
      at[d] = v;
      const t = project(at);
      ctx.strokeStyle = rgba(tokenRgb('--nn-text-secondary'), 0.75);
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(t.x, t.y);
      ctx.lineTo(t.x + nx * 5 * dpr, t.y + ny * 5 * dpr);
      ctx.stroke();
      // «0» в начале координат подписан один раз — иначе три надписи налипают.
      if (v !== 0) {
        ctx.fillStyle = rgba(tokenRgb('--nn-text-secondary'), 0.85);
        ctx.fillText(
          String(v),
          t.x + nx * (d === 2 ? 20 : 14) * dpr,
          t.y + ny * (d === 2 ? 20 : 14) * dpr,
        );
      }
    }

    ctx.fillStyle = token('--nn-text-secondary');
    ctx.font = `600 ${13 * dpr}px ${fontBase}`;
    ctx.fillText(
      labels ? labels[d] : AXIS_LABELS[d],
      z.x + ux * 18 * dpr,
      z.y + uy * 18 * dpr,
    );
  }

  // Точки: дальние раньше ближних (живопись по глубине).
  const withDepth = points.map((pt) => ({ pt, pr: project(pt.p) }));
  withDepth.sort((m, n) => n.pr.depth - m.pr.depth);
  for (const { pt, pr } of withDepth) {
    const r = (pt.r ?? 4.2) * dpr * (0.55 + 0.45 * pr.persp);
    ctx.fillStyle = pt.color;
    ctx.strokeStyle = rgba(tokenRgb('--nn-surface'), 0.75);
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.arc(pr.x, pr.y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Точка классификации — крупный тёмный ромб с белой обводкой.
  if (target) {
    const t = project(target);
    const r = 7.5 * dpr * (0.6 + 0.4 * t.persp);
    ctx.fillStyle = token('--nn-text');
    ctx.strokeStyle = token('--nn-surface');
    ctx.lineWidth = 2.2 * dpr;
    ctx.beginPath();
    ctx.moveTo(t.x, t.y - r);
    ctx.lineTo(t.x + r, t.y);
    ctx.lineTo(t.x, t.y + r);
    ctx.lineTo(t.x - r, t.y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
}
