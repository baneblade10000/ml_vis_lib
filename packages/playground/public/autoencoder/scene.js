// scene.js — скрытое пространство [−r, r]³ на холсте 2D: орбитальная камера
// с ортографической проекцией, рамка куба, оси z₁ z₂ z₃ (z₃ — вверх), сферы
// априора и эллипсоиды q(z|x).
// Цвета — только через palette.js (public/tokens.css), своих здесь нет.

import { token, tokenRgb, rgba, font } from './palette.js';
import { drawLabel } from './plane.js';

const PITCH_MIN = -1.45;
const PITCH_MAX = 1.45;
const ZOOM_MIN = 0.4;
const ZOOM_MAX = 3;

/** Точка эллипса на холсте: ELLIPSE_SEGMENT сегментов на полный оборот. */
const ELLIPSE_SEGMENTS = 48;

export function createScene(canvas, { r = 4, axisLabels = ['z₁', 'z₂', 'z₃'] } = {}) {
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
    /** Возвращает камеру к исходному виду. */
    reset() {
      scene.yaw = Math.PI / 4;
      scene.pitch = 0.5;
      scene.zoom = 1;
    },
    /** Поворот камеры перетаскиванием (dx, dy в CSS-пикселях). */
    rotate(dx, dy) {
      scene.yaw -= dx * 0.01;
      scene.pitch = Math.min(PITCH_MAX, Math.max(PITCH_MIN, scene.pitch + dy * 0.01));
    },
    /** Масштаб колесом: factor > 1 приближает. */
    zoomBy(factor) {
      scene.zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, scene.zoom * factor));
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
      // Направление на зрителя: yaw вокруг вертикали z₃, подъём на pitch.
      const cp = Math.cos(scene.pitch), sp = Math.sin(scene.pitch);
      const cy = Math.cos(scene.yaw), sy = Math.sin(scene.yaw);
      scene.out = [cp * cy, cp * sy, sp];
      scene.right = [-sy, cy, 0];
      scene.up = [-sp * cy, -sp * sy, cp];
    },
    /** Мировые координаты → CSS-пиксели; depth растёт к зрителю. */
    px(x, y, z) {
      const c = sizeHalf(scene);
      const d = scene.out;
      return [
        c + scene.k * (scene.right[0] * x + scene.right[1] * y + scene.right[2] * z),
        c - scene.k * (scene.up[0] * x + scene.up[1] * y + scene.up[2] * z),
        d[0] * x + d[1] * y + d[2] * z,
      ];
    },
    /** CSS-пиксели → точка плоскости через нуль, параллельной экрану. */
    world(px, py) {
      const c = sizeHalf(scene);
      const a = (px - c) / scene.k;
      const b = (c - py) / scene.k;
      return Float64Array.from([0, 1, 2], (_, j) => scene.right[j] * a + scene.up[j] * b);
    },
  };
  return scene;
}

function sizeHalf(scene) {
  return scene.size / 2;
}

/** Рамка куба [−r, r]³ и оси с подписями. */
export function drawSceneFrame(scene) {
  const { ctx, r } = scene;
  const muted = token('--nn-text-muted');
  ctx.lineWidth = 1;
  ctx.strokeStyle = rgba(tokenRgb('--nn-border'), 0.7);
  ctx.beginPath();
  for (let j = 0; j < 3; j++) {
    for (const a of [-r, r]) {
      for (const b of [-r, r]) {
        segment(ctx, scene, j, a, b, -r, r);
      }
    }
  }
  ctx.stroke();

  // Оси и деления на них.
  ctx.strokeStyle = token('--nn-border-strong');
  ctx.beginPath();
  for (let j = 0; j < 3; j++) segment(ctx, scene, j, 0, 0, -r, r);
  ctx.stroke();
  for (let j = 0; j < 3; j++) {
    for (let v = -3; v <= 3; v++) {
      if (v === 0) continue;
      const [qx, qy] = scene.px(...axisPoint(j, v));
      drawLabel(scene, String(v).replace('-', '−'), qx, qy, { color: muted, size: 9 });
    }
    const [tx, ty] = scene.px(...axisPoint(j, r));
    drawLabel(scene, scene.axisLabels[j], tx, ty - 10, { color: token('--nn-text-secondary'), size: 11 });
  }
}

/** Отрезок оси j от lo до hi; остальные координаты — a и b по порядку. */
function segment(ctx, scene, j, a, b, lo, hi) {
  const [ax, ay] = scene.px(...axisPoint(j, lo, a, b));
  const [bx, by] = scene.px(...axisPoint(j, hi, a, b));
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
}

function axisPoint(j, v, a = 0, b = 0) {
  const p = [0, 0, 0];
  p[j] = v;
  p[(j + 1) % 3] = a;
  p[(j + 2) % 3] = b;
  return p;
}

/** Сфера радиуса radius с центром в нуле: при ортографической проекции — окружность. */
export function drawSphere(scene, radius, { color, alpha = 1, width = 1, dash = null } = {}) {
  const { ctx } = scene;
  const [px, py] = scene.px(0, 0, 0);
  ctx.save();
  ctx.strokeStyle = rgba(color, alpha);
  ctx.lineWidth = width;
  ctx.setLineDash(dash ?? []);
  ctx.beginPath();
  ctx.arc(px, py, radius * scene.k, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}

/**
 * Эллипсоид с центром mu и полуосями sigma вдоль осей координат
 * (изолиния гауссианы с диагональной ковариацией). При ортографической
 * проекции сфера единичного радиуса переходит в эллипс с матрицей M = A·Aᵀ,
 * где A — базис экрана, умноженный на σ по столбцам; точки эллипса — L·(cosθ, sinθ).
 */
export function drawEllipsoid(scene, mu, sigma, { color, alpha = 1, width = 1, dash = null, fill = null } = {}) {
  const { ctx } = scene;
  const [cx, cy] = scene.px(...mu);
  const R = scene.right, U = scene.up;
  let m11 = 0, m12 = 0, m22 = 0;
  for (let j = 0; j < 3; j++) {
    m11 += (R[j] * sigma[j]) ** 2;
    m12 += R[j] * U[j] * sigma[j] ** 2;
    m22 += (U[j] * sigma[j]) ** 2;
  }
  // Холецкий: эллипс = L·(cosθ, sinθ), где L·Lᵀ = M.
  const l11 = Math.sqrt(m11) || 1e-9;
  const l21 = m12 / l11;
  const l22 = Math.sqrt(Math.max(0, m22 - l21 * l21));
  ctx.save();
  ctx.beginPath();
  for (let i = 0; i <= ELLIPSE_SEGMENTS; i++) {
    const t = 2 * Math.PI * i / ELLIPSE_SEGMENTS;
    const c = Math.cos(t), s = Math.sin(t);
    const x = scene.k * (l11 * c);
    const y = -scene.k * (l21 * c + l22 * s);
    if (i === 0) ctx.moveTo(cx + x, cy + y);
    else ctx.lineTo(cx + x, cy + y);
  }
  ctx.closePath();
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  ctx.strokeStyle = rgba(color, alpha);
  ctx.lineWidth = width;
  ctx.setLineDash(dash ?? []);
  ctx.stroke();
  ctx.restore();
}
