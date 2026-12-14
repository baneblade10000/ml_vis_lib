// plane.js — квадратная плоскость кода [-r, r]² на холсте: фон, сетка, оси
// и примитивы (ячейки-многоугольники, точки, подписи). Цвета — только через
// palette.js (public/tokens.css), своих здесь нет.

import { token, font } from './palette.js';

/** Пунктир тыльных дуг и ненадёжных границ. */
export const DASH = [5, 4];

export function createPlane(canvas, { r = 4, axisLabels = ['z₁', 'z₂'] } = {}) {
  const ctx = canvas.getContext('2d');
  const plane = {
    canvas,
    ctx,
    r,
    axisLabels,
    size: 0,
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
      plane.size = size;
      return size;
    },
    /** Координаты плоскости → CSS-пиксели. */
    px(x, y) {
      return [(x + r) / (2 * r) * plane.size, (r - y) / (2 * r) * plane.size];
    },
    /** CSS-пиксели → координаты плоскости. */
    world(px, py) {
      return [px / plane.size * 2 * r - r, r - py / plane.size * 2 * r];
    },
  };
  return plane;
}

export function drawBackground(plane) {
  const { ctx, size } = plane;
  ctx.fillStyle = token('--nn-bg');
  ctx.fillRect(0, 0, size, size);
}

/** Сетка через единицу и оси с подписями. */
export function drawGrid(plane) {
  const { ctx, r, size } = plane;
  const [ox, oy] = plane.px(0, 0);
  ctx.lineWidth = 1;
  ctx.strokeStyle = token('--nn-border');
  ctx.beginPath();
  for (let v = Math.ceil(-r); v <= r; v++) {
    if (v === 0) continue;
    const [gx] = plane.px(v, 0);
    const [, gy] = plane.px(0, v);
    ctx.moveTo(Math.round(gx) + 0.5, 0);
    ctx.lineTo(Math.round(gx) + 0.5, size);
    ctx.moveTo(0, Math.round(gy) + 0.5);
    ctx.lineTo(size, Math.round(gy) + 0.5);
  }
  ctx.stroke();
  ctx.strokeStyle = token('--nn-border-strong');
  ctx.beginPath();
  ctx.moveTo(0, Math.round(oy) + 0.5);
  ctx.lineTo(size, Math.round(oy) + 0.5);
  ctx.moveTo(Math.round(ox) + 0.5, 0);
  ctx.lineTo(Math.round(ox) + 0.5, size);
  ctx.stroke();

  const muted = token('--nn-text-muted');
  ctx.font = font(10);
  ctx.fillStyle = muted;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let v = Math.ceil(-r) + 1; v < r; v++) {
    if (v === 0) continue;
    const [gx] = plane.px(v, 0);
    ctx.fillText(String(v).replace('-', '−'), gx, oy + 4);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let v = Math.ceil(-r) + 1; v < r; v++) {
    if (v === 0) continue;
    const [, gy] = plane.px(0, v);
    ctx.fillText(String(v).replace('-', '−'), ox - 5, gy);
  }
  // Имена осей — у концов осей.
  ctx.font = font(11, '600');
  ctx.fillStyle = token('--nn-text-secondary');
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillText(plane.axisLabels[0], size - 4, oy - 4);
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(plane.axisLabels[1], ox + 5, 2);
}

/**
 * Выпуклый многоугольник в координатах плоскости: poly — [[x, y], ...].
 * fillAlpha > 0 — заливка цветом color, width > 0 — обводка.
 */
export function drawPolygon(plane, poly, { color, fillAlpha = 0, alpha = 1, width = 1, dash = null } = {}) {
  if (poly.length < 3) return;
  const { ctx } = plane;
  ctx.beginPath();
  for (let i = 0; i < poly.length; i++) {
    const [x, y] = plane.px(poly[i][0], poly[i][1]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.save();
  ctx.lineJoin = 'round';
  if (fillAlpha > 0) {
    ctx.fillStyle = color;
    ctx.globalAlpha = fillAlpha;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
  if (width > 0) {
    ctx.strokeStyle = color;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = width;
    ctx.setLineDash(dash ?? []);
    ctx.stroke();
  }
  ctx.restore();
}

/** Закрашенная точка в CSS-пикселях. */
export function drawDot(plane, px, py, r, fill, { stroke = null, width = 1 } = {}) {
  const { ctx } = plane;
  ctx.beginPath();
  ctx.arc(px, py, r, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.lineWidth = width;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
}

/** Кружок в CSS-пикселях. */
export function drawRing(plane, px, py, r, color, width = 1.4, dash = null) {
  const { ctx } = plane;
  ctx.save();
  ctx.beginPath();
  ctx.arc(px, py, r, 0, Math.PI * 2);
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.setLineDash(dash ?? []);
  ctx.stroke();
  ctx.restore();
}

/** Крестик зонда в CSS-пикселях. */
export function drawCross(plane, px, py, arm, color, width = 1.6) {
  const { ctx } = plane;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(px - arm, py);
  ctx.lineTo(px + arm, py);
  ctx.moveTo(px, py - arm);
  ctx.lineTo(px, py + arm);
  ctx.stroke();
  ctx.restore();
}

/**
 * Подпись с подложкой — читается поверх линий и точек. target — всё, что
 * имеет ctx (плоскость или сцена); halo — цвет подложки.
 */
export function drawLabel(target, text, px, py, { color, halo = null, align = 'center', baseline = 'middle', size = 10, weight = '600' } = {}) {
  const { ctx } = target;
  ctx.save();
  ctx.font = font(size, weight);
  ctx.textAlign = align;
  ctx.textBaseline = baseline;
  ctx.lineJoin = 'round';
  ctx.lineWidth = 3;
  ctx.strokeStyle = halo ?? token('--nn-bg');
  ctx.strokeText(text, px, py);
  ctx.fillStyle = color;
  ctx.fillText(text, px, py);
  ctx.restore();
}

/** Попадает ли хоть одна точка списка (пары x, y) в прямоугольник с полустронами hw, hh? */
export function hitsPoint(points, px, py, hw, hh) {
  for (let j = 0; j < points.length; j += 2) {
    if (Math.abs(points[j] - px) < hw && Math.abs(points[j + 1] - py) < hh) return true;
  }
  return false;
}

/** Насколько кандидат может выйти за холст и всё же прижаться к краю. */
const LABEL_SLACK = 12;

/**
 * Место для подписи: первый кандидат (пары x, y, в порядке предпочтения),
 * который прижат к краю холста не более чем на LABEL_SLACK, не подходит к
 * точкам списка (пары x, y) ближе pad, не наезжает на уже поставленные
 * подписи placed — их [x, y, полуширина, полувысота]. Свободного места нет — null.
 */
export function freeLabelSpot(candidates, halfW, halfH, size, points, placed, pad = 0) {
  for (const [qx, qy] of candidates) {
    const px = Math.min(size - halfW - 2, Math.max(halfW + 2, qx));
    const py = Math.min(size - halfH - 2, Math.max(halfH + 2, qy));
    if (Math.abs(px - qx) > LABEL_SLACK || Math.abs(py - qy) > LABEL_SLACK) continue;
    if (hitsPoint(points, px, py, halfW + pad, halfH + pad)) continue;
    if (placed.some(b => Math.abs(b[0] - px) < halfW + b[2] + 3 && Math.abs(b[1] - py) < halfH + b[3] + 3)) continue;
    return [px, py];
  }
  return null;
}

/** Ограничивает рисование пределами плоскости; парный вызов — ctx.restore(). */
export function clipToPlane(plane) {
  const { ctx, size } = plane;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, size, size);
  ctx.clip();
}
