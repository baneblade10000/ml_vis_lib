// plane.js — квадратная плоскость [-r, r]² на холсте: фон, сетка и оси,
// плотность тепловой картой, изолинии и примитивы (точки, эллипсы, стрелки).
// Цвета — только через palette.js (public/tokens.css), своих здесь нет.

import { token, tokenRgb, rgba, font } from './palette.js';

// Изолинии (marching squares). Биты случая: 1 — верхний левый узел выше
// уровня, 2 — верхний правый, 4 — нижний правый, 8 — нижний левый. Рёбра
// ячейки: 0 — верхнее, 1 — правое, 2 — нижнее, 3 — левое.
const T = 0, R = 1, B = 2, L = 3;
const CONTOUR_SEGMENTS = [
  null, [L, T], [T, R], [L, R], [R, B], [L, T, R, B], [T, B], [L, B],
  [L, B], [T, B], [L, T, R, B], [R, B], [L, R], [T, R], [L, T], null,
];

/** Пунктир априора и контуров 2σ, 3σ. */
export const DASH = [5, 4];

export function createPlane(canvas, { r = 4, axisLabels = ['x₁', 'x₂'] } = {}) {
  const ctx = canvas.getContext('2d');
  const plane = {
    canvas,
    ctx,
    r,
    axisLabels,
    size: 0,
    heat: { n: 0, img: null, small: null },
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
    /** Мировые координаты → CSS-пиксели. */
    px(x, y) {
      return [(x + r) / (2 * r) * plane.size, (r - y) / (2 * r) * plane.size];
    },
    /** CSS-пиксели → мировые координаты. */
    world(px, py) {
      return [px / plane.size * 2 * r - r, r - py / plane.size * 2 * r];
    },
  };
  return plane;
}

// Скрытая прямая: ось посередине-снизу, над ней кривые плотностей, под ней —
// дорожки, по которым разложены коды, чтобы точки не садились друг на друга.
const LINE_LANES = 8;

export function createLine(canvas, { r = 4, axisLabels = ['z₁'] } = {}) {
  const ctx = canvas.getContext('2d');
  const line = {
    canvas,
    ctx,
    r,
    axisLabels,
    size: 0,
    /** Дорожка точки: смещение вниз от оси в CSS-пикселях. */
    laneY(lane) {
      return 7 + lane * 4.5;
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
      line.size = size;
      line.axis = size * 0.66;     // ось z₁
      line.base = size * 0.66 - 16; // основание кривых плотности
      line.top = size * 0.12;      // вершина кривой априора
      return size;
    },
    /** Координата z → CSS-пиксели: на оси (lane = null) или на дорожке. */
    px(x, lane = null) {
      return [(x + r) / (2 * r) * line.size, lane === null ? line.axis : line.axis + line.laneY(lane)];
    },
    /** CSS-пиксели → координата z на прямой. */
    world(px) {
      return Float64Array.from([px / line.size * 2 * r - r]);
    },
  };
  return line;
}

/** Ось z₁ с делениями и интервалы априора N(0, 1): ±1σ, ±2σ, ±3σ. */
export function drawLineFrame(line) {
  const { ctx, r, size } = line;
  ctx.lineWidth = 1;
  ctx.strokeStyle = token('--nn-border-strong');
  ctx.beginPath();
  ctx.moveTo(0, Math.round(line.axis) + 0.5);
  ctx.lineTo(size, Math.round(line.axis) + 0.5);
  ctx.stroke();
  const accent = tokenRgb('--nn-accent');
  ctx.strokeStyle = rgba(accent, 0.8);
  ctx.lineWidth = 1.2;
  ctx.setLineDash(DASH);
  ctx.beginPath();
  for (let s = 1; s <= 3; s++) {
    for (const sign of [-1, 1]) {
      const [qx] = line.px(sign * s);
      ctx.moveTo(Math.round(qx) + 0.5, line.base);
      ctx.lineTo(Math.round(qx) + 0.5, line.axis);
    }
  }
  ctx.stroke();
  ctx.setLineDash([]);
  const muted = token('--nn-text-muted');
  for (let v = Math.ceil(-r) + 1; v < r; v++) {
    if (v === 0) continue;
    const [qx] = line.px(v);
    drawLabel(line, String(v).replace('-', '−'), qx, line.axis + line.laneY(LINE_LANES) + 6, { color: muted, size: 10 });
  }
  for (let s = 1; s <= 3; s++) {
    for (const sign of [-1, 1]) {
      const [qx] = line.px(sign * s);
      // Выше ряда сэмплов (он идёт сразу над основанием кривых).
      drawLabel(line, `${s}σ`, qx, line.base - 9, { color: token('--nn-accent'), size: 10 });
    }
  }
  ctx.font = font(11, '600');
  ctx.fillStyle = token('--nn-text-secondary');
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillText(line.axisLabels[0], size - 2, line.axis - 3);
}

/**
 * Плотность на прямой линией: n значений на [−r, r], высота растёт с
 * p / peak (единица — высота от основания line.base до line.top), сверху
 * ограничена единицей. fill — залить площадь под кривой.
 */
export function drawDensityLine(line, vals, n, peak, { color, alpha = 1, width = 1.4, dash = null, fill = false }) {
  const { ctx, size } = line;
  const h = line.base - line.top;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(0, line.base);
  for (let i = 0; i < n; i++) {
    const u = Math.min(1, vals[i] / peak);
    ctx.lineTo(i / (n - 1) * size, line.base - h * u);
  }
  ctx.lineTo(size, line.base);
  if (fill) {
    ctx.fillStyle = rgba(color, alpha);
    ctx.fill();
  } else {
    ctx.strokeStyle = rgba(color, alpha);
    ctx.lineWidth = width;
    ctx.setLineDash(dash ?? []);
    ctx.stroke();
  }
  ctx.restore();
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
  const labelY = Math.min(Math.max(oy + 4, 2), size - 14);
  for (let v = Math.ceil(-r) + 1; v < r; v++) {
    if (v === 0) continue;
    const [gx] = plane.px(v, 0);
    ctx.fillText(String(v), gx, labelY);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const labelX = Math.min(Math.max(ox - 5, 16), size - 4);
  for (let v = Math.ceil(-r) + 1; v < r; v++) {
    if (v === 0) continue;
    const [, gy] = plane.px(0, v);
    ctx.fillText(String(v), labelX, gy);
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
 * Плотность тепловой картой: n×n значений на [−r, r]² растягиваются на холст.
 * Оттенок растёт с логарифмом плотности от уровня lo (нулевая прозрачность)
 * до уровня hi (полная); цвет — конец числовой шкалы --scale-negative.
 */
export function drawHeat(plane, vals, n, { lo, hi, alphaMax = 0.38 } = {}) {
  const { ctx, size, heat } = plane;
  if (heat.n !== n) {
    heat.n = n;
    heat.img = ctx.createImageData(n, n);
    heat.small = document.createElement('canvas');
    heat.small.width = n;
    heat.small.height = n;
  }
  const bg = tokenRgb('--nn-bg');
  const ink = tokenRgb('--scale-negative');
  const data = heat.img.data;
  const span = Math.log(hi / lo) || 1;
  for (let i = 0; i < n * n; i++) {
    const u = Math.min(1, Math.max(0, Math.log(vals[i] / lo) / span));
    // Гамма числовой шкалы (1.6): середина остаётся светлой.
    const a = alphaMax * u ** 1.6;
    const o = i * 4;
    data[o] = bg[0] + (ink[0] - bg[0]) * a;
    data[o + 1] = bg[1] + (ink[1] - bg[1]) * a;
    data[o + 2] = bg[2] + (ink[2] - bg[2]) * a;
    data[o + 3] = 255;
  }
  heat.small.getContext('2d').putImageData(heat.img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(heat.small, 0, 0, size, size);
}

/** Изолинии поля vals (n×n) на заданных уровнях. */
export function drawContours(plane, vals, n, levels, { color, alpha = 1, width = 1 } = {}) {
  const { ctx, size } = plane;
  const step = size / (n - 1);
  ctx.save();
  ctx.strokeStyle = rgba(color, alpha);
  ctx.lineWidth = width;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (const level of levels) {
    for (let iy = 0; iy < n - 1; iy++) {
      const row = iy * n;
      const next = row + n;
      for (let ix = 0; ix < n - 1; ix++) {
        const v0 = vals[row + ix];
        const v1 = vals[row + ix + 1];
        const v2 = vals[next + ix + 1];
        const v3 = vals[next + ix];
        const segs = CONTOUR_SEGMENTS[(v0 > level ? 1 : 0) | (v1 > level ? 2 : 0) | (v2 > level ? 4 : 0) | (v3 > level ? 8 : 0)];
        if (!segs) continue;
        const at = edge => {
          switch (edge) {
            case T: return [ix + (level - v0) / (v1 - v0), iy];
            case R: return [ix + 1, iy + (level - v1) / (v2 - v1)];
            case B: return [ix + (level - v3) / (v2 - v3), iy + 1];
            default: return [ix, iy + (level - v0) / (v3 - v0)];
          }
        };
        for (let s = 0; s < segs.length; s += 2) {
          const a = at(segs[s]);
          const b = at(segs[s + 1]);
          ctx.moveTo(a[0] * step, a[1] * step);
          ctx.lineTo(b[0] * step, b[1] * step);
        }
      }
    }
  }
  ctx.stroke();
  ctx.restore();
}

/** Окружность (или дуга) в мировых координатах. */
export function drawCircle(plane, cx, cy, radius, { color, alpha = 1, width = 1, dash = null } = {}) {
  const { ctx } = plane;
  const [px, py] = plane.px(cx, cy);
  ctx.save();
  ctx.strokeStyle = rgba(color, alpha);
  ctx.lineWidth = width;
  ctx.setLineDash(dash ?? []);
  ctx.beginPath();
  ctx.arc(px, py, radius * plane.size / (2 * plane.r), 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}

/** Эллипс с осями вдоль координат (изолиния гауссианы с диагональной ковариацией). */
export function drawEllipse(plane, cx, cy, rx, ry, { color, alpha = 1, width = 1, dash = null, fill = null } = {}) {
  const { ctx } = plane;
  const [px, py] = plane.px(cx, cy);
  const k = plane.size / (2 * plane.r);
  ctx.save();
  ctx.beginPath();
  ctx.ellipse(px, py, Math.max(0.5, rx * k), Math.max(0.5, ry * k), 0, 0, Math.PI * 2);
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

/** Стрелка между двумя мировыми точками; ложь, если они слиплись. */
export function drawArrow(plane, x0, y0, x1, y1, { color, alpha = 1, width = 1.6, head = 7 } = {}) {
  const { ctx } = plane;
  const [ax, ay] = plane.px(x0, y0);
  const [bx, by] = plane.px(x1, y1);
  const dx = bx - ax;
  const dy = by - ay;
  const len = Math.hypot(dx, dy);
  if (len < 3) return false;
  const ux = dx / len;
  const uy = dy / len;
  const tx = bx - ux * head * 0.8;
  const ty = by - uy * head * 0.8;
  ctx.save();
  ctx.strokeStyle = rgba(color, alpha);
  ctx.fillStyle = rgba(color, alpha);
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(tx, ty);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(bx, by);
  ctx.lineTo(bx - ux * head - uy * head * 0.45, by - uy * head + ux * head * 0.45);
  ctx.lineTo(bx - ux * head + uy * head * 0.45, by - uy * head - ux * head * 0.45);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
  return true;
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
export function drawRing(plane, px, py, r, color, width = 1.4) {
  const { ctx } = plane;
  ctx.beginPath();
  ctx.arc(px, py, r, 0, Math.PI * 2);
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.stroke();
}

/** Ромб в CSS-пикселях. */
export function drawDiamond(plane, px, py, r, fill, stroke = null) {
  const { ctx } = plane;
  ctx.beginPath();
  ctx.moveTo(px, py - r);
  ctx.lineTo(px + r, py);
  ctx.lineTo(px, py + r);
  ctx.lineTo(px - r, py);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.lineWidth = 1;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
}

/** Подпись с подложкой цвета плоскости — читается поверх карты и линий. */
export function drawLabel(plane, text, px, py, { color, align = 'center', baseline = 'middle', size = 10 } = {}) {
  const { ctx } = plane;
  ctx.save();
  ctx.font = font(size, '600');
  ctx.textAlign = align;
  ctx.textBaseline = baseline;
  ctx.lineJoin = 'round';
  ctx.lineWidth = 3;
  ctx.strokeStyle = token('--nn-bg');
  ctx.strokeText(text, px, py);
  ctx.fillStyle = color;
  ctx.fillText(text, px, py);
  ctx.restore();
}

/** Ограничивает рисование пределами плоскости; парный вызов — ctx.restore(). */
export function clipToPlane(plane) {
  const { ctx, size } = plane;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, size, size);
  ctx.clip();
}
