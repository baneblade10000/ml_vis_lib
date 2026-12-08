// chart.js — график функций потерь по уровням дерева: линейная ось, окно
// последних точек, серии различаются цветом. Цвета — только через palette.js.

import { token, rgba, font } from './palette.js';

const PAD = { l: 46, r: 12, t: 24, b: 24 };

/** Подгоняет холст под CSS-размер и плотность пикселей; размеры в CSS-пикселях. */
function fitChart(canvas) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = canvas.clientWidth || 300;
  const h = canvas.clientHeight || 200;
  const W = Math.round(w * dpr);
  const H = Math.round(h * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** «Красивый» шаг оси: первый из 1, 2, 2.5, 5, 10 × 10ᵏ, не меньший x. */
function niceStep(x) {
  const base = 10 ** Math.floor(Math.log10(x));
  for (const f of [1, 2, 2.5, 5, 10]) {
    if (f * base >= x) return f * base;
  }
  return 10 * base;
}

function fmtTick(v) {
  return String(Number(v.toPrecision(3))).replace('-', '−');
}

/**
 * steps — номера шагов; series — [{ label, color: [r, g, b], values: number[] }],
 * значения серий записаны на тех же шагах. Рисуются последние window точек.
 */
export function drawLossChart(canvas, steps, series, { window = 240 } = {}) {
  const { ctx, w, h } = fitChart(canvas);
  const muted = token('--nn-text-muted');
  ctx.font = font(10);

  // Легенда над графиком, слева направо, пока помещается.
  let lx = PAD.l;
  const ly = 10;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  for (const s of series) {
    ctx.strokeStyle = rgba(s.color, 1);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.lineTo(lx + 14, ly);
    ctx.stroke();
    ctx.fillStyle = token('--nn-text-secondary');
    const label = s.label;
    ctx.fillText(label, lx + 19, ly);
    lx += 19 + ctx.measureText(label).width + 14;
  }

  const x0 = PAD.l;
  const x1 = w - PAD.r;
  const y0 = h - PAD.b;
  const y1 = PAD.t + 6;
  ctx.strokeStyle = token('--nn-border');
  ctx.lineWidth = 1;
  ctx.fillStyle = muted;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  if (steps.length < 2) return;
  const last = steps.length;
  const first = Math.max(0, last - window);
  let max = 0;
  for (const s of series) for (let i = first; i < last; i++) max = Math.max(max, s.values[i]);
  const tick = niceStep((max || 1) / 4);
  const top = tick * 4;
  const sx = i => x0 + (x1 - x0) * ((steps[i] - steps[first]) / Math.max(1, steps[last - 1] - steps[first]) || 0);
  const sy = v => y0 - (y0 - y1) * Math.min(1, v / top);

  for (let t = 0; t <= 4; t++) {
    const y = Math.round(sy(t * tick)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x1, y);
    ctx.stroke();
    ctx.fillText(fmtTick(t * tick), x0 - 6, y);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText(`шаг ${steps[first]}`, x0, y0 + 5);
  ctx.fillText(String(steps[last - 1]), x1, y0 + 5);

  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  for (const s of series) {
    ctx.strokeStyle = rgba(s.color, 1);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = first; i < last; i++) {
      const x = sx(i);
      const y = sy(s.values[i]);
      if (i === first) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  ctx.restore();
}
