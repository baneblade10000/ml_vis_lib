// Отрисовка страницы: целевая кривая со «столбиками» нейронов, мини-графики
// активаций в карточках, предпросмотр выборки и две диаграммы ошибки.
// Цвета — только через palette.js: своего цвета у страницы нет, всё из
// public/tokens.css.

import { token, tokenRgb, rgba, font } from './palette.js';
import { ACTIVATIONS, levelAt } from './approx.js';

// Отступы главного графика: слева место для подписей оси y, снизу — для оси x.
export const HERO_PAD = { left: 50, right: 18, top: 18, bottom: 30 };

/** Шкалы главного графика в CSS-пикселях; по ним же мышь находит кружок нейрона. */
export function heroScales(w, h, view) {
  const [xa, xb] = view.domain, [ya, yb] = view.yRange;
  const box = {
    x: HERO_PAD.left,
    y: HERO_PAD.top,
    w: Math.max(1, w - HERO_PAD.left - HERO_PAD.right),
    h: Math.max(1, h - HERO_PAD.top - HERO_PAD.bottom),
  };
  return {
    box,
    xAt: x => box.x + ((x - xa) / (xb - xa)) * box.w,
    yAt: y => box.y + ((yb - y) / (yb - ya)) * box.h,
    xOf: px => xa + ((px - box.x) / box.w) * (xb - xa),
    yOf: py => yb - ((py - box.y) / box.h) * (yb - ya),
  };
}

/** Деления оси с «красивым» шагом (1, 2 или 5 при нужном порядке) и разрядностью подписи. */
function niceTicks(lo, hi, count) {
  const raw = (hi - lo) / Math.max(1, count);
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const ratio = raw / pow;
  const step = (ratio < 1.5 ? 1 : ratio < 3.5 ? 2 : ratio < 7.5 ? 5 : 10) * pow;
  const digits = Math.max(0, -Math.floor(Math.log10(step)));
  const ticks = [];
  for (let k = Math.ceil(lo / step); k * step <= hi + step * 1e-6; k++) {
    ticks.push(Number((k * step).toFixed(digits)));
  }
  return { ticks, digits };
}

const minus = text => String(text).replace('-', '−');

function line(ctx, x1, y1, x2, y2) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function strokeValues(ctx, xs, values, xAt, yAt) {
  ctx.beginPath();
  for (let p = 0; p < xs.length; p++) {
    if (p === 0) ctx.moveTo(xAt(xs[p]), yAt(values[p]));
    else ctx.lineTo(xAt(xs[p]), yAt(values[p]));
  }
  ctx.stroke();
}

function drawAxes(ctx, scales, view) {
  const { box } = scales;
  ctx.font = font(11);
  ctx.lineWidth = 1;

  // Горизонтальные линии — уровни y, подписи слева; ноль выделен.
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const y of niceTicks(view.yRange[0], view.yRange[1], 5).ticks) {
    const py = Math.round(scales.yAt(y)) + 0.5;
    ctx.strokeStyle = token(y === 0 ? '--nn-border-strong' : '--nn-border');
    line(ctx, box.x, py, box.x + box.w, py);
    ctx.fillStyle = token('--nn-text-muted');
    ctx.fillText(minus(y), box.x - 8, py);
  }

  // Вертикальные линии — деления x, подписи снизу.
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const xTicks = niceTicks(view.domain[0], view.domain[1], 8);
  for (const x of xTicks.ticks) {
    const px = Math.round(scales.xAt(x)) + 0.5;
    ctx.strokeStyle = token('--nn-border');
    line(ctx, px, box.y, px, box.y + box.h);
    ctx.fillStyle = token('--nn-text-muted');
    ctx.fillText(minus(x.toFixed(xTicks.digits)), px, box.y + box.h + 7);
  }

  ctx.strokeStyle = token('--nn-border');
  ctx.strokeRect(box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1);
}

function circle(ctx, x, y, radius) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
}

/**
 * Главный график.
 * view = { domain, yRange, grid, target, samples: { xs, ys }, activation, steepness,
 *          shown, neurons: [{ c, v, rgb }] — нейроны слева направо по сдвигу,
 *          bars: [{ from, to, base, top, rgb }] — прямоугольные столбики barChart
 *          для первых shown нейронов,
 *          startLevel — уровень, с которого начинается конструкция,
 *          highlight — ранг подсвеченного нейрона или null,
 *          knobs: [{ x, y }] — кружки на верхних краях столбиков }.
 * Гладкая линия приближения считается через levelAt — это настоящий выход сети;
 * столбики — её идеальная ступенчатая версия (см. barChart).
 */
export function drawHero(ctx, w, h, view) {
  const scales = heroScales(w, h, view);
  const { box } = scales;
  const { grid, target, neurons, shown, knobs, bars, activation, steepness } = view;
  const visible = neurons.slice(0, shown);
  const level = (rank, x) => levelAt(visible, rank, x, view.bias, activation, steepness);
  const count = grid.length;
  // Кривые, ушедшие за график, рисуются за его краем и обрезаются, а не липнут к рамке.
  const [ya, yb] = view.yRange, slack = (yb - ya) * 0.5;
  const xAt = scales.xAt;
  const yAt = y => scales.yAt(Math.max(ya - slack, Math.min(yb + slack, y)));

  ctx.clearRect(0, 0, w, h);
  drawAxes(ctx, { ...scales, yAt }, view);

  const model = new Float64Array(count);
  for (let p = 0; p < count; p++) model[p] = level(visible.length, grid[p]);

  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x, box.y, box.w, box.h);
  ctx.clip();

  // Ошибка — алая дымка между приближением и целевой кривой.
  ctx.beginPath();
  for (let p = 0; p < count; p++) {
    if (p === 0) ctx.moveTo(xAt(grid[p]), yAt(model[p]));
    else ctx.lineTo(xAt(grid[p]), yAt(model[p]));
  }
  for (let p = count - 1; p >= 0; p--) ctx.lineTo(xAt(grid[p]), yAt(target[p]));
  ctx.closePath();
  ctx.fillStyle = rgba(tokenRgb('--nn-crimson'), 0.1);
  ctx.fill();

  // «Столбики» растут от оси, как на интеграле Римана, но верх у каждого —
  // гладкий уровень конструкции (levelAt), то есть настоящий вклад нейронов:
  // на гладкой цели видны плавные сигмоиды, на ступенчатой — почти прямоугольники.
  const { highlight } = view;
  const y0 = yAt(0);

  // Слева от первого нейрона конструкция — константа (смещение b с «левыми
  // хвостами»): тоже отрезок картинки, но нейрона за ним нет, поэтому серый.
  if (bars.length && bars[0].from > view.domain[0] + 1e-9) {
    const left = xAt(view.domain[0]), right = xAt(bars[0].from);
    const top = yAt(level(0, view.domain[0]));
    if (Math.abs(top - y0) >= 0.5) {
      ctx.fillStyle = rgba(tokenRgb('--nn-text-muted'), highlight === null ? 0.28 : 0.16);
      ctx.fillRect(left, Math.min(top, y0), right - left, Math.abs(top - y0));
      ctx.strokeStyle = rgba(tokenRgb('--nn-text-muted'), highlight === null ? 0.7 : 0.4);
      ctx.lineWidth = 1.2;
      ctx.strokeRect(left + 0.5, Math.min(top, y0) + 0.5, right - left - 1, Math.abs(top - y0) - 1);
    }
  }

  bars.forEach((bar, r) => {
    if (bar.to - bar.from < 1e-9) return;
    const left = xAt(bar.from), right = xAt(bar.to);
    const steps = 48;
    ctx.beginPath();
    ctx.moveTo(left, y0);
    for (let p = 0; p <= steps; p++) {
      const x = bar.from + ((bar.to - bar.from) * p) / steps;
      ctx.lineTo(xAt(x), yAt(level(r + 1, x)));
    }
    ctx.lineTo(right, y0);
    ctx.closePath();
    const lit = highlight === r;
    ctx.fillStyle = rgba(bar.rgb, highlight === null ? 0.4 : lit ? 0.66 : 0.16);
    ctx.fill();
    ctx.strokeStyle = rgba(bar.rgb, highlight === null || lit ? 0.95 : 0.4);
    ctx.lineWidth = 1.2;
    ctx.lineJoin = 'round';
    ctx.stroke();

    // Пунктир разбиения на левом крае столбика; у первого он отделяет его от серого отрезка смещения.
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = rgba(bar.rgb, highlight === null || lit ? 0.8 : 0.35);
    ctx.lineWidth = 1;
    line(ctx, Math.round(left) + 0.5, y0, Math.round(left) + 0.5, yAt(level(r + 1, bar.from)));
    ctx.setLineDash([]);
  });

  // Точки выборки поверх столбиков: через них сеть видит кривую.
  ctx.fillStyle = rgba(tokenRgb('--nn-text-muted'), 0.55);
  for (let p = 0; p < view.samples.xs.length; p++) {
    const sy = yAt(view.samples.ys[p]);
    if (sy < box.y || sy > box.y + box.h) continue;
    circle(ctx, xAt(view.samples.xs[p]), sy, 2.2);
    ctx.fill();
  }

  // Приближение сети и целевая кривая.
  ctx.lineJoin = 'round';
  ctx.strokeStyle = token('--nn-accent');
  ctx.lineWidth = 2.5;
  strokeValues(ctx, grid, model, xAt, yAt);
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = token('--nn-text-secondary');
  ctx.lineWidth = 1.6;
  strokeValues(ctx, grid, target, xAt, yAt);
  ctx.setLineDash([]);
  ctx.restore();

  // Подсвеченный нейрон: пунктир через его сдвиг. В начале пошаговой сборки
  // подсвеченного ещё нет (ранг −1), так что проверяются и границы списка.
  const active = highlight !== null && highlight >= 0 && highlight < shown ? highlight : null;
  if (active !== null) {
    const gx = Math.round(xAt(neurons[active].c)) + 0.5;
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = rgba(neurons[active].rgb, 0.9);
    ctx.lineWidth = 1.5;
    line(ctx, gx, box.y, gx, box.y + box.h);
    ctx.setLineDash([]);
  }

  // Кружки нейронов — за них «столбик» тянут.
  knobs.forEach((knob, r) => {
    if (r >= shown) return;
    const ky = Math.max(box.y, Math.min(box.y + box.h, yAt(knob.y)));
    circle(ctx, xAt(knob.x), ky, r === active ? 7.5 : 5.5);
    ctx.fillStyle = rgba(neurons[r].rgb, 1);
    ctx.fill();
    ctx.strokeStyle = token('--nn-surface');
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });
}

/**
 * Активация одного нейрона в его карточке: v·φ(k·(x − c)) на той же оси x и с тем
 * же размахом по y, что и главный график: «столбик» здесь той же высоты.
 */
export function drawNeuronPlot(ctx, w, h, neuron, rgb, activation, steepness, domain, yRange) {
  const { value } = ACTIVATIONS[activation];
  const padX = 6, padY = 6;
  const xAt = x => padX + ((x - domain[0]) / (domain[1] - domain[0])) * (w - 2 * padX);
  const yAt = y => padY + ((yRange[1] - y) / (yRange[1] - yRange[0])) * (h - 2 * padY);
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = token('--nn-border-strong');
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  line(ctx, padX, yAt(0), w - padX, yAt(0));
  ctx.setLineDash([]);

  const steps = 140;
  const curve = new Float64Array(steps + 1);
  for (let p = 0; p <= steps; p++) {
    const x = domain[0] + ((domain[1] - domain[0]) * p) / steps;
    curve[p] = yAt(neuron.v * value(steepness * (x - neuron.c)));
  }

  // Заливка от нуля до кривой, затем сама кривая.
  ctx.beginPath();
  ctx.moveTo(xAt(domain[0]), yAt(0));
  for (let p = 0; p <= steps; p++) ctx.lineTo(padX + ((w - 2 * padX) * p) / steps, curve[p]);
  ctx.lineTo(xAt(domain[1]), yAt(0));
  ctx.closePath();
  ctx.fillStyle = rgba(rgb, 0.22);
  ctx.fill();
  ctx.beginPath();
  for (let p = 0; p <= steps; p++) {
    const px = padX + ((w - 2 * padX) * p) / steps;
    if (p === 0) ctx.moveTo(px, curve[p]);
    else ctx.lineTo(px, curve[p]);
  }
  ctx.strokeStyle = `rgb(${rgb.r}, ${rgb.g}, ${rgb.b})`;
  ctx.lineWidth = 1.8;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // Сдвиг нейрона.
  ctx.setLineDash([2, 3]);
  ctx.strokeStyle = rgba(rgb, 0.75);
  ctx.lineWidth = 1;
  line(ctx, Math.round(xAt(neuron.c)) + 0.5, padY, Math.round(xAt(neuron.c)) + 0.5, h - padY);
  ctx.setLineDash([]);
}

/** Предпросмотр на вкладке данных: целевая кривая и точки выборки. */
export function drawPreview(ctx, w, h, target, samples, yRange) {
  const view = { domain: target.domain, yRange };
  const scales = heroScales(w, h, view);
  const { box } = scales;
  ctx.clearRect(0, 0, w, h);
  drawAxes(ctx, scales, view);

  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x, box.y, box.w, box.h);
  ctx.clip();
  const grid = new Float64Array(360), values = new Float64Array(360);
  for (let p = 0; p < grid.length; p++) {
    grid[p] = target.domain[0] + ((target.domain[1] - target.domain[0]) * p) / (grid.length - 1);
    values[p] = target.f(grid[p]);
  }
  ctx.fillStyle = rgba(tokenRgb('--nn-text-muted'), 0.55);
  for (let p = 0; p < samples.xs.length; p++) {
    circle(ctx, scales.xAt(samples.xs[p]), scales.yAt(samples.ys[p]), 2.6);
    ctx.fill();
  }
  ctx.strokeStyle = token('--nn-accent');
  ctx.lineWidth = 2.2;
  ctx.lineJoin = 'round';
  strokeValues(ctx, grid, values, scales.xAt, scales.yAt);
  ctx.restore();
}

// Число в легенде диаграммы: четыре знака у маленьких ошибок, три — у остальных.
const fmtValue = v => v.toFixed(v < 0.01 ? 4 : 3);

/**
 * Линейная диаграмма по общим осям; ошибки неотрицательны, ось y идёт от нуля.
 * series: [{ label, values, color, points, last }] — values[i] отвечает x = i;
 * last: false — не показывать в легенде последнее значение ряда.
 * opts: { xLabel, xCount, empty, marks: [{ x, y, color, rgb, label }] }.
 */
export function drawLineChart(ctx, w, h, series, opts = {}) {
  const { xLabel = '', xCount = 0, empty = 'Нет данных', marks = [] } = opts;
  const padL = 52, padR = 14, padT = 28, padB = 40;
  const plotW = Math.max(1, w - padL - padR), plotH = Math.max(1, h - padT - padB);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = token('--nn-surface-muted');
  ctx.fillRect(0, 0, w, h);

  const hasValues = series.some(s => s.values.length);
  const count = Math.max(xCount, 2, ...series.map(s => s.values.length), ...marks.map(mark => mark.x + 1));
  // Без данных шкала условная — от 0 до 1, чтобы деления не ушли в миллиардные.
  const top = (hasValues
    ? Math.max(1e-9, ...series.flatMap(s => s.values), ...marks.filter(mark => mark.y > 0).map(mark => mark.y))
    : 1) * 1.1;
  const xAt = i => padL + (i / (count - 1)) * plotW;
  const yAt = v => padT + plotH - (v / top) * plotH;

  ctx.font = font(11);
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const yTicks = niceTicks(0, top, 4);
  for (const v of yTicks.ticks) {
    const py = Math.round(yAt(v)) + 0.5;
    ctx.strokeStyle = token(v === 0 ? '--nn-border-strong' : '--nn-border');
    line(ctx, padL, py, padL + plotW, py);
    ctx.fillStyle = token('--nn-text-muted');
    ctx.fillText(v.toFixed(yTicks.digits), padL - 8, py);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const v of niceTicks(0, count - 1, 7).ticks) {
    const px = Math.round(xAt(v)) + 0.5;
    ctx.strokeStyle = token('--nn-border');
    line(ctx, px, padT, px, padT + plotH);
    ctx.fillStyle = token('--nn-text-muted');
    ctx.fillText(minus(v), px, padT + plotH + 6);
  }
  ctx.strokeStyle = token('--nn-border');
  ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);

  if (!hasValues) {
    ctx.fillStyle = token('--nn-text-muted');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(empty, padL + plotW / 2, padT + plotH / 2);
    return;
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, plotW, plotH);
  ctx.clip();
  for (const s of series) {
    if (!s.values.length) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    s.values.forEach((v, i) => {
      if (i === 0) ctx.moveTo(xAt(i), yAt(v));
      else ctx.lineTo(xAt(i), yAt(v));
    });
    ctx.stroke();
    if (!s.points) continue;
    ctx.fillStyle = s.color;
    s.values.forEach((v, i) => {
      circle(ctx, xAt(i), yAt(v), 2.6);
      ctx.fill();
    });
  }
  for (const mark of marks) {
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = rgba(mark.rgb, 0.6);
    line(ctx, Math.round(xAt(mark.x)) + 0.5, padT, Math.round(xAt(mark.x)) + 0.5, padT + plotH);
    ctx.setLineDash([]);
    circle(ctx, xAt(mark.x), yAt(mark.y), 5);
    ctx.fillStyle = mark.color;
    ctx.fill();
    ctx.strokeStyle = token('--nn-surface');
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.restore();

  // Легенда сверху: название ряда и его последнее значение.
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.font = font(11, 600);
  let lx = padL + 8;
  const legend = (color, text) => {
    ctx.fillStyle = color;
    ctx.fillText(text, lx, 13);
    lx += ctx.measureText(text).width + 16;
  };
  for (const s of series) {
    if (!s.values.length) continue;
    const last = s.values[s.values.length - 1];
    legend(s.color, s.last === false ? s.label : `${s.label}: ${fmtValue(last)}`);
  }
  for (const mark of marks) legend(mark.color, `${mark.label}: ${fmtValue(mark.y)}`);

  if (xLabel) {
    ctx.fillStyle = token('--nn-text-secondary');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.font = font(11);
    ctx.fillText(xLabel, padL + plotW / 2, h - 17);
  }
}
