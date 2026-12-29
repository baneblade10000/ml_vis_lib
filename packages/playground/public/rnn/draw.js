// ============================================================
// draw.js — отрисовка экрана по плану из layout.js и данным из views.js
// ============================================================
// Панель рисуется в своих границах, ячейка имеет свой размер, числа видны
// везде, где помещаются. Выделение — тонкой линией, а не рамкой.

import { rgba, rgbCss, signedColor, tokens } from "./palette.js";
import { buildPanels } from "./views.js";
import { composePanels, hitPanel, cellRect, gridOffset, CELL } from "./layout.js";

const FONT = '"Inter", system-ui, sans-serif';

export function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(240, Math.round(rect.width || canvas.clientWidth || 800));
  const h = Math.max(120, Math.round(rect.height || canvas.clientHeight || 320));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function text(ctx, str, x, y, color, size = 11, weight = "500", align = "left") {
  ctx.fillStyle = color;
  ctx.font = `${weight} ${size}px ${FONT}`;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(str, x, y);
}

function fmt(v, digits = 2) {
  if (typeof v === "string") return v;
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 0.001) return v.toExponential(1);
  if (a >= 1000) return v.toExponential(1);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(digits);
}

function cellColor(C, kind, v, panel, r, c) {
  switch (kind) {
    case "signed": {
      const scale = panel.scale ?? 0.6;
      return signedColor(v / scale, 0.95);
    }
    case "gate": {
      const p = 1 / (1 + Math.exp(-v));
      return rgba(C.accent, 0.1 + 0.75 * p);
    }
    case "loss": {
      const k = Math.min(1, Math.abs(v) / 3);
      return rgba(C.crimson, 0.08 + 0.5 * k);
    }
    case "target":
      return rgba(C.accent, 0.25);
    default:
      return rgba(C.surfaceMuted, 0.75);
  }
}

/**
 * Число в ячейке: шрифт подбирается под ширину, формат — компактный.
 * Числа не исчезают молча: если даже мелкий шрифт не помещается, показывается
 * знак приблизительного равенства.
 */
function cellNumber(v, digits, cellW, cellH) {
  if (typeof v === "string") return { text: v, size: Math.min(10, Math.max(7, cellH * 0.5)) };
  if (!Number.isFinite(v)) return { text: "—", size: 9 };
  const size = Math.max(6, Math.min(9.5, (cellW - 4) / 3.1, cellH - 5));
  const candidates = [
    v.toFixed(digits),
    v.toPrecision(3),
    v.toPrecision(2),
    v.toExponential(1),
  ];
  for (const candidate of candidates) {
    if (candidate.length * size * 0.56 <= cellW - 3) return { text: candidate, size };
  }
  return { text: "≈", size };
}

/** Таблица чисел внутри панели. */
function drawPanelTable(ctx, panel, opts) {
  const C = tokens();
  const gridX = panel.x + CELL.labelW + gridOffset(panel);
  const gridY = panel.y + CELL.titleH + CELL.headerH;
  const cellW = panel.cellW;
  const cellH = panel.cellH;
  const showDigits = opts.showNumbers !== false;

  // Подписи столбцов и строк — тонким текстом, без рамок.
  if (panel.colLabels) {
    const step = Math.max(1, Math.ceil(panel.cols / Math.max(1, Math.floor((panel.w - CELL.labelW) / 40))));
    for (let c = 0; c < panel.cols; c += step) {
      text(
        ctx,
        String(panel.colLabels[c]),
        gridX + (c + 0.5) * cellW,
        panel.y + CELL.titleH + CELL.headerH / 2,
        rgbCss(C.textMuted),
        9,
        "600",
        "center",
      );
    }
  }
  if (panel.rowLabels) {
    for (let r = 0; r < panel.rows; r++) {
      // Подпись строки стоит вплотную к первому столбцу, а не у края панели.
      text(ctx, String(panel.rowLabels[r]), gridX - 6, gridY + (r + 0.5) * cellH, rgbCss(C.textMuted), 9, "500", "right");
    }
  }

  for (let r = 0; r < panel.rows; r++) {
    for (let c = 0; c < panel.cols; c++) {
      const v = panel.get(r, c);
      const cx = gridX + c * cellW;
      const cy = gridY + r * cellH;
      // Цвет задаётся либо строкой (общее правило), либо функцией от ячейки.
      const spec = panel.color;
      const kind = panel.kind === "text" ? "plain" : typeof spec === "function" ? spec(r, c, v) : spec;
      ctx.fillStyle = cellColor(C, typeof kind === "string" ? kind : "signed", v, panel, r, c);
      ctx.fillRect(cx, cy, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
      if (panel.kind === "text" && panel.mark) {
        const mark = panel.mark(r, c);
        if (mark === "good") ctx.fillStyle = rgba(C.green, 0.22);
        else if (mark === "bad") ctx.fillStyle = rgba(C.crimson, 0.22);
        else ctx.fillStyle = rgba(C.surfaceMuted, 0.75);
        ctx.fillRect(cx, cy, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
      }
      if (showDigits) {
        const shown = cellNumber(v, panel.digits ?? 2, cellW, cellH);
        const align = panel.kind === "text" ? (panel.align ?? "left") : "center";
        const tx = align === "left" ? cx + 5 : cx + cellW / 2;
        text(ctx, shown.text, tx, cy + cellH / 2, rgbCss(C.text), shown.size, "600", align);
      }
    }
  }

  // Разделители между блоками ворот (в матрицах весов).
  if (panel.gateBlocks && panel.gateBlocks > 1) {
    ctx.strokeStyle = rgba(C.borderStrong, 0.7);
    ctx.lineWidth = 1;
    for (let g = 1; g < panel.gateBlocks; g++) {
      const y = gridY + (g * panel.rows) / panel.gateBlocks * cellH;
      ctx.beginPath();
      ctx.moveTo(gridX, y);
      ctx.lineTo(gridX + cellW * panel.cols, y);
      ctx.stroke();
    }
  }
}

function drawPanelHeader(ctx, panel, M) {
  const C = tokens();
  text(ctx, panel.title, panel.x, panel.y + CELL.titleH / 2, rgbCss(C.text), 10.5, "700");
  if (panel.subtitle) {
    text(ctx, panel.subtitle, panel.x + panel.w, panel.y + CELL.titleH / 2, rgbCss(C.textMuted), 9, "500", "right");
  }
}

/**
 * Плотный ряд: когда точек больше, чем пикселей, рисуется огибающая
 * (минимум и максимум в каждом пиксельном столбце). Иначе линия из тысяч
 * точек сливается в белую полосу.
 */
function drawSeries(ctx, values, color, width, x0, x1, yOf) {
  if (!values.length) return;
  const span = Math.max(1, Math.round(x1 - x0));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineJoin = "round";
  if (values.length <= span) {
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = x0 + (i / Math.max(1, values.length - 1)) * (x1 - x0);
      const y = yOf(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    return;
  }
  const min = new Float64Array(span).fill(Infinity);
  const max = new Float64Array(span).fill(-Infinity);
  values.forEach((v, i) => {
    const col = Math.min(span - 1, Math.max(0, Math.floor((i / Math.max(1, values.length - 1)) * span)));
    const y = yOf(v);
    if (y < min[col]) min[col] = y;
    if (y > max[col]) max[col] = y;
  });
  ctx.beginPath();
  for (let c = 0; c < span; c++) {
    if (!Number.isFinite(min[c])) continue;
    ctx.moveTo(x0 + c + 0.5, min[c]);
    ctx.lineTo(x0 + c + 0.5, max[c]);
  }
  ctx.stroke();
}

/** Кривая влияния первого символа. Масштаб — по самим данным. */
function drawInfluenceCurve(ctx, panel, last, M) {
  const C = tokens();
  const x0 = panel.x + 6;
  const y0 = panel.y + CELL.titleH + CELL.headerH;
  const w = panel.w - 12;
  const h = panel.h - CELL.titleH - CELL.headerH - 10;
  const values = Array.from(last.influence);
  const hi = Math.max(...values);
  const lo = Math.min(...values);
  const span = Math.max(1e-6, hi - lo);
  const yOf = (v) => y0 + h - ((v - lo) / span) * h;
  ctx.strokeStyle = rgba(C.border, 1);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x0, y0 + h);
  ctx.lineTo(x0 + w, y0 + h);
  ctx.stroke();
  drawSeries(ctx, values, rgba(C.accent, 0.95), 1.8, x0, x0 + w, yOf);
  for (let i = 0; i < values.length; i++) {
    const x = x0 + (i / Math.max(1, values.length - 1)) * w;
    ctx.fillStyle = rgba(C.accent, 0.8);
    ctx.beginPath();
    ctx.arc(x, yOf(values[i]), 2.2, 0, Math.PI * 2);
    ctx.fill();
  }
  text(ctx, hi.toFixed(3), x0 + w, y0 + 6, rgbCss(C.textMuted), 9, "500", "right");
  text(ctx, lo.toFixed(3), x0 + w, y0 + h - 4, rgbCss(C.textMuted), 9, "500", "right");
}

/**
 * Кривые обучения: потеря, точность и норма градиента — тремя отдельными
 * графиками, у каждого своя шкала. Наложенные на одном полотне кривые
 * читались одинаково и сливались в одну.
 */
function drawTrainingCurves(ctx, panel, engine, M) {
  const C = tokens();
  const x0 = panel.x + 56;
  const y0 = panel.y + CELL.titleH + CELL.headerH;
  const w = panel.w - 80;
  const h = panel.h - CELL.titleH - CELL.headerH - 6;
  const n = engine.histLoss.length;
  if (!n) {
    text(ctx, M.statusNoData, panel.x + panel.w / 2, y0 + h / 2, rgbCss(C.textMuted), 11, "500", "center");
    return;
  }
  const from = Math.max(0, n - 600);
  const smooth = [];
  let ema = engine.histLoss[from];
  for (let i = from; i < n; i++) {
    ema = i === from ? engine.histLoss[i] : ema * 0.85 + engine.histLoss[i] * 0.15;
    smooth.push(ema);
  }
  const bands = [
    { title: M.legendLoss, color: rgba(C.crimson, 0.95), values: smooth, fixed: false },
    { title: M.legendAcc, color: rgba(C.green, 0.9), values: engine.histAcc.slice(from), fixed: true },
    { title: M.legendGrad, color: rgba(C.accentHover, 0.9), values: engine.histGrad.slice(from), fixed: false },
  ];
  const bandH = (h - (bands.length - 1) * 12) / bands.length;
  bands.forEach((band, bi) => {
    const top = y0 + bi * (bandH + 12);
    const bottom = top + bandH;
    ctx.strokeStyle = rgba(C.border, 1);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x0, top);
    ctx.lineTo(x0, bottom);
    ctx.lineTo(x0 + w, bottom);
    ctx.stroke();
    text(ctx, band.title, panel.x + 4, top + bandH / 2, band.color, 9.5, "700");
    const vals = band.values.filter((v) => Number.isFinite(v));
    if (!vals.length) return;
    const hi = band.fixed ? 1 : Math.max(...vals);
    const lo = band.fixed ? 0 : Math.min(...vals);
    const span = Math.max(1e-9, hi - lo);
    const yOf = (v) => bottom - (Math.min(hi, Math.max(lo, v)) - lo) / span * bandH;
    drawSeries(ctx, band.values, band.color, 1.6, x0, x0 + w, yOf);
    text(ctx, hi.toPrecision(3), x0 - 6, top + 4, rgbCss(C.textMuted), 9, "500", "right");
    text(ctx, lo.toPrecision(2), x0 - 6, bottom - 4, rgbCss(C.textMuted), 9, "500", "right");
  });
  text(ctx, `${M.statusStep} ${n}`, x0 + w, y0 + h + 6, rgbCss(C.textMuted), 9, "400", "right");
}

/**
 * Главный холст. Возвращает раскладку: по ней считается попадание курсора.
 */
export function drawView(canvas, opts) {
  const { ctx, w, h } = setupCanvas(canvas);
  const C = tokens();
  const M = opts.M;
  const area = { x: 8, y: 22, w: w - 16, h: h - 40 };

  text(ctx, M.modeTitle[opts.mode] ?? "", 8, 11, rgbCss(C.text), 12, "700");
  text(ctx, M.hintRightClick, w - 8, 11, rgbCss(C.textMuted), 9.5, "500", "right");

  if (!opts.last) {
    text(ctx, M.statusNoData, w / 2, h / 2, rgbCss(C.textSecondary), 13, "500", "center");
    return { panels: [], area };
  }

  const panels = buildPanels(opts.mode, {
    engine: opts.engine,
    last: opts.last,
    M,
    step: opts.step,
    showMemory: opts.showMemory !== false,
  });
  const layout = composePanels(panels, area);

  for (const panel of layout.panels) {
    drawPanelHeader(ctx, panel, M);
    if (panel.kind === "curve") {
      if (panel.curve === "influence") drawInfluenceCurve(ctx, panel, opts.last, M);
      else drawTrainingCurves(ctx, panel, opts.engine, M);
    } else {
      drawPanelTable(ctx, panel, opts);
    }
  }

  // Выделение цели: тонкая линия и подсветка строки, без рамки вокруг ячейки.
  if (opts.focus && opts.focus.panelId) {
    const panel = layout.panels.find((p) => p.id === opts.focus.panelId);
    if (panel) {
      const rect = opts.focus.row !== null && opts.focus.row !== undefined
        ? cellRect(panel, opts.focus.row, opts.focus.col ?? 0)
        : { x: panel.x + CELL.labelW, y: panel.y + CELL.headerH, w: panel.cellW * panel.cols, h: panel.cellH };
      ctx.fillStyle = rgba(C.accent, 0.12);
      ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
      ctx.fillStyle = rgba(C.accent, 0.9);
      ctx.fillRect(rect.x, rect.y - 2, rect.w, 2);
    }
  }
  return layout;
}

export { hitPanel, cellRect, CELL };
