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
      text(ctx, String(panel.rowLabels[r]), panel.x + CELL.labelW - 6, gridY + (r + 0.5) * cellH, rgbCss(C.textMuted), 9, "500", "right");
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
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x0, y0 + h);
  ctx.lineTo(x0 + w, y0 + h);
  ctx.stroke();
  ctx.strokeStyle = rgba(C.accent, 0.95);
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  values.forEach((v, i) => {
    const x = x0 + (i / Math.max(1, values.length - 1)) * w;
    const y = yOf(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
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

/** Кривые обучения: потеря (сглаженная), точность, норма градиента. */
function drawTrainingCurves(ctx, panel, engine, M) {
  const C = tokens();
  const x0 = panel.x + 40;
  const y0 = panel.y + CELL.titleH + CELL.headerH;
  const w = panel.w - 86;
  const h = panel.h - CELL.titleH - CELL.headerH - 16;
  const n = engine.histLoss.length;
  ctx.strokeStyle = rgba(C.border, 1);
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x0, y0 + h);
  ctx.lineTo(x0 + w, y0 + h);
  ctx.stroke();
  if (!n) {
    text(ctx, M.statusNoData, x0 + w / 2, y0 + h / 2, rgbCss(C.textMuted), 11, "500", "center");
    return;
  }
  const from = Math.max(0, n - 600);
  const lo = Math.min(...engine.histLoss.slice(from));
  const hi = Math.max(...engine.histLoss.slice(from), lo + 0.1);
  const topLog = Math.log10(hi + 0.01);
  const botLog = Math.log10(Math.max(1e-4, lo * 0.8));
  const py = (v) => y0 + h * (1 - (Math.log10(Math.max(1e-4, v) + 0.01) - botLog) / Math.max(1e-6, topLog - botLog));
  const px = (i) => x0 + (i / Math.max(1, n - 1)) * w;

  const smooth = new Float64Array(n);
  let ema = engine.histLoss[from];
  for (let i = from; i < n; i++) {
    ema = i === from ? engine.histLoss[i] : ema * 0.85 + engine.histLoss[i] * 0.15;
    smooth[i] = ema;
  }
  const line = (values, color, width, toY) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (let i = from; i < n; i++) {
      const x = px(i);
      const y = toY(values[i]);
      if (i === from) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  line(engine.histLoss, rgba(C.crimson, 0.22), 1, py);
  line(smooth, rgba(C.crimson, 0.95), 1.8, py);
  if (engine.histGrad.length === n) {
    const gHi = Math.max(1e-6, ...engine.histGrad.slice(from));
    const gLo = Math.max(1e-8, Math.min(...engine.histGrad.slice(from)));
    line(
      engine.histGrad,
      rgba(C.accentHover, 0.8),
      1.2,
      (v) => y0 + h * (1 - (Math.log10(Math.max(1e-8, v)) - Math.log10(gLo)) / Math.max(1e-6, Math.log10(gHi) - Math.log10(gLo))),
    );
  }
  line(engine.histAcc, rgba(C.green, 0.85), 1.2, (v) => y0 + h * (1 - v));
  text(ctx, hi.toFixed(2), x0 - 6, y0 + 4, rgbCss(C.textMuted), 9, "500", "right");
  text(ctx, lo.toFixed(3), x0 - 6, y0 + h - 4, rgbCss(C.textMuted), 9, "500", "right");
  text(ctx, M.legendLoss, x0 + 6, y0 + 7, rgba(C.crimson, 0.95), 9, "600");
  text(ctx, M.legendGrad, x0 + 6, y0 + 19, rgba(C.accentHover, 0.9), 9, "600");
  text(ctx, M.legendAcc, x0 + w + 6, y0 + 7, rgba(C.green, 0.9), 9, "600");
  text(ctx, `${M.statusStep} ${n}`, x0 + w, y0 + h + 8, rgbCss(C.textMuted), 9, "400", "right");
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
