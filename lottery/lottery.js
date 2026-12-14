// Ядро нейросети (MLP), Magnitude Pruning и отрисовка графов/графиков.
// Цвета canvas — через palette.js: страница живёт на токенах public/tokens.css,
// своего цвета не имеет.

import {
  token, tokenRgb, rgba,
  valueToRgb, weightColor, weightMagnitude, weightValueNormalized,
} from './palette.js';

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function createOptState(layers) {
  const mW = [], vW = [], mb = [], vb = [];
  for (let l = 0; l < layers.length - 1; l++) {
    const inDim = layers[l], outDim = layers[l + 1];
    mW.push(Array.from({ length: outDim }, () => new Float64Array(inDim)));
    vW.push(Array.from({ length: outDim }, () => new Float64Array(inDim)));
    mb.push(new Float64Array(outDim));
    vb.push(new Float64Array(outDim));
  }
  return { t: 0, mW, vW, mb, vb };
}

export function createMLP(layers, activation = 'tanh') {
  const W = [], b = [], mask = [];
  const isRelu = activation === 'relu' || activation === 'leaky_relu';

  for (let l = 0; l < layers.length - 1; l++) {
    const inDim = layers[l], outDim = layers[l + 1];
    // He-инициализация для ReLU/LeakyReLU, Xavier — для Tanh/Sigmoid
    const scale = isRelu ? Math.sqrt(2 / inDim) : Math.sqrt(1 / inDim);
    W.push(Array.from({ length: outDim }, () =>
      Array.from({ length: inDim }, () => randn() * scale)
    ));
    mask.push(Array.from({ length: outDim }, () => new Uint8Array(inDim).fill(1)));
    b.push(new Float64Array(outDim));
  }
  return {
    layers,
    activation,
    W,
    b,
    mask,
    opt: createOptState(layers)
  };
}

export function cloneMLP(net) {
  return {
    layers: [...net.layers],
    activation: net.activation || 'tanh',
    W: net.W.map(layer => layer.map(row => [...row])),
    b: net.b.map(vec => new Float64Array(vec)),
    mask: net.mask.map(layer => layer.map(row => new Uint8Array(row))),
    opt: createOptState(net.layers) // при клонировании или откате моменты сбрасываются
  };
}

export function applyMaskAndRewind(sourceW0, mask) {
  const net = cloneMLP(sourceW0);
  for (let l = 0; l < net.W.length; l++) {
    for (let i = 0; i < net.W[l].length; i++) {
      for (let j = 0; j < net.W[l][i].length; j++) {
        net.mask[l][i][j] = mask[l][i][j];
        if (!mask[l][i][j]) net.W[l][i][j] = 0;
      }
    }
  }
  return net;
}

export function applyMaskAndReinit(layers, mask, activation = 'tanh') {
  const net = createMLP(layers, activation);
  return applyMaskAndRewind(net, mask);
}

function activate(z, type) {
  if (type === 'relu') return z > 0 ? z : 0;
  if (type === 'leaky_relu') return z > 0 ? z : 0.01 * z;
  if (type === 'sigmoid') return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  return Math.tanh(z);
}

function activateDeriv(a, z, type) {
  if (type === 'relu') return z > 0 ? 1 : 0;
  if (type === 'leaky_relu') return z > 0 ? 1 : 0.01;
  if (type === 'sigmoid') return a * (1 - a);
  return 1 - a * a; // tanh
}

export function forwardMLP(net, x) {
  let a = x;
  const acts = [a];
  const zs = [];
  const actType = net.activation || 'tanh';

  for (let l = 0; l < net.W.length; l++) {
    const isLast = l === net.W.length - 1;
    const outDim = net.W[l].length;
    const zVec = new Float64Array(outDim);
    const nextA = new Float64Array(outDim);

    for (let i = 0; i < outDim; i++) {
      let s = net.b[l][i];
      const wRow = net.W[l][i];
      const mRow = net.mask[l][i];
      for (let j = 0; j < a.length; j++) {
        if (mRow[j]) s += wRow[j] * a[j];
      }
      zVec[i] = s;
      nextA[i] = isLast ? activate(s, 'sigmoid') : activate(s, actType);
    }
    zs.push(zVec);
    acts.push(nextA);
    a = nextA;
  }
  return { prob: a[0], acts, zs };
}

function updateParam(val, grad, opt, mArr, vArr, idx, lr, optimizer) {
  if (optimizer === 'momentum') {
    const beta = 0.9;
    mArr[idx] = beta * mArr[idx] + grad;
    return val - lr * mArr[idx];
  }
  if (optimizer === 'rmsprop') {
    const beta = 0.9, eps = 1e-8;
    vArr[idx] = beta * vArr[idx] + (1 - beta) * grad * grad;
    return val - (lr / (Math.sqrt(vArr[idx]) + eps)) * grad;
  }
  if (optimizer === 'adam') {
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    mArr[idx] = b1 * mArr[idx] + (1 - b1) * grad;
    vArr[idx] = b2 * vArr[idx] + (1 - b2) * grad * grad;
    const mHat = mArr[idx] / (1 - Math.pow(b1, opt.t));
    const vHat = vArr[idx] / (1 - Math.pow(b2, opt.t));
    return val - (lr * mHat) / (Math.sqrt(vHat) + eps);
  }
  // Обычный SGD
  return val - lr * grad;
}

export function trainEpochMLP(net, X, y, opts = {}) {
  const {
    lr = 0.05,
    optimizer = 'adam',
    regType = 'none',
    regLambda = 0
  } = typeof opts === 'number' ? { lr: opts } : opts;

  const n = X.length;
  if (!n) return;
  const actType = net.activation || 'tanh';

  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }

  for (const idx of order) {
    net.opt.t++;
    const { prob, acts, zs } = forwardMLP(net, X[idx]);
    let delta = new Float64Array([prob - y[idx]]);

    for (let l = net.W.length - 1; l >= 0; l--) {
      const prevA = acts[l];
      const nextDelta = new Float64Array(prevA.length);

      for (let i = 0; i < net.W[l].length; i++) {
        const d = delta[i];
        net.b[l][i] = updateParam(net.b[l][i], d, net.opt, net.opt.mb[l], net.opt.vb[l], i, lr, optimizer);

        const wRow = net.W[l][i];
        const mRow = net.mask[l][i];
        const mwRow = net.opt.mW[l][i];
        const vwRow = net.opt.vW[l][i];

        for (let j = 0; j < prevA.length; j++) {
          if (!mRow[j]) continue;
          nextDelta[j] += wRow[j] * d;

          let grad = d * prevA[j];
          if (regType === 'l2' && regLambda > 0) grad += regLambda * wRow[j];
          else if (regType === 'l1' && regLambda > 0) grad += regLambda * Math.sign(wRow[j]);

          wRow[j] = updateParam(wRow[j], grad, net.opt, mwRow, vwRow, j, lr, optimizer);
        }
      }

      if (l > 0) {
        const prevZ = zs[l - 1];
        for (let j = 0; j < prevA.length; j++) {
          nextDelta[j] *= activateDeriv(prevA[j], prevZ[j], actType);
        }
        delta = nextDelta;
      }
    }
  }
}

export function evaluateMLP(net, X, y) {
  if (!y.length) return { acc: 0, loss: 0 };
  let ok = 0, loss = 0;
  for (let i = 0; i < X.length; i++) {
    const p = Math.max(1e-7, Math.min(1 - 1e-7, forwardMLP(net, X[i]).prob));
    if ((p >= 0.5 ? 1 : 0) === y[i]) ok++;
    loss += -(y[i] * Math.log(p) + (1 - y[i]) * Math.log(1 - p));
  }
  return { acc: ok / X.length, loss: loss / X.length };
}

// Обрезка доли pruneRate от ТЕКУЩИХ живых весов (для итеративного прунинга)
export function pruneStepMagnitude(net, currentMask, pruneRate) {
  const mags = [];
  for (let l = 0; l < net.W.length; l++) {
    for (let i = 0; i < net.W[l].length; i++) {
      for (let j = 0; j < net.W[l][i].length; j++) {
        if (currentMask[l][i][j]) mags.push(Math.abs(net.W[l][i][j]));
      }
    }
  }
  mags.sort((a, b) => a - b);
  const cutIdx = Math.min(mags.length - 2, Math.floor(mags.length * pruneRate));
  const thresh = cutIdx >= 0 ? mags[cutIdx] : 0;

  let total = 0, alive = 0;
  const nextMask = currentMask.map((layer, l) =>
    layer.map((row, i) => {
      const out = new Uint8Array(row.length);
      for (let j = 0; j < row.length; j++) {
        total++;
        const keep = row[j] && Math.abs(net.W[l][i][j]) > thresh ? 1 : 0;
        out[j] = keep;
        if (keep) alive++;
      }
      return out;
    })
  );
  return { mask: nextMask, alive, total, sparsity: 1 - alive / total };
}

export function drawNetworkGraph(ctx, w, h, net) {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = token('--nn-surface-muted');
  ctx.fillRect(0, 0, w, h);

  if (!net) {
    ctx.fillStyle = token('--nn-text-muted');
    ctx.font = '12px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Обучите сеть для отображения связей', w / 2, h / 2);
    return;
  }

  const layers = net.layers;
  const L = layers.length;
  const padX = 40, padY = 24;
  const stepX = (w - 2 * padX) / (L - 1);

  const pos = layers.map((cnt, l) => {
    const x = padX + l * stepX;
    const stepY = (h - 2 * padY) / Math.max(1, cnt - 1);
    return Array.from({ length: cnt }, (_, i) => ({
      x,
      y: cnt === 1 ? h / 2 : padY + i * stepY
    }));
  });

  for (let l = 0; l < L - 1; l++) {
    for (let i = 0; i < layers[l + 1]; i++) {
      for (let j = 0; j < layers[l]; j++) {
        if (!net.mask[l][i][j]) continue;
        const weight = net.W[l][i][j];
        // Числовая шкала ядра: цвет ведёт знак веса через белый, толщина и
        // прозрачность растут с величиной (weightColor/weightMagnitude).
        const mag = weightMagnitude(weight);
        ctx.strokeStyle = weightColor(weightValueNormalized(weight));
        ctx.globalAlpha = 0.45 + mag * 0.55;
        ctx.lineWidth = 0.8 + mag * 2.2;
        ctx.beginPath();
        ctx.moveTo(pos[l][j].x, pos[l][j].y);
        ctx.lineTo(pos[l + 1][i].x, pos[l + 1][i].y);
        ctx.stroke();
      }
    }
  }
  ctx.globalAlpha = 1;

  for (let l = 0; l < L; l++) {
    for (let i = 0; i < layers[l]; i++) {
      ctx.fillStyle = token('--nn-surface');
      ctx.strokeStyle = token('--nn-text-secondary');
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(pos[l][i].x, pos[l][i].y, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
}

export function drawDecisionField(ctx, size, net, X, y, isTest) {
  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = token('--nn-surface');
  ctx.fillRect(0, 0, size, size);

  if (net) {
    const step = 4;
    for (let px = 0; px < size; px += step) {
      for (let py = 0; py < size; py += step) {
        const wx = ((px + step / 2) / size) * 2.4 - 1.2;
        const wy = -(((py + step / 2) / size) * 2.4 - 1.2);
        const p = forwardMLP(net, [wx, wy]).prob;
        // Поле решений — числовая шкала ядра (probabilityToRgba):
        // класс 0 уводит в индиго, класс 1 — в циан.
        const { r, g, b } = valueToRgb(p * 2 - 1);
        ctx.fillStyle = `rgba(${r},${g},${b},0.35)`;
        ctx.fillRect(px, py, step, step);
      }
    }
  }

  // Сетка осей
  ctx.strokeStyle = rgba(tokenRgb('--nn-text-muted'), 0.35);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(size / 2, 0); ctx.lineTo(size / 2, size);
  ctx.moveTo(0, size / 2); ctx.lineTo(size, size / 2);
  ctx.stroke();

  // Точки выборки
  for (let i = 0; i < X.length; i++) {
    const pt = X[i];
    const px = ((pt.at(0) + 1.2) / 2.4) * size;
    const py = ((-pt.at(1) + 1.2) / 2.4) * size;
    // Классы — на концах шкалы (CLASS_0/CLASS_1_HEX в ядре): точки совпадают со своим полем.
    ctx.fillStyle = y[i] === 1 ? token('--scale-positive') : token('--scale-negative');
    ctx.strokeStyle = isTest[i] ? token('--nn-surface') : token('--nn-text');
    ctx.lineWidth = isTest[i] ? 1.5 : 0.8;
    ctx.beginPath();
    ctx.arc(px, py, isTest[i] ? 3.5 : 2.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

export function drawMultiLineChart(ctx, w, h, series, opts = {}) {
  const { xLabel = '', yMin = 0, yMax = null } = opts;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = token('--nn-surface-muted');
  ctx.fillRect(0, 0, w, h);

  const padL = 42, padR = 12, padT = 24, padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  ctx.strokeStyle = token('--nn-border');
  ctx.strokeRect(padL + 0.5, padT + 0.5, plotW, plotH);

  const validSeries = series.filter(s => s.values && s.values.length > 0);
  if (!validSeries.length) {
    ctx.fillStyle = token('--nn-text-muted');
    ctx.font = '11px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Нет данных для графика', padL + plotW / 2, padT + plotH / 2);
    return;
  }

  const all = validSeries.flatMap(s => s.values);
  const minV = yMin !== null ? yMin : Math.min(...all);
  const maxV = yMax !== null ? yMax : Math.max(...all) * 1.08 || 1;
  const maxLen = Math.max(...validSeries.map(s => s.values.length));

  const xAt = i => padL + (maxLen === 1 ? plotW / 2 : (i / (maxLen - 1)) * plotW);
  const yAt = v => padT + plotH - ((v - minV) / (maxV - minV || 1)) * plotH;

  // Деления Y
  ctx.font = '10px sans-serif';
  ctx.fillStyle = token('--nn-text-secondary');
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let k = 0; k <= 2; k++) {
    const val = minV + (maxV - minV) * (k / 2);
    const y = yAt(val);
    ctx.fillText(val.toFixed(2), padL - 5, y);
  }

  // Линии
  for (const s of validSeries) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.values.forEach((v, i) => {
      const x = xAt(i), y = yAt(v);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Легенда
  let lx = padL;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.font = '600 10px sans-serif';
  for (const s of validSeries) {
    const last = s.values[s.values.length - 1];
    const txt = `${s.label}: ${last.toFixed(2)}`;
    ctx.fillStyle = s.color;
    ctx.fillText(txt, lx, 6);
    lx += ctx.measureText(txt).width + 12;
  }

  if (xLabel) {
    ctx.fillStyle = token('--nn-text-secondary');
    ctx.textAlign = 'center';
    ctx.fillText(xLabel, padL + plotW / 2, h - 12);
  }
}
