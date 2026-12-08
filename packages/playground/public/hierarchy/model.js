// model.js — кодировщик и функции потерь страницы: иерархический триплет-лосс на
// сфере S² и иерархическая кросс-энтропия на плоскости. Чистые вычисления:
// ни DOM, ни токенов, поэтому модуль прогоняется в node (проверка градиента,
// сходимость).

import { createRng, BOX } from './data.js';

const TANH_GAIN = 5 / 3;   // инициализация Ксавье для tanh
const BETA1 = 0.9;
const BETA2 = 0.999;
const EPS = 1e-8;

/** Параметр сети: веса, градиент и моменты Adam; gain 0 даёт нули (смещения). */
function param(size, rng, fanIn, gain) {
  const w = new Float64Array(size);
  const std = gain * Math.sqrt(1 / fanIn);
  for (let i = 0; i < size; i++) w[i] = rng.normal() * std;
  return { w, g: new Float64Array(size), m: new Float64Array(size), v: new Float64Array(size) };
}

/** Adam по списку параметров; step — номер шага с единицы, weightDecay — разъязженный (AdamW). */
export function adamStep(params, lr, step, weightDecay = 0) {
  const c1 = 1 - BETA1 ** step;
  const c2 = 1 - BETA2 ** step;
  for (const { w, g, m, v } of params) {
    for (let i = 0; i < w.length; i++) {
      const gi = g[i];
      m[i] = BETA1 * m[i] + (1 - BETA1) * gi;
      v[i] = BETA2 * v[i] + (1 - BETA2) * gi * gi;
      w[i] -= lr * ((m[i] / c1) / (Math.sqrt(v[i] / c2) + EPS) + weightDecay * w[i]);
      g[i] = 0;
    }
  }
}

/* ---------- Кодировщик ---------- */

/** Кодировщик inDim → hidden → hidden → outDim, скрытые слои с tanh.
 *  capacity — наибольшее число точек в одном проходе (под кэши активаций). */
export function createEncoder(inDim, hidden, outDim, rng, capacity, outGain = 1) {
  return {
    inDim, hidden, outDim, step: 0,
    p: [
      param(hidden * inDim, rng, inDim, TANH_GAIN),
      param(hidden, rng, 1, 0),
      param(hidden * hidden, rng, hidden, TANH_GAIN),
      param(hidden, rng, 1, 0),
      param(outDim * hidden, rng, hidden, outGain),
      param(outDim, rng, 1, 0),
    ],
    h1: new Float64Array(capacity * hidden),
    h2: new Float64Array(capacity * hidden),
    dh2: new Float64Array(hidden),
    dh1: new Float64Array(hidden),
  };
}

function denseTanh(W, b, x, xo, inDim, out, oo, outDim) {
  for (let j = 0; j < outDim; j++) {
    let s = b[j];
    const row = j * inDim;
    for (let k = 0; k < inDim; k++) s += W[row + k] * x[xo + k];
    out[oo + j] = Math.tanh(s);
  }
}

/** Прямой проход X (n × inDim) → out (n × outDim); активации скрытых слоёв — в кэше. */
export function forward(net, X, out) {
  const { inDim, hidden, outDim, p, h1, h2 } = net;
  const [W1, b1, W2, b2, W3, b3] = p;
  const n = out.length / outDim;
  for (let i = 0; i < n; i++) {
    const a = i * hidden;
    denseTanh(W1.w, b1.w, X, i * inDim, inDim, h1, a, hidden);
    denseTanh(W2.w, b2.w, h1, a, hidden, h2, a, hidden);
    for (let o = 0; o < outDim; o++) {
      let s = b3.w[o];
      const row = o * hidden;
      for (let j = 0; j < hidden; j++) s += W3.w[row + j] * h2[a + j];
      out[i * outDim + o] = s;
    }
  }
  return n;
}

/** Обратный проход: накапливает градиенты параметров по dOut (n × outDim). */
export function backward(net, X, dOut) {
  const { inDim, hidden, outDim, p, h1, h2, dh2, dh1 } = net;
  const [W1, b1, W2, b2, W3, b3] = p;
  const n = dOut.length / outDim;
  for (let i = 0; i < n; i++) {
    const xo = i * inDim;
    const a = i * hidden;
    for (let j = 0; j < hidden; j++) {
      let s = 0;
      for (let o = 0; o < outDim; o++) s += dOut[i * outDim + o] * W3.w[o * hidden + j];
      dh2[j] = s * (1 - h2[a + j] ** 2);
    }
    for (let o = 0; o < outDim; o++) {
      const d = dOut[i * outDim + o];
      b3.g[o] += d;
      for (let j = 0; j < hidden; j++) W3.g[o * hidden + j] += d * h2[a + j];
    }
    for (let j = 0; j < hidden; j++) {
      let s = 0;
      for (let k = 0; k < hidden; k++) s += dh2[k] * W2.w[k * hidden + j];
      dh1[j] = s * (1 - h1[a + j] ** 2);
    }
    for (let k = 0; k < hidden; k++) {
      const d = dh2[k];
      b2.g[k] += d;
      for (let j = 0; j < hidden; j++) W2.g[k * hidden + j] += d * h1[a + j];
    }
    for (let j = 0; j < hidden; j++) {
      const d = dh1[j];
      b1.g[j] += d;
      for (let k = 0; k < inDim; k++) W1.g[j * inDim + k] += d * X[xo + k];
    }
  }
}

/** Собирает точки пакета idx из X (n × dim) в out (|idx| × dim). */
export function gather(X, idx, dim, out) {
  for (let i = 0; i < idx.length; i++) {
    for (let k = 0; k < dim; k++) out[i * dim + k] = X[idx[i] * dim + k];
  }
}

/** Перемешанный порядок позиций 0 … n − 1. */
function shuffledOrder(n, rng) {
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

/** Пакет по k точек с каждого листа: перемешанная очередь позиций листа, кончилась — новая. */
export function createBatchSampler(data, k, rng) {
  const L = data.leafSamples.length;
  const orders = data.leafSamples.map(samples => shuffledOrder(samples.length, rng));
  const pos = new Int32Array(L);
  const batch = new Int32Array(L * k);
  return {
    batch,
    next() {
      let n = 0;
      for (let l = 0; l < L; l++) {
        const samples = data.leafSamples[l];
        for (let j = 0; j < k; j++) {
          if (pos[l] >= samples.length) {
            orders[l] = shuffledOrder(samples.length, rng);
            pos[l] = 0;
          }
          batch[n++] = samples[orders[l][pos[l]++]];
        }
      }
      return batch.subarray(0, n);
    },
  };
}

/** Копия выборки в масштабе, удобном сети: x / BOX. */
function scaledCopy(X) {
  const out = new Float64Array(X.length);
  for (let i = 0; i < X.length; i++) out[i] = X[i] / BOX;
  return out;
}

/* ---------- Сфера S²: иерархический триплет-лосс ---------- */

/** Угол между единичными векторами a и b, 0 … π. */
function angle(a, ao, b, bo) {
  const c = Math.min(1, Math.max(-1, a[ao] * b[bo] + a[ao + 1] * b[bo + 1] + a[ao + 2] * b[bo + 2]));
  return Math.atan2(Math.sqrt((1 - c) * (1 + c)), c);
}

/** Точность угла в ключе сортировки: 2⁻¹⁶ радиана. */
const SORT_SHIFT = 16;

/** Градиент угла θ(a, b) по вектору a, умноженный на scale: −(b − cos θ · a) / sin θ.
 *  Ложь, когда направление не определено: векторы слиплись или противонаправлены. */
function addAngleGrad(a, ao, b, bo, out, oo, scale) {
  const c = Math.min(1, Math.max(-1, a[ao] * b[bo] + a[ao + 1] * b[bo + 1] + a[ao + 2] * b[bo + 2]));
  const s2 = (1 - c) * (1 + c);
  if (s2 < 1e-12) return false;
  const k = -scale / Math.sqrt(s2);
  out[oo] += k * (b[bo] - c * a[ao]);
  out[oo + 1] += k * (b[bo + 1] - c * a[ao + 1]);
  out[oo + 2] += k * (b[bo + 2] - c * a[ao + 2]);
  return true;
}

/**
 * Иерархический триплет-лосс на сфере. Каждый внутренний узел дерева
 * разделяет своих детей: для пары детей c и c′ одного узла и тройки
 * (a, p ∈ c, n ∈ c′)
 *   L = [d(a, p) − d(a, n) + margin]₊.
 * Потеря — среднее по якорям суммы по узлам пути якоря средних по всем парам
 * (p, n). Из ограничений старших уровней следует, что и всякая точка вне
 * родителя дальше любого своего с тем же запасом. Плоский лосс — дерево без
 * иерархии: все листья — дети корня, тройки только между листьями.
 * Перебор пар заменён проходом по точкам, отсортированным по углу до якоря:
 * для положительного p достаточно знать, сколько отрицательных ближе, чем
 * d(a, p) + margin, для отрицательного n — сколько положительных дальше, чем
 * d(a, n) − margin. U — единичные векторы пакета (B × 3); work.level — вклад
 * каждого уровня дерева, work.grad — градиент по U.
 */
export function tripletLoss(U, idx, hier, data, margin, flat, work) {
  const B = idx.length;
  const V = hier.nodes.length;
  const { member, leafOf } = data;
  const { dist, grad, level, levelCount, keys, order, sortedD, posIdx, negIdx, negD, cntPos, cntNeg } = work;
  grad.fill(0);
  level.fill(0);
  levelCount.fill(0);
  for (let a = 0; a < B; a++) {
    for (let b = a + 1; b < B; b++) {
      const d = angle(U, 3 * a, U, 3 * b);
      dist[a * B + b] = d;
      dist[b * B + a] = d;
    }
  }
  let loss = 0;
  const inv = 1 / B;
  for (let a = 0; a < B; a++) {
    // Остальные точки пакета — по возрастанию угла до якоря. Ключ — округлённый
    // угол и номер точки в младших битах: числовой sort без компаратора.
    const row = a * B;
    const scale = 2 ** SORT_SHIFT;
    const base = 2 ** Math.ceil(Math.log2(B));
    let m = 0;
    for (let b = 0; b < B; b++) {
      if (b !== a) keys[m++] = Math.floor(dist[row + b] * scale) * base + b;
    }
    keys.subarray(0, m).sort();
    for (let k = 0; k < m; k++) {
      order[k] = keys[k] % base;
      sortedD[k] = dist[row + order[k]];
    }
    const path = hier.nodes[leafOf[idx[a]]].path;
    for (let pi = flat ? path.length - 1 : 0; pi < path.length; pi++) {
      const c = path[pi];
      // Родитель разделителя: для верхнего узла дерева и в плоском режиме — корень.
      const u = flat || pi === 0 ? 0 : path[pi - 1];
      let nPos = 0;
      let nNeg = 0;
      for (let k = 0; k < m; k++) {
        const mv = idx[order[k]] * V;
        if (member[mv + c]) posIdx[nPos++] = k;
        else if (member[mv + u]) {
          negIdx[nNeg] = k;
          negD[nNeg++] = sortedD[k];
        }
      }
      if (nPos === 0 || nNeg === 0) continue;

      let h = 0;
      let sumPos = 0;
      let pairs = 0;
      for (let t = 0; t < nPos; t++) {
        const x = sortedD[posIdx[t]];
        while (h < nNeg && negD[h] < x + margin) h++;
        cntPos[t] = h;
        sumPos += h * x;
        pairs += h;
      }
      let l = 0;
      let sumNeg = 0;
      for (let t = 0; t < nNeg; t++) {
        while (l < nPos && sortedD[posIdx[l]] <= negD[t] - margin) l++;
        cntNeg[t] = nPos - l;
        sumNeg += cntNeg[t] * negD[t];
      }
      const w = inv / (nPos * nNeg);
      const term = Math.max(0, (sumPos - sumNeg + pairs * margin) / (nPos * nNeg));
      loss += term;
      level[hier.nodes[c].depth] += term;
      levelCount[hier.nodes[c].depth] += 1;
      // Нарушенная пара тянет p к якорю и отталкивает n; вес пары — w на каждую тройку.
      for (let t = 0; t < nPos; t++) {
        if (cntPos[t] === 0) continue;
        const p = 3 * order[posIdx[t]];
        const sw = cntPos[t] * w;
        addAngleGrad(U, 3 * a, U, p, grad, 3 * a, sw);
        addAngleGrad(U, p, U, 3 * a, grad, p, sw);
      }
      for (let t = 0; t < nNeg; t++) {
        if (cntNeg[t] === 0) continue;
        const q = 3 * order[negIdx[t]];
        const sw = cntNeg[t] * w;
        addAngleGrad(U, 3 * a, U, q, grad, 3 * a, -sw);
        addAngleGrad(U, q, U, 3 * a, grad, q, -sw);
      }
    }
  }
  for (let d = 1; d <= hier.depth; d++) level[d] /= Math.max(1, levelCount[d]);
  work.loss = loss * inv;
  return work;
}

/**
 * Триплеты одной точки-якоря по всей выборке (для инспектора): на каждом узле
 * пути — d⁺ до самой дальней точки своей группы и d⁻ до ближайшей точки
 * сиблингов (в плоском режиме — любых других листьев).
 */
export function anchorTriplets(U, i, hier, data, margin, flat) {
  const V = hier.nodes.length;
  const { member, leafOf, n } = data;
  const ao = 3 * i;
  const path = hier.nodes[leafOf[i]].path;
  const rows = [];
  for (let k = flat ? path.length - 1 : 0; k < path.length; k++) {
    const c = path[k];
    const u = flat || k === 0 ? 0 : path[k - 1];
    let dPos = -1;
    let dNeg = Infinity;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const d = angle(U, ao, U, 3 * j);
      if (member[j * V + c]) {
        if (d > dPos) dPos = d;
      } else if (member[j * V + u] && d < dNeg) dNeg = d;
    }
    if (dPos < 0 || !Number.isFinite(dNeg)) continue;
    rows.push({ node: c, depth: hier.nodes[c].depth, dPos, dNeg, ok: dNeg - dPos >= margin });
  }
  return rows;
}

export function createSphereModel(data, hier, seed, { hidden = 32, outGain = 1, perLeaf = 4 } = {}) {
  const rng = createRng(seed);
  const B = data.leafSamples.length * perLeaf;
  return {
    kind: 'sphere', hier, data, dim: 3, perLeaf,
    Xs: scaledCopy(data.X),
    net: createEncoder(3, hidden, 3, rng, Math.max(B, data.n), outGain),
    sampler: createBatchSampler(data, perLeaf, rng),
    xb: new Float64Array(B * 3),
    y: new Float64Array(B * 3),
    u: new Float64Array(B * 3),
    norm: new Float64Array(B),
    gy: new Float64Array(B * 3),
    work: {
      dist: new Float64Array(B * B), grad: new Float64Array(B * 3), loss: 0,
      level: new Float64Array(hier.depth + 1), levelCount: new Float64Array(hier.depth + 1),
      keys: new Float64Array(B), order: new Int32Array(B), sortedD: new Float64Array(B),
      posIdx: new Int32Array(B), negIdx: new Int32Array(B), negD: new Float64Array(B),
      cntPos: new Float64Array(B), cntNeg: new Float64Array(B),
    },
    margin: 0.2,
    flat: false,
  };
}

/** Один шаг на сфере: код нормируется, триплет-лосс, обратный проход через нормировку. */
export function trainSphereStep(model, lr) {
  const { net, xb, y, u, norm, gy, work, data, hier, margin, flat } = model;
  const idx = model.sampler.next();
  const B = idx.length;
  gather(model.Xs, idx, 3, xb);
  forward(net, xb, y);
  for (let i = 0; i < B; i++) {
    const o = 3 * i;
    const r = Math.hypot(y[o], y[o + 1], y[o + 2]);
    norm[i] = r;
    if (r > 1e-9) {
      u[o] = y[o] / r;
      u[o + 1] = y[o + 1] / r;
      u[o + 2] = y[o + 2] / r;
    } else {
      u[o] = 1;
      u[o + 1] = 0;
      u[o + 2] = 0;
    }
  }
  tripletLoss(u, idx, hier, data, margin, flat, work);
  gy.fill(0);
  // u = y / |y|, значит ∂L/∂y = (g − (g·u) u) / |y|: касательный градиент без радиальной части.
  for (let i = 0; i < B; i++) {
    const o = 3 * i;
    if (norm[i] < 1e-6) continue;
    const g = work.grad;
    const dot = g[o] * u[o] + g[o + 1] * u[o + 1] + g[o + 2] * u[o + 2];
    const k = 1 / norm[i];
    gy[o] = (g[o] - dot * u[o]) * k;
    gy[o + 1] = (g[o + 1] - dot * u[o + 1]) * k;
    gy[o + 2] = (g[o + 2] - dot * u[o + 2]) * k;
  }
  backward(net, xb, gy);
  adamStep(net.p, lr, ++net.step);
  return work;
}

/* ---------- Плоскость: иерархическая кросс-энтропия ---------- */

const CODE_BOX = 3.6;      // коды плоскости не выходят за квадрат [-3.6, 3.6]²

/**
 * Классификатор над эмбеддингом: у каждого внутреннего узла — softmax по его
 * детям. flat — дерево без иерархии: все листья дети корня, один softmax.
 * pairs — для каждого листа список (голова узла, номер ребёнка на пути).
 */
export function buildClassifier(hier, flat) {
  const heads = [];
  const pairs = hier.leaves.map(() => []);
  let size = 0;
  for (const v of flat ? [0] : hier.internal) {
    const children = flat ? hier.leaves : hier.nodes[v].children;
    const h = heads.length;
    heads.push({ node: v, children, off: size });
    size += 3 * children.length;
    children.forEach((c, k) => {
      for (const leaf of hier.nodes[c].leaves) pairs[hier.leafRank[leaf]].push({ h, k });
    });
  }
  return { heads, pairs, size };
}

function createHead(size, rng) {
  const head = param(size, rng, 1, 0.1);
  head.step = 0;
  return head;
}

/**
 * Иерархическая кросс-энтропия: точка относит свой лист к детям каждого узла
 * на пути, L = Σ_путь −log p(ребёнок пути | узел). Возвращает среднее по
 * пакету; work.level — вклад каждого уровня, work.dz — градиент по кодам Z.
 */
export function crossEntropy(head, cls, hier, data, Z, idx, work) {
  const B = idx.length;
  const { w, g } = head;
  const { level, levelCount, score, prob, dz } = work;
  const inv = 1 / B;
  level.fill(0);
  levelCount.fill(0);
  dz.fill(0);
  let loss = 0;
  for (let i = 0; i < B; i++) {
    const zx = Z[2 * i];
    const zy = Z[2 * i + 1];
    for (const { h, k } of cls.pairs[hier.leafRank[data.leafOf[idx[i]]]]) {
      const { children, off } = cls.heads[h];
      const m = children.length;
      let maxScore = -Infinity;
      for (let c = 0; c < m; c++) {
        const s = w[off + 3 * c] * zx + w[off + 3 * c + 1] * zy + w[off + 3 * c + 2];
        score[c] = s;
        if (s > maxScore) maxScore = s;
      }
      let sum = 0;
      for (let c = 0; c < m; c++) sum += prob[c] = Math.exp(score[c] - maxScore);
      const pk = Math.max(prob[k] / sum, 1e-12);
      loss -= Math.log(pk);
      const d = hier.nodes[children[k]].depth;
      level[d] -= Math.log(pk);
      levelCount[d] += 1;
      for (let c = 0; c < m; c++) {
        const dc = (prob[c] / sum - (c === k ? 1 : 0)) * inv;
        const o = off + 3 * c;
        dz[2 * i] += dc * w[o];
        dz[2 * i + 1] += dc * w[o + 1];
        g[o] += dc * zx;
        g[o + 1] += dc * zy;
        g[o + 2] += dc;
      }
    }
  }
  for (let d = 1; d <= hier.depth; d++) level[d] /= Math.max(1, levelCount[d]);
  return loss * inv;
}

export function createPlaneModel(data, hier, seed, { hidden = 32, perLeaf = 4 } = {}) {
  const rng = createRng(seed ^ 0x9e3779b9);
  const B = data.leafSamples.length * perLeaf;
  // В плоском режиме у корня сразу все листья — буферы softmaxа должны их вместить.
  const width = Math.max(hier.leaves.length, ...hier.nodes.map(node => node.children.length));
  return {
    kind: 'plane', hier, data, dim: 2, perLeaf,
    Xs: scaledCopy(data.X),
    net: createEncoder(3, hidden, 2, rng, Math.max(B, data.n)),
    sampler: createBatchSampler(data, perLeaf, rng),
    xb: new Float64Array(B * 3),
    z: new Float64Array(B * 2),
    work: {
      level: new Float64Array(hier.depth + 1), levelCount: new Float64Array(hier.depth + 1),
      score: new Float64Array(width), prob: new Float64Array(width), dz: new Float64Array(B * 2),
    },
    cls: null,
    head: null,
    flat: false,
  };
}

/** (Пере)собирает голову под текущий режим: плоский или иерархический. */
export function resetHead(model, seed) {
  model.cls = buildClassifier(model.hier, model.flat);
  model.head = createHead(model.cls.size, createRng(seed ^ 0x51ed270b));
}

export function trainPlaneStep(model, lr) {
  const { net, xb, z, work } = model;
  const idx = model.sampler.next();
  gather(model.Xs, idx, 3, xb);
  forward(net, xb, z);
  const loss = crossEntropy(model.head, model.cls, model.hier, model.data, z, idx, work);
  backward(net, xb, work.dz);
  adamStep(net.p, lr, ++net.step);
  adamStep([model.head], lr, ++model.head.step);
  // На разделимых данных у кросс-энтропии нет конечного минимума: логиты и коды
  // растут неограниченно. Последний слой умножается так, чтобы коды пакета
  // вернулись в квадрат [-CODE_BOX, CODE_BOX]².
  let reach = 0;
  for (let i = 0; i < z.length; i++) reach = Math.max(reach, Math.abs(z[i]));
  if (reach > CODE_BOX) {
    const k = CODE_BOX / reach;
    const last = net.p[4].w;
    const bias = net.p[5].w;
    for (let i = 0; i < last.length; i++) last[i] *= k;
    for (let i = 0; i < bias.length; i++) bias[i] *= k;
  }
  return { loss, level: work.level };
}

/**
 * Точность классификатора по уровням: доля точек, которых голова их предка
 * направляет в правильного ребёнка; out[0] — доля точек с верным путём до листа.
 * В плоском режиме голова одна, её точность попадает в уровень листьев.
 */
export function pathAccuracy(model, E, out) {
  const { hier, data, cls, head, flat } = model;
  out.fill(0);
  const counts = new Float64Array(hier.depth + 1);
  for (let i = 0; i < data.n; i++) {
    const path = hier.nodes[data.leafOf[i]].path;
    let every = true;
    for (const hop of predictPath(cls, head, hier, E[2 * i], E[2 * i + 1])) {
      const ok = path.includes(hop.children[hop.best]);
      const d = flat ? hier.depth : hier.nodes[hop.node].depth + 1;
      out[d] += ok;
      counts[d] += 1;
      every = every && ok;
    }
    out[0] += every;
  }
  for (let d = 1; d <= hier.depth; d++) out[d] /= Math.max(1, counts[d]);
  out[0] /= data.n;
  return out;
}

/** Путь предсказания для кода z: на каждом внутреннем узле — softmax по детям и следующий узел аргументом максимума. */
export function predictPath(cls, head, hier, zx, zy) {
  const { w } = head;
  const out = [];
  let h = 0;
  while (h >= 0) {
    const { children, off } = cls.heads[h];
    const probs = [];
    let maxScore = -Infinity;
    for (let c = 0; c < children.length; c++) {
      const s = w[off + 3 * c] * zx + w[off + 3 * c + 1] * zy + w[off + 3 * c + 2];
      probs.push(s);
      if (s > maxScore) maxScore = s;
    }
    let sum = 0;
    for (let c = 0; c < children.length; c++) sum += probs[c] = Math.exp(probs[c] - maxScore);
    for (let c = 0; c < children.length; c++) probs[c] /= sum;
    let best = 0;
    for (let c = 1; c < children.length; c++) if (probs[c] > probs[best]) best = c;
    const node = children[best];
    out.push({ node: cls.heads[h].node, depth: hier.nodes[node].depth, children, probs, best });
    h = hier.nodes[node].children.length > 0 ? headIndexOf(cls, node) : -1;
  }
  return out;
}

function headIndexOf(cls, v) {
  return cls.heads.findIndex(head => head.node === v);
}

/** Распределение по детям узла v в точке z: вероятности в порядке children(v). */
export function childProbs(cls, head, hier, v, zx, zy) {
  const h = headIndexOf(cls, v);
  if (h < 0) return null;
  const { children, off } = cls.heads[h];
  const { w } = head;
  const probs = [];
  let maxScore = -Infinity;
  for (let c = 0; c < children.length; c++) {
    const s = w[off + 3 * c] * zx + w[off + 3 * c + 1] * zy + w[off + 3 * c + 2];
    probs.push(s);
    if (s > maxScore) maxScore = s;
  }
  let sum = 0;
  for (let c = 0; c < children.length; c++) sum += probs[c] = Math.exp(probs[c] - maxScore);
  for (let c = 0; c < children.length; c++) probs[c] /= sum;
  return probs;
}

/* ---------- Эмбеддинг всей выборки и показатели ---------- */

/** Коды всех точек выборки; на сфере — единичные векторы. */
export function embedAll(model, out) {
  forward(model.net, model.Xs, out);
  if (model.kind !== 'sphere') return out;
  const dim = 3;
  for (let i = 0; i < out.length; i += dim) {
    const r = Math.hypot(out[i], out[i + 1], out[i + 2]) || 1;
    out[i] /= r;
    out[i + 1] /= r;
    out[i + 2] /= r;
  }
  return out;
}

/** Средний код точек каждого узла; на сфере он же — единичное направление центра. */
export function centroids(model, E, out) {
  const { nodes, leafRank } = model.hier;
  const { leafSamples, perLeaf } = model.data;
  const dim = model.dim;
  out.fill(0);
  nodes.forEach((node, v) => {
    const count = node.leaves.length * perLeaf;
    if (count === 0) return;
    for (const leaf of node.leaves) {
      for (const i of leafSamples[leafRank[leaf]]) {
        for (let k = 0; k < dim; k++) out[v * dim + k] += E[i * dim + k];
      }
    }
    // На сфере делим на длину среднего: направление центра — единичный вектор.
    let norm = count;
    if (model.kind === 'sphere') {
      let mean2 = 0;
      for (let k = 0; k < dim; k++) mean2 += (out[v * dim + k] / count) ** 2;
      norm = (Math.sqrt(mean2) || 1) * count;
    }
    for (let k = 0; k < dim; k++) out[v * dim + k] /= norm;
  });
  return out;
}

/** Точность листа по ближайшему центру листа: доля точек, чей лист — ближайший в эмбеддинге. */
export function nearestLeafAccuracy(model, E, C) {
  const { hier, data } = model;
  const dim = model.dim;
  const L = hier.leaves.length;
  let good = 0;
  for (let i = 0; i < data.n; i++) {
    let best = -1;
    let bestD = Infinity;
    for (let c = 0; c < L; c++) {
      const leaf = hier.leaves[c];
      let d = 0;
      if (model.kind === 'sphere') {
        // Ближайший центр — по углу: максимум скалярного произведения.
        d = -(E[i * dim] * C[leaf * dim] + E[i * dim + 1] * C[leaf * dim + 1] + E[i * dim + 2] * C[leaf * dim + 2]);
      } else {
        d = (E[i * dim] - C[leaf * dim]) ** 2 + (E[i * dim + 1] - C[leaf * dim + 1]) ** 2;
      }
      if (d < bestD) {
        bestD = d;
        best = c;
      }
    }
    if (hier.leaves[best] === data.leafOf[i]) good += 1;
  }
  return good / data.n;
}

/* ---------- Шапочки: «узел против остальных» на сфере ---------- */

const CAP_SCALE = 4;       // масштаб разделителя, когда свой и чужой не разделить

const CAP_ITERS = 60;

/** Косинус угла между направлением c и точкой i. */
function capCos(c, E, i) {
  return c[0] * E[3 * i] + c[1] * E[3 * i + 1] + c[2] * E[3 * i + 2];
}

/**
 * Шапочка узла v: центр — направление центра минимальной шапочки вокруг своих
 * точек, rIn — её радиус, rOut — угол до ближайшей чужой точки, порог
 * разделителя — середина между ними. Центр ищется итерациями Бэдою —
 * Кларксона: центр шара в хордах шаг за шагом сдвигается к самой дальней точке.
 */
export function createCap() {
  return { c: new Float64Array(3), rIn: 0, rOut: 0, cosMid: 1 };
}

export function buildCap(cap, v, E, member, V, n) {
  const { c } = cap;
  const samples = [];
  for (let i = 0; i < n; i++) {
    if (member[i * V + v]) samples.push(i);
  }
  let bx = E[3 * samples[0]];
  let by = E[3 * samples[0] + 1];
  let bz = E[3 * samples[0] + 2];
  for (let it = 1; it <= CAP_ITERS; it++) {
    let far = samples[0];
    let best = -Infinity;
    for (const i of samples) {
      const dx = E[3 * i] - bx;
      const dy = E[3 * i + 1] - by;
      const dz = E[3 * i + 2] - bz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > best) {
        best = d2;
        far = i;
      }
    }
    const k = 1 / (it + 1);
    bx += k * (E[3 * far] - bx);
    by += k * (E[3 * far + 1] - by);
    bz += k * (E[3 * far + 2] - bz);
  }
  const len = Math.hypot(bx, by, bz) || 1;
  c[0] = bx / len;
  c[1] = by / len;
  c[2] = bz / len;
  let rIn = 0;
  let rOut = Math.PI;
  for (let i = 0; i < n; i++) {
    const t = Math.acos(Math.min(1, Math.max(-1, capCos(c, E, i))));
    if (member[i * V + v]) rIn = Math.max(rIn, t);
    else rOut = Math.min(rOut, t);
  }
  cap.rIn = rIn;
  cap.rOut = rOut;
  cap.cosMid = (Math.cos(rIn) + Math.cos(rOut)) / 2;
  return cap;
}

/**
 * Разделимость иерархии шапочками. Уровень d — доля точек, для которых верны
 * разделители всех узлов глубины d (свои — внутри шапочки, чужие — снаружи);
 * out[0] — доля точек, для которых верны шапочки всех узлов сразу.
 */
export function separability(hier, data, caps, E, out) {
  const { member, n } = data;
  const V = hier.nodes.length;
  out.fill(0);
  for (let i = 0; i < n; i++) {
    const row = i * V;
    let all = true;
    for (let d = 1; d <= hier.depth; d++) {
      let level = true;
      for (const v of hier.byLevel[d - 1]) {
        level = level && (capCos(caps[v].c, E, i) > caps[v].cosMid) === (member[row + v] === 1);
      }
      out[d] += level;
      all = all && level;
    }
    out[0] += all;
  }
  for (let d = 0; d <= hier.depth; d++) out[d] /= n;
  return out;
}
