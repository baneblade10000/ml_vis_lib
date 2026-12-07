// model.js — распределения на плоскости (смеси гауссиан), автоэнкодер и VAE,
// обучение методом Adam. Чистая математика без DOM: модуль прогоняется в node
// для проверки градиентов и сходимости.

// Формы выборки в том порядке, в каком они идут в переключателе страницы.
export const SHAPE_IDS = ['blobs', 'ring', 'moons', 'spiral'];

// Пределы log σ²: за ними градиент обнуляется, чтобы σ не обращался в нуль
// и не рос бесконечно.
const LOG_VAR_MIN = -9;
const LOG_VAR_MAX = 4;

/* ---------- ГПСЧ (mulberry32) и нормальные числа ---------- */

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randn(rng) {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* ---------- Смесь гауссиан на плоскости ---------- */
// Каждая форма выборки — смесь 2D-гауссиан, поэтому её плотность известна
// точно и линии уровня можно провести по массе, а не на глаз.
//   mean — центры (2k), inv — обратные ковариации (3k: A, B, C в квадратичной
//   форме A·dx² + 2B·dx·dy + C·dy²), chol — множители Холецкого (3k),
//   amp — веса, делённые на 2π√|Σ|, cum — накопленные веса.

function makeMixture(id, means, covs, weights) {
  const k = weights.length;
  const mean = new Float64Array(means);
  const amp = new Float64Array(k);
  const inv = new Float64Array(3 * k);
  const chol = new Float64Array(3 * k);
  const cum = new Float64Array(k);
  const wsum = weights.reduce((s, w) => s + w, 0);
  let acc = 0;
  for (let j = 0; j < k; j++) {
    const a = covs[3 * j], b = covs[3 * j + 1], c = covs[3 * j + 2];
    const det = a * c - b * b;
    amp[j] = weights[j] / wsum / (2 * Math.PI * Math.sqrt(det));
    inv[3 * j] = c / det;
    inv[3 * j + 1] = -b / det;
    inv[3 * j + 2] = a / det;
    const l11 = Math.sqrt(a);
    const l21 = b / l11;
    chol[3 * j] = l11;
    chol[3 * j + 1] = l21;
    chol[3 * j + 2] = Math.sqrt(c - l21 * l21);
    acc += weights[j] / wsum;
    cum[j] = acc;
  }
  return { id, k, mean, amp, inv, chol, cum };
}

export function shapeMixture(id) {
  if (id === 'ring') {
    // 96 гауссиан вдоль окружности радиуса 2: радиальная толщина σ = 0.2.
    const M = 96, R = 2, s = 0.2;
    const means = [], covs = [], w = [];
    for (let j = 0; j < M; j++) {
      const ang = 2 * Math.PI * j / M;
      means.push(R * Math.cos(ang), R * Math.sin(ang));
      covs.push(s * s, 0, s * s);
      w.push(1);
    }
    return makeMixture(id, means, covs, w);
  }
  if (id === 'spiral') {
    // Спираль Архимеда: 2¼ витка, r от 0.4 до 2.6, шум σ = 0.13. Веса
    // пропорциональны скорости вдоль кривой — точки ложатся равномерно
    // по длине дуги.
    const M = 180, TURNS = 2.25, R0 = 0.4, R1 = 2.6, s = 0.13;
    const w0 = TURNS * 2 * Math.PI;
    const means = [], covs = [], w = [];
    for (let j = 0; j < M; j++) {
      const t = (j + 0.5) / M;
      const ang = w0 * t + Math.PI / 2;
      const r = R0 + (R1 - R0) * t;
      means.push(r * Math.cos(ang), r * Math.sin(ang));
      covs.push(s * s, 0, s * s);
      const dr = (R1 - R0);
      w.push(Math.sqrt(dr * dr + r * r * w0 * w0));
    }
    return makeMixture(id, means, covs, w);
  }
  if (id === 'moons') {
    // Две полудуги: (cos t, sin t) и (1 − cos t, 0.5 − sin t), t ∈ [0, π],
    // приведены к масштабу остальных форм; шум σ = 0.16.
    const M = 48, S = 1.7, s = 0.16;
    const means = [], covs = [], w = [];
    for (let moon = 0; moon < 2; moon++) {
      for (let j = 0; j < M; j++) {
        const t = Math.PI * (j + 0.5) / M;
        const u = moon === 0 ? Math.cos(t) : 1 - Math.cos(t);
        const v = moon === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
        means.push((u - 0.5) * S, (v - 0.25) * S);
        covs.push(s * s, 0, s * s);
        w.push(1);
      }
    }
    return makeMixture(id, means, covs, w);
  }
  // «Кластеры»: пять анизотропных гауссиан — четыре по углам, одна в центре;
  // (x, y, угол наклона, σ вдоль большой оси, σ вдоль малой).
  const centers = [
    [-1.8, -1.3, 0.3, 0.80, 0.35],
    [1.7, -1.5, -0.5, 0.70, 0.30],
    [-1.4, 1.6, 1.2, 0.75, 0.30],
    [1.5, 1.7, 2.0, 0.65, 0.28],
    [0.1, 0.0, 0.3, 0.40, 0.22],
  ];
  const means = [], covs = [], w = [];
  for (const [cx, cy, phi, s1, s2] of centers) {
    const c = Math.cos(phi), sn = Math.sin(phi);
    means.push(cx, cy);
    // Σ = R(φ)·diag(s1², s2²)·R(φ)ᵀ
    covs.push(
      c * c * s1 * s1 + sn * sn * s2 * s2,
      c * sn * (s1 * s1 - s2 * s2),
      sn * sn * s1 * s1 + c * c * s2 * s2,
    );
    w.push(1);
  }
  return makeMixture(id, means, covs, w);
}

/** n независимых точек из смеси → Float64Array длины 2n. */
export function sampleMixture(mix, n, rng) {
  const X = new Float64Array(2 * n);
  const { cum, mean, chol, k } = mix;
  for (let i = 0; i < n; i++) {
    const u = rng();
    let j = 0;
    while (j < k - 1 && u > cum[j]) j++;
    const n1 = randn(rng), n2 = randn(rng);
    X[2 * i] = mean[2 * j] + chol[3 * j] * n1;
    X[2 * i + 1] = mean[2 * j + 1] + chol[3 * j + 1] * n1 + chol[3 * j + 2] * n2;
  }
  return X;
}

/** Плотность смеси в точке. */
export function mixtureDensity(mix, x, y) {
  const { k, mean, amp, inv } = mix;
  let p = 0;
  for (let j = 0; j < k; j++) {
    const dx = x - mean[2 * j];
    const dy = y - mean[2 * j + 1];
    const q = inv[3 * j] * dx * dx + 2 * inv[3 * j + 1] * dx * dy + inv[3 * j + 2] * dy * dy;
    p += amp[j] * Math.exp(-0.5 * q);
  }
  return p;
}

/**
 * Плотность на квадратной сетке n×n, покрывающей [−r, r]². Строки идут сверху
 * вниз (строка 0 — y = +r), как у холста: индекс iy·n + ix.
 */
export function densityGrid(mix, r, n) {
  const vals = new Float64Array(n * n);
  for (let iy = 0; iy < n; iy++) {
    const y = r - 2 * r * iy / (n - 1);
    for (let ix = 0; ix < n; ix++) {
      const x = -r + 2 * r * ix / (n - 1);
      vals[iy * n + ix] = mixtureDensity(mix, x, y);
    }
  }
  return vals;
}

/**
 * Уровни плотности, внутри которых лежит заданная доля массы распределения
 * (области наибольшей плотности). Уровень ищется монте-карло: плотности
 * большой выборки сортируются, доля mass — её квантиль; так контур на сетке
 * проводится по точному уровню, а не по сумме по ячейкам.
 */
export function massLevels(mix, masses, { samples = 20000, rng } = {}) {
  const draw = rng ?? mulberry32(1);
  const X = sampleMixture(mix, samples, draw);
  const dens = new Float64Array(samples);
  for (let i = 0; i < samples; i++) dens[i] = mixtureDensity(mix, X[2 * i], X[2 * i + 1]);
  dens.sort();
  return masses.map(mass => ({ mass, level: dens[Math.min(samples - 1, Math.floor((1 - mass) * samples))] }));
}

/** n точек из стандартной нормальной dim-мерной — априора скрытого кода. */
export function samplePrior(n, rng, dim = 2) {
  const Z = new Float64Array(dim * n);
  for (let i = 0; i < dim * n; i++) Z[i] = randn(rng);
  return Z;
}

/* ---------- Многослойная сеть: tanh внутри, линейный выход ---------- */
// Слой: W — матрица in×out построчно (W[i·outDim + o]), b — смещение.
// forward держит активации слоя l в acts[l + 1], вход — в acts[0].

function initLayer(inDim, outDim, rng) {
  const W = new Float64Array(inDim * outDim);
  const std = Math.sqrt(1 / inDim); // инициализация Ксавье для tanh
  for (let i = 0; i < W.length; i++) W[i] = randn(rng) * std;
  return { inDim, outDim, W, b: new Float64Array(outDim) };
}

function createMLP(sizes, rng) {
  const layers = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    layers.push(initLayer(sizes[l], sizes[l + 1], rng));
  }
  return { layers };
}

function forward(net, acts) {
  const L = net.layers;
  let a = acts[0];
  for (let l = 0; l < L.length; l++) {
    const layer = L[l];
    const out = acts[l + 1];
    const od = layer.outDim;
    const W = layer.W;
    out.set(layer.b);
    for (let i = 0; i < layer.inDim; i++) {
      const ai = a[i];
      const row = i * od;
      for (let o = 0; o < od; o++) out[o] += W[row + o] * ai;
    }
    if (l < L.length - 1) {
      for (let o = 0; o < od; o++) out[o] = Math.tanh(out[o]);
    }
    a = out;
  }
}

// Обратный проход: dTop — производная потерь по выходу; d[l] — готовый
// буфер под производную по активации слоя l (acts[l]).
function backward(net, g, acts, d, dTop) {
  const L = net.layers;
  let dOut = dTop;
  for (let l = L.length - 1; l >= 0; l--) {
    const layer = L[l];
    const a = acts[l];
    const od = layer.outDim;
    const id = layer.inDim;
    const W = layer.W;
    const gl = g.layers[l];
    const dIn = d[l];
    for (let o = 0; o < od; o++) gl.b[o] += dOut[o];
    for (let i = 0; i < id; i++) {
      const ai = a[i];
      const row = i * od;
      let s = 0;
      for (let o = 0; o < od; o++) {
        s += W[row + o] * dOut[o];
        gl.W[row + o] += ai * dOut[o];
      }
      dIn[i] = s;
    }
    if (l > 0) {
      const act = acts[l];
      for (let i = 0; i < id; i++) dIn[i] *= 1 - act[i] * act[i];
    }
    dOut = dIn;
  }
}

function gradsOf(net) {
  return {
    layers: net.layers.map(L => ({
      W: new Float64Array(L.W.length),
      b: new Float64Array(L.b.length),
    })),
  };
}

function adamOf(net) {
  return {
    layers: net.layers.map(L => ({
      mW: new Float64Array(L.W.length),
      vW: new Float64Array(L.W.length),
      mb: new Float64Array(L.b.length),
      vb: new Float64Array(L.b.length),
    })),
  };
}

function zeroGrads(g) {
  for (const gl of g.layers) {
    gl.W.fill(0);
    gl.b.fill(0);
  }
}

function adamLayer(layer, gl, opt, lr, batch, c1, c2) {
  const B1 = 0.9, B2 = 0.999, EPS = 1e-8;
  const upd = (p, g, m, v) => {
    for (let i = 0; i < p.length; i++) {
      const gi = g[i] / batch;
      m[i] = B1 * m[i] + (1 - B1) * gi;
      v[i] = B2 * v[i] + (1 - B2) * gi * gi;
      p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + EPS);
    }
  };
  upd(layer.W, gl.W, opt.mW, opt.vW);
  upd(layer.b, gl.b, opt.mb, opt.vb);
}

function adamStep(m, batch, lr) {
  const adam = m.adam;
  adam.t++;
  const c1 = 1 - 0.9 ** adam.t;
  const c2 = 1 - 0.999 ** adam.t;
  for (let l = 0; l < m.enc.layers.length; l++) {
    adamLayer(m.enc.layers[l], m.gEnc.layers[l], adam.enc.layers[l], lr, batch, c1, c2);
    adamLayer(m.dec.layers[l], m.gDec.layers[l], adam.dec.layers[l], lr, batch, c1, c2);
  }
}

/**
 * Модель: кодировщик 2 → H ×depth → (latent | 2·latent), декодер
 * latent → H ×depth → 2, где latent — размерность кода (1, 2 или 3), depth —
 * число скрытых слоёв по hidden нейронов в каждом. У VAE кодировщик выдаёт μ
 * и log σ² по каждому измерению кода; у AE — сам код z.
 */
export function createModel({ kind, hidden, seed = 1, latent = 2, depth = 2 }) {
  const rng = mulberry32(seed);
  const encOut = kind === 'vae' ? 2 * latent : latent;
  const hiddenSizes = new Array(depth).fill(hidden);
  const enc = createMLP([2, ...hiddenSizes, encOut], rng);
  const dec = createMLP([latent, ...hiddenSizes, 2], rng);
  // Активации слоёв: вход слоя l в acts[l], выход сети — в acts[L].
  const actsOf = net => net.layers.map(L => new Float64Array(L.inDim)).concat([new Float64Array(net.layers.at(-1).outDim)]);
  // Производные по активациям тех же слоёв; d[l] — производная по acts[l + 1].
  const gradsOfActs = net => net.layers.map(L => new Float64Array(L.inDim));
  return {
    kind,
    hidden,
    latent,
    depth,
    seed,
    step: 0,
    rng,
    enc,
    dec,
    gEnc: gradsOf(enc),
    gDec: gradsOf(dec),
    adam: { t: 0, enc: adamOf(enc), dec: adamOf(dec) },
    buf: {
      encActs: actsOf(enc),
      decActs: actsOf(dec),
      dEnc: gradsOfActs(enc),
      dDec: gradsOfActs(dec),
      dTop: new Float64Array(encOut),
      dxh: new Float64Array(2),
      // Шум репараметризации, срезанные σ по измерениям кода и флаг выхода
      // log σ² за пределы (бит 2j — у μ, бит 2j + 1 — у log σ²).
      eps: new Float64Array(latent),
      s: new Float64Array(latent),
      clamped: 0,
      w: 1, // вес восстановления 1/σₓ² текущего шага
      stats: { recon: 0, kl: 0 },
    },
  };
}

// Прямой проход одной точки. eps — шум репараметризации (у VAE), w — вес
// восстановления 1/σₓ². Возвращает потерю точки:
// ½‖x − x̂‖²/σₓ² + β·KL(q(z|x) ‖ N(0, I)).
function sampleForward(m, x0, x1, eps, w, beta) {
  const ea = m.buf.encActs;
  ea[0][0] = x0;
  ea[0][1] = x1;
  forward(m.enc, ea);
  const out = ea[ea.length - 1];
  const da = m.buf.decActs;
  const buf = m.buf;
  const d = m.latent;
  let kl = 0;
  if (m.kind === 'vae') {
    buf.clamped = 0;
    for (let j = 0; j < d; j++) {
      const mu = out[j];
      const lv = Math.min(LOG_VAR_MAX, Math.max(LOG_VAR_MIN, out[d + j]));
      const s = Math.exp(0.5 * lv);
      buf.eps[j] = eps[j];
      buf.s[j] = s;
      if (lv !== out[d + j]) buf.clamped |= 1 << (2 * j);
      da[0][j] = mu + s * eps[j];
      kl += 0.5 * (mu * mu + s * s - 1 - lv);
    }
  } else {
    for (let j = 0; j < d; j++) da[0][j] = out[j];
  }
  forward(m.dec, da);
  const xh = da[da.length - 1];
  const r0 = xh[0] - x0;
  const r1 = xh[1] - x1;
  const recon = 0.5 * (r0 * r0 + r1 * r1);
  m.buf.w = w;
  m.buf.stats.recon = recon;
  m.buf.stats.kl = kl;
  return w * recon + beta * kl;
}

// Обратный проход той же точки: градиенты копятся в m.gEnc, m.gDec.
function sampleBackward(m, beta) {
  const { buf } = m;
  const da = buf.decActs;
  const ea = buf.encActs;
  const out = ea[ea.length - 1];
  const xh = da[da.length - 1];
  buf.dxh[0] = buf.w * (xh[0] - ea[0][0]);
  buf.dxh[1] = buf.w * (xh[1] - ea[0][1]);
  backward(m.dec, m.gDec, da, buf.dDec, buf.dxh);
  const dz = buf.dDec[0];
  const d = m.latent;
  const dTop = buf.dTop;
  for (let j = 0; j < d; j++) {
    if (m.kind === 'vae') {
      // Репараметризация z = μ + σ⊙ε: dμ = dz, d log σ² = dz·ε·σ/2; плюс KL.
      const s = buf.s[j];
      dTop[j] = dz[j] + beta * out[j];
      dTop[d + j] = buf.clamped >> (2 * j) & 1 ? 0 : dz[j] * buf.eps[j] * 0.5 * s + beta * 0.5 * (s * s - 1);
    } else {
      dTop[j] = dz[j];
    }
  }
  backward(m.enc, m.gEnc, ea, buf.dEnc, buf.dTop);
}

/** Средняя потеря по набору точек с заданным шумом репараметризации. */
export function batchLoss(m, X, idx, eps, w, beta) {
  let L = 0;
  for (let s = 0; s < idx.length; s++) {
    const i = idx[s];
    L += sampleForward(m, X[2 * i], X[2 * i + 1], eps.subarray(m.latent * s), w, beta);
  }
  return L / idx.length;
}

/**
 * Прямые и обратные проходы по набору точек: градиенты копятся в m.gEnc,
 * m.gDec (суммой по точкам, без деления на размер). Возвращает средние по
 * точкам ½‖x − x̂‖² и KL.
 */
export function accumulateBatch(m, X, idx, eps, w, beta) {
  zeroGrads(m.gEnc);
  zeroGrads(m.gDec);
  let recon = 0, kl = 0;
  for (let s = 0; s < idx.length; s++) {
    const i = idx[s];
    sampleForward(m, X[2 * i], X[2 * i + 1], eps.subarray(m.latent * s), w, beta);
    sampleBackward(m, beta);
    recon += m.buf.stats.recon;
    kl += m.buf.stats.kl;
  }
  return { recon: recon / idx.length, kl: kl / idx.length };
}

/** Один шаг Adam по набору точек. */
export function trainBatch(m, X, idx, eps, w, beta, lr) {
  const out = accumulateBatch(m, X, idx, eps, w, beta);
  adamStep(m, idx.length, lr);
  m.step++;
  return out;
}

/** Шаг по случайному мини-батчу: batch точек, каждая с возвращением. */
export function trainStep(m, X, n, { lr, w = 1, beta = 1, batch = 128 }) {
  const idx = new Uint32Array(batch);
  const eps = new Float64Array(m.latent * batch);
  for (let s = 0; s < batch; s++) {
    idx[s] = Math.min(n - 1, Math.floor(m.rng() * n));
    for (let j = 0; j < m.latent; j++) eps[m.latent * s + j] = randn(m.rng);
  }
  return trainBatch(m, X, idx, eps, w, beta, lr);
}

/** Коды всех точек: μ = E(x) и σ (у AE σ = 0); строка i — latent значений. */
export function encode(m, X, n, out = {}) {
  const d = m.latent;
  const mu = out.mu ?? new Float64Array(d * n);
  const sigma = out.sigma ?? new Float64Array(d * n);
  const ea = m.buf.encActs;
  for (let i = 0; i < n; i++) {
    ea[0][0] = X[2 * i];
    ea[0][1] = X[2 * i + 1];
    forward(m.enc, ea);
    for (let j = 0; j < d; j++) {
      const v = ea[ea.length - 1][j];
      mu[d * i + j] = v;
      sigma[d * i + j] = m.kind === 'vae' ? Math.exp(0.5 * Math.min(LOG_VAR_MAX, Math.max(LOG_VAR_MIN, ea[ea.length - 1][d + j]))) : 0;
    }
  }
  return { mu, sigma };
}

/** Образы точек скрытого пространства: x̂ = D(z); строка i — latent значений. */
export function decode(m, Z, n, out = new Float64Array(2 * n)) {
  const da = m.buf.decActs;
  const d = m.latent;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) da[0][j] = Z[d * i + j];
    forward(m.dec, da);
    out[2 * i] = da[da.length - 1][0];
    out[2 * i + 1] = da[da.length - 1][1];
  }
  return out;
}

/** KL(q(z|x) ‖ N(0, I)) для точки i с кодом μ и σ (строки по m.latent). */
export function pointKL(m, mu, sigma, i) {
  const d = m.latent;
  let kl = 0;
  for (let j = 0; j < d; j++) {
    const s = sigma[d * i + j];
    if (s === 0) continue;
    kl += 0.5 * (mu[d * i + j] ** 2 + s * s - 1 - 2 * Math.log(s));
  }
  return kl;
}

/**
 * Метрики на всём наборе без шума: mse = среднее ‖x − D(E(x))‖²,
 * kl — среднее по точкам, loss = ½·mse/σₓ² + β·kl, sigma — среднее σ по осям.
 */
export function evaluate(m, X, n, { w = 1, beta = 1 } = {}) {
  const { mu, sigma } = encode(m, X, n);
  const xh = decode(m, mu, n);
  let mse = 0, kl = 0, sigmaSum = 0;
  for (let i = 0; i < n; i++) {
    const d0 = xh[2 * i] - X[2 * i];
    const d1 = xh[2 * i + 1] - X[2 * i + 1];
    mse += d0 * d0 + d1 * d1;
    kl += pointKL(m, mu, sigma, i);
    for (let j = 0; j < m.latent; j++) sigmaSum += sigma[m.latent * i + j];
  }
  mse /= n;
  kl /= n;
  return { mse, kl, loss: w * 0.5 * mse + beta * kl, sigma: sigmaSum / (m.latent * n) };
}
