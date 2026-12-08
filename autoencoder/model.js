// model.js — распределения на плоскости (смеси гауссиан) и обвязка сети:
// автоэнкодер и VAE с обучением методом Adam считаются в WASM (крейт
// crates/autoencoder, сборка — pnpm wasm:build:autoencoder). Второй реализации
// сети на JS нет: градиенты и сходимость проверяются тестами крейта.

// Формы выборки в том порядке, в каком они идут в переключателе страницы.
export const SHAPE_IDS = ['blobs', 'ring', 'moons', 'spiral'];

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
    // Спираль Архимеда: 1½ витка, r от 0.4 до 2.6, шум σ = 0.13. Веса
    // пропорциональны скорости вдоль кривой — точки ложатся равномерно
    // по длине дуги.
    const M = 120, TURNS = 1.5, R0 = 0.4, R1 = 2.6, s = 0.13;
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

/** n точек из стандартной нормальной dim-мерной — распределения скрытого кода. */
export function samplePrior(n, rng, dim = 2) {
  const Z = new Float64Array(dim * n);
  for (let i = 0; i < dim * n; i++) Z[i] = randn(rng);
  return Z;
}

/* ---------- Сеть в WASM ---------- */

let engine = null;
let loading = null;

/** Подключает WASM-модуль (один раз); промис отвергается, если он не собран. */
export async function loadEngine() {
  loading ??= import('./wasm/autoencoder.js').then(mod => mod.default().then(() => mod));
  engine ??= await loading;
  return engine;
}

/**
 * Модель: кодировщик 2 → H×depth → (latent | 2·latent), декодер
 * latent → H×depth → 2, где latent — размерность кода (1, 2 или 3), depth —
 * число скрытых слоёв по hidden нейронов в каждом. У VAE кодировщик выдаёт μ
 * и log σ² по каждому измерению кода; у AE — сам код z.
 * Требует завершённого loadEngine().
 */
export function createModel({ kind, hidden, seed = 1, latent = 2, depth = 2 }) {
  const raw = new engine.Autoencoder(kind === 'vae', hidden, depth, latent, seed);
  return { kind, hidden, latent, depth, seed, raw, get step() { return raw.step; } };
}

/** Шаг по случайному мини-батчу: batch точек, каждая с возвращением. */
export function trainStep(m, X, n, { lr, w = 1, beta = 1, batch = 128 }) {
  const out = m.raw.train_step(X.subarray(0, 2 * n), lr, w, beta, batch);
  return { recon: out[0], kl: out[1] };
}

/** Коды всех точек: μ = E(x) и σ (у AE σ = 0); строка i — latent значений. */
export function encode(m, X, n, out = {}) {
  const d = m.latent;
  const mu = out.mu ?? new Float64Array(d * n);
  const sigma = out.sigma ?? new Float64Array(d * n);
  const code = m.raw.encode(X.subarray(0, 2 * n));
  mu.set(code.subarray(0, d * n));
  sigma.set(code.subarray(d * n));
  return { mu, sigma };
}

/** Образы точек скрытого пространства: x̂ = D(z); строка i — 2 значения. */
export function decode(m, Z, n, out = new Float64Array(2 * n)) {
  // Z — Float64Array с запасом (d·n ≥ 2n) или короткий массив одного зонда.
  const src = m.raw.decode(Z.subarray ? Z.subarray(0, m.latent * n) : Z);
  for (let i = 0; i < 2 * n; i++) out[i] = src[i];
  return out;
}

/** KL(q(z|x) ‖ N(0, I)) для точки i с кодом μ и σ (строки по m.latent). */
export function pointKL(m, mu, sigma, i) {
  return engine.point_kl(mu, sigma, i, m.latent);
}

/**
 * Метрики на всём наборе без шума: mse = среднее ‖x − D(E(x))‖²,
 * kl — среднее по точкам, loss = ½·mse/σₓ² + β·kl, sigma — среднее σ по осям.
 */
export function evaluate(m, X, n, { w = 1, beta = 1 } = {}) {
  const [mse, kl, loss, sigma] = m.raw.evaluate(X.subarray(0, 2 * n), w, beta);
  return { mse, kl, loss, sigma };
}
