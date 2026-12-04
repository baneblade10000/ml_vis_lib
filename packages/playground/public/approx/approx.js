// Математика страницы: целевые кривые, смещённые функции активации и сеть
// 1–N–1, которая собирает из них приближение. Три способа её построить: точные
// веса при заданных сдвигах (МНК), жадное добавление нейрона туда, где ошибка
// больше всего, и обучение сдвигов вместе с весами (Adam).
// Числа и только числа: DOM и canvas не трогает.

// ---- Функции активации ----
// Аргумент активации u = k·(x − c): k — крутизна, c — сдвиг. Остальные поля —
// как активация работает «столбиком» на главном графике (см. barChart):
//   left — значение далеко слева от сдвига: с таких хвостов начинается конструкция;
//   cell — форма клетки по x: 'step' — от сдвига до сдвига следующего нейрона
//          (сигмоида, tanh: столбик — перепад ступеньки), 'ramp' — клин ReLU от
//          излома до излома следующего, 'center' — колокол от середины до
//          середины между соседями.

export const ACTIVATIONS = {
  sigmoid: {
    value(u) {
      return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, u))));
    },
    deriv(u) {
      const s = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, u))));
      return s * (1 - s);
    },
    left: 0,
    cell: 'step',
  },
  tanh: {
    value(u) { return Math.tanh(u); },
    deriv(u) { const t = Math.tanh(u); return 1 - t * t; },
    left: -1,
    cell: 'step',
  },
  relu: {
    value(u) { return u > 0 ? u : 0; },
    deriv(u) { return u > 0 ? 1 : 0; },
    left: 0,
    cell: 'ramp',
  },
  gauss: {
    value(u) { return Math.exp(-0.5 * u * u); },
    deriv(u) { return -u * Math.exp(-0.5 * u * u); },
    left: 0,
    cell: 'center',
  },
  heaviside: {
    // Идеальная ступенька: сеть из таких нейронов — кусочно-постоянная «лесенка»,
    // та же, из которой складывается интеграл Римана. Производная равна нулю
    // всюду, кроме точки скачка, поэтому градиент по сдвигам нулевой: их двигают
    // жадный шаг и перетаскивание, «Обучить» правит только веса и смещение.
    value(u) { return u < 0 ? 0 : 1; },
    deriv() { return 0; },
    left: 0,
    cell: 'step',
  },
};

// ---- Целевые кривые ----
// Хевисайд: кусочно-постоянные столбики разной высоты — сумма сдвинутых функций
// Хевисайда H(x − c) с разными амплитудами. Именно так выглядит интеграл Римана,
// и сеть из сигмоид собирает её буквально: по одному нейрону на каждый перепад,
// с весом = высоте перепада.
const HEAVISIDE_BARS = [-0.6, 0.4, 1.0, 0.2, -0.5, 0.8];

export const TARGETS = [
  { id: 'sin', name: 'Синус', domain: [-Math.PI, Math.PI], f: x => Math.sin(x) },
  { id: 'abs', name: 'Модуль', domain: [-3, 3], f: x => Math.abs(x) - 1.2 },
  { id: 'step', name: 'Ступенька', domain: [-3, 3], f: x => (x < 0 ? -1 : 1) },
  {
    id: 'heaviside',
    name: 'Хевисайд',
    domain: [-3, 3],
    f: x => HEAVISIDE_BARS[Math.min(HEAVISIDE_BARS.length - 1, Math.max(0, Math.floor(x + 3)))],
  },
  { id: 'bump', name: 'Колокол', domain: [-3, 3], f: x => 1.4 * Math.exp(-2 * x * x) - 0.4 },
  { id: 'zigzag', name: 'Зигзаг', domain: [-3, 3], f: x => 2 * Math.abs(2 * (((x / 2 + 0.5) % 1 + 1) % 1) - 1) - 1 },
  { id: 'parabola', name: 'Парабола', domain: [-3, 3], f: x => 0.15 * x * x - 0.8 },
];

// ---- Выборка ----
// Детерминированный ГПСЧ: пока выборка не перевыбрана, страница открывается с теми же точками.
export function createRng(seed = 1) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

/** Равномерная сетка точек, через которые сеть видит кривую; шум — гауссов. */
export function makeSamples(target, count, noise, rng) {
  const [xa, xb] = target.domain;
  const xs = new Float64Array(count), ys = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const x = xa + (xb - xa) * (count === 1 ? 0.5 : i / (count - 1));
    xs[i] = x;
    ys[i] = target.f(x) + (noise > 0 ? randn(rng) * noise : 0);
  }
  return { xs, ys };
}

// ---- Модель: ŷ(x) = b + Σ v_i·φ(k·(x − c_i)) ----
// Один вход, N скрытых нейронов с активацией φ и линейный выход. У каждого
// нейрона два параметра: сдвиг c и вес v; b — смещение выходного нейрона.

export const MAX_NEURONS = 20;

// Предел веса при подборе по МНК. Пока веса укладываются в него, решение
// точное. Если нейроны почти совпали и веса уходят в противофазные сотни,
// включается штраф на веса (solveWeights), и столбики остаются в пределах графика.
const WEIGHT_CAP = 8;

export function createModel(neurons = [], bias = 0) {
  return { neurons, bias };
}

/** Индексы нейронов слева направо по сдвигу. */
export function sortByShift(neurons) {
  return neurons.map((_, i) => i).sort((a, b) => neurons[a].c - neurons[b].c || a - b);
}

/** Значения активаций всех нейронов в точках xs: basis[i][p] = φ(k·(xs[p] − c_i)). */
export function basisMatrix(neurons, xs, activation, steepness) {
  const { value } = ACTIVATIONS[activation];
  return neurons.map(neuron => {
    const column = new Float64Array(xs.length);
    for (let p = 0; p < xs.length; p++) column[p] = value(steepness * (xs[p] - neuron.c));
    return column;
  });
}

/** Выход сети в точках xs; basis — из basisMatrix для тех же нейронов и точек. */
export function predict(model, basis, count) {
  const out = new Float64Array(count).fill(model.bias);
  model.neurons.forEach((neuron, i) => {
    const column = basis[i];
    for (let p = 0; p < count; p++) out[p] += neuron.v * column[p];
  });
  return out;
}

export function rmseBetween(ys, predicted) {
  let sq = 0;
  for (let p = 0; p < ys.length; p++) sq += (predicted[p] - ys[p]) ** 2;
  return Math.sqrt(sq / Math.max(1, ys.length));
}

/** RMSE сети на выборке. */
export function modelRmse(model, xs, ys, activation, steepness) {
  return rmseBetween(ys, predict(model, basisMatrix(model.neurons, xs, activation, steepness), xs.length));
}

// Решение A·x = b исключением Гаусса с выбором ведущего элемента по столбцу.
function solveLinear(a, b) {
  const n = b.length;
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }
    [a[col], a[pivot]] = [a[pivot], a[col]];
    [b[col], b[pivot]] = [b[pivot], b[col]];
    const lead = a[col][col] || 1e-12;
    for (let row = col + 1; row < n; row++) {
      const factor = a[row][col] / lead;
      if (factor === 0) continue;
      for (let c = col; c < n; c++) a[row][c] -= factor * a[col][c];
      b[row] -= factor * b[col];
    }
  }
  const x = new Float64Array(n);
  for (let row = n - 1; row >= 0; row--) {
    let sum = b[row];
    for (let c = row + 1; c < n; c++) sum -= a[row][c] * x[c];
    x[row] = sum / (a[row][row] || 1e-12);
  }
  return x;
}

/**
 * Веса и смещение при заданных сдвигах — минимум квадратичной ошибки: модель
 * линейна по ним, так что это система (N + 1) × (N + 1) — нормальные уравнения.
 * Пишет результат в модель и возвращает её.
 */
export function solveWeights(model, xs, ys, activation, steepness) {
  const n = model.neurons.length, m = xs.length;
  const basis = basisMatrix(model.neurons, xs, activation, steepness);
  // AᵀA и Aᵀy; последний столбец A — константа (смещение).
  const ata = Array.from({ length: n + 1 }, () => new Float64Array(n + 1));
  const aty = new Float64Array(n + 1);
  for (let p = 0; p < m; p++) {
    for (let i = 0; i < n; i++) {
      const bi = basis[i][p];
      for (let j = 0; j < n; j++) ata[i][j] += bi * basis[j][p];
      ata[i][n] += bi;
      ata[n][i] += bi;
      aty[i] += bi * ys[p];
    }
    ata[n][n] += 1;
    aty[n] += ys[p];
  }

  // Штраф на веса (доля диагонали) растёт по десяткам, пока самый большой вес
  // не уложится в WEIGHT_CAP; обычно хватает первой попытки — штраф лишь численный.
  let w;
  for (let ridge = 1e-9; ; ridge *= 10) {
    w = solveLinear(
      ata.map((row, i) => row.map((value, j) => (i === j ? value * (1 + ridge) + 1e-12 : value))),
      aty.slice(),
    );
    let largest = 0;
    for (let i = 0; i < n; i++) largest = Math.max(largest, Math.abs(w[i]));
    if (largest <= WEIGHT_CAP || ridge >= 1) break;
  }
  model.neurons.forEach((neuron, i) => { neuron.v = w[i]; });
  model.bias = w[n];
  return model;
}

/**
 * Жадный шаг конструктивной аппроксимации: перебирает сдвиги по сетке и
 * оставляет тот, с которым новый нейрон сильнее всего уменьшает квадратичную
 * ошибку (его вес и поправка смещения при этом оптимальны — МНК 2 × 2).
 * Возвращает нейрон с нулевым весом: веса всех нейронов пересчитывает solveWeights.
 */
export function bestShift(model, xs, ys, activation, steepness, domain, candidates = 48) {
  const { value } = ACTIVATIONS[activation];
  const m = xs.length, [xa, xb] = domain;
  const yh = predict(model, basisMatrix(model.neurons, xs, activation, steepness), m);
  let sumR = 0;
  for (let p = 0; p < m; p++) sumR += ys[p] - yh[p];

  let best = null;
  for (let j = 0; j < candidates; j++) {
    const c = xa + (xb - xa) * (j + 0.5) / candidates;
    let gg = 0, g1 = 0, gr = 0;
    for (let p = 0; p < m; p++) {
      const g = value(steepness * (xs[p] - c));
      gg += g * g;
      g1 += g;
      gr += g * (ys[p] - yh[p]);
    }
    // Оптимальные вес нового нейрона и поправка смещения — МНК 2 × 2; gain —
    // на сколько падает сумма квадратов ошибки.
    const a11 = gg * (1 + 1e-9) + 1e-12, a12 = g1, a22 = m * (1 + 1e-9) + 1e-12;
    const det = a11 * a22 - a12 * a12;
    if (det <= 1e-12) continue;
    const v = (gr * a22 - sumR * a12) / det;
    const db = (sumR * a11 - gr * a12) / det;
    const gain = v * gr + db * sumR;
    if (!best || gain > best.gain) best = { c, gain };
  }
  return { c: best ? best.c : (xa + xb) / 2, v: 0 };
}

/**
 * Один жадный шаг: добавляет нейрон в лучшую позицию и пересчитывает все веса.
 * Возвращает RMSE после шага. Ограничение на веса может сделать ошибку чуть
 * больше прежней — тогда шаг откатывается, и новый нейрон остаётся с нулевым
 * весом: конструкция никогда не становится хуже.
 */
export function addBestNeuron(model, xs, ys, activation, steepness, domain) {
  const before = modelRmse(model, xs, ys, activation, steepness);
  const previous = model.neurons.map(neuron => neuron.v), previousBias = model.bias;
  model.neurons.push(bestShift(model, xs, ys, activation, steepness, domain));
  solveWeights(model, xs, ys, activation, steepness);
  let error = modelRmse(model, xs, ys, activation, steepness);
  if (error > before) {
    model.neurons.forEach((neuron, i) => { neuron.v = previous[i] ?? 0; });
    model.bias = previousBias;
    error = before;
  }
  return error;
}

/**
 * Жадная конструкция из count нейронов с нуля: нейрон за нейроном, каждый —
 * туда, где ошибка больше всего, веса после каждого шага точные (МНК).
 * onStep(n, error) вызывается после каждого шага, начиная с n = 0 (одно смещение).
 */
export function greedyModel(count, xs, ys, activation, steepness, domain, onStep = null) {
  const model = createModel();
  solveWeights(model, xs, ys, activation, steepness);
  if (onStep) onStep(0, modelRmse(model, xs, ys, activation, steepness));
  for (let n = 1; n <= count; n++) {
    const error = addBestNeuron(model, xs, ys, activation, steepness, domain);
    if (onStep) onStep(n, error);
  }
  return model;
}

// ---- Обучение: Adam по сдвигам, весам и смещению ----
export function createAdam(model) {
  const size = 2 * model.neurons.length + 1;
  return { t: 0, m: new Float64Array(size), v: new Float64Array(size) };
}

// Доля эпох запуска на разгон learning rate.
const WARMUP = 0.05;

/**
 * Learning rate эпохи epoch из запуска в epochs эпох: короткий разгон от 2% lr,
 * затем косинусный спад до 1%.
 * Разгон нужен, чтобы моменты Adam успели наполниться, пока шаги ещё малы:
 * иначе первые шаги величиной с lr выбивают модель из оптимума, и повторное
 * обучение ухудшает сошедшееся приближение. А с постоянным lr Adam не сходится,
 * а ходит вокруг оптимума с шагом порядка lr.
 */
export function runLr(lr, epoch, epochs) {
  const warm = epochs * WARMUP;
  if (epoch < warm) return lr * (0.02 + 0.98 * (epoch / warm));
  return lr * (0.01 + 0.99 * 0.5 * (1 + Math.cos((Math.PI * (epoch - warm)) / (epochs - warm))));
}

/**
 * Градиент средней квадратичной ошибки по параметрам модели; порядок тот же,
 * что у Adam: [c_0 … c_{N−1}, v_0 … v_{N−1}, b].
 */
export function lossGradients(model, xs, ys, activation, steepness) {
  const n = model.neurons.length, m = Math.max(1, xs.length);
  const { value, deriv } = ACTIVATIONS[activation];
  const grad = new Float64Array(2 * n + 1);
  const phi = new Float64Array(n), drv = new Float64Array(n);
  for (let p = 0; p < xs.length; p++) {
    const x = xs[p];
    let yh = model.bias;
    for (let i = 0; i < n; i++) {
      const u = steepness * (x - model.neurons[i].c);
      phi[i] = value(u);
      drv[i] = deriv(u);
      yh += model.neurons[i].v * phi[i];
    }
    const d = 2 * (yh - ys[p]) / m;
    for (let i = 0; i < n; i++) {
      // ∂ŷ/∂c_i = −k·v_i·φ'(u_i), ∂ŷ/∂v_i = φ_i
      grad[i] -= d * steepness * model.neurons[i].v * drv[i];
      grad[n + i] += d * phi[i];
    }
    grad[2 * n] += d;
  }
  return grad;
}

/** Средняя квадратичная ошибка на выборке. */
export function modelMse(model, xs, ys, activation, steepness) {
  const yh = predict(model, basisMatrix(model.neurons, xs, activation, steepness), xs.length);
  let sq = 0;
  for (let p = 0; p < ys.length; p++) sq += (yh[p] - ys[p]) ** 2;
  return sq / Math.max(1, ys.length);
}

/**
 * Один шаг Adam по всем параметрам; возвращает RMSE до шага.
 * Сдвиг не выпускает нейрон далеко за пределы области определения.
 */
export function trainStep(model, xs, ys, activation, steepness, opt, lr = 0.05, domain) {
  const n = model.neurons.length;
  if (opt.m.length !== 2 * n + 1) Object.assign(opt, createAdam(model));
  const grad = lossGradients(model, xs, ys, activation, steepness);
  const rmseBefore = Math.sqrt(modelMse(model, xs, ys, activation, steepness));

  opt.t++;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const c1 = 1 - Math.pow(b1, opt.t), c2 = 1 - Math.pow(b2, opt.t);
  const step = (theta, g, k) => {
    opt.m[k] = b1 * opt.m[k] + (1 - b1) * g;
    opt.v[k] = b2 * opt.v[k] + (1 - b2) * g * g;
    return theta - lr * (opt.m[k] / c1) / (Math.sqrt(opt.v[k] / c2) + eps);
  };
  const [xa, xb] = domain, slack = 0.05 * (xb - xa);
  for (let i = 0; i < n; i++) {
    const neuron = model.neurons[i];
    neuron.c = Math.min(xb + slack, Math.max(xa - slack, step(neuron.c, grad[i], i)));
    neuron.v = step(neuron.v, grad[n + i], n + i);
  }
  model.bias = step(model.bias, grad[2 * n], 2 * n);
  return rmseBefore;
}

/**
 * Уровень конструкции после нейронов 0…rank − 1 списка в точке x. Конструкция
 * начинается на уровне bias плюс «левые хвосты» нейронов списка (tanh слева от
 * сдвига равна −1) и растёт на v·(φ(x) − φ_left) каждого нейрона: на ступень —
 * для сигмоиды, tanh и ReLU, на колокол — для гауссовой активации.
 * Последний уровень (rank = нейронов в списке) — выход сети.
 * Верх столбика нейрона — уровень после него; чтобы пересчитать вес по высоте
 * кружка, список берут без этого нейрона: база не должна зависеть от его веса.
 */
export function levelAt(neurons, rank, x, bias, activation, steepness) {
  const { value, left } = ACTIVATIONS[activation];
  let level = bias;
  for (let j = 0; j < neurons.length; j++) level += neurons[j].v * left;
  for (let j = 0; j < rank; j++) {
    level += neurons[j].v * (value(steepness * (x - neurons[j].c)) - left);
  }
  return level;
}

/**
 * «Столбики» главного графика — идеальная, ступенчатая версия вкладов: то, во
 * что превращается вклад нейрона при большой крутизне, когда его сигмоида
 * становится ступенькой. Возвращает по одному столбику на нейрон списка
 * (в порядке списка): { from, to, base, top, span }.
 *   from, to — клетка столбика по x; у ступени (сигмоида, tanh) это от сдвига
 *              до сдвига следующего нейрона, у клина ReLU — так же, у колокола —
 *              от середины до середины между соседями. Клетки примыкают друг
 *              к другу, так что столбики стоят встык, как на барчарте.
 *   base     — уровень, на котором стоит столбик: смещение, «левые хвосты» всех
 *              нейронов и полные вклады нейронов левее;
 *   span     — прибавка высоты на единицу веса: перепад ступеньки (сигмоида 1,
 *              tanh 2), высота клина ReLU на правом краю клетки, вершина колокола 1;
 *   top      — base + v·span: верх столбика, на нём стоит кружок хвата.
 */
export function barChart(neurons, bias, activation, steepness, domain) {
  const { left, cell } = ACTIVATIONS[activation];
  let base = bias + neurons.reduce((sum, neuron) => sum + neuron.v * left, 0);
  return neurons.map((neuron, r) => {
    const next = r + 1 < neurons.length ? neurons[r + 1].c : null;
    const [from, to, span] = cell === 'center'
      ? [r > 0 ? (neurons[r - 1].c + neuron.c) / 2 : domain[0],
         next === null ? domain[1] : (next + neuron.c) / 2, 1]
      : cell === 'ramp'
        ? [neuron.c, next === null ? domain[1] : Math.max(neuron.c, next), steepness * (Math.max(neuron.c, next ?? domain[1]) - neuron.c)]
        : [neuron.c, next === null ? domain[1] : Math.max(neuron.c, next), 1 - left];
    const top = base + neuron.v * span;
    const bar = { from, to, base, top, span };
    base = top;
    return bar;
  });
}

/**
 * Точка хвата столбика: середина его клетки по x, верх — гладкий уровень
 * конструкции после этого нейрона (levelAt), phi — активация в этой точке.
 * Кружок на графике и формула перетаскивания берут одну и ту же точку:
 * вес = (высота курсора − уровень без нейрона) / phi.
 */
export function knobPoint(neurons, rank, bias, activation, steepness, domain) {
  const { cell, value } = ACTIVATIONS[activation];
  const neuron = neurons[rank];
  const next = rank + 1 < neurons.length ? neurons[rank + 1].c : null;
  const prev = rank > 0 ? neurons[rank - 1].c : null;
  let from, to;
  if (cell === 'center') {
    from = prev === null ? domain[0] : (prev + neuron.c) / 2;
    to = next === null ? domain[1] : (next + neuron.c) / 2;
  } else {
    from = neuron.c;
    to = next === null ? domain[1] : Math.max(neuron.c, next);
  }
  const x = (from + to) / 2;
  return {
    x,
    y: levelAt(neurons, rank + 1, x, bias, activation, steepness),
    phi: value(steepness * (x - neuron.c)),
  };
}
