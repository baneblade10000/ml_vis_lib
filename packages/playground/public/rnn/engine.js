// ============================================================
// engine.js — рекуррентные сети: RNN, LSTM, GRU и обучение через время
// ============================================================
// Чистая математика без DOM: прямой проход, обратное распространение через
// время (BPTT) с усечением, отсечение градиента, Adam, диагностика памяти.
// Параметры хранятся в одном плоском Float64Array, чтобы оптимизатор,
// экспорт модели и шарды не расходились в порядке весов.

export const TASKS = {
  delay: { vocab: ["А", "Б", "В", "Г"], out: 4 },
  parity: { vocab: ["0", "1"], out: 2 },
  first: { vocab: ["А", "Б", "В", "Г"], out: 4 },
  counter: { vocab: ["0", "1"], out: 4 },
  language: { vocab: [], out: 0 },
};

// Небольшой рукописный корпус: предложения о последовательностях и памяти.
// Каждый символ — отдельный токен; важна повторяемость конструкций.
const CORPUS = [
  "Сеть помнит предыдущий символ и предсказывает следующий.",
  "Градиент течёт назад через время и постепенно затухает.",
  "Ворота забывания сохраняют состояние ячейки на долгих шагах.",
  "Короткая память теряет начало последовательности.",
  "Рекуррентная сеть разворачивается в цепочку одинаковых блоков.",
  "Обратное распространение через время считает производные по весам.",
  "Отсечение градиента защищает обучение от взрыва производных.",
  "Долгая зависимость требует почти единичного коэффициента забывания.",
  "Скрытое состояние сжимает всю историю в один вектор чисел.",
  "Ячейка памяти хранит сигнал отдельно от видимого состояния.",
  "Модель читает строку по символам и удерживает смысл фразы.",
  "Если ворота закрыты, важный признак доходит до конца строки.",
  "Сравнение трёх ячеек показывает цену долгой памяти.",
  "Трансформер заменяет рекурсию механизмом внимания к позициям.",
  "Последовательность можно проверять на чётность без внешнего счётчика.",
];

export const DEFAULT_CONFIG = {
  cell: "lstm", // rnn | lstm | gru
  task: "delay", // delay | parity | first | counter | language
  hidden: 12,
  seqLen: 12,
  lag: 6,
  bptt: 12,
  lr: 0.01,
  clip: 1.0,
  optimizer: "adam", // adam | sgd
  activation: "tanh", // tanh | relu
  forgetBias: 1.0,
  noise: 0.0,
  trainRatio: 0.8,
  seed: 7,
  // Расширенные настройки обучения.
  batch: 1, // сколько последовательностей накапливается в одном шаге
  weightDecay: 0.0, // L2-штраф на веса (не на смещения)
  gradNoise: 0.0, // шум градиента: шум вносит «дрожание» в обучение
  lrSchedule: "constant", // constant | cosine
  scheduleSteps: 600, // длина cosine-расписания в шагах
};

/** mulberry32: воспроизводимый генератор для задач и инициализации. */
export function createRng(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sigmoid(x) {
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

function tanh(x) {
  return Math.tanh(x);
}

function act(x, kind) {
  return kind === "relu" ? Math.max(0, x) : tanh(x);
}

function actDeriv(a, h, kind) {
  return kind === "relu" ? (a > 0 ? 1 : 0) : 1 - h * h;
}

function softmax(logits) {
  let peak = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > peak) peak = logits[i];
  const out = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    out[i] = Math.exp(logits[i] - peak);
    sum += out[i];
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

function zeros(n) {
  return new Float64Array(n);
}

function cloneArr(a) {
  return new Float64Array(a);
}

function matVecAdd(out, W, x, b, rows, cols, startRow = 0) {
  // out[startRow .. startRow+rows) = W[rows x cols] · x + b[rows]
  for (let r = 0; r < rows; r++) {
    let s = b[startRow + r];
    const base = (startRow + r) * cols;
    for (let c = 0; c < cols; c++) s += W[base + c] * x[c];
    out[startRow + r] = s;
  }
}

function addOuter(W, dout, x, rows, cols, startRow = 0) {
  for (let r = 0; r < rows; r++) {
    const g = dout[startRow + r];
    const base = (startRow + r) * cols;
    for (let c = 0; c < cols; c++) W[base + c] += g * x[c];
  }
}

function addMatVec(out, W, dout, rows, cols, startRow = 0, scale = 1) {
  // out[cols] += scale · W[rows x cols]ᵀ · dout[startRow .. startRow+rows)
  for (let r = 0; r < rows; r++) {
    const g = scale * dout[startRow + r];
    const base = (startRow + r) * cols;
    for (let c = 0; c < cols; c++) out[c] += W[base + c] * g;
  }
}

/**
 * Словарь языковой задачи строится из корпуса один раз: порядок символов
 * фиксирован, поэтому сохранённая модель совместима между перезагрузками.
 */
function buildLanguageVocab() {
  const set = new Set();
  for (const line of CORPUS) for (const ch of line) set.add(ch);
  const vocab = Array.from(set).sort();
  const chars = Array.from(new Set([...vocab, ...Array.from(" абвгдеёжзийклмнопрстуфхцчшщъыьэюя.,—")]));
  return chars.sort((a, b) => a.localeCompare(b, "ru"));
}

const LANGUAGE_VOCAB = buildLanguageVocab();

export function vocabOf(task) {
  if (task === "language") return LANGUAGE_VOCAB;
  return TASKS[task].vocab;
}

/** Генератор одного примера для задачи. */
export function generateSample(config, rng, overrideSymbols = null) {
  const T = Math.max(2, config.seqLen | 0);
  const vocab = vocabOf(config.task);
  let inputSymbols;
  if (overrideSymbols && overrideSymbols.length === T) {
    inputSymbols = overrideSymbols.slice();
  } else if (config.task === "language") {
    inputSymbols = generateTextWindow(rng, T);
  } else {
    inputSymbols = [];
    for (let t = 0; t < T; t++) {
      inputSymbols.push(vocab[Math.floor(rng() * vocab.length)]);
    }
  }
  return sampleFromSymbols(config.task, inputSymbols, config.lag);
}

/** Построение примера по заданной входной строке (для редактора данных). */
export function sampleFromSymbols(task, inputSymbols, lag = 5) {
  const T = inputSymbols.length;
  const vocab = vocabOf(task);
  const idx = new Map(vocab.map((s, i) => [s, i]));
  const xs = new Int32Array(T);
  const targets = new Int32Array(T);
  const mask = new Float64Array(T);
  const targetSymbols = new Array(T).fill("·");

  if (task === "delay") {
    const k = Math.max(0, Math.min(T - 1, lag | 0));
    for (let t = 0; t < T; t++) {
      xs[t] = idx.get(inputSymbols[t]) ?? 0;
      if (t >= k) {
        targets[t] = idx.get(inputSymbols[t - k]) ?? 0;
        mask[t] = 1;
        targetSymbols[t] = inputSymbols[t - k];
      }
    }
  } else if (task === "parity") {
    let p = 0;
    for (let t = 0; t < T; t++) {
      xs[t] = idx.get(inputSymbols[t]) ?? 0;
      p ^= xs[t];
      targets[t] = p;
      mask[t] = 1;
      targetSymbols[t] = vocab[p];
    }
  } else if (task === "first") {
    const first = idx.get(inputSymbols[0]) ?? 0;
    for (let t = 0; t < T; t++) {
      xs[t] = idx.get(inputSymbols[t]) ?? 0;
      targets[t] = first;
      mask[t] = t === T - 1 ? 1 : 0;
      targetSymbols[t] = t === T - 1 ? vocab[first] : "·";
    }
  } else if (task === "counter") {
    let count = 0;
    for (let t = 0; t < T; t++) {
      xs[t] = idx.get(inputSymbols[t]) ?? 0;
      count = (count + xs[t]) % 4;
      targets[t] = count;
      mask[t] = 1;
      targetSymbols[t] = String(count);
    }
  } else if (task === "language") {
    const text = inputSymbols.join("");
    // Языковая модель: по символу в позиции t предсказать символ t+1.
    for (let t = 0; t < T; t++) {
      const ch = inputSymbols[t] ?? " ";
      const next = inputSymbols[t + 1] ?? CORPUS[0][0];
      xs[t] = idx.get(ch) ?? 0;
      targets[t] = idx.get(next) ?? 0;
      mask[t] = 1;
      targetSymbols[t] = next;
    }
  }
  return {
    inputSymbols: inputSymbols.slice(),
    targetSymbols,
    xs,
    targets,
    mask,
    outSize: task === "language" ? LANGUAGE_VOCAB.length : TASKS[task].out,
    vocab,
  };
}

/** Случайный фрагмент корпуса для языковой модели. */
export function generateTextWindow(rng, length) {
  const line = CORPUS[Math.floor(rng() * CORPUS.length)];
  const start = Math.floor(rng() * Math.max(1, line.length - length));
  const chars = Array.from(line.slice(start, start + length));
  while (chars.length < length) chars.push(" ");
  return chars;
}

export const TASK_DESCRIPTIONS = {
  delay: {
    ru: "Задержка: на шаге t нужно выдать символ из позиции t − k. Проверяет, удерживает ли сеть историю ровно на k шагов.",
    en: "Delay: at step t output the symbol from position t − k. Tests whether the network holds history for exactly k steps.",
  },
  parity: {
    ru: "Накопленная чётность: выход — XOR всех битов от начала строки. Требует памяти о каждом прочитаном символе.",
    en: "Running parity: output the XOR of all bits seen so far. Requires memory of every symbol read.",
  },
  first: {
    ru: "Первый символ: нужно запомнить первый символ строки и выдать его только в последней позиции. Прямая проверка долгой памяти.",
    en: "First symbol: remember the first symbol and recall it only at the final position. A direct long-range memory test.",
  },
  counter: {
    ru: "Счётчик импульсов: выход — число единиц по модулю 4. Сеть должна поддерживать внутреннее состояние-счётчик.",
    en: "Pulse counter: output the number of ones modulo 4. The network must maintain an internal counting state.",
  },
  language: {
    ru: "Языковая модель: по текущей букве предсказать следующую. Память нужна для согласования слов внутри фразы.",
    en: "Language model: predict the next character from the current one. Memory is needed to keep a phrase coherent.",
  },
};

const GATE_COUNT = { rnn: 1, lstm: 4, gru: 3 };

/**
 * Полная модель: параметры + состояние оптимизатора + диагностика последнего
 * прямого и обратного прохода.
 */
export class RecurrentEngine {
  constructor(config = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.rng = createRng(this.config.seed);
    this.step = 0;
    this.histLoss = [];
    this.histAcc = [];
    this.histGrad = [];
    this.last = null;
    this.build();
  }

  get inSize() {
    return vocabOf(this.config.task).length;
  }

  get outSize() {
    return this.config.task === "language" ? LANGUAGE_VOCAB.length : TASKS[this.config.task].out;
  }

  get gateCount() {
    return GATE_COUNT[this.config.cell];
  }

  /** Имена и размеры всех параметров в плоском массиве. */
  build() {
    const cfg = this.config;
    const X = this.inSize;
    const H = Math.max(2, cfg.hidden | 0);
    const Y = this.outSize;
    const G = this.gateCount;
    this.dims = { X, H, Y, G };
    this.shapes = [
      ["Wxh", G * H, X],
      ["Whh", G * H, H],
      ["bh", G * H, 1],
      ["Why", Y, H],
      ["by", Y, 1],
    ];
    let total = 0;
    for (const [, rows, cols] of this.shapes) total += rows * cols;
    this.param = zeros(total);
    this.grad = zeros(total);
    this.m = zeros(total);
    this.v = zeros(total);
    this.offsets = {};
    let at = 0;
    for (const [name, rows, cols] of this.shapes) {
      this.offsets[name] = { at, rows, cols, size: rows * cols };
      at += rows * cols;
    }
    this.initWeights();
    this.step = 0;
    this.histLoss = [];
    this.histAcc = [];
    this.histGrad = [];
    this.last = null;
  }

  view(arr, name) {
    const { at, size } = this.offsets[name];
    return arr.subarray(at, at + size);
  }

  initWeights() {
    const rng = createRng(this.config.seed + 1009);
    const { X, H, Y, G } = this.dims;
    const scaleIn = Math.sqrt(1 / Math.max(1, X));
    const scaleRec = Math.sqrt(1 / Math.max(1, H));
    const scaleOut = Math.sqrt(1 / Math.max(1, H));
    const fill = (name, scale) => {
      const a = this.view(this.param, name);
      for (let i = 0; i < a.length; i++) a[i] = (rng() * 2 - 1) * scale;
    };
    fill("Wxh", scaleIn);
    fill("Whh", scaleRec);
    fill("bh", 0);
    fill("Why", scaleOut);
    fill("by", 0);
    // Смещение ворот забывания: +1 по умолчанию держит память открытой.
    if (this.config.cell === "lstm" && this.config.forgetBias > 0) {
      const bh = this.view(this.param, "bh");
      for (let j = 0; j < H; j++) bh[j] = this.config.forgetBias;
    }
    this.grad.fill(0);
    this.m.fill(0);
    this.v.fill(0);
    // Немного шума на входе задача задаёт сама, веса от него не зависят.
    void G; void Y;
  }

  setConfig(patch) {
    const needRebuild =
      ("cell" in patch && patch.cell !== this.config.cell) ||
      ("task" in patch && patch.task !== this.config.task) ||
      ("hidden" in patch && patch.hidden !== this.config.hidden) ||
      ("seed" in patch && patch.seed !== this.config.seed);
    this.config = { ...this.config, ...patch };
    if (needRebuild) {
      this.build();
    } else if (this.config.cell === "lstm" && "forgetBias" in patch) {
      const bh = this.view(this.param, "bh");
      for (let j = 0; j < this.dims.H; j++) bh[j] = this.config.forgetBias;
    }
    return needRebuild;
  }

  reset() {
    this.rng = createRng(this.config.seed);
    this.build();
  }

  exportModel() {
    return {
      version: 1,
      config: { ...this.config },
      step: this.step,
      param: Array.from(this.param),
      histLoss: this.histLoss.slice(-600),
      histAcc: this.histAcc.slice(-600),
      histGrad: this.histGrad.slice(-600),
    };
  }

  importModel(data) {
    if (!data || data.version !== 1 || !Array.isArray(data.param)) {
      throw new Error("Неверный формат модели");
    }
    this.config = { ...DEFAULT_CONFIG, ...data.config };
    this.build();
    if (data.param.length !== this.param.length) {
      throw new Error("Размерность сохранённой модели не совпадает");
    }
    this.param.set(data.param);
    this.step = data.step | 0;
    this.histLoss = Array.isArray(data.histLoss) ? data.histLoss.slice() : [];
    this.histAcc = Array.isArray(data.histAcc) ? data.histAcc.slice() : [];
    this.histGrad = Array.isArray(data.histGrad) ? data.histGrad.slice() : [];
  }

  /** Прямой проход; возвращает полную траекторию для визуализации. */
  forward(sample, { perturbFirst = 0 } = {}) {
    const { X, H, Y, G } = this.dims;
    const T = sample.xs.length;
    const Wxh = this.view(this.param, "Wxh");
    const Whh = this.view(this.param, "Whh");
    const bh = this.view(this.param, "bh");
    const Why = this.view(this.param, "Why");
    const by = this.view(this.param, "by");
    const cell = this.config.cell;
    const actKind = this.config.activation;

    const h = zeros(H);
    const c = zeros(H);
    const states = [];
    const xOne = zeros(X);
    const influence = new Float64Array(T);

    for (let t = 0; t < T; t++) {
      xOne.fill(0);
      const token = sample.xs[t];
      xOne[token] = 1;
      if (t === 0 && perturbFirst !== 0) {
        // Возмущение по всем компонентам входного вектора: мера влияния
        // первого символа на состояние на далёком шаге t.
        for (let k = 0; k < X; k++) xOne[k] += perturbFirst / Math.sqrt(X);
      }
      const z = zeros(G * H);
      matVecAdd(z, Wxh, xOne, bh, G * H, X);
      for (let r = 0; r < G * H; r++) {
        let s = z[r];
        const base = r * H;
        for (let j = 0; j < H; j++) s += Whh[base + j] * h[j];
        z[r] = s;
      }

      const hPrev = cloneArr(h);
      const cPrev = cloneArr(c);
      const gates = {};
      const hNew = zeros(H);
      const cNew = zeros(H);

      if (cell === "rnn") {
        const a = zeros(H);
        for (let j = 0; j < H; j++) a[j] = act(z[j], actKind);
        gates.a = a;
        hNew.set(a);
        cNew.set(a);
      } else if (cell === "lstm") {
        const f = zeros(H);
        const i = zeros(H);
        const g = zeros(H);
        const o = zeros(H);
        for (let j = 0; j < H; j++) {
          f[j] = sigmoid(z[j]);
          i[j] = sigmoid(z[H + j]);
          g[j] = tanh(z[2 * H + j]);
          o[j] = sigmoid(z[3 * H + j]);
          cNew[j] = f[j] * cPrev[j] + i[j] * g[j];
          hNew[j] = o[j] * tanh(cNew[j]);
        }
        gates.f = f;
        gates.i = i;
        gates.g = g;
        gates.o = o;
        gates.c = cNew;
      } else {
        const u = zeros(H);
        const r = zeros(H);
        const g = zeros(H);
        for (let j = 0; j < H; j++) {
          u[j] = sigmoid(z[j]);
          r[j] = sigmoid(z[H + j]);
        }
        const zr = zeros(G * H);
        matVecAdd(zr, Wxh, xOne, bh, G * H, X);
        for (let j = 0; j < H; j++) {
          let s = zr[2 * H + j];
          const base = (2 * H + j) * H;
          for (let k = 0; k < H; k++) s += Whh[base + k] * (r[j] * hPrev[k]);
          g[j] = tanh(s);
          hNew[j] = (1 - u[j]) * hPrev[j] + u[j] * g[j];
        }
        gates.z = u;
        gates.r = r;
        gates.g = g;
        cNew.set(g);
        void zr;
      }
      h.set(hNew);
      c.set(cNew);

      const logits = zeros(Y);
      matVecAdd(logits, Why, h, by, Y, H);
      const probs = softmax(logits);
      const target = sample.targets[t];
      const loss = sample.mask[t] > 0 ? -Math.log(Math.max(1e-12, probs[target])) : 0;
      const pred = argmax(probs);
      const correct = sample.mask[t] > 0 && pred === target ? 1 : 0;
      influence[t] = 0;

      states.push({
        t,
        hPrev,
        cPrev,
        h: cloneArr(h),
        c: cloneArr(c),
        z,
        gates,
        logits,
        probs,
        loss,
        pred,
        target,
        correct,
        x: token,
      });
    }
    return { states, influence, T, hEnd: cloneArr(h), cEnd: cloneArr(c) };
  }

  /** Обратный проход по усечённому окну BPTT; возвращает диагностику градиентов. */
  backward(sample, forwardResult, { accumulate = false } = {}) {
    const { H, Y, G } = this.dims;
    const { states, T } = forwardResult;
    const cell = this.config.cell;
    const actKind = this.config.activation;
    const Wxh = this.view(this.param, "Wxh");
    const Whh = this.view(this.param, "Whh");
    const Why = this.view(this.param, "Why");
    const dWxh = this.view(this.grad, "Wxh");
    const dWhh = this.view(this.grad, "Whh");
    const dbh = this.view(this.grad, "bh");
    const dWhy = this.view(this.grad, "Why");
    const dby = this.view(this.grad, "by");
    if (!accumulate) this.grad.fill(0);

    const xOne = zeros(this.dims.X);
    let dhNext = zeros(H);
    let dcNext = zeros(H);
    const dhMag = new Float64Array(T);
    const dGateMag = new Array(T);
    const start = Math.max(0, T - Math.max(1, Math.min(T, this.config.bptt | 0)));

    for (let t = T - 1; t >= 0; t--) {
      const s = states[t];
      const dh = cloneArr(dhNext);
      const target = s.target;
      const weight = sample.mask[t];
      if (weight > 0 || t >= start) {
        const dlogits = zeros(Y);
        for (let k = 0; k < Y; k++) dlogits[k] = s.probs[k] - (k === target ? 1 : 0);
        if (weight > 0) {
          for (let k = 0; k < Y; k++) dlogits[k] *= weight;
          addOuter(dWhy, dlogits, s.h, Y, H);
          for (let k = 0; k < Y; k++) dby[k] += dlogits[k];
          addMatVec(dh, Why, dlogits, Y, H);
        }
      }
      dhMag[t] = norm(dh);
      const dz = zeros(G * H);
      const dPrev = zeros(H);
      const dGate = {};
      xOne.fill(0);
      xOne[s.x] = 1;

      if (cell === "rnn") {
        const da = zeros(H);
        for (let j = 0; j < H; j++) {
          da[j] = dh[j] * actDeriv(s.z[j], s.h[j], actKind);
          dz[j] = da[j];
        }
        addOuter(dWxh, dz, xOne, G * H, this.dims.X);
        addOuter(dWhh, dz, s.hPrev, G * H, H);
        for (let j = 0; j < G * H; j++) dbh[j] += dz[j];
        addMatVec(dPrev, Whh, dz, G * H, H);
        dGate.a = cloneArr(da);
      } else if (cell === "lstm") {
        const { f, i, g, o, c } = s.gates;
        const dc = cloneArr(dcNext);
        const df = zeros(H);
        const di = zeros(H);
        const dg = zeros(H);
        const do_ = zeros(H);
        for (let j = 0; j < H; j++) {
          const tc = tanh(c[j]);
          do_[j] = dh[j] * tc * o[j] * (1 - o[j]);
          dc[j] += dh[j] * o[j] * (1 - tc * tc);
          df[j] = dc[j] * s.cPrev[j] * f[j] * (1 - f[j]);
          di[j] = dc[j] * g[j] * i[j] * (1 - i[j]);
          dg[j] = dc[j] * i[j] * (1 - g[j] * g[j]);
        }
        dz.set(df, 0);
        dz.set(di, H);
        dz.set(dg, 2 * H);
        dz.set(do_, 3 * H);
        addOuter(dWxh, dz, xOne, G * H, this.dims.X);
        addOuter(dWhh, dz, s.hPrev, G * H, H);
        for (let j = 0; j < G * H; j++) dbh[j] += dz[j];
        addMatVec(dPrev, Whh, dz, G * H, H);
        dcNext = zeros(H);
        for (let j = 0; j < H; j++) dcNext[j] = dc[j] * f[j];
        dGate.f = df;
        dGate.i = di;
        dGate.g = dg;
        dGate.o = do_;
        dGate.c = dc;
      } else {
        const { z: u, r, g } = s.gates;
        const du = zeros(H);
        const dr = zeros(H);
        const dg = zeros(H);
        const dgR = zeros(H);
        for (let j = 0; j < H; j++) {
          du[j] = dh[j] * (g[j] - s.hPrev[j]) * u[j] * (1 - u[j]);
          dg[j] = dh[j] * u[j] * (1 - g[j] * g[j]);
          dPrev[j] += dh[j] * (1 - u[j]);
          // a_j = W_g[j] · (r_j ⊙ hPrev) = r_j · (W_g[j] · hPrev)
          let sRow = 0;
          const base = (2 * H + j) * H;
          for (let k = 0; k < H; k++) sRow += Whh[base + k] * s.hPrev[k];
          dr[j] = dg[j] * sRow * r[j] * (1 - r[j]);
          dgR[j] = dg[j] * r[j];
        }
        addMatVec(dPrev, Whh.subarray(2 * H * H), dgR, H, H);
        dz.set(du, 0);
        dz.set(dr, H);
        dz.set(dg, 2 * H);
        addOuter(dWxh, dz, xOne, G * H, this.dims.X);
        addOuter(dWhh, dz, s.hPrev, 2 * H, H);
        // Третий блок GRU использует r ⊙ h_{t-1}
        for (let j = 0; j < H; j++) {
          const base = (2 * H + j) * H;
          for (let k = 0; k < H; k++) dWhh[base + k] += dg[j] * (r[j] * s.hPrev[k]);
        }
        for (let j = 0; j < G * H; j++) dbh[j] += dz[j];
        addMatVec(dPrev, Whh, dz, 2 * H, H);
        dGate.z = du;
        dGate.r = dr;
        dGate.g = dg;
      }
      dGateMag[t] = dGate;
      dhNext = dPrev;
    }

    // Норма градиента считается здесь, отсечение — на уровне шага обучения:
    // при накоплении по пакету отсекать нужно суммарный градиент.
    const gnorm = norm(this.grad);
    return { gradNorm: gnorm, clipped: 1, dhMag, dGateMag, bpttStart: start };
  }

  applyStep() {
    const lr = this.currentLr();
    if (this.config.optimizer === "sgd") {
      for (let i = 0; i < this.param.length; i++) this.param[i] -= lr * this.grad[i];
    } else {
      const b1 = 0.9;
      const b2 = 0.999;
      const eps = 1e-8;
      const t = this.step + 1;
      const c1 = 1 - Math.pow(b1, t);
      const c2 = 1 - Math.pow(b2, t);
      for (let i = 0; i < this.param.length; i++) {
        const g = this.grad[i];
        this.m[i] = b1 * this.m[i] + (1 - b1) * g;
        this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
        this.param[i] -= lr * (this.m[i] / c1) / (Math.sqrt(this.v[i] / c2) + eps);
      }
    }
    this.step++;
  }

  /**
   * Мера влияния первого символа: отношение изменения скрытого состояния
   * к малому возмущению первого входа (конечная разница прямым проходом).
   */
  measureInfluence(sample, eps = 1e-3) {
    const a = this.forward(sample);
    const b = this.forward(sample, { perturbFirst: eps });
    const out = new Float64Array(a.states.length);
    for (let t = 0; t < out.length; t++) {
      const u = b.states[t].h;
      const v = a.states[t].h;
      let s = 0;
      for (let j = 0; j < u.length; j++) s += (u[j] - v[j]) ** 2;
      out[t] = Math.sqrt(s) / eps;
    }
    return out;
  }

  /**
   * Шаг обучения: пакет последовательностей, накопление градиентов, штраф
   * веса, шум градиента, отсечение по норме и обновление весов.
   * overrideSymbols позволяет обучаться на вручную отредактированной строке.
   */
  trainOne(overrideSymbols = null) {
    const batch = Math.max(1, this.config.batch | 0);
    let loss = 0;
    let count = 0;
    let correct = 0;
    let lastSample = null;
    let lastFwd = null;
    let lastBwd = null;
    for (let b = 0; b < batch; b++) {
      const sample = generateSample(this.config, this.rng, overrideSymbols);
      const fwd = this.forward(sample);
      const bwd = this.backward(sample, fwd, { accumulate: b > 0 });
      for (const s of fwd.states) {
        if (sample.mask[s.t] > 0) {
          loss += s.loss;
          count++;
          correct += s.correct;
        }
      }
      lastSample = sample;
      lastFwd = fwd;
      lastBwd = bwd;
    }
    loss = count > 0 ? loss / count : 0;
    const acc = count > 0 ? correct / count : 0;

    // L2-штраф на веса: смещения не штрафуются.
    const decay = Math.max(0, this.config.weightDecay || 0);
    if (decay > 0) {
      for (const name of ["Wxh", "Whh", "Why"]) {
        const { at, size } = this.offsets[name];
        for (let i = 0; i < size; i++) this.grad[at + i] += decay * this.param[at + i];
      }
    }
    // Шум градиента: стохастический градиентный спуск.
    const noise = Math.max(0, this.config.gradNoise || 0);
    if (noise > 0) {
      const rng = createRng(this.config.seed + this.step * 7919 + 13);
      for (let i = 0; i < this.grad.length; i++) {
        this.grad[i] += noise * (rng() * 2 - 1);
      }
    }
    const gnorm = norm(this.grad);
    const clip = Math.max(0, this.config.clip || 0);
    let clipped = 1;
    if (clip > 0 && gnorm > clip) {
      clipped = clip / gnorm;
      for (let i = 0; i < this.grad.length; i++) this.grad[i] *= clipped;
    }

    this.histLoss.push(loss);
    this.histAcc.push(acc);
    this.histGrad.push(gnorm);
    if (this.histLoss.length > 1200) this.histLoss.shift();
    if (this.histAcc.length > 1200) this.histAcc.shift();
    if (this.histGrad.length > 1200) this.histGrad.shift();

    this.last = {
      sample: lastSample,
      states: lastFwd.states,
      influence: this.measureInfluence(lastSample),
      dhMag: lastBwd.dhMag,
      dGateMag: lastBwd.dGateMag,
      gradNorm: gnorm,
      clipped,
      bpttStart: lastBwd.bpttStart,
      loss,
      acc,
      step: this.step,
    };
    this.applyStep();
    return this.last;
  }

  /** Матрица параметра по имени: строки, столбцы и сами числа. */
  matrix(name) {
    const off = this.offsets[name];
    if (!off) return null;
    return {
      rows: off.rows,
      cols: off.cols,
      data: this.param.subarray(off.at, off.at + off.size),
    };
  }

  /** Текущая скорость обучения с учётом расписания. */
  currentLr() {
    const base = Math.max(1e-6, this.config.lr);
    if (this.config.lrSchedule !== "cosine") return base;
    const total = Math.max(1, this.config.scheduleSteps | 0);
    const k = Math.min(1, this.step / total);
    return base * 0.5 * (1 + Math.cos(Math.PI * k));
  }

  /** Прямой и обратный проход на заданной строке без обновления весов. */
  inspect(overrideSymbols = null) {
    const sample = generateSample(this.config, this.rng, overrideSymbols);
    const fwd = this.forward(sample);
    const bwd = this.backward(sample, fwd);
    let loss = 0;
    let count = 0;
    let correct = 0;
    for (const s of fwd.states) {
      if (sample.mask[s.t] > 0) {
        loss += s.loss;
        count++;
        correct += s.correct;
      }
    }
    this.last = {
      sample,
      states: fwd.states,
      influence: this.measureInfluence(sample),
      dhMag: bwd.dhMag,
      dGateMag: bwd.dGateMag,
      gradNorm: bwd.gradNorm,
      clipped: bwd.clipped,
      bpttStart: bwd.bpttStart,
      loss: count > 0 ? loss / count : 0,
      acc: count > 0 ? correct / count : 0,
      step: this.step,
    };
    return this.last;
  }

  /** Оценка на отдельной строке без обновления весов. */
  evaluate(overrideSymbols = null) {
    const sample = generateSample(this.config, createRng(this.config.seed + 77777), overrideSymbols);
    const fwd = this.forward(sample);
    let loss = 0;
    let count = 0;
    let correct = 0;
    for (const s of fwd.states) {
      if (sample.mask[s.t] > 0) {
        loss += s.loss;
        count++;
        correct += s.correct;
      }
    }
    return {
      loss: count > 0 ? loss / count : 0,
      acc: count > 0 ? correct / count : 0,
      sample,
      states: fwd.states,
    };
  }

  /** Жадное продолжение строки для языковой задачи. */
  generate(prompt, length = 48) {
    if (this.config.task !== "language") return "";
    const vocab = LANGUAGE_VOCAB;
    const idx = new Map(vocab.map((s, i) => [s, i]));
    const chars = Array.from(prompt.length ? prompt : CORPUS[0].slice(0, 6));
    const { H, X, Y, G } = this.dims;
    const Wxh = this.view(this.param, "Wxh");
    const Whh = this.view(this.param, "Whh");
    const bh = this.view(this.param, "bh");
    const Why = this.view(this.param, "Why");
    const by = this.view(this.param, "by");
    const h = zeros(H);
    const c = zeros(H);
    const x = zeros(X);
    const z = zeros(G * H);
    const logits = zeros(Y);
    let current = chars[0] ?? " ";
    for (let n = 0; n < length; n++) {
      x.fill(0);
      x[idx.get(current) ?? 0] = 1;
      matVecAdd(z, Wxh, x, bh, G * H, X);
      for (let r = 0; r < G * H; r++) {
        let s = z[r];
        const base = r * H;
        for (let j = 0; j < H; j++) s += Whh[base + j] * h[j];
        z[r] = s;
      }
      const hPrev = cloneArr(h);
      const cPrev = cloneArr(c);
      const hNew = zeros(H);
      const cNew = zeros(H);
      if (this.config.cell === "rnn") {
        for (let j = 0; j < H; j++) hNew[j] = act(z[j], this.config.activation);
        cNew.set(hNew);
      } else if (this.config.cell === "lstm") {
        for (let j = 0; j < H; j++) {
          const f = sigmoid(z[j]);
          const i = sigmoid(z[H + j]);
          const g = tanh(z[2 * H + j]);
          const o = sigmoid(z[3 * H + j]);
          cNew[j] = f * cPrev[j] + i * g;
          hNew[j] = o * tanh(cNew[j]);
        }
      } else {
        const u = zeros(H);
        const r = zeros(H);
        const g = zeros(H);
        const zr = zeros(G * H);
        matVecAdd(zr, Wxh, x, bh, G * H, X);
        for (let j = 0; j < H; j++) {
          u[j] = sigmoid(z[j]);
          r[j] = sigmoid(z[H + j]);
        }
        for (let j = 0; j < H; j++) {
          let s = zr[2 * H + j];
          const base = (2 * H + j) * H;
          for (let k = 0; k < H; k++) s += Whh[base + k] * (r[j] * hPrev[k]);
          g[j] = tanh(s);
          hNew[j] = (1 - u[j]) * hPrev[j] + u[j] * g[j];
        }
      }
      h.set(hNew);
      c.set(cNew);
      matVecAdd(logits, Why, h, by, Y, H);
      const next = vocab[argmax(logits)];
      chars.push(next);
      current = next;
    }
    return chars.join("");
  }
}

function norm(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s);
}

function argmax(a) {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

/** Знаки ворот в порядке строк матриц весов. */
export function gateNames(cell) {
  if (cell === "lstm") return ["f", "i", "g", "o"];
  if (cell === "gru") return ["z", "r", "g"];
  return ["a"];
}

/** Имя канала памяти для ячейки (в визуализации «ворота»). */export function memoryChannelLabel(cell, locale) {
  if (cell === "lstm") return locale === "ru" ? "Состояние ячейки c" : "Cell state c";
  if (cell === "gru") return locale === "ru" ? "Кандидат ĝ" : "Candidate ĝ";
  return locale === "ru" ? "Пред активацией a" : "Pre-activation a";
}

export function gateLabels(cell, locale) {
  if (cell === "rnn") {
    return locale === "ru"
      ? { a: "Активация", h: "Состояние h" }
      : { a: "Activation", h: "State h" };
  }
  if (cell === "lstm") {
    return locale === "ru"
      ? { f: "Забывание f", i: "Вход i", g: "Кандидат g", o: "Выход o", c: "Память c", h: "Состояние h" }
      : { f: "Forget f", i: "Input i", g: "Candidate g", o: "Output o", c: "Memory c", h: "State h" };
  }
  return locale === "ru"
    ? { z: "Обновление z", r: "Сброс r", g: "Кандидат g", h: "Состояние h" }
    : { z: "Update z", r: "Reset r", g: "Candidate g", h: "State h" };
}
