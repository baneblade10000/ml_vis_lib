// ============================================================
// wnn.js — Windowed Nearest Neighbour: сети из wnn_nn.py
// ============================================================
// Зеркало reference-реализации wnn_nn.py (PyTorch):
//   Linear(inter_dim → train_set) → ReLU → AdaptiveMaxPool1d(1)
// Сеть не обучается: вес первого слоя — матрица x_train своего класса,
// а смещение пересчитывается под каждую маску P_i как −1/2·⟨x, P_i x⟩.
// Тестовый вектор перед прогоном умножается на маску P_i.
// Браузер не располагает torch/CUDA, поэтому прямой проход считается
// на CPU средствами JS — арифметика полностью совпадает с torch.

export class WNN {
  /**
   * @param {number[][]} X матрица x_train класса: строка — один образец.
   * Класс может остаться без образцов после правок данных: тогда его
   * расстояние бесконечно и он не может стать предсказанным.
   */
  constructor(X) {
    this.W = X;
    this.n = X.length;
    this.dim = X.length ? X[0].length : 3;
    // Смещение первого слоя под текущую маску (wnn_nn.py: bias = −1/2·⟨x, P x⟩).
    this.b = new Float64Array(this.n);
  }

  /** Пересчитать смещение под маску P: b_k = −1/2·⟨x_k, P x_k⟩. */
  setWindowBias(P) {
    const { W, dim } = this;
    for (let k = 0; k < this.n; k++) {
      let acc = 0;
      const row = W[k];
      for (let d = 0; d < dim; d++) acc += P[d] * row[d] * row[d];
      this.b[k] = -0.5 * acc;
    }
  }

  /**
   * Прямой проход: Linear → ReLU → max-pooling.
   * @param {number[]} x тестовый вектор, уже умноженный на маску P.
   * @returns {{ out: number, rawMax: number, nearest: number }}
   *   out — выход сети (relu от max-pooling), rawMax — max по нейронам до ReLU,
   *   nearest — индекс нейрона (образца) с наибольшей суммой.
   */
  forward(x) {
    if (!this.n) return { out: 0, rawMax: -Infinity, nearest: -1 };
    const { W, b, dim } = this;
    let rawMax = -Infinity;
    let nearest = 0;
    for (let k = 0; k < this.n; k++) {
      const row = W[k];
      let s = b[k];
      for (let d = 0; d < dim; d++) s += x[d] * row[d];
      if (s > rawMax) { rawMax = s; nearest = k; }
    }
    return { out: rawMax > 0 ? rawMax : 0, rawMax, nearest };
  }
}

/**
 * Прогон тестового вектора через все сети по всем маскам.
 *
 * Для каждой маски P_i: смещения сетей пересчитываются под P_i, тестовый
 * вектор умножается на P_i и проходит через каждую сеть класса. Выходы
 * собираются в тензор [маска][тестовый вектор][сеть класса] — здесь тестовый
 * вектор один, поэтому тензор — [маска][класс].
 *
 * Max-pooling находит ближайший к тестовой точке элемент класса в этой
 * проекции: ½⟨x_test⊙P, x_test⟩ − s_k = ½·Σ_d P_d·(x_test_d − x_k_d)², так
 * что максимум s_k по элементам — это минимум квадрата расстояния. Из
 * пред-ReLU максимума восстанавливается само расстояние d_i (ReLU мог
 * обнулить выходы далёких классов).
 *
 * Расстояния окна по классу складываются в вектор (d_1, …, d_m), и расстояние
 * до класса — его длина: D_c = sqrt(Σ_i d_i²). Класс тестовой точки — минимум
 * этой длины.
 *
 * @param {WNN[]} networks по одной сети на класс.
 * @param {{ p: number[] }[]} masks активные маски-окна.
 * @param {number[]} point тестовый вектор.
 */
export function wnnClassify(networks, masks, point) {
  const classes = networks.length;
  // Тензор выходов сетей: [индекс маски][индекс класса].
  const tensor = [];
  // Расстояние окна до класса и индекс ближайшего образца в этом окне.
  const windowDist = [];
  const windowNearest = [];

  for (const mask of masks) {
    const P = mask.p;
    const xMasked = point.map((v, d) => v * P[d]);
    const c = 0.5 * point.reduce((acc, v, d) => acc + P[d] * v * v, 0);

    const row = [];
    const distRow = [];
    const nearRow = [];
    for (const net of networks) {
      net.setWindowBias(P);
      const { out, rawMax, nearest } = net.forward(xMasked);
      row.push(out);
      // ½·d² → истинное евклидово расстояние d до ближайшего элемента класса.
      distRow.push(Math.sqrt(Math.max(0, 2 * (c - rawMax))));
      nearRow.push(nearest);
    }
    tensor.push(row);
    windowDist.push(distRow);
    windowNearest.push(nearRow);
  }

  // Выход сетей: RMS по окнам; расстояние до класса — длина вектора
  // расстояний (d_1, …, d_m) по активным окнам.
  const m = masks.length || 1;
  const scores = new Array(classes).fill(0);
  const distances = new Array(classes).fill(0);
  for (let c = 0; c < classes; c++) {
    let sumSqOut = 0;
    let sumSqDist = 0;
    for (let i = 0; i < tensor.length; i++) {
      sumSqOut += tensor[i][c] * tensor[i][c];
      sumSqDist += windowDist[i][c] * windowDist[i][c];
    }
    scores[c] = Math.sqrt(sumSqOut / m);
    distances[c] = Math.sqrt(sumSqDist);
  }
  let predicted = 0;
  for (let c = 1; c < classes; c++) {
    if (distances[c] < distances[predicted]) predicted = c;
  }
  return { tensor, windowDist, windowNearest, scores, distances, predicted };
}
