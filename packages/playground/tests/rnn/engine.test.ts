// Тесты математики страницы рекуррентных сетей: градиенты, задачи, обучение.
import { describe, expect, it } from "vitest";
import {
  RecurrentEngine,
  DEFAULT_CONFIG,
  sampleFromSymbols,
  generateSample,
  createRng,
  vocabOf,
} from "../../public/rnn/engine.js";

/** Потеря на одном примере — как её считает движок. */
function lossOf(engine, sample) {
  const fwd = engine.forward(sample);
  let loss = 0;
  let n = 0;
  for (const s of fwd.states) {
    if (sample.mask[s.t] > 0) {
      loss += s.loss;
      n++;
    }
  }
  return n > 0 ? loss / n : 0;
}

function norm(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s);
}

describe("градиенты", () => {
  for (const cell of ["rnn", "lstm", "gru"]) {
    it(`${cell}: аналитический градиент совпадает с конечными разностями`, () => {
      const engine = new RecurrentEngine({
        ...DEFAULT_CONFIG,
        cell,
        task: "delay",
        hidden: 3,
        seqLen: 5,
        lag: 2,
        bptt: 5,
        clip: 0,
      });
      const sample = generateSample(engine.config, createRng(123));
      const fwd = engine.forward(sample);
      engine.backward(sample, fwd);
      const count = countMasked(sample);
      const eps = 1e-6;
      let worst = 0;
      for (let i = 0; i < engine.param.length; i++) {
        const orig = engine.param[i];
        engine.param[i] = orig + eps;
        const lp = lossOf(engine, sample);
        engine.param[i] = orig - eps;
        const lm = lossOf(engine, sample);
        engine.param[i] = orig;
        const numeric = (lp - lm) / (2 * eps);
        const analytic = engine.grad[i] / count;
        const rel = Math.abs(numeric - analytic) / Math.max(1e-5, Math.abs(numeric), Math.abs(analytic));
        worst = Math.max(worst, rel);
      }
      expect(worst).toBeLessThan(1e-3);
    });
  }
});

function countMasked(sample) {
  let n = 0;
  for (const m of sample.mask) if (m > 0) n++;
  return Math.max(1, n);
}

describe("задачи", () => {
  it("задержка: цель — символ на k шагов раньше, ранние позиции не учитываются", () => {
    const symbols = "АБВГ".split("");
    const sample = sampleFromSymbols("delay", symbols, 2);
    expect(sample.targetSymbols[0]).toBe("·");
    expect(sample.targetSymbols[1]).toBe("·");
    expect(sample.targetSymbols[2]).toBe("А");
    expect(sample.targetSymbols[3]).toBe("Б");
    expect(sample.mask[0]).toBe(0);
    expect(sample.mask[2]).toBe(1);
  });

  it("чётность: цель — XOR всех прочитанных битов", () => {
    const sample = sampleFromSymbols("parity", "0110".split(""), 0);
    expect(sample.targetSymbols).toEqual(["0", "1", "0", "0"]);
  });

  it("первый символ: цель только на последней позиции", () => {
    const sample = sampleFromSymbols("first", "АБВ".split(""), 0);
    expect(sample.mask[2]).toBe(1);
    expect(sample.mask[0]).toBe(0);
    expect(sample.targetSymbols[2]).toBe("А");
  });

  it("счётчик: цель — число единиц по модулю 4", () => {
    const sample = sampleFromSymbols("counter", "1101".split(""), 0);
    expect(sample.targetSymbols).toEqual(["1", "2", "2", "3"]);
  });

  it("языковая модель: цель — следующая буква", () => {
    const symbols = Array.from("абв");
    const sample = sampleFromSymbols("language", symbols, 0);
    expect(sample.targetSymbols[0]).toBe("б");
    expect(sample.targetSymbols[1]).toBe("в");
  });

  it("словарь задачи совпадает с размерностью входа", () => {
    const engine = new RecurrentEngine({ ...DEFAULT_CONFIG, task: "counter" });
    expect(vocabOf("counter").length).toBe(engine.inSize);
  });
});

describe("обучение", () => {
  it("сеть учится решать чётность и потеря падает", () => {
    const engine = new RecurrentEngine({
      ...DEFAULT_CONFIG,
      cell: "lstm",
      task: "parity",
      hidden: 12,
      seqLen: 8,
      bptt: 8,
      lr: 0.02,
    });
    const first = engine.trainOne();
    let last = first;
    for (let i = 0; i < 200; i++) last = engine.trainOne();
    expect(last.loss).toBeLessThan(first.loss);
    expect(last.acc).toBeGreaterThan(0.9);
  });

  it("RNN забывает начало строки быстрее, чем LSTM с открытыми воротами забывания", () => {
    const rnn = new RecurrentEngine({
      ...DEFAULT_CONFIG, cell: "rnn", task: "delay", hidden: 12, seqLen: 12, lag: 6, bptt: 12,
    });
    const lstm = new RecurrentEngine({
      ...DEFAULT_CONFIG, cell: "lstm", task: "delay", hidden: 12, seqLen: 12, lag: 6, bptt: 12, forgetBias: 1,
    });
    rnn.inspect();
    lstm.inspect();
    const decay = (engine) => {
      const infl = engine.last.influence;
      return infl[infl.length - 1] / (infl[0] || 1);
    };
    expect(decay(lstm)).toBeGreaterThan(decay(rnn));
  });

  it("отсечение градиента держит норму ниже порога", () => {
    const engine = new RecurrentEngine({
      ...DEFAULT_CONFIG, cell: "rnn", task: "delay", hidden: 8, seqLen: 10, lag: 6, bptt: 10, clip: 0.5,
    });
    for (let i = 0; i < 20; i++) engine.trainOne();
    expect(norm(engine.grad)).toBeLessThanOrEqual(0.5 + 1e-9);
  });

  it("шум градиента и штраф веса не ломают обучение", () => {
    const engine = new RecurrentEngine({
      ...DEFAULT_CONFIG, cell: "gru", task: "counter", hidden: 8, seqLen: 8, bptt: 8,
      lr: 0.02, batch: 2, weightDecay: 0.001, gradNoise: 0.001,
    });
    for (let i = 0; i < 40; i++) {
      const out = engine.trainOne();
      expect(Number.isFinite(out.loss)).toBe(true);
      expect(out.states.every((s) => s.h.every(Number.isFinite))).toBe(true);
    }
  });

  it("косинусное расписание уменьшает скорость обучения", () => {
    const engine = new RecurrentEngine({
      ...DEFAULT_CONFIG, lr: 0.01, lrSchedule: "cosine", scheduleSteps: 100,
    });
    const start = engine.currentLr();
    for (let i = 0; i < 60; i++) engine.trainOne();
    expect(engine.currentLr()).toBeLessThan(start);
  });

  it("пакет примеров даёт один шаг обучения", () => {
    const engine = new RecurrentEngine({ ...DEFAULT_CONFIG, batch: 4 });
    const before = engine.step;
    engine.trainOne();
    expect(engine.step).toBe(before + 1);
  });
});

describe("сохранение модели", () => {
  it("экспорт и импорт сохраняют веса и историю", () => {
    const engine = new RecurrentEngine({ ...DEFAULT_CONFIG, task: "parity", hidden: 8, seqLen: 8 });
    for (let i = 0; i < 10; i++) engine.trainOne();
    const model = engine.exportModel();
    const restored = new RecurrentEngine({ ...DEFAULT_CONFIG });
    restored.importModel(model);
    expect(restored.step).toBe(engine.step);
    expect(Array.from(restored.param)).toEqual(Array.from(engine.param));
    expect(restored.histLoss.length).toBe(engine.histLoss.length);
  });

  it("импорт чужой модели не проходит молча", () => {
    const engine = new RecurrentEngine({ ...DEFAULT_CONFIG });
    expect(() => engine.importModel({ version: 1, param: [1, 2, 3] })).toThrow();
  });
});
