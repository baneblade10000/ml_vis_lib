// Тесты связи «что под курсором → какое объяснение предлагать».
import { describe, expect, it } from "vitest";
import {
  explanationTarget,
  cellExplanation,
  taskExplanation,
  gateExplanation,
} from "../../public/rnn/target.js";

const M = new Proxy({}, { get: (_t, key) => String(key) });
const ctx = { M, cell: "lstm", task: "delay" };

describe("объяснения по цели", () => {
  it("ячейка памяти определяется по типу ячейки", () => {
    expect(cellExplanation("lstm")).toBe("cellLstm");
    expect(cellExplanation("gru")).toBe("cellGru");
    expect(cellExplanation("rnn")).toBe("cellRnn");
  });

  it("задача определяется по названию", () => {
    expect(taskExplanation("parity")).toBe("taskParity");
    expect(taskExplanation("language")).toBe("taskLanguage");
  });

  it("ворота определяются по знаку", () => {
    expect(gateExplanation("f")).toBe("gateForget");
    expect(gateExplanation("i")).toBe("gateInput");
    expect(gateExplanation("o")).toBe("gateOutput");
    expect(gateExplanation("z")).toBe("gateUpdate");
    expect(gateExplanation("r")).toBe("gateReset");
    expect(gateExplanation("g")).toBe("gates");
  });
});

describe("меню под курсором", () => {
  it("без цели предлагает общий набор", () => {
    const target = explanationTarget(null, ctx);
    expect(target.title).toBeNull();
    expect(target.keys).toContain("cellLstm");
    expect(target.keys).toContain("taskDelay");
  });

  it("под воротами f — объяснение забывания", () => {
    const hit = { panel: { id: "gates", colLabels: ["f", "i", "g", "o"] }, col: 0, row: 3 };
    const target = explanationTarget(hit, ctx);
    expect(target.keys[0]).toBe("gateForget");
    expect(target.title).toContain("f");
  });

  it("под воротами i — объяснение записи", () => {
    const hit = { panel: { id: "gates", colLabels: ["f", "i", "g", "o"] }, col: 1, row: 0 };
    expect(explanationTarget(hit, ctx).keys[0]).toBe("gateInput");
  });

  it("под матрицей входных весов — разговор о матрице", () => {
    const hit = { panel: { id: "wxh-f" }, col: 1, row: 2 };
    const target = explanationTarget(hit, ctx);
    expect(target.keys).toContain("wxh");
    expect(target.keys).toContain("adam");
  });

  it("под матрицей рекуррентных весов — разговор о затухании", () => {
    const hit = { panel: { id: "whh-h" }, col: 0, row: 0 };
    const target = explanationTarget(hit, ctx);
    expect(target.keys).toContain("whh");
    expect(target.keys).toContain("vanish");
  });

  it("под таблицей символов — разговор о задаче и маске", () => {
    const hit = { panel: { id: "io" }, col: 0, row: 5 };
    const target = explanationTarget(hit, ctx);
    expect(target.keys).toContain("taskDelay");
    expect(target.keys).toContain("mask");
  });

  it("под вероятностями выхода — разговор о softmax", () => {
    const hit = { panel: { id: "out" }, col: 0, row: 0 };
    expect(explanationTarget(hit, ctx).keys).toContain("softmax");
  });

  it("под потоком градиента — разговор о затухании и BPTT", () => {
    const hit = { panel: { id: "gradient" }, col: 1, row: 4 };
    const target = explanationTarget(hit, ctx);
    expect(target.keys).toContain("vanish");
    expect(target.keys).toContain("bptt");
  });

  it("смена ячейки меняет подсказку", () => {
    const hit = { panel: { id: "state" }, col: 0, row: 0 };
    expect(explanationTarget(hit, { ...ctx, cell: "gru" }).keys).toContain("cellGru");
  });
});
