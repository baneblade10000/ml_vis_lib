import { describe, expect, it } from "vitest";
import { CompGraphEngine } from "./engine";

/** Operation node ids of the default (a + b) * c preset, in step order. */
function opIds(engine: CompGraphEngine): string[] {
  return [...engine.graph.nodes.values()].filter((n) => !n.isLeaf).map((n) => n.id);
}

function leaf(engine: CompGraphEngine, symbol: string) {
  return [...engine.graph.nodes.values()].find((n) => n.symbol === symbol)!;
}

function expectNothingComputed(engine: CompGraphEngine, total = 2): void {
  expect(engine.graph.forwardProgress()).toEqual({ done: 0, total });
  expect(engine.graph.backwardProgress()).toEqual({ done: 0, total });
  expect(engine.graph.lastStep).toBeNull();
}

describe("CompGraphEngine", () => {
  it("knows no value or gradient until a pass is run", () => {
    const engine = new CompGraphEngine();
    expectNothingComputed(engine);
    expect(engine.graph.hasGrad(leaf(engine, "a").id)).toBe(false);
  });

  it("runStep takes one operation per step where each depends on the last", () => {
    const engine = new CompGraphEngine();
    const [sum, prod] = opIds(engine);

    expect(engine.runStep()).toEqual({ ids: [sum], pass: "forward" });
    expect(engine.graph.isComputed(sum)).toBe(true);
    expect(engine.graph.isComputed(prod)).toBe(false);
    expect(engine.runStep()).toEqual({ ids: [prod], pass: "forward" });
  });

  it("runStep takes every operation node that is ready at the same time", () => {
    const engine = new CompGraphEngine({ preset: "mlp" });
    const total = 16;

    // The six products of a weight by an input read leaves only.
    engine.runStep();
    expect(engine.graph.forwardProgress()).toEqual({ done: 6, total });

    // Each of the three sums waits for two of those products.
    engine.runStep();
    expect(engine.graph.forwardProgress()).toEqual({ done: 9, total });

    engine.runForward();
    // The readout is the only operation nothing downstream reads.
    engine.runStep();
    expect(engine.graph.backwardProgress()).toEqual({ done: 1, total });

    // The three products v·h feed the readout alone.
    engine.runStep();
    expect(engine.graph.backwardProgress()).toEqual({ done: 4, total });
  });

  it("connectNodes feeds the port it is given", () => {
    const engine = new CompGraphEngine({ preset: "hinge" });
    const margin = [...engine.graph.nodes.values()].find((n) => engine.graph.labelOf(n) === "1−y·ŷ")!;
    const y = leaf(engine, "y");

    // y takes port 0 over from the constant 1.
    engine.connectNodes(y.id, margin.id, 0);
    engine.runForward();

    // y − y·ŷ = −1 − (−1 · 2.5)
    expect(margin.value).toBe(1.5);
  });

  it("runStep continues into the backward pass once the forward pass is complete", () => {
    const engine = new CompGraphEngine();
    const a = leaf(engine, "a");
    const [sum, prod] = opIds(engine);

    engine.runForward();
    expect(engine.graph.hasGrad(a.id)).toBe(false);

    expect(engine.runStep()).toEqual({ ids: [prod], pass: "backward" });
    expect(engine.runStep()).toEqual({ ids: [sum], pass: "backward" });
    expect(a.grad).toBe(4);
    expect(engine.runStep()).toBeNull();
  });

  it("runForward completes a partly stepped pass", () => {
    const engine = new CompGraphEngine();
    engine.runStep();
    engine.runForward();

    expect(engine.graph.forwardProgress()).toEqual({ done: 2, total: 2 });
    expect(engine.graph.lastStep).toBeNull();
  });

  it("runBackward computes every value and gradient at once", () => {
    const engine = new CompGraphEngine();
    const a = leaf(engine, "a");
    engine.runStep();
    expect(a.grad).toBe(0);
    expect(engine.graph.hasGrad(a.id)).toBe(false);

    engine.runBackward();

    expect(engine.graph.forwardProgress()).toEqual({ done: 2, total: 2 });
    expect(engine.graph.backwardProgress()).toEqual({ done: 2, total: 2 });
    expect(a.grad).toBe(4);
    expect(engine.graph.hasGrad(a.id)).toBe(true);
  });

  it("a leaf value edit forgets the values and gradients computed so far", () => {
    const engine = new CompGraphEngine();
    const a = leaf(engine, "a");
    const [sum] = opIds(engine);
    engine.runForward();
    engine.runStep();

    engine.setNodeValue(a.id, 7);

    expectNothingComputed(engine);
    expect(engine.runStep()).toEqual({ ids: [sum], pass: "forward" });
    expect(engine.graph.getNode(sum)!.value).toBe(4);
  });

  it("a topology edit forgets the values and gradients computed so far", () => {
    const engine = new CompGraphEngine();
    const [sum] = opIds(engine);
    engine.runBackward();

    const extra = engine.addPaletteNode("input", { x: 0, y: 0 });
    engine.setNodeValue(extra, 10);
    engine.connectNodes(extra, sum);

    expectNothingComputed(engine);
    engine.runStep();
    expect(engine.graph.getNode(sum)!.value).toBe(9);
  });

  it("changes a node symbol without invalidating computed values", () => {
    const engine = new CompGraphEngine();
    const [sum] = opIds(engine);
    engine.runBackward();

    expect(engine.setNodeSymbol(sum, "subtotal")).toBe(true);

    expect(engine.graph.getNode(sum)!.symbol).toBe("subtotal");
    expect(engine.graph.forwardProgress()).toEqual({ done: 2, total: 2 });
    expect(engine.graph.backwardProgress()).toEqual({ done: 2, total: 2 });
  });

  it("reset forgets the passes but keeps the edited graph", () => {
    const engine = new CompGraphEngine();
    engine.runBackward();
    const extra = engine.graph.addNode("input", { symbol: "q" });
    const before = [...engine.graph.nodes.keys()];

    engine.reset();
    expectNothingComputed(engine);
    expect([...engine.graph.nodes.keys()]).toEqual(before);
    expect(engine.graph.getNode(extra.id)?.symbol).toBe("q");
    expect(engine.config.preset).toBe("expr");

    engine.loadPreset("neuron");
    expectNothingComputed(engine, 4);
  });
});

describe("CompGraphEngine variable names", () => {
  it("names a new variable x1, x2, … and never leaves one nameless", () => {
    const engine = new CompGraphEngine();
    const first = engine.addPaletteNode("input", { x: 0, y: 0 });
    const second = engine.addPaletteNode("input", { x: 0, y: 100 });
    expect(engine.graph.getNode(first)!.symbol).toBe("x1");
    expect(engine.graph.getNode(second)!.symbol).toBe("x2");

    // the preset's inputs are named a, b, c: x1 is taken by the node added above
    engine.setNodeSymbol(first, "x2");
    engine.setNodeSymbol(second, "");
    expect(engine.graph.getNode(second)!.symbol).toBe("x1");

    // an operation and a constant may stay nameless
    const sum = engine.addPaletteNode("add", { x: 200, y: 0 });
    const konst = engine.addPaletteNode("const", { x: 0, y: 200 });
    engine.setNodeSymbol(sum, "");
    engine.setNodeSymbol(konst, "");
    expect(engine.graph.getNode(sum)!.named).toBe(false);
    expect(engine.graph.getNode(konst)!.named).toBe(false);
  });
});
