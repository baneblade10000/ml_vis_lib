import { describe, expect, it } from "vitest";
import { autogradToLatex } from "./latex";
import { AutogradGraph } from "./graph";
import { buildAutogradPreset } from "./presets";

describe("autogradToLatex", () => {
  it("inlines anonymous operations", () => {
    expect(autogradToLatex(buildAutogradPreset("expr"))).toEqual([
      "f = \\left(a + b\\right) \\cdot c",
    ]);
  });

  it("writes named intermediate values on separate lines", () => {
    expect(autogradToLatex(buildAutogradPreset("sigmoid"))).toEqual([
      "\\sigma = \\frac{1}{1 + e^{-z}}",
      "z = w_{1} \\cdot x_{1} + w_{2} \\cdot x_{2} + b",
    ]);

    expect(autogradToLatex(buildAutogradPreset("twolayer"))).toEqual([
      "\\hat{y} = \\tanh\\left(z_{2}\\right)",
      "z_{1} = w_{1} \\cdot x + b_{1}",
      "h = \\tanh\\left(z_{1}\\right)",
      "z_{2} = w_{2} \\cdot h + b_{2}",
    ]);
  });

  it("supports hats, Greek letters, and numeric subscripts", () => {
    const neuron = autogradToLatex(buildAutogradPreset("neuron"));
    expect(neuron).toContain("\\Sigma = w_{1} \\cdot x_{1} + w_{2} \\cdot x_{2} + b");

    const twolayer = autogradToLatex(buildAutogradPreset("twolayer"));
    expect(twolayer[0]).toContain("\\hat{y}");
  });

  it("uses explicit symbols for variables and operations of any name", () => {
    const graph = buildAutogradPreset("expr");
    const a = [...graph.nodes.values()].find((node) => node.symbol === "a")!;
    const sum = [...graph.nodes.values()].find((node) => graph.labelOf(node) === "a+b")!;

    a.symbol = "t";
    sum.symbol = "total_1";

    expect(autogradToLatex(graph)).toEqual([
      "f = \\mathrm{total}_{1} \\cdot c",
      "\\mathrm{total}_{1} = t + b",
    ]);

    sum.symbol = "";
    expect(autogradToLatex(graph)).toEqual([
      "f = \\left(t + b\\right) \\cdot c",
    ]);
  });

  it("keeps missing operands visible after an edit", () => {
    const graph = buildAutogradPreset("expr");
    const c = [...graph.nodes.values()].find((node) => node.symbol === "c")!;
    const edge = [...graph.edges.values()].find((candidate) => candidate.source === c.id)!;

    graph.removeEdge(edge.id);

    expect(autogradToLatex(graph)).toEqual([
      "f = \\left(a + b\\right) \\cdot \\square",
    ]);
  });
});

describe("numbers in products", () => {
  function product(op: "mul" | "sub", ...operands: [op: "input" | "const", value: number, symbol?: string][]) {
    const graph = new AutogradGraph();
    const target = graph.addNode(op);
    operands.forEach(([kind, value, symbol], slot) => {
      const node = graph.addNode(kind, { value, symbol });
      graph.connect(node.id, target.id, slot);
    });
    graph.setOutput(target.id);
    return [graph.labelOf(target), autogradToLatex(graph)[0]] as const;
  }

  it("puts any number in front, its sign before it", () => {
    expect(product("mul", ["input", 0, "z"], ["const", -2])).toEqual(["−2·z", "f = -2 \\cdot z"]);
    expect(product("mul", ["input", 0, "z"], ["const", 3])).toEqual(["3·z", "f = 3 \\cdot z"]);
    expect(product("mul", ["input", 0, "z"], ["input", 0, "w"], ["const", 0.5])).toEqual([
      "0.5·z·w",
      "f = 0.5 \\cdot z \\cdot w",
    ]);
  });

  it("cancels an even count of minuses and keeps a named constant in place", () => {
    expect(product("mul", ["const", -1], ["input", 0, "z"], ["const", -4])).toEqual(["4·z", "f = 4 \\cdot z"]);
    expect(product("mul", ["const", -1], ["const", -1])).toEqual(["1", "f = 1"]);
    expect(product("mul", ["input", 0, "z"], ["const", 3, "k"])).toEqual([
      "z·k",
      "f = z \\cdot k",
    ]);
  });

  it("reads subtracting a negative number as a plus", () => {
    expect(product("sub", ["input", 0, "z"], ["const", -2])).toEqual(["z+2", "f = z + 2"]);
    expect(product("sub", ["input", 0, "z"], ["const", 2])).toEqual(["z−2", "f = z - 2"]);
  });
});

describe("ln", () => {
  function logarithm(value: number) {
    const graph = new AutogradGraph();
    const x = graph.addNode("input", { value, symbol: "x" });
    const out = graph.addNode("ln");
    graph.connect(x.id, out.id);
    graph.setOutput(out.id);
    graph.forward();
    graph.backward();
    return { graph, out, x };
  }

  it("reads as ln and differentiates to 1/x", () => {
    const { graph, out, x } = logarithm(2);
    expect(graph.labelOf(out)).toBe("ln(x)");
    expect(autogradToLatex(graph)).toEqual(["f = \\ln\\left(x\\right)"]);
    expect(out.value).toBeCloseTo(Math.log(2), 12);
    expect(x.grad).toBeCloseTo(0.5, 12);
  });

  it("is undefined off its domain", () => {
    const { out, x } = logarithm(-1);
    expect(out.value).toBeNaN();
    expect(x.grad).toBeNaN();
  });
});
