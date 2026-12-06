import { describe, expect, it } from "vitest";
import { autogradToLatex } from "./latex";
import { buildAutogradPreset } from "./presets";

describe("autogradToLatex", () => {
  it("inlines anonymous operations", () => {
    expect(autogradToLatex(buildAutogradPreset("expr"))).toEqual([
      "\\left(a + b\\right) \\cdot c",
    ]);
  });

  it("writes named intermediate values on separate lines", () => {
    expect(autogradToLatex(buildAutogradPreset("sigmoid"))).toEqual([
      "\\sigma = \\frac{1}{e^{-z} + 1}",
      "z = x_{1} \\cdot w_{1} + x_{2} \\cdot w_{2} + b",
    ]);

    expect(autogradToLatex(buildAutogradPreset("twolayer"))).toEqual([
      "\\hat{y} = \\tanh\\left(z_{2}\\right)",
      "z_{1} = x \\cdot w_{1} + b_{1}",
      "h = \\tanh\\left(z_{1}\\right)",
      "z_{2} = h \\cdot w_{2} + b_{2}",
    ]);
  });

  it("supports hats, Greek letters, and numeric subscripts", () => {
    const lines = autogradToLatex(buildAutogradPreset("attention"));

    expect(lines[0]).toBe("\\mathrm{out} = \\alpha_{1} \\cdot v_{1} + \\alpha_{2} \\cdot v_{2}");
    expect(lines).toContain("\\alpha_{1} = \\frac{e^{q \\cdot k_{1}}}{\\Sigma e}");
    expect(lines).toContain("\\Sigma e = e^{q \\cdot k_{1}} + e^{q \\cdot k_{2}}");
  });

  it("keeps missing operands visible after an edit", () => {
    const graph = buildAutogradPreset("expr");
    const c = [...graph.nodes.values()].find((node) => node.label === "c")!;
    const edge = [...graph.edges.values()].find((candidate) => candidate.source === c.id)!;

    graph.removeEdge(edge.id);

    expect(autogradToLatex(graph)).toEqual([
      "\\left(a + b\\right) \\cdot \\square",
    ]);
  });
});
