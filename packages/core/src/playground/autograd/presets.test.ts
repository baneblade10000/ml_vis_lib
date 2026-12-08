import { describe, expect, it } from "vitest";
import type { AutogradGraph, AutogradNode } from "./graph";
import { AUTOGRAD_PRESETS, buildAutogradPreset, type AutogradPresetId } from "./presets";
import { OP_SPECS } from "./types";

// Node box as the playground renders it; mirrors AUTOGRAD_NODE_WIDTH,
// AUTOGRAD_NODE_HEIGHT and autogradNodeHeight in the React adapter. An input
// is a circle, as wide as a node is tall.
const NODE_WIDTH = 96;
const NODE_HEIGHT = 64;
const PORT_SPACING = 16;

/** A node is as tall as its input ports need: the base height, or one that keeps their spacing. */
function nodeHeight(graph: AutogradGraph, node: AutogradNode): number {
  return Math.max(NODE_HEIGHT, (graph.inputPortCount(node.id) + 1) * PORT_SPACING);
}

function nodeWidth(node: AutogradNode): number {
  return node.op === "input" ? NODE_HEIGHT : NODE_WIDTH;
}

const [h1, h2, h3] = [0.5 * 1 - 1 * 0.5 + 0.25, -0.5 * 1 + 1 * 0.5 - 0.25, 1 * 1 + 0.5 * 0.5].map(Math.tanh);

/** Closed form of each preset's output at its default leaf values. */
const EXPECTED_OUTPUT: Record<AutogradPresetId, number> = {
  empty: NaN,
  expr: (2 + -3) * 4,
  neuron: Math.tanh(1 * -2 + 0.5 * 1 + 0.5),
  sigmoid: 1 / (1 + Math.exp(-(-2 * 1 + 1 * 0.5 + 0.5))),
  hinge: Math.max(0, 1 - -1 * (1 * 2 + 0.5)),
  twolayer: Math.tanh(-0.5 * Math.tanh(1 * 2 - 1) + 0.25),
  mlp: h1 - h2 + 0.5 * h3 + 0.1,
  // ŷ = σ(-1); with y = 1 only the y·ln ŷ term is left
  xent: -Math.log(1 / (1 + Math.exp(1))),
};

/** Central finite difference of the output with respect to one leaf. */
function numericGrad(graph: AutogradGraph, leafId: string, step = 1e-6): number {
  const leaf = graph.getNode(leafId)!;
  const output = graph.getNode(graph.outputId)!;
  const original = leaf.value;
  leaf.value = original + step;
  graph.forward();
  const plus = output.value;
  leaf.value = original - step;
  graph.forward();
  const minus = output.value;
  leaf.value = original;
  graph.forward();
  return (plus - minus) / (2 * step);
}

function nodeByLabel(graph: AutogradGraph, label: string) {
  return [...graph.nodes.values()].find((n) => graph.labelOf(n) === label)!;
}

describe.each<AutogradPresetId>(AUTOGRAD_PRESETS.filter((preset) => preset !== "empty"))("preset %s", (preset) => {
  it("computes the documented function", () => {
    const g = buildAutogradPreset(preset);
    g.forward();

    expect(g.getNode(g.outputId)!.value).toBeCloseTo(EXPECTED_OUTPUT[preset], 12);
  });

  it("knows no operation value until a pass is run", () => {
    const g = buildAutogradPreset(preset);

    expect(g.forwardProgress().done).toBe(0);
    expect(g.forwardProgress().total).toBe([...g.nodes.values()].filter((n) => !n.isLeaf).length);
  });

  it("lays out every node without overlaps and keeps every edge left to right", () => {
    const g = buildAutogradPreset(preset);
    const boxes = [...g.nodes.values()].map((n) => {
      const position = g.positions.get(n.id);
      expect(position, `node ${g.labelOf(n)} has no position`).toBeDefined();
      return { x: position!.x, y: position!.y, width: nodeWidth(n), height: nodeHeight(g, n) };
    });

    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i];
        const b = boxes[j];
        const overlaps =
          a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
        expect(overlaps, `nodes ${i} and ${j} overlap`).toBe(false);
      }
    }
    for (const edge of g.edges.values()) {
      const source = g.positions.get(edge.source)!;
      const target = g.positions.get(edge.target)!;
      expect(source.x, `${g.labelOf(g.getNode(edge.source))} -> ${g.labelOf(g.getNode(edge.target))} goes backwards`).toBeLessThan(
        target.x,
      );
    }
  });

  it("feeds every node into the output, the only sink", () => {
    const g = buildAutogradPreset(preset);

    const sinks = [...g.nodes.values()].filter((n) => g.outputEdges(n.id).length === 0);
    expect(sinks.map((n) => n.id)).toEqual([g.outputId]);

    const upstream = new Set<string>([g.outputId]);
    for (const id of upstream) {
      for (const edge of g.inputEdges(id)) upstream.add(edge.source);
    }
    expect(upstream.size).toBe(g.nodes.size);
  });

  it("feeds each operand through a port of its own", () => {
    const g = buildAutogradPreset(preset);

    for (const node of g.nodes.values()) {
      if (node.isLeaf) continue;
      const slots = g.inputEdges(node.id).map((edge) => edge.slot);
      const arity = OP_SPECS[node.op].arity;
      expect(slots, `${g.labelOf(node)} ports`).toEqual(slots.map((_, port) => port));
      expect(g.inputPortCount(node.id), `${g.labelOf(node)} port count`).toBe(
        arity === Infinity ? Math.max(2, slots.length) : arity,
      );
    }
  });

  it("matches central finite differences on every leaf", () => {
    const g = buildAutogradPreset(preset);
    g.forward();
    g.backward();

    for (const node of g.nodes.values()) {
      if (!node.isLeaf) continue;
      expect(node.grad, `gradient of ${g.labelOf(node)}`).toBeCloseTo(numericGrad(g, node.id), 5);
    }
  });
});

describe("preset gradients", () => {
  it("sigmoid: the shared constant accumulates the gradient of both its consumers", () => {
    const g = buildAutogradPreset("sigmoid");
    g.forward();
    g.backward();
    const out = g.getNode(g.outputId)!.value;

    // σ'(z) = σ(1 − σ); the constant 1 reaches σ through the numerator and through 1 + e^(−z).
    expect(nodeByLabel(g, "1").grad).toBeCloseTo(out * (1 - out), 12);
  });

  it("hinge: a satisfied margin cuts every gradient at the ReLU kink", () => {
    const g = buildAutogradPreset("hinge");
    // x = −1 gives ŷ = −1.5, so 1 − y·ŷ = −0.5 < 0 and the loss is flat.
    nodeByLabel(g, "x").value = -1;
    g.forward();
    g.backward();

    expect(g.getNode(g.outputId)!.value).toBe(0);
    for (const node of g.nodes.values()) {
      if (node.id === g.outputId) continue;
      expect(node.grad, `gradient of ${g.labelOf(node)}`).toBe(0);
    }
  });

});

describe("the empty preset", () => {
  it("has no nodes, no output, and passes that do nothing", () => {
    const graph = buildAutogradPreset("empty");
    expect(graph.nodes.size).toBe(0);
    expect(graph.outputId).toBe("");

    expect(() => {
      graph.forward();
      graph.backward();
    }).not.toThrow();
    expect(graph.getNode(graph.outputId)).toBeUndefined();
  });
});
