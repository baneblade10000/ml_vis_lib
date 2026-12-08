import { AutogradGraph, resetAutogradIdCounter } from "./graph";
import type { AutogradPosition } from "./types";

export type AutogradPresetId =
  | "empty"
  | "expr"
  | "neuron"
  | "sigmoid"
  | "hinge"
  | "twolayer"
  | "mlp"
  | "xent"
;

/**
 * A preset is built only from what the palette and the inspector can set: an
 * operation, its value (leaves) and its symbol. Nothing else is stored on a
 * node, so every preset graph can be rebuilt by hand and then behaves the same.
 */
const COL = 200;
const ROW = 110;

/** A node's top-left corner; a fractional row centres it between two leaf rows. */
function at(col: number, row: number): AutogradPosition {
  return { x: col * COL, y: row * ROW };
}

/** (a + b) * c — the classic intro example for computational graphs. */
function buildExpr(): AutogradGraph {
  resetAutogradIdCounter(1);
  const graph = new AutogradGraph();
  const a = graph.addNode("input", { value: 2, symbol: "a", position: { x: 0, y: 0 } });
  const b = graph.addNode("input", { value: -3, symbol: "b", position: { x: 0, y: ROW } });
  const c = graph.addNode("input", { value: 4, symbol: "c", position: { x: 0, y: 2 * ROW } });
  const sum = graph.addNode("add", { position: { x: COL, y: ROW / 2 } });
  const prod = graph.addNode("mul", { position: { x: 2 * COL, y: ROW } });

  graph.connect(a.id, sum.id);
  graph.connect(b.id, sum.id);
  graph.connect(sum.id, prod.id);
  graph.connect(c.id, prod.id);
  graph.setOutput(prod.id);
  return graph;
}

/** tanh(w1*x1 + w2*x2 + b) — a single neuron, bridging to neural networks. */
function buildNeuron(): AutogradGraph {
  resetAutogradIdCounter(1);
  const graph = new AutogradGraph();
  // Each w above its x in one column, each product level with its pair. The
  // bias goes under the second product, one row from the sum's lowest port; the
  // sum spans both products and tanh continues its row.
  const w1 = graph.addNode("input", { value: -2, symbol: "w1", position: at(0, 0) });
  const x1 = graph.addNode("const", { value: 1, symbol: "x1", position: at(0, 1) });
  const w2 = graph.addNode("input", { value: 1, symbol: "w2", position: at(0, 2) });
  const x2 = graph.addNode("const", { value: 0.5, symbol: "x2", position: at(0, 3) });
  const bias = graph.addNode("input", { value: 0.5, symbol: "b", position: at(1, 3.25) });

  const m1 = graph.addNode("mul", { position: at(1, 0.5) });
  const m2 = graph.addNode("mul", { position: at(1, 2.5) });
  const sum = graph.addNode("add", { symbol: "Σ", position: at(2, 1.75) });
  const out = graph.addNode("tanh", { position: at(3, 1.75) });

  graph.connect(w1.id, m1.id);
  graph.connect(x1.id, m1.id);
  graph.connect(w2.id, m2.id);
  graph.connect(x2.id, m2.id);
  graph.connect(m1.id, sum.id);
  graph.connect(m2.id, sum.id);
  graph.connect(bias.id, sum.id);
  graph.connect(sum.id, out.id);
  graph.setOutput(out.id);
  return graph;
}

/**
 * σ(z) = 1 / (1 + e^(−z)) with z = w1·x1 + w2·x2 + b — the "neuron" preset with
 * its activation spelled out. The constant 1 feeds two consumers, so its
 * gradient sums over both paths.
 */
function buildSigmoid(): AutogradGraph {
  resetAutogradIdCounter(1);
  const graph = new AutogradGraph();
  // The same column of leaves as "neuron". z starts the chain; every constant
  // sits one row from the node it feeds: -1 below the negation, the 1 above the
  // sum, so each edge stays on its own side and none cross. The 1 also jumps
  // over the sum to the numerator, above it.
  const w1 = graph.addNode("input", { value: -2, symbol: "w1", position: at(0, 0) });
  const x1 = graph.addNode("const", { value: 1, symbol: "x1", position: at(0, 1) });
  const w2 = graph.addNode("input", { value: 1, symbol: "w2", position: at(0, 2) });
  const x2 = graph.addNode("const", { value: 0.5, symbol: "x2", position: at(0, 3) });
  const bias = graph.addNode("input", { value: 0.5, symbol: "b", position: at(1, 3.25) });

  const m1 = graph.addNode("mul", { position: at(1, 0.5) });
  const m2 = graph.addNode("mul", { position: at(1, 2.5) });
  const z = graph.addNode("add", { symbol: "z", position: at(2, 2.25) });
  const minusOne = graph.addNode("const", { value: -1, position: at(2, 3.25) });
  const neg = graph.addNode("mul", { position: at(3, 2.75) });
  const exp = graph.addNode("exp", { position: at(4, 2.75) });
  const one = graph.addNode("const", { value: 1, position: at(4, 1.75) });
  const denom = graph.addNode("add", { position: at(5, 2.75) });
  const out = graph.addNode("div", { symbol: "σ", position: at(6, 2.75) });

  graph.connect(w1.id, m1.id);
  graph.connect(x1.id, m1.id);
  graph.connect(w2.id, m2.id);
  graph.connect(x2.id, m2.id);
  graph.connect(m1.id, z.id);
  graph.connect(m2.id, z.id);
  graph.connect(bias.id, z.id);
  graph.connect(z.id, neg.id);
  graph.connect(minusOne.id, neg.id);
  graph.connect(neg.id, exp.id);
  // The 1 goes in first: 1 + e^(-z) reads top to bottom, like its ports.
  graph.connect(one.id, denom.id);
  graph.connect(exp.id, denom.id);
  graph.connect(one.id, out.id);
  graph.connect(denom.id, out.id);
  graph.setOutput(out.id);
  return graph;
}

/**
 * L = −(y·ln ŷ + (1−y)·ln(1−ŷ)) — the binary cross-entropy, the loss the
 * sigmoid is trained with, with ŷ = σ(z) spelled out as in the "sigmoid"
 * preset. The label y and the prediction ŷ each feed both terms, so each of
 * their gradients sums over two paths.
 */
function buildXent(): AutogradGraph {
  resetAutogradIdCounter(1);
  const graph = new AutogradGraph();

  const w1 = graph.addNode("input", { value: -2, symbol: "w1", position: at(0, 0) });
  const x1 = graph.addNode("const", { value: 1, symbol: "x1", position: at(0, 1) });
  const w2 = graph.addNode("input", { value: 1, symbol: "w2", position: at(0, 2) });
  const x2 = graph.addNode("const", { value: 0.5, symbol: "x2", position: at(0, 3) });
  const bias = graph.addNode("input", { value: 0.5, symbol: "b", position: at(1, 3.25) });

  const m1 = graph.addNode("mul", { position: at(1, 0.5) });
  const m2 = graph.addNode("mul", { position: at(1, 2.5) });
  const z = graph.addNode("add", { symbol: "z", position: at(2, 3.25) });
  const minusZ = graph.addNode("const", { value: -1, position: at(2, 4.25) });
  const neg = graph.addNode("mul", { position: at(3, 3.75) });
  const exp = graph.addNode("exp", { position: at(4, 3.75) });
  const numerator = graph.addNode("const", { value: 1, position: at(4, 2.75) });
  const denom = graph.addNode("add", { position: at(5, 3.75) });
  const yhat = graph.addNode("div", { symbol: "ŷ", position: at(6, 3.75) });

  // The y·ln ŷ term runs along row 2.75, above the prediction; (1−y)·ln(1−ŷ)
  // runs below it. Each constant sits one row from the node it feeds.
  const y = graph.addNode("input", { value: 1, symbol: "y", position: at(7, 1.75) });
  const lnYhat = graph.addNode("ln", { position: at(7, 2.75) });
  const termY = graph.addNode("mul", { position: at(8, 2.75) });

  const oneMinusY = graph.addNode("const", { value: 1, position: at(7, 4) });
  const diffY = graph.addNode("sub", { position: at(8, 5.5) });
  const oneMinusYhat = graph.addNode("const", { value: 1, position: at(7, 4.85) });
  const diffYhat = graph.addNode("sub", { position: at(9, 6.7) });
  const lnDiffYhat = graph.addNode("ln", { position: at(10, 6.7) });
  const termNotY = graph.addNode("mul", { position: at(11, 5.5) });

  const sum = graph.addNode("add", { position: at(12, 3.75) });
  const minusOne = graph.addNode("const", { value: -1, position: at(12.4, 4.75) });
  const loss = graph.addNode("mul", { symbol: "L", position: at(13, 3.75) });

  graph.connect(w1.id, m1.id);
  graph.connect(x1.id, m1.id);
  graph.connect(w2.id, m2.id);
  graph.connect(x2.id, m2.id);
  graph.connect(m1.id, z.id);
  graph.connect(m2.id, z.id);
  graph.connect(bias.id, z.id);
  graph.connect(z.id, neg.id);
  graph.connect(minusZ.id, neg.id);
  graph.connect(neg.id, exp.id);
  // The 1 goes in first: 1 + e^(-z) reads top to bottom, like its ports.
  graph.connect(numerator.id, denom.id);
  graph.connect(exp.id, denom.id);
  graph.connect(numerator.id, yhat.id);
  graph.connect(denom.id, yhat.id);

  graph.connect(y.id, termY.id);
  graph.connect(lnYhat.id, termY.id);
  graph.connect(yhat.id, lnYhat.id);
  // sub is positional: the minuend (the constant 1) goes in first.
  graph.connect(oneMinusY.id, diffY.id);
  graph.connect(y.id, diffY.id);
  graph.connect(oneMinusYhat.id, diffYhat.id);
  graph.connect(yhat.id, diffYhat.id);
  graph.connect(diffY.id, termNotY.id);
  graph.connect(diffYhat.id, lnDiffYhat.id);
  graph.connect(lnDiffYhat.id, termNotY.id);

  graph.connect(termY.id, sum.id);
  graph.connect(termNotY.id, sum.id);
  graph.connect(sum.id, loss.id);
  graph.connect(minusOne.id, loss.id);
  graph.setOutput(loss.id);
  return graph;
}

/**
 * L = max(0, 1 − y·ŷ) with ŷ = w·x + b — the SVM hinge loss for a target
 * y ∈ {−1, +1}. Once the margin is satisfied the ReLU kink cuts every
 * gradient to zero.
 */
function buildHinge(): AutogradGraph {
  resetAutogradIdCounter(1);
  const graph = new AutogradGraph();
  // x above w (the product's port order), the bias under the product, the
  // target y above ŷ: every sum reads its operands top to bottom.
  const w = graph.addNode("input", { value: 2, symbol: "w", position: at(0, 1) });
  const x = graph.addNode("const", { value: 1, symbol: "x", position: at(0, 2) });
  const bias = graph.addNode("input", { value: 0.5, symbol: "b", position: at(1, 3) });
  const y = graph.addNode("input", { value: -1, symbol: "y", position: at(2, 1) });
  const one = graph.addNode("const", { value: 1, position: at(3, 0) });

  const wx = graph.addNode("mul", { position: at(1, 1.5) });
  const yhat = graph.addNode("add", { symbol: "ŷ", position: at(2, 2) });
  const prod = graph.addNode("mul", { position: at(3, 1.5) });
  const margin = graph.addNode("sub", { position: at(4, 1) });
  const loss = graph.addNode("relu", { symbol: "L", position: at(5, 1) });

  graph.connect(w.id, wx.id);
  graph.connect(x.id, wx.id);
  graph.connect(wx.id, yhat.id);
  graph.connect(bias.id, yhat.id);
  graph.connect(y.id, prod.id);
  graph.connect(yhat.id, prod.id);
  // sub is positional: the minuend (the constant 1) goes in first.
  graph.connect(one.id, margin.id);
  graph.connect(prod.id, margin.id);
  graph.connect(margin.id, loss.id);
  graph.setOutput(loss.id);
  return graph;
}

/**
 * ŷ = tanh(w2·tanh(w1·x + b1) + b2) — two stacked tanh neurons. The output
 * gradient has to thread two saturating nonlinearities before it reaches
 * x, w1 and b1.
 */
function buildTwoLayer(): AutogradGraph {
  resetAutogradIdCounter(1);
  const graph = new AutogradGraph();
  // Two "neuron" halves on shared rows: x under w1, each bias under the node
  // before its sum, w2 above the hidden value it multiplies.
  const w1 = graph.addNode("input", { value: 2, symbol: "w1", position: at(0, 1) });
  const x = graph.addNode("const", { value: 1, symbol: "x", position: at(0, 2) });
  const b1 = graph.addNode("input", { value: -1, symbol: "b1", position: at(1, 3) });
  const w2 = graph.addNode("input", { value: -0.5, symbol: "w2", position: at(3, 1) });
  const b2 = graph.addNode("input", { value: 0.25, symbol: "b2", position: at(4, 3) });

  const m1 = graph.addNode("mul", { position: at(1, 1.5) });
  const pre1 = graph.addNode("add", { symbol: "z1", position: at(2, 2) });
  const hidden = graph.addNode("tanh", { symbol: "h", position: at(3, 2) });
  const m2 = graph.addNode("mul", { position: at(4, 1.5) });
  const pre2 = graph.addNode("add", { symbol: "z2", position: at(5, 2) });
  const out = graph.addNode("tanh", { symbol: "ŷ", position: at(6, 2) });

  graph.connect(w1.id, m1.id);
  graph.connect(x.id, m1.id);
  graph.connect(m1.id, pre1.id);
  graph.connect(b1.id, pre1.id);
  graph.connect(pre1.id, hidden.id);
  graph.connect(w2.id, m2.id);
  graph.connect(hidden.id, m2.id);
  graph.connect(m2.id, pre2.id);
  graph.connect(b2.id, pre2.id);
  graph.connect(pre2.id, out.id);
  graph.setOutput(out.id);
  return graph;
}

/**
 * 2→3→1 perceptron unrolled into scalar ops: hⱼ = tanh(wⱼ1·x1 + wⱼ2·x2 + bⱼ)
 * and ŷ = Σⱼ vⱼ·hⱼ + c. Both inputs fan out to three multiplications each.
 */
function buildMlp(): AutogradGraph {
  const weights = [
    [0.5, -1],
    [-0.5, 1],
    [1, 0.5],
  ];
  const biases = [0.25, -0.25, 0];
  const readout = [1, -1, 0.5];

  resetAutogradIdCounter(1);
  const graph = new AutogradGraph();
  const x1 = graph.addNode("const", { value: 1, symbol: "x1", position: at(1, 0.5) });
  const x2 = graph.addNode("const", { value: 0.5, symbol: "x2", position: at(1, 6.5) });
  const x = [x1, x2];
  const c = graph.addNode("input", { value: 0.1, symbol: "c", position: at(6, 4.5) });
  const y = graph.addNode("add", { symbol: "ŷ", position: at(7, 3.5) });

  // Hidden neuron j owns rows 2j+1 (x1 branch) and 2j+2 (x2 branch).
  for (let j = 0; j < weights.length; j++) {
    const n = j + 1;
    const top = 1 + 2 * j;
    const sum = graph.addNode("add", { symbol: `z${n}`, position: at(4, top + 0.5) });
    const hidden = graph.addNode("tanh", { symbol: `h${n}`, position: at(5, top + 0.5) });
    const v = graph.addNode("input", { value: readout[j], symbol: `v${n}`, position: at(5, top + 1.5) });
    const prod = graph.addNode("mul", { position: at(6, top + 0.5) });
    const bias = graph.addNode("input", { value: biases[j], symbol: `b${n}`, position: at(3, top + 1.5) });

    for (let i = 0; i < x.length; i++) {
      const w = graph.addNode("input", { value: weights[j][i], symbol: `w${n}${i + 1}`, position: at(0, top + i) });
      const m = graph.addNode("mul", { position: at(2, top + i) });
      graph.connect(w.id, m.id);
      graph.connect(x[i].id, m.id);
      graph.connect(m.id, sum.id);
    }
    graph.connect(bias.id, sum.id);
    graph.connect(sum.id, hidden.id);
    graph.connect(hidden.id, prod.id);
    graph.connect(v.id, prod.id);
    graph.connect(prod.id, y.id);
  }
  graph.connect(c.id, y.id);
  graph.setOutput(y.id);
  return graph;
}

/** Nothing at all: a canvas to build a graph on from zero. */
function buildEmpty(): AutogradGraph {
  resetAutogradIdCounter(1);
  return new AutogradGraph();
}

const PRESET_BUILDERS: Record<AutogradPresetId, () => AutogradGraph> = {
  empty: buildEmpty,
  expr: buildExpr,
  neuron: buildNeuron,
  sigmoid: buildSigmoid,
  hinge: buildHinge,
  twolayer: buildTwoLayer,
  mlp: buildMlp,
  xent: buildXent,
};

/**
 * Presets define topology and leaf values only: nothing is computed until the
 * user runs a forward pass.
 */
export function buildAutogradPreset(preset: AutogradPresetId): AutogradGraph {
  return PRESET_BUILDERS[preset]();
}

export const AUTOGRAD_PRESETS: AutogradPresetId[] = [
  "empty",
  "expr",
  "neuron",
  "sigmoid",
  "hinge",
  "twolayer",
  "mlp",
  "xent",
];
