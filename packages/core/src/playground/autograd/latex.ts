import type { AutogradGraph, AutogradNode } from "./graph";

interface LatexExpression {
  text: string;
  precedence: number;
}

const PRECEDENCE = {
  additive: 1,
  multiplicative: 2,
  unary: 3,
  atom: 4,
};

const GREEK: Record<string, string> = {
  α: "\\alpha",
  β: "\\beta",
  γ: "\\gamma",
  δ: "\\delta",
  ε: "\\varepsilon",
  θ: "\\theta",
  λ: "\\lambda",
  μ: "\\mu",
  π: "\\pi",
  σ: "\\sigma",
  τ: "\\tau",
  φ: "\\phi",
  ω: "\\omega",
  Σ: "\\Sigma",
};

function withSubscript(base: string, digits: string): string {
  return digits ? `${base}_{${digits}}` : base;
}

function symbolToLatex(label: string | undefined): string | null {
  if (!label) return null;
  const symbol = label.trim();

  let match = /^([A-Za-z])(\d*)$/.exec(symbol);
  if (match) return withSubscript(match[1], match[2]);

  match = /^([ŷŶ])(\d*)$/.exec(symbol);
  if (match) return withSubscript(`\\hat{${match[1] === "ŷ" ? "y" : "Y"}}`, match[2]);

  match = /^([αβγδεθλμπστφωΣ])([A-Za-z]?)(\d*)$/.exec(symbol);
  if (match) {
    const suffix = match[2] ? ` ${match[2]}` : "";
    return withSubscript(`${GREEK[match[1]]}${suffix}`, match[3]);
  }

  match = /^(out)(\d*)$/.exec(symbol);
  if (match) return withSubscript("\\mathrm{out}", match[2]);

  return null;
}

function textToLatex(text: string): string {
  const escaped = text.replace(/[\\{}#$%&_]/g, (char) => `\\${char}`);
  return `\\text{${escaped}}`;
}

function numberToLatex(value: number): string {
  if (Number.isNaN(value)) return "\\mathrm{NaN}";
  if (!Number.isFinite(value)) return value < 0 ? "-\\infty" : "\\infty";
  return String(value).replace(/e([+-]?\d+)$/i, "\\cdot 10^{$1}");
}

function atom(text: string): LatexExpression {
  return { text, precedence: PRECEDENCE.atom };
}

function parenthesize(expression: LatexExpression, precedence: number, includeEqual = false): string {
  const needsParens = includeEqual
    ? expression.precedence <= precedence
    : expression.precedence < precedence;
  return needsParens ? `\\left(${expression.text}\\right)` : expression.text;
}

function fallbackInputSymbols(graph: AutogradGraph): Map<string, string> {
  const symbols = new Map<string, string>();
  let index = 0;
  for (const node of graph.nodes.values()) {
    if (node.op !== "input") continue;
    index += 1;
    if (!node.label) symbols.set(node.id, `x_{${index}}`);
  }
  return symbols;
}

function expressionFor(
  graph: AutogradGraph,
  node: AutogradNode,
  inputSymbols: Map<string, string>,
  expandNamed: boolean,
): LatexExpression {
  if (node.isLeaf) {
    if (node.op === "const" && !node.label) return atom(numberToLatex(node.value));
    if (node.op === "const" && node.label && Number.isFinite(Number(node.label))) {
      return atom(numberToLatex(Number(node.label)));
    }
    return atom(symbolToLatex(node.label) ?? inputSymbols.get(node.id) ?? textToLatex(node.label ?? node.id));
  }

  if (!expandNamed) {
    const symbol = symbolToLatex(node.label);
    if (symbol) return atom(symbol);
  }

  const edgesBySlot = new Map(graph.inputEdges(node.id).map((edge) => [edge.slot, edge]));
  const operands = Array.from({ length: graph.inputPortCount(node.id) }, (_, slot) => {
    const edge = edgesBySlot.get(slot);
    const source = edge ? graph.getNode(edge.source) : undefined;
    return source ? expressionFor(graph, source, inputSymbols, false) : atom("\\square");
  });

  switch (node.op) {
    case "add":
      return {
        text: operands.map((operand) => parenthesize(operand, PRECEDENCE.additive)).join(" + "),
        precedence: PRECEDENCE.additive,
      };
    case "sub":
      return {
        text: `${parenthesize(operands[0], PRECEDENCE.additive)} - ${parenthesize(operands[1], PRECEDENCE.additive, true)}`,
        precedence: PRECEDENCE.additive,
      };
    case "mul":
      return {
        text: operands.map((operand) => parenthesize(operand, PRECEDENCE.multiplicative)).join(" \\cdot "),
        precedence: PRECEDENCE.multiplicative,
      };
    case "div":
      return atom(`\\frac{${operands[0].text}}{${operands[1].text}}`);
    case "neg":
      return {
        text: `-${parenthesize(operands[0], PRECEDENCE.unary)}`,
        precedence: PRECEDENCE.unary,
      };
    case "exp":
      return atom(`e^{${operands[0].text}}`);
    case "tanh":
      return atom(`\\tanh\\left(${operands[0].text}\\right)`);
    case "relu":
      return atom(`\\operatorname{ReLU}\\left(${operands[0].text}\\right)`);
    default:
      return atom(textToLatex(node.label ?? node.op));
  }
}

export function autogradToLatex(graph: AutogradGraph): string[] {
  const output = graph.getNode(graph.outputId);
  if (!output) return [];

  const reachable = new Set<string>();
  const visit = (id: string) => {
    if (reachable.has(id)) return;
    reachable.add(id);
    for (const edge of graph.inputEdges(id)) visit(edge.source);
  };
  visit(output.id);

  const inputSymbols = fallbackInputSymbols(graph);
  const outputSymbol = symbolToLatex(output.label);
  const outputExpression = expressionFor(graph, output, inputSymbols, true).text;
  const lines = [
    !output.isLeaf && outputSymbol ? `${outputSymbol} = ${outputExpression}` : outputExpression,
  ];

  for (const id of graph.getTopoOrder()) {
    if (id === output.id || !reachable.has(id)) continue;
    const node = graph.getNode(id);
    if (!node || node.isLeaf) continue;
    const symbol = symbolToLatex(node.label);
    if (!symbol) continue;
    lines.push(`${symbol} = ${expressionFor(graph, node, inputSymbols, true).text}`);
  }

  return lines;
}
