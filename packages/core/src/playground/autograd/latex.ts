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

  let match = /^([A-Za-z])(?:_?(\d+))?$/.exec(symbol);
  if (match) return withSubscript(match[1], match[2] ?? "");

  match = /^([ŷŶ])(?:_?(\d+))?$/.exec(symbol);
  if (match) return withSubscript(`\\hat{${match[1] === "ŷ" ? "y" : "Y"}}`, match[2] ?? "");

  match = /^([αβγδεθλμπστφωΣ])([A-Za-z]?)(?:_?(\d+))?$/.exec(symbol);
  if (match) {
    const suffix = match[2] ? ` ${match[2]}` : "";
    return withSubscript(`${GREEK[match[1]]}${suffix}`, match[3] ?? "");
  }

  match = /^(out)(?:_?(\d+))?$/.exec(symbol);
  if (match) return withSubscript("\\mathrm{out}", match[2] ?? "");

  return null;
}

function textToLatex(text: string): string {
  const escaped = text.replace(/[\\{}#$%&_]/g, (char) => `\\${char}`);
  return `\\text{${escaped}}`;
}

function explicitSymbolToLatex(symbol: string): string | null {
  const trimmed = symbol.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith("\\")) return trimmed;

  const common = symbolToLatex(trimmed);
  if (common) return common;

  const word = /^([A-Za-z]+)(?:_?(\d+))?$/.exec(trimmed);
  if (word) return withSubscript(`\\mathrm{${word[1]}}`, word[2] ?? "");
  return textToLatex(trimmed);
}

function nodeSymbolToLatex(node: AutogradNode): string | null {
  return node.named ? explicitSymbolToLatex(node.symbol as string) : null;
}

export function autogradNodeSymbol(node: AutogradNode): string {
  return node.symbol ?? "";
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
  for (const node of graph.nodes.values()) {
    if (node.op !== "input" || node.named) continue;
    symbols.set(node.id, `x_{${graph.unnamedInputIndex(node.id) + 1}}`);
  }
  return symbols;
}

function isNegativeConst(node: AutogradNode | undefined): boolean {
  return node?.op === "const" && node.value < 0;
}

/** An unnamed constant is a plain number, not a variable: it leads a product. */
function isNumberFactor(node: AutogradNode | undefined): node is AutogradNode {
  return node?.op === "const" && !node.named && Number.isFinite(node.value);
}

/** A sum whose negative constants fold into the minus: z + (-1) reads as z - 1. */
function addTerms(sources: (AutogradNode | undefined)[], operands: LatexExpression[]): string {
  let out = "";
  sources.forEach((source, index) => {
    if (isNegativeConst(source)) {
      out += index === 0 ? `-${numberToLatex(-(source?.value ?? 0))}` : ` - ${numberToLatex(-(source?.value ?? 0))}`;
    } else {
      const text = parenthesize(operands[index], PRECEDENCE.additive);
      out += index === 0 ? text : ` + ${text}`;
    }
  });
  return out;
}

function expressionFor(
  graph: AutogradGraph,
  node: AutogradNode,
  inputSymbols: Map<string, string>,
  expandNamed: boolean,
): LatexExpression {
  if (node.isLeaf) {
    const symbol = nodeSymbolToLatex(node);
    if (symbol) return atom(symbol);
    if (node.op === "const") return atom(numberToLatex(node.value));
    return atom(inputSymbols.get(node.id) ?? textToLatex(node.id));
  }

  if (!expandNamed) {
    const symbol = nodeSymbolToLatex(node);
    if (symbol) return atom(symbol);
  }

  const edgesBySlot = new Map(graph.inputEdges(node.id).map((edge) => [edge.slot, edge]));
  const sources = Array.from({ length: graph.inputPortCount(node.id) }, (_, slot) => {
    const edge = edgesBySlot.get(slot);
    return edge ? graph.getNode(edge.source) : undefined;
  });
  const operands = sources.map((source) =>
    source ? expressionFor(graph, source, inputSymbols, false) : atom("\\square"),
  );

  switch (node.op) {
    case "add":
      return {
        text: addTerms(sources, operands),
        precedence: PRECEDENCE.additive,
      };
    case "sub": {
      // Subtracting a negative number is a plus: z−(−1) reads as z + 1.
      const subtrahend = sources[1];
      if (isNumberFactor(subtrahend) && subtrahend.value < 0) {
        return {
          text: `${parenthesize(operands[0], PRECEDENCE.additive)} + ${numberToLatex(-subtrahend.value)}`,
          precedence: PRECEDENCE.additive,
        };
      }
      return {
        text: `${parenthesize(operands[0], PRECEDENCE.additive)} - ${parenthesize(operands[1], PRECEDENCE.additive, true)}`,
        precedence: PRECEDENCE.additive,
      };
    }
    case "mul": {
      // A number leads: z·w·2 reads as 2 \cdot z \cdot w, its sign in front (-2 \cdot z);
      // two negatives cancel, so the leading minus appears only when it is odd.
      const numbers = sources.filter(isNumberFactor);
      const negative = numbers.filter((number) => number.value < 0).length % 2 === 1;
      const numberFactors = numbers
        .map((number) => numberToLatex(Math.abs(number.value)))
        // ±1 vanishes unless it is the whole product
        .filter((abs) => abs !== "1");
      const factors = [
        ...numberFactors,
        ...sources
          .filter((source) => !numbers.includes(source as AutogradNode))          .map((source) => parenthesize(operands[sources.indexOf(source)], PRECEDENCE.multiplicative)),
      ];
      const text = factors.length > 0 ? factors.join(" \\cdot ") : "1";
      if (!negative) return { text, precedence: PRECEDENCE.multiplicative };
      return { text: `-${text}`, precedence: PRECEDENCE.unary };
    }
    case "div":
      return atom(`\\frac{${operands[0].text}}{${operands[1].text}}`);
    case "neg":
      return {
        text: `-${parenthesize(operands[0], PRECEDENCE.unary)}`,
        precedence: PRECEDENCE.unary,
      };
    case "exp":
      return atom(`e^{${operands[0].text}}`);
    case "ln":
      return atom(`\\ln\\left(${operands[0].text}\\right)`);
    case "tanh":
      return atom(`\\tanh\\left(${operands[0].text}\\right)`);
    case "relu":
      return atom(`\\operatorname{ReLU}\\left(${operands[0].text}\\right)`);
    default:
      return atom(textToLatex(node.op));
  }
}

/**
 * The node's on-canvas name as LaTeX: an explicit user symbol wins; otherwise
 * the operation reads as its expression over the input names.
 */
export function autogradNodeLatex(graph: AutogradGraph, node: AutogradNode | undefined): string {
  if (!node) return "\\square";
  if (node.symbol !== undefined && node.symbol !== "") {
    return explicitSymbolToLatex(node.symbol) ?? textToLatex(node.symbol);
  }
  if (node.isLeaf) {
    if (node.op === "const") return numberToLatex(node.value);
    if (node.named) return explicitSymbolToLatex(node.symbol as string) ?? textToLatex(node.symbol as string);
    return fallbackInputSymbols(graph).get(node.id) ?? textToLatex(node.id);
  }
  return expressionFor(graph, node, fallbackInputSymbols(graph), true).text;
}

/**
 * A compact denominator name: only an explicit symbol qualifies; an unnamed
 * node has none and falls back to its full expression.
 */
export function autogradNodeDenomLatex(node: AutogradNode | undefined): string | null {
  if (!node) return null;
  if (node.named) return explicitSymbolToLatex(node.symbol as string);
  if (node.op === "const") return "\\mathrm{const}";
  return null;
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
  // An unnamed output goes by "f", so the fraction numerators (∂f/∂…) agree
  // with the definition line in this panel.
  const outputSymbol = nodeSymbolToLatex(output) ?? (output.isLeaf ? null : "f");
  const outputExpression = expressionFor(graph, output, inputSymbols, true).text;
  const lines = [
    !output.isLeaf && outputSymbol ? `${outputSymbol} = ${outputExpression}` : outputExpression,
  ];

  for (const id of graph.getTopoOrder()) {
    if (id === output.id || !reachable.has(id)) continue;
    const node = graph.getNode(id);
    if (!node || node.isLeaf) continue;
    const symbol = nodeSymbolToLatex(node);
    if (!symbol) continue;
    lines.push(`${symbol} = ${expressionFor(graph, node, inputSymbols, true).text}`);
  }

  return lines;
}
