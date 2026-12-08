export type AutogradOp =
  | "input"
  | "const"
  | "add"
  | "mul"
  | "sub"
  | "div"
  | "neg"
  | "exp"
  | "ln"
  | "tanh"
  | "relu";

export interface AutogradPosition {
  x: number;
  y: number;
}

export interface AutogradNodeDef {
  id: string;
  op: AutogradOp;
  /** Optional mathematical name; operations with one get a separate LaTeX definition. */
  symbol?: string;
  /** Stored scalar for leaf nodes (input / const). Ignored for operations. */
  value: number;
}

export interface AutogradEdgeDef {
  id: string;
  source: string;
  target: string;
  /**
   * The input port of the target the edge feeds. Snapshots written before
   * operations had ports leave it out: such an edge feeds the port after the
   * ones its target already has.
   */
  slot?: number;
}

export interface AutogradSnapshot {
  nodes: AutogradNodeDef[];
  edges: AutogradEdgeDef[];
  outputId: string;
  positions: Record<string, AutogradPosition>;
}

/** Which way a pass over the graph goes: values, then gradients. */
export type AutogradPass = "forward" | "backward";

/**
 * One step of a pass: every operation node it worked on. A step takes all the
 * nodes that are ready at the same time, so independent operations advance
 * together.
 */
export interface AutogradStep {
  ids: string[];
  pass: AutogradPass;
}

export interface OpSpec {
  symbol: string;
  label: string;
  /** Number of inputs the op accepts. `Infinity` = variadic (n-ary). */
  arity: number;
  /** Whether input order matters (sub, div). Commutative ops (add, mul) do not care. */
  ordered: boolean;
  /** Leaf nodes carry an editable scalar and take no inputs. */
  leaf: boolean;
}

export const OP_SPECS: Record<AutogradOp, OpSpec> = {
  input: { symbol: "x", label: "Variable", arity: 0, ordered: false, leaf: true },
  const: { symbol: "c", label: "Const", arity: 0, ordered: false, leaf: true },
  add: { symbol: "+", label: "Add", arity: Infinity, ordered: false, leaf: false },
  mul: { symbol: "×", label: "Multiply", arity: Infinity, ordered: false, leaf: false },
  sub: { symbol: "−", label: "Subtract", arity: 2, ordered: true, leaf: false },
  div: { symbol: "÷", label: "Divide", arity: 2, ordered: true, leaf: false },
  neg: { symbol: "±", label: "Negate", arity: 1, ordered: false, leaf: false },
  exp: { symbol: "eˣ", label: "Exp", arity: 1, ordered: false, leaf: false },
  ln: { symbol: "ln", label: "Ln", arity: 1, ordered: false, leaf: false },
  tanh: { symbol: "tanh", label: "Tanh", arity: 1, ordered: false, leaf: false },
  relu: { symbol: "relu", label: "ReLU", arity: 1, ordered: false, leaf: false },
};

/** Ops offered in the build palette (excludes the output node, which is implicit). */
export const AUTOGRAD_PALETTE_OPS: AutogradOp[] = [
  "input",
  "const",
  "add",
  "mul",
  "sub",
  "div",
  "exp",
  "ln",
  "tanh",
  "relu",
];
