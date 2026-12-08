import { AutogradGraph } from "./graph";
import { AUTOGRAD_PRESETS, buildAutogradPreset, type AutogradPresetId } from "./presets";
import { type AutogradOp, type AutogradPosition, type AutogradStep } from "./types";

export interface CompGraphConfig {
  preset: AutogradPresetId;
}

export const DEFAULT_COMPGRAPH_CONFIG: CompGraphConfig = {
  preset: "expr",
};

/**
 * UI-facing wrapper around {@link AutogradGraph}, mirroring the role of
 * `PlaygroundEngine` for the neural-network layout. Owns the current graph,
 * runs forward/backward on demand, and exposes editing operations used by the
 * builder UI.
 *
 * Values and gradients become known only as a pass computes them: none on load
 * or after an edit, every node that is ready per {@link CompGraphEngine.runStep}
 * (independent ones advance together), all of them on
 * {@link CompGraphEngine.runForward} and {@link CompGraphEngine.runBackward}.
 * `runStep` goes through the forward pass first and, once that is complete,
 * through the backward pass.
 */
export class CompGraphEngine {
  config: CompGraphConfig;
  graph: AutogradGraph;
  private initialPreset: AutogradPresetId;

  constructor(config?: Partial<CompGraphConfig>) {
    this.config = { ...DEFAULT_COMPGRAPH_CONFIG, ...config };
    this.initialPreset = this.config.preset;
    this.graph = buildAutogradPreset(this.config.preset);
  }

  /** Add a palette node at the given canvas position. Leaf nodes get a default value. */
  addPaletteNode(op: AutogradOp, position: AutogradPosition): string {
    const value = op === "const" ? 1 : 0;
    // A variable cannot go nameless: a new one starts as x1, x2, …
    const symbol = op === "input" ? this.freeInputName() : undefined;
    const node = this.graph.addNode(op, { position, value, symbol });
    this.invalidate();
    return node.id;
  }

  /** Connect two nodes through a port of the target; without `port`, the first free one. */
  connectNodes(sourceId: string, targetId: string, port?: number): boolean {
    const edge = this.graph.connect(sourceId, targetId, port);
    if (!edge) return false;
    this.invalidate();
    return true;
  }

  /** Remove every edge from source to target: one source may feed several ports of the same node. */
  disconnectNodes(sourceId: string, targetId: string): boolean {
    const between = [...this.graph.edges.values()].filter((e) => e.source === sourceId && e.target === targetId);
    for (const edge of between) this.graph.removeEdge(edge.id);
    if (!between.length) return false;
    this.invalidate();
    return true;
  }

  removeEdge(edgeId: string): boolean {
    if (!this.graph.edges.has(edgeId)) return false;
    this.graph.removeEdge(edgeId);
    this.invalidate();
    return true;
  }

  removeNode(nodeId: string): boolean {
    if (!this.graph.nodes.has(nodeId)) return false;
    this.graph.removeNode(nodeId);
    this.invalidate();
    return true;
  }

  setNodePosition(nodeId: string, position: AutogradPosition): void {
    this.graph.setPosition(nodeId, position);
  }

  setNodeSymbol(nodeId: string, symbol: string): boolean {
    const node = this.graph.getNode(nodeId);
    if (!node) return false;
    // A variable must keep a name: clearing it gives the next free x-number
    node.symbol = node.op === "input" && !symbol.trim() ? this.freeInputName() : symbol.trim();
    return true;
  }

  /** x1, x2, … — the first the graph's nodes do not use as a symbol. */
  freeInputName(): string {
    const taken = new Set(
      [...this.graph.nodes.values()]
        .filter((node) => node.named)
        .map((node) => node.symbol!.trim().toLowerCase()),
    );
    let index = 1;
    while (taken.has(`x${index}`)) index += 1;
    return `x${index}`;
  }

  /** Update an editable leaf (input / const) scalar; every computed value and gradient goes stale with it. */
  setNodeValue(nodeId: string, value: number): boolean {
    const node = this.graph.getNode(nodeId);
    if (!node || !node.isLeaf || !Number.isFinite(value)) return false;
    node.value = value;
    this.invalidate();
    return true;
  }

  setOutput(nodeId: string): void {
    this.graph.setOutput(nodeId);
    this.invalidate();
  }

  loadPreset(preset: AutogradPresetId): void {
    this.config.preset = preset;
    this.graph = buildAutogradPreset(preset);
  }

  /**
   * Refresh topology after a graph edit and drop every computed value and
   * gradient: nothing is known about the edited graph until the user runs a
   * pass.
   */
  invalidate(): void {
    this.graph.recomputeTopoOrder();
    this.graph.resetPasses();
  }

  /** Run one step of whichever pass is up next; returns it, or null once the forward and backward passes are complete. */
  runStep(): AutogradStep | null {
    return this.graph.step();
  }

  runForward(): void {
    this.graph.recomputeTopoOrder();
    this.graph.forward();
  }

  runBackward(): void {
    this.graph.recomputeTopoOrder();
    this.graph.forward();
    this.graph.backward();
  }

  /** Clears the passes: every computed value and gradient is forgotten, the graph itself stays as edited. */
  reset(): void {
    this.graph.recomputeTopoOrder();
    this.graph.resetPasses();
  }

  /** Brings back the preset the page started with, the current graph discarded. */
  resetToInitial(): void {
    this.config = { ...DEFAULT_COMPGRAPH_CONFIG, preset: this.initialPreset };
    this.graph = buildAutogradPreset(this.initialPreset);
  }
}

export { AUTOGRAD_PRESETS };
export type { AutogradPresetId };
