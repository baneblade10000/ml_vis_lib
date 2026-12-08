import { useState } from "react";
import { autogradNodeSymbol, type AutogradGraph } from "@ml-vis/core/autograd";
import { useAutogradMessages } from "./messages";

function fmt(value: number): string {
  if (!Number.isFinite(value)) return "∞";
  return Math.abs(value) < 1 ? value.toFixed(4) : value.toFixed(3);
}

export function AutogradInspector({
  graph,
  version,
  selectedNodeId,
  selectedEdgeId,
  onSetNodeSymbol,
  onSetNodeValue,
  onSetOutput,
  onRemoveNode,
  onRemoveEdge,
}: {
  graph: AutogradGraph;
  version: number;
  selectedNodeId: string | null;
  selectedEdgeId: string | null;
  onSetNodeSymbol: (id: string, symbol: string) => void;
  onSetNodeValue: (id: string, value: number) => void;
  onSetOutput: (id: string) => void;
  onRemoveNode: (id: string) => void;
  onRemoveEdge: (id: string) => void;
}) {
  void version;
  const t = useAutogradMessages();
  // The symbol field mid-edit: a variable may be emptied while typing, and only
  // the committed value (on blur) names the node again.
  const [symbolDraft, setSymbolDraft] = useState<{ id: string; text: string } | null>(null);
  const node = selectedNodeId ? graph.getNode(selectedNodeId) : undefined;
  const edge = selectedEdgeId ? graph.edges.get(selectedEdgeId) : undefined;

  if (!node && !edge) {
    return (
      <div className="nn-network-inspector">
        <div className="nn-network-inspector-empty">{t.inspectorEmpty}</div>
      </div>
    );
  }

  if (edge) {
    return (
      <div className="nn-network-inspector">
        <div className="nn-network-inspector-title">{t.inspectorEdge}</div>
        <div className="nn-network-inspector-row">
          <span className="label">{t.inspectorFrom}</span>
          <span className="value">{graph.getNode(edge.source) ? graph.labelOf(graph.getNode(edge.source)) : edge.source}</span>
        </div>
        <div className="nn-network-inspector-row">
          <span className="label">{t.inspectorTo}</span>
          <span className="value">
            {graph.getNode(edge.target) ? graph.labelOf(graph.getNode(edge.target)) : edge.target} ·{" "}
            {t.inspectorInput.replace("{n}", String(edge.slot + 1))}
          </span>
        </div>
        {graph.hasLocalDer(edge.id) && (
          <div className="nn-network-inspector-row">
            <span className="label">{t.inspectorLocalDer}</span>
            <span className="value">{fmt(edge.localDer)}</span>
          </div>
        )}
        <button type="button" className="nn-btn nn-btn--ghost nn-btn--sm" onClick={() => onRemoveEdge(edge.id)}>
          {t.removeEdge}
        </button>
      </div>
    );
  }

  if (!node) return null;

  const isOutput = graph.outputId === node.id;

  return (
    <div className="nn-network-inspector">
      <div className="nn-network-inspector-title">{graph.labelOf(node)}</div>
      <div className="nn-network-inspector-row">
        <span className="label">{node.isLeaf ? t.inspectorKindArg : t.inspectorKindFn}</span>
        <span className="value">{t.opLabels[node.op]}</span>
      </div>

      <label className="ag-value-field">
        <span className="label">{t.inspectorSymbol}</span>
        <input
          type="text"
          className="nn-select nn-select--dock ag-value-input"
          value={symbolDraft?.id === node.id ? symbolDraft.text : autogradNodeSymbol(node)}
          placeholder={node.op === "input" ? "x" : "x, z, ŷ, α1"}
          onChange={(e) => {
            setSymbolDraft({ id: node.id, text: e.target.value });
            if (node.op !== "input" || e.target.value.trim() !== "") onSetNodeSymbol(node.id, e.target.value);
          }}
          onBlur={() => {
            // A variable cannot stay nameless: an emptied field gets its name back
            if (symbolDraft?.id === node.id && symbolDraft.text.trim() === "") onSetNodeSymbol(node.id, "");
            setSymbolDraft(null);
          }}
          data-testid="autograd-symbol-input"
        />
      </label>

      {node.isLeaf ? (
        <label className="ag-value-field">
          <span className="label">{t.inspectorValue}</span>
          <input
            type="number"
            step="0.1"
            className="nn-select nn-select--dock ag-value-input"
            value={Number.isFinite(node.value) ? node.value : 0}
            onChange={(e) => onSetNodeValue(node.id, Number(e.target.value))}
          />
        </label>
      ) : (
        <div className="nn-network-inspector-row">
          <span className="label">{t.value}</span>
          <span className="value">{graph.isComputed(node.id) ? fmt(node.value) : "—"}</span>
        </div>
      )}

      {graph.hasShownGrad(node.id) && (
        <div className="nn-network-inspector-row">
          <span className="label">{t.grad}</span>
          <span className="value">{fmt(node.grad)}</span>
        </div>
      )}

      {!isOutput && !node.isLeaf && (
        <button type="button" className="nn-btn nn-btn--ghost nn-btn--sm" onClick={() => onSetOutput(node.id)}>
          {t.setAsOutput}
        </button>
      )}
      <button type="button" className="nn-btn nn-btn--ghost nn-btn--sm" onClick={() => onRemoveNode(node.id)}>
        {t.removeNode}
      </button>
    </div>
  );
}
