import { useCallback, useRef, useState } from "react";
import { AUTOGRAD_PRESETS, CompGraphEngine, type AutogradOp, type AutogradPresetId, type CompGraphConfig } from "@ml-vis/core/autograd";
import { AutogradFlowGraph } from "./AutogradFlowGraph";
import { AutogradPalette } from "./AutogradPalette";
import { AutogradInspector } from "./AutogradInspector";
import { AutogradLatexPanel } from "./AutogradLatexPanel";
import { useAutogradMessages } from "./messages";

export interface ComputationalGraphPlaygroundProps {
  initialConfig?: Partial<CompGraphConfig>;
  toolbarStart?: React.ReactNode;
  toolbarEnd?: React.ReactNode;
}

function fmt(value: number): string {
  if (!Number.isFinite(value)) return "∞";
  return Math.abs(value) < 1 ? value.toFixed(4) : value.toFixed(3);
}

export function ComputationalGraphPlayground({
  initialConfig,
  toolbarStart,
  toolbarEnd,
}: ComputationalGraphPlaygroundProps) {
  const engineRef = useRef<CompGraphEngine>(undefined as unknown as CompGraphEngine);
  if (!engineRef.current) {
    engineRef.current = new CompGraphEngine(initialConfig);
  }
  const engine = engineRef.current;
  const t = useAutogradMessages();

  const [version, setVersion] = useState(0);
  const [fitKey, setFitKey] = useState(0);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [preset, setPreset] = useState<AutogradPresetId>(engine.config.preset);
  const addSlotRef = useRef(0);

  const bump = useCallback(() => setVersion((v) => v + 1), []);

  const nextDropPosition = useCallback(() => {
    const n = addSlotRef.current++;
    return { x: 60 + (n % 4) * 130, y: 40 + Math.floor(n / 4) * 90 };
  }, []);

  // A structural/value edit keeps leaf scalars in place but stales every computed
  // value and gradient — all stay hidden until the next pass.
  const afterEdit = useCallback(() => {
    engine.invalidate();
    bump();
  }, [engine, bump]);

  const onAddOp = useCallback(
    (op: AutogradOp) => {
      engine.addPaletteNode(op, nextDropPosition());
      afterEdit();
    },
    [engine, afterEdit, nextDropPosition],
  );

  const onConnect = useCallback(
    (s: string, tId: string, port?: number) => {
      engine.connectNodes(s, tId, port);
      afterEdit();
    },
    [engine, afterEdit],
  );

  const onDropNode = useCallback((kind: string, position: { x: number; y: number }) => {
    addSlotRef.current += 1;
    engine.addPaletteNode(kind as never, position);
    afterEdit();
  }, [engine, afterEdit]);

  const onMoveNode = useCallback((id: string, position: { x: number; y: number }) => {
    engine.setNodePosition(id, position);
  }, [engine]);

  const onRemoveNode = useCallback((id: string) => {
    engine.removeNode(id);
    setSelectedNodeId(null);
    afterEdit();
  }, [engine, afterEdit]);

  const onRemoveEdge = useCallback((id: string) => {
    engine.removeEdge(id);
    setSelectedEdgeId(null);
    afterEdit();
  }, [engine, afterEdit]);

  const onSetNodeSymbol = useCallback((id: string, symbol: string) => {
    engine.setNodeSymbol(id, symbol);
    bump();
  }, [engine, bump]);

  const onSetNodeValue = useCallback((id: string, value: number) => {
    engine.setNodeValue(id, value);
    afterEdit();
  }, [engine, afterEdit]);

  const onSetOutput = useCallback((id: string) => {
    engine.setOutput(id);
    afterEdit();
  }, [engine, afterEdit]);

  const onStep = useCallback(() => {
    engine.runStep();
    bump();
  }, [engine, bump]);

  const onForward = useCallback(() => {
    engine.runForward();
    bump();
  }, [engine, bump]);

  const onBackward = useCallback(() => {
    engine.runBackward();
    bump();
  }, [engine, bump]);

  const onReset = useCallback(() => {
    engine.reset();
    addSlotRef.current = 0;
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
    setFitKey((k) => k + 1);
    bump();
  }, [engine, bump]);

  const onPresetChange = useCallback((next: AutogradPresetId) => {
    engine.loadPreset(next);
    addSlotRef.current = 0;
    setPreset(next);
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
    setFitKey((k) => k + 1);
    bump();
  }, [engine, bump]);

  const presetLabels: Record<AutogradPresetId, string> = {
    empty: t.presetEmpty,
    xent: t.presetXent,
    expr: t.presetExpr,
    neuron: t.presetNeuron,
    sigmoid: t.presetSigmoid,
    hinge: t.presetHinge,
    twolayer: t.presetTwoLayer,
    mlp: t.presetMlp,
  };

  const graph = engine.graph;
  const outputNode = graph.getNode(graph.outputId);
  const nextStep = graph.nextStep;
  const forward = graph.forwardProgress();
  const backward = graph.backwardProgress();
  const stepTitles = { forward: t.stepTitle, backward: t.stepTitleBackward };

  return (
    <div className="nn-playground nn-playground--immersive">
      <div className="nn-immersive-toolbar">
        <div className="nn-toolbar-group nn-toolbar-group--actions">
          {toolbarStart}
          <button type="button" className="nn-btn nn-btn--ghost" onClick={onReset}>
            {t.reset}
          </button>
          <button
            type="button"
            className="nn-btn nn-btn--ghost ag-toolbar-step"
            onClick={onStep}
            disabled={nextStep === null}
            title={nextStep ? stepTitles[nextStep.pass] : t.stepDone}
            data-testid="autograd-step"
          >
            {t.step}
          </button>
          <button type="button" className="nn-btn nn-btn--primary" onClick={onForward}>
            {t.forward}
          </button>
          <button type="button" className="nn-btn nn-btn--secondary" onClick={onBackward}>
            {t.backward}
          </button>
          <label className="network-training-field ag-toolbar-preset">
            <span className="network-training-label">{t.preset}</span>
            <select
              className="nn-select nn-select--dock"
              value={preset}
              onChange={(e) => onPresetChange(e.target.value as AutogradPresetId)}
            >
              {AUTOGRAD_PRESETS.map((id) => (
                <option key={id} value={id}>
                  {presetLabels[id]}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="nn-toolbar-group nn-toolbar-group--params">
          <div className="nn-toolbar-stat">
            <span className="label">{t.forward}</span>
            <span className="value">
              {forward.done} / {forward.total}
            </span>
          </div>
          <div className="nn-toolbar-stat">
            <span className="label">{t.backward}</span>
            <span className="value">
              {backward.done} / {backward.total}
            </span>
          </div>
          <div className="nn-toolbar-stat">
            <span className="label">{t.value}</span>
            <span className="value">
              {outputNode && graph.isComputed(outputNode.id) ? fmt(outputNode.value) : "—"}
            </span>
          </div>
          {toolbarEnd}
        </div>
      </div>

      <div className="nn-immersive-body">
        <AutogradFlowGraph
          graph={graph}
          version={version}
          fitViewKey={`${preset}:${fitKey}`}
          selectedNodeId={selectedNodeId}
          selectedEdgeId={selectedEdgeId}
          onSelectNode={setSelectedNodeId}
          onSelectEdge={setSelectedEdgeId}
          onConnect={onConnect}
          onDropNode={onDropNode}
          onMoveNode={onMoveNode}
          onRemoveNode={onRemoveNode}
          onRemoveEdge={onRemoveEdge}
        >
          <aside className="nn-flow-dock nn-flow-dock--left">
            <AutogradPalette onAddOp={onAddOp} />
            <AutogradInspector
              graph={graph}
              version={version}
                  selectedNodeId={selectedNodeId}
              selectedEdgeId={selectedEdgeId}
              onSetNodeSymbol={onSetNodeSymbol}
              onSetNodeValue={onSetNodeValue}
              onSetOutput={onSetOutput}
              onRemoveNode={onRemoveNode}
              onRemoveEdge={onRemoveEdge}
            />
          </aside>
          <AutogradLatexPanel graph={graph} />
        </AutogradFlowGraph>
      </div>
    </div>
  );
}
