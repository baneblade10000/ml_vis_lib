import {
  BaseEdge,
  EdgeLabelRenderer,
  getBezierPath,
  Handle,
  Position,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import {
  autogradNodeHeight,
  autogradPortHandle,
  autogradPortOffset,
  gradColor,
  type AutogradEdgeData,
  type AutogradNodeData,
  type AutogradOp,
  type AutogradStepRole,
} from "./adapter";
import katex from "katex";
import "katex/dist/katex.min.css";
import { useAutogradMessages } from "./messages";

function fmt(value: number): string {
  if (!Number.isFinite(value)) return "∞";
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs >= 1000 || abs < 0.001) return value.toExponential(1);
  return value.toFixed(Math.abs(value) < 1 ? 3 : 2);
}

function nodeClass(base: string, data: AutogradNodeData): string {
  const step = data.step ? ` ag-node--${data.step.state}` : "";
  return `${base}${data.selected ? " selected" : ""}${step}`;
}

/** Tooltip naming what a step does, or will do, to a node. */
function useStepTitle(step: AutogradStepRole | null): string | undefined {
  const t = useAutogradMessages();
  if (!step) return undefined;
  const titles = {
    active: { forward: t.stepActiveForward, backward: t.stepActiveBackward },
    next: { forward: t.stepNextForward, backward: t.stepNextBackward },
  };
  return titles[step.state][step.pass];
}

/** Ink for a gradient label: muted slate on a constant (its ∂ is always 0), crimson elsewhere. */
function gradInk(op: AutogradOp, grad: number): string {
  return op === "const" ? "#94a3b8" : gradColor(grad);
}

/** A single atom (a letter, word, or number) needs no parentheses in a fraction.
    Operators hide both as symbols and as LaTeX commands: \cdot in x_{1} \cdot w_{1}. */
function isAtomLatex(tex: string): boolean {
  return !/[+\u2212\u00b7\u00d7\u00f7/-]|\\(cdot|times|frac|tanh|ln|operatorname|sum)/.test(tex);
}

/** A differential fraction with its value, e.g. ∂f/∂a = 2, typeset by KaTeX. */
function GradFraction({ numerator, denominator, value, color, testId }: {
  numerator: string;
  denominator: string;
  value: string;
  color: string;
  testId: string;
}) {
  const part = (tex: string) => (isAtomLatex(tex) ? tex : `\\left(${tex}\\right)`);
  const tex = `\\frac{\\partial ${part(numerator)}}{\\partial ${part(denominator)}} = ${value}`;
  return (
    <span
      className="ag-node-grad"
      data-testid={testId}
      style={{ color }}
      dangerouslySetInnerHTML={{
        __html: katex.renderToString(tex, { throwOnError: false }),
      }}
    />
  );
}

function NodeBody({ data }: { data: AutogradNodeData }) {
  if (data.isLeaf) {
    return (
      <>
        <div className="ag-node-head">
          <span
            className="ag-node-label"
            title={data.label}
            dangerouslySetInnerHTML={{
              __html: katex.renderToString(data.latexLabel, { throwOnError: false }),
            }}
          />
        </div>
        <div className="ag-node-stats">
          {data.computed && !data.labelIsValue && (
            <span className="ag-node-value" title="value">{fmt(data.value)}</span>
          )}
          {data.showGrad && (
            <GradFraction
              numerator={data.outLabel}
              denominator={data.fracDenom}
              value={fmt(data.grad)}
              color={gradInk(data.op, data.grad)}
              testId="autograd-grad"
            />
          )}
        </div>
      </>
    );
  }
  // The symbol badge sits on the left, vertically centred between the input
  // ports; the name and the numbers stay in a column to its right.
  return (
    <>
      <span className="ag-node-symbol">{data.symbol}</span>
      <div className="ag-node-content">
        <div className="ag-node-head">
          <span
            className="ag-node-label"
            title={data.label}
            dangerouslySetInnerHTML={{
              __html: katex.renderToString(data.latexLabel, { throwOnError: false }),
            }}
          />
        </div>
        <div className="ag-node-stats">
          {data.computed && !data.labelIsValue && (
            <span className="ag-node-value" title="value">{fmt(data.value)}</span>
          )}
          {data.showGrad && (
            <GradFraction
              numerator={data.outLabel}
              denominator={data.fracDenom}
              value={fmt(data.grad)}
              color={gradInk(data.op, data.grad)}
              testId="autograd-grad"
            />
          )}
        </div>
      </div>
    </>
  );
}

export function LeafFlowNode({ data }: NodeProps<Node<AutogradNodeData>>) {
  const stepTitle = useStepTitle(data.step);
  return (
    <div className={nodeClass(`ag-node ag-node--leaf ag-node--${data.op}`, data)} title={stepTitle}>
      <NodeBody data={data} />
      <Handle type="source" position={Position.Right} className="ag-handle" />
    </div>
  );
}

/** A node's input ports down its left side, at the positions the adapter declares for them. */
function InputPorts({ ports }: { ports: boolean[] }) {
  return (
    <>
      {ports.map((fed, port) => (
        <Handle
          key={port}
          type="target"
          position={Position.Left}
          id={autogradPortHandle(port)}
          className={fed ? "ag-handle" : "ag-handle ag-port--empty"}
          style={{ top: `${autogradPortOffset(ports.length, port) * 100}%` }}
        />
      ))}
    </>
  );
}

/** An operation node: as tall as its ports need, with a source handle unless it is the output. */
function OperationNode({ data, sink = false }: { data: AutogradNodeData; sink?: boolean }) {
  const stepTitle = useStepTitle(data.step);
  return (
    <div
      className={nodeClass(sink ? "ag-node ag-node--op ag-node--sink" : "ag-node ag-node--op", data)}
      style={{ minHeight: autogradNodeHeight(data.inputPorts.length) }}
      title={stepTitle}
    >
      <InputPorts ports={data.inputPorts} />
      <NodeBody data={data} />
      {!sink && <Handle type="source" position={Position.Right} className="ag-handle" />}
    </div>
  );
}

export function OpFlowNode({ data }: NodeProps<Node<AutogradNodeData>>) {
  return <OperationNode data={data} />;
}

export function SinkFlowNode({ data }: NodeProps<Node<AutogradNodeData>>) {
  return <OperationNode data={data} sink />;
}

export const autogradNodeTypes = {
  leaf: LeafFlowNode,
  op: OpFlowNode,
  sink: SinkFlowNode,
};

function edgeFmt(value: number): string {
  if (!Number.isFinite(value)) return "∞";
  const abs = Math.abs(value);
  if (abs >= 1000 || (abs < 0.001 && abs > 0)) return value.toExponential(1);
  return value.toFixed(2);
}

export function AutogradFlowEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  selected,
  data,
}: EdgeProps<Edge<AutogradEdgeData>>) {
  const [path, labelX, labelY] = getBezierPath({
    sourceX,
    sourceY,
    targetX,
    targetY,
    sourcePosition,
    targetPosition,
  });
  const sourceLabel = data?.sourceLabel ?? "x";
  const targetLabel = data?.targetLabel ?? "f";
  const localDer = data?.localDer ?? 0;
  const hasLocalDer = data?.hasLocalDer ?? false;
  const stepInput = data?.stepInput ?? false;

  return (
    <>
      <BaseEdge
        id={id}
        path={path}
        style={{
          stroke: selected ? "#4f46e5" : stepInput ? "var(--nn-crimson)" : "#94a3b8",
          strokeWidth: selected || stepInput ? 2.5 : 1.75,
        }}
      />
      {hasLocalDer && localDer !== 0 && (
        <EdgeLabelRenderer>
          <div
            className="ag-edge-label"
            style={{
              transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
            }}
          >
            <span
              className="ag-node-grad"
              style={{ color: "var(--nn-crimson)" }}
              dangerouslySetInnerHTML={{
                __html: katex.renderToString(
                  `\\frac{\\partial ${isAtomLatex(targetLabel) ? targetLabel : `\\left(${targetLabel}\\right)`}}{\\partial ${isAtomLatex(sourceLabel) ? sourceLabel : `\\left(${sourceLabel}\\right)`}} = ${edgeFmt(localDer)}`,
                  { throwOnError: false },
                ),
              }}
            />
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}

export const autogradEdgeTypes = {
  autograd: AutogradFlowEdge,
};
