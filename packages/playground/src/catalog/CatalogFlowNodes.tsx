import { createContext, useContext, useLayoutEffect, useRef } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import { withAlpha, type CatalogAnchor, type CatalogNodeKind } from "./layout";

export interface TreeNodeData extends Record<string, unknown> {
  kind: CatalogNodeKind;
  label: string;
  accent: string;
  /** Subtopics only: a planned branch without cards. */
  ghost: boolean;
  /** Visualizations in the subtree; the header badge for sections. */
  vizCount: number;
  dimmed: boolean;
  matched: boolean;
  /** Tooltip text for planned (empty) branches. */
  ghostHint?: string;
  /** Sections only: the container is folded down to its header band. */
  collapsed?: boolean;
}

export interface VizCardData extends Record<string, unknown> {
  /** Short kind label shown before the title (theory cards only). */
  badge?: string;
  title: string;
  description: string;
  accent: string;
  dimmed: boolean;
  matched: boolean;
  /** The subtopic row this card hangs under — the fold toggle hides it. */
  subtopicId?: string;
}

export type CatalogTreeFlowNode = Node<TreeNodeData, "section" | "subtopic">;
export type CatalogVizFlowNode = Node<VizCardData, "viz">;
export type CatalogTheoryFlowNode = Node<VizCardData, "theory">;

/**
 * Reports the measured height of a section header, in flow pixels. A long
 * title wraps and the header outgrows HEADER_HEIGHT; the rows of the section
 * are positioned from the measured value.
 */
export const HeaderHeightContext = createContext<(sectionId: string, height: number) => void>(
  () => {},
);

const ANCHOR_POSITION: Record<CatalogAnchor, Position> = {
  top: Position.Top,
  right: Position.Right,
  bottom: Position.Bottom,
  left: Position.Left,
};

/**
 * A section container. Its subtopics and cards are separate React Flow nodes
 * parented to this one, so the body stays empty here — only the header band.
 * Hidden handles on every border anchor the progression edges to containers.
 */
export function SectionFlowNode({ id, data }: NodeProps<CatalogTreeFlowNode>) {
  const headRef = useRef<HTMLDivElement>(null);
  const reportHeight = useContext(HeaderHeightContext);
  useLayoutEffect(() => {
    const head = headRef.current;
    if (!head) return;
    const report = () => reportHeight(id, head.offsetHeight);
    report();
    const observer = new ResizeObserver(report);
    observer.observe(head);
    return () => observer.disconnect();
  }, [id, reportHeight]);
  return (
    <div
      className={`catalog-section-node${data.dimmed ? " is-dimmed" : ""}${data.matched ? " is-matched" : ""}`}
      style={
        {
          "--topic-accent": data.accent,
          "--topic-accent-soft": withAlpha(data.accent, 0.13),
        } as React.CSSProperties
      }
    >
      {(["top", "right", "bottom", "left"] as const).map((side) => (
        <Handle
          key={`source-${side}`}
          id={side}
          type="source"
          position={ANCHOR_POSITION[side]}
          className="catalog-graph-handle"
        />
      ))}
      {(["top", "right", "bottom", "left"] as const).map((side) => (
        <Handle
          key={`target-${side}`}
          id={side}
          type="target"
          position={ANCHOR_POSITION[side]}
          className="catalog-graph-handle"
        />
      ))}
      <div ref={headRef} className="catalog-section-head">
        <span className="catalog-node-dot" />
        <span className="catalog-section-node-label">{data.label}</span>
        {data.vizCount > 0 && (
          <span className="catalog-section-node-count">{data.vizCount}</span>
        )}
        <span className={`catalog-section-chevron${data.collapsed ? " is-collapsed" : ""}`}>
          ▾
        </span>
      </div>
    </div>
  );
}

export function SubtopicFlowNode({ data }: NodeProps<CatalogTreeFlowNode>) {
  return (
    <div
      className={`catalog-tree-node catalog-subtopic-node${data.ghost ? " is-ghost" : ""}${data.dimmed ? " is-dimmed" : ""}${data.matched ? " is-matched" : ""}`}
      style={
        {
          "--topic-accent": data.accent,
          "--topic-accent-soft": withAlpha(data.accent, 0.13),
        } as React.CSSProperties
      }
      title={data.ghost ? data.ghostHint : undefined}
    >
      <span className="catalog-subtopic-node-label">{data.label}</span>
      {data.vizCount > 0 && <span className="catalog-subtopic-node-count">{data.vizCount}</span>}
      {data.vizCount > 0 && (
        <span className={`catalog-section-chevron${data.collapsed ? " is-collapsed" : ""}`}>
          ▾
        </span>
      )}
    </div>
  );
}

export function VizFlowNode({ data }: NodeProps<CatalogVizFlowNode>) {
  return (
    <div
      className={`catalog-viz-node${data.matched ? " is-highlighted" : ""}${data.dimmed ? " is-dimmed" : ""}`}
      style={
        {
          "--topic-accent": data.accent,
          "--topic-accent-soft": withAlpha(data.accent, 0.13),
        } as React.CSSProperties
      }
    >
      <h4 className="catalog-viz-node-title">{data.title}</h4>
      <p className="catalog-viz-node-description">{data.description}</p>
    </div>
  );
}

/** A theory block: the same card as a visualization, marked as a PDF document. */
export function TheoryFlowNode({ data }: NodeProps<CatalogTheoryFlowNode>) {
  return (
    <div
      className={`catalog-viz-node catalog-viz-node--theory${data.matched ? " is-highlighted" : ""}${data.dimmed ? " is-dimmed" : ""}`}
    >
      <h4 className="catalog-viz-node-title">
        <span className="catalog-viz-node-badge">{data.badge}</span>
        {data.title}
      </h4>
      <p className="catalog-viz-node-description">{data.description}</p>
    </div>
  );
}

export const catalogNodeTypes = {
  section: SectionFlowNode,
  subtopic: SubtopicFlowNode,
  viz: VizFlowNode,
  theory: TheoryFlowNode,
};
