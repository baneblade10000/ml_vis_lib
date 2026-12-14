import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { useNavigate } from "react-router-dom";
import {
  Background,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  useNodesState,
  useReactFlow,
  useViewport,
  type Edge,
  type NodeChange,
  type Viewport,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useI18n } from "@ml-vis/react";
import { playgroundMessages, usePlaygroundT } from "../i18n";
import { getTheoryById, theoryBlocks, type TheoryId } from "../theory";
import { getVisualizationById, visualizations, type VisualizationId } from "../visualizations";
import { catalogKnowledgeTree, type CatalogTreeNode } from "./tree";
import { conceptCardKey, conceptCards, conceptCardLinks } from "./conceptCards";
import {
  CARD_INDENT,
  CARD_SIZE,
  CONTAINER_STACK,
  HEADER_HEIGHT,
  SUBTOPIC_SIZE,
  computeKnowledgeTreeLayout,
  resolveOverlaps,
  restackColumns,
  withAlpha,
} from "./layout";
import { searchCatalog, theoryNodeKey } from "./search";
import { CARD_LINKS, layoutCardLinks, type CardLink, type CardLinkBox } from "./cardLinks";
import { CatalogCardLinks } from "./CatalogCardLinks";
import {
  HeaderHeightContext,
  catalogNodeTypes,
  type CatalogTheoryFlowNode,
  type CatalogTreeFlowNode,
  type CatalogVizFlowNode,
  type TreeNodeData,
  type VizCardData,
} from "./CatalogFlowNodes";

type CatalogFlowNode = CatalogTreeFlowNode | CatalogVizFlowNode | CatalogTheoryFlowNode;

// CONCEPT BRANCH ONLY: a concept card is addressed by its subtopic id.
const ALL_CARD_LINKS: readonly CardLink[] = CARD_LINKS.concat(
  conceptCardLinks.map((link) => {
    const resolve = (card: string) => (conceptCards[card] ? conceptCardKey(card) : card);
    return { from: resolve(link.from), to: resolve(link.to) };
  }),
);

const MIN_ZOOM = 0.05;
const MAX_ZOOM = 1.5;
const FIT_MAX_ZOOM = 0.9;

/**
 * Thickness and dash length of a section edge, in screen pixels at any zoom:
 * the stroke is drawn unscaled, and the dash is divided by the current zoom.
 */
const EDGE_WIDTH = 10;
const EDGE_DASH = 7;

interface BuiltGraph {
  nodes: CatalogFlowNode[];
  edges: Edge[];
  /** The query is not blank and lit nothing. */
  noMatches: boolean;
  bounds: { minX: number; minY: number; maxX: number; maxY: number };
}

/** Fit viewport for given flow bounds into a container — no DOM measurement needed. */
function viewportForBounds(
  bounds: BuiltGraph["bounds"],
  width: number,
  height: number,
): Viewport {
  if (width <= 0 || height <= 0) return { x: 0, y: 0, zoom: 1 };
  // Rendered boxes run slightly larger than the declared size hints.
  const boundsWidth = Math.max(bounds.maxX - bounds.minX, 1) * 1.1;
  const boundsHeight = Math.max(bounds.maxY - bounds.minY, 1) * 1.2;
  const zoom = Math.min(
    Math.max(Math.min((width - 32) / boundsWidth, (height - 32) / boundsHeight), MIN_ZOOM),
    FIT_MAX_ZOOM,
  );
  return {
    x: 16 + (width - 32 - (bounds.maxX - bounds.minX) * zoom) / 2 - bounds.minX * zoom,
    y: 16 + (height - 32 - (bounds.maxY - bounds.minY) * zoom) / 2 - bounds.minY * zoom,
    zoom,
  };
}

function collectTree(
  node: CatalogTreeNode,
  depth: number,
  visit: (node: CatalogTreeNode, depth: number) => void,
) {
  visit(node, depth);
  for (const child of node.children ?? []) collectTree(child, depth + 1, visit);
}

/**
 * Grid of section containers. Subtopics and cards are React Flow children of
 * their container (`parentId`), so positions are container-relative and
 * dragging a container carries its content along.
 */
function buildGraph(locale: "en" | "ru", query: string): BuiltGraph {
  const messages = playgroundMessages[locale];
  const layout = computeKnowledgeTreeLayout();
  const { searching, matchedNodes, matchedViz, matchedTheory, lit } = searchCatalog(locale, query);

  const labels = new Map<string, string>();
  collectTree(catalogKnowledgeTree, 0, (node) => {
    labels.set(node.id, locale === "ru" ? node.label.ru : node.label.en);
  });

  const vizById = new Map(visualizations.map((viz) => [viz.id, viz]));
  const theoryById = new Map(theoryBlocks.map((block) => [block.id, block]));
  // CONCEPT BRANCH ONLY: a concept card has no page, so searchCatalog does
  // not index it. Match it by its own text, the way the search matches real
  // cards, and light its subtopic and section with it.
  const needle = query.trim().toLowerCase();
  const conceptLit = new Set<string>();
  if (needle.length > 0) {
    for (const placement of layout.nodes) {
      const concept = placement.vizCount === 0 ? conceptCards[placement.id] : undefined;
      if (!concept) continue;
      const hit = [concept.title[locale], concept.description[locale]].some((text) =>
        text.toLowerCase().includes(needle),
      );
      if (hit) {
        conceptLit.add(placement.id);
        conceptLit.add(placement.containerId);
      }
    }
  }
  const isNodeDimmed = (id: string) => searching && !lit.has(id) && !conceptLit.has(id);
  const isCardDimmed = (cardNodeId: string) => searching && !lit.has(cardNodeId);

  const nodes: CatalogFlowNode[] = [];

  for (const container of layout.containers) {
    const data: TreeNodeData = {
      kind: "section",
      label: labels.get(container.id) ?? container.id,
      accent: container.accent,
      ghost: false,
      vizCount: container.vizCount,
      dimmed: isNodeDimmed(container.id),
      matched: searching && matchedNodes.has(container.id),
    };
    nodes.push({
      id: container.id,
      type: "section",
      position: { x: container.x, y: container.y },
      width: container.width,
      height: container.height,
      data,
    });
  }

  for (const placement of layout.nodes) {
    // CONCEPT BRANCH ONLY: a subtopic without a visualization gets a concept
    // card (conceptCards.ts) so the board reads as filled — drop before merging.
    const concept = placement.vizCount === 0 ? conceptCards[placement.id] : undefined;
    const data: TreeNodeData = {
      kind: "subtopic",
      label: labels.get(placement.id) ?? placement.id,
      accent: placement.accent,
      ghost: !concept && placement.vizCount === 0,
      vizCount: concept ? 1 : placement.vizCount,
      dimmed: isNodeDimmed(placement.id),
      matched: searching && (matchedNodes.has(placement.id) || conceptLit.has(placement.id)),
      ghostHint:
        locale === "ru"
          ? "Раздел запланирован — визуализации появятся позже"
          : "Planned branch — visualizations are coming later",
    };
    nodes.push({
      id: placement.id,
      type: "subtopic",
      parentId: placement.containerId,
      extent: "parent",
      draggable: false,
      // Height is measured: React Flow reports it back and the restack pass
      // re-stacks the rows (the declared sizes are estimates only).
      width: SUBTOPIC_SIZE.width,
      position: { x: placement.x, y: placement.y },
      data,
    });
    if (concept) {
      nodes.push({
        id: conceptCardKey(placement.id),
        type: "viz",
        parentId: placement.containerId,
        extent: "parent",
        draggable: false,
        width: CARD_SIZE.width,
        position: { x: placement.x + CARD_INDENT, y: placement.y + SUBTOPIC_SIZE.height },
        data: {
          title: concept.title[locale],
          description: concept.description[locale],
          accent: placement.accent,
          dimmed: isNodeDimmed(placement.id),
          matched: searching && conceptLit.has(placement.id),
          subtopicId: placement.id,
        },
      });
    }
  }

  for (const card of layout.cards) {
    if (card.kind === "viz") {
      const viz = vizById.get(card.id as VisualizationId);
      if (!viz) continue;
      const data: VizCardData = {
        title: messages[viz.titleKey],
        description: messages[viz.descriptionKey],
        accent: card.accent,
        dimmed: isCardDimmed(card.nodeId),
        matched: searching && (matchedViz.has(viz.id) || matchedNodes.has(card.nodeId)),
        subtopicId: card.nodeId,
      };
      nodes.push({
        id: card.id,
        type: "viz",
        parentId: card.containerId,
        extent: "parent",
        draggable: false,
        width: CARD_SIZE.width,
        position: { x: card.x, y: card.y },
        data,
      });
      continue;
    }

    const block = theoryById.get(card.id as TheoryId);
    if (!block) continue;
    const key = theoryNodeKey(block.id);
    const data: VizCardData = {
      badge: messages.theoryBlockLabel,
      title: messages[block.titleKey],
      description: messages[block.descriptionKey],
      accent: card.accent,
      dimmed: isCardDimmed(card.nodeId),
      matched: searching && (matchedTheory.has(key) || matchedNodes.has(card.nodeId)),
      subtopicId: card.nodeId,
    };
    nodes.push({
      id: key,
      type: "theory",
      parentId: card.containerId,
      extent: "parent",
      draggable: false,
      width: CARD_SIZE.width,
      position: { x: card.x, y: card.y },
      data,
    });
  }

  // Progression edges between section containers, dashed and tinted with the
  // source theme's accent. Dimmed when neither end is lit by the search. The
  // dash comes from --edge-dash, which the component keeps in screen pixels.
  const edges: Edge[] = layout.links.map((link) => ({
    id: `${link.source}->${link.target}`,
    source: link.source,
    target: link.target,
    sourceHandle: link.sourceAnchor,
    targetHandle: link.targetAnchor,
    className:
      searching && isNodeDimmed(link.source) && isNodeDimmed(link.target)
        ? "is-dimmed"
        : undefined,
    style: {
      stroke: withAlpha(link.accent, 0.45),
      strokeWidth: EDGE_WIDTH,
      strokeDasharray: "var(--edge-dash)",
      vectorEffect: "non-scaling-stroke",
    },
  }));

  return { nodes, edges, noMatches: searching && lit.size === 0 && conceptLit.size === 0, bounds: computeBoundsFromNodes(nodes) };
}

/**
 * Box of a node on the board: a child is offset by its container. Uses React
 * Flow's measurements when available, declared sizes as the fallback — so it
 * works before the first measurement pass too.
 */
function worldBox(
  node: CatalogFlowNode,
  originById: Map<string, { x: number; y: number }>,
): CardLinkBox {
  const origin = node.parentId ? originById.get(node.parentId) : undefined;
  return {
    id: node.id,
    x: (origin?.x ?? 0) + node.position.x,
    y: (origin?.y ?? 0) + node.position.y,
    width: node.measured?.width ?? node.width ?? CARD_SIZE.width,
    height: node.measured?.height ?? node.height ?? CARD_SIZE.height,
    accent: node.data.accent,
    dimmed: node.data.dimmed,
  };
}

/**
 * World-space footprint of the current nodes: children offset by their
 * container.
 */
function computeBoundsFromNodes(flowNodes: CatalogFlowNode[]): BuiltGraph["bounds"] {
  const originById = new Map(flowNodes.map((node) => [node.id, node.position]));
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const node of flowNodes) {
    // Children hidden by a fold are not on the board.
    if (node.hidden) continue;
    const { x, y, width, height } = worldBox(node, originById);
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x + width);
    maxY = Math.max(maxY, y + height);
  }
  return { minX, minY, maxX, maxY };
}

/** The cards on the board, in flow coordinates. */
function cardBoxes(flowNodes: CatalogFlowNode[]): CardLinkBox[] {
  const originById = new Map(flowNodes.map((node) => [node.id, node.position]));
  const boxes: CardLinkBox[] = [];
  for (const node of flowNodes) {
    // Cards hidden by a fold are not on the board.
    if (node.hidden || (node.type !== "viz" && node.type !== "theory")) continue;
    boxes.push(worldBox(node, originById));
  }
  return boxes;
}

/**
 * Re-stack each container's rows with the heights React Flow measured in the
 * DOM: cards wrap their descriptions, so the declared 88px is an estimate
 * until the first measurement (and again when fonts settle). The canonical
 * order is the current top-to-bottom order; containers are then re-flowed
 * down their columns. Collapsed containers are skipped — they stay folded.
 * Returns null when nothing moved, so the dimension-change handler settles
 * instead of looping.
 */
function stackChildren(
  flowNodes: CatalogFlowNode[],
  collapsedSections: ReadonlySet<string>,
  headerHeights: ReadonlyMap<string, number>,
): CatalogFlowNode[] | null {
  const childHeight = (node: CatalogFlowNode) =>
    node.measured?.height ?? (node.type === "viz" ? CARD_SIZE.height : SUBTOPIC_SIZE.height);

  const indexById = new Map(flowNodes.map((node, index) => [node.id, index]));
  const byParent = new Map<string, CatalogFlowNode[]>();
  for (const node of flowNodes) {
    if (!node.parentId) continue;
    const siblings = byParent.get(node.parentId);
    if (siblings) siblings.push(node);
    else byParent.set(node.parentId, [node]);
  }

  let changed = false;
  const next = [...flowNodes];
  for (const [parentId, children] of byParent) {
    const containerIndex = indexById.get(parentId);
    const container = containerIndex === undefined ? undefined : flowNodes[containerIndex];
    if (!container) continue;
    // A folded container keeps its collapsed height; its children are hidden.
    if (collapsedSections.has(parentId)) continue;
    // Hidden cards (folded subtopics) leave the rhythm; when the subtopic
    // unfolds again the measurement pass re-stacks them.
    const visible = children.filter((child) => !child.hidden);
    const sorted = [...visible].sort(
      (a, b) => a.position.y - b.position.y || a.position.x - b.position.x,
    );
    // A header with a wrapped title is taller than the declared band.
    let cursor =
      (headerHeights.get(parentId) ?? HEADER_HEIGHT) +
      (CONTAINER_STACK.contentTop - HEADER_HEIGHT);
    sorted.forEach((child, index) => {
      if (Math.abs(child.position.y - cursor) > 0.5) {
        next[indexById.get(child.id)!] = {
          ...child,
          position: { ...child.position, y: cursor },
        };
        changed = true;
      }
      cursor += childHeight(child);
      const nextChild = sorted[index + 1];
      if (nextChild) {
        cursor += nextChild.type === "subtopic" ? CONTAINER_STACK.subtopicGap : CONTAINER_STACK.cardGap;
      }
    });
    const height = cursor - CONTAINER_STACK.subtopicGap + CONTAINER_STACK.bottomPad;
    if (container.height === undefined || Math.abs(container.height - height) > 0.5) {
      next[containerIndex!] = { ...container, height };
      changed = true;
    }
  }

  // A container that grew would overlap its neighbours: re-flow the columns
  // with the measured heights, then push apart what still overlaps.
  const containers = resolveOverlaps(
    restackColumns(
      next.map((node, index) => ({ node, index })).filter(({ node }) => node.type === "section").map(({ node, index }) => ({
        index,
        x: node.position.x,
        y: node.position.y,
        width: node.width ?? 0,
        height: node.height ?? 0,
      })),
    ),
  );
  for (const container of containers) {
    const node = next[container.index];
    if (node.position.y !== container.y) {
      next[container.index] = { ...node, position: { ...node.position, y: container.y } };
      changed = true;
    }
  }
  return changed ? next : null;
}

interface CatalogTopicGraphProps {
  query: string;
}

function CatalogTopicGraphInner({ query }: CatalogTopicGraphProps) {
  const { locale } = useI18n();
  const t = usePlaygroundT(locale);
  const navigate = useNavigate();
  const rf = useReactFlow();
  const { zoom } = useViewport();
  const canvasRef = useRef<HTMLDivElement>(null);

  const { nodes: computedNodes, edges: computedEdges, noMatches, bounds: initialBounds } = useMemo(
    () => buildGraph(locale, query),
    [locale, query],
  );

  // Sections folded down to their header band, subtopics folded to a bare
  // row without their cards. Clicking a section or subtopic toggles it.
  const [collapsedIds, setCollapsedIds] = useState<ReadonlySet<string>>(() => new Set());
  const [collapsedSubtopicIds, setCollapsedSubtopicIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const collapsedRef = useRef(collapsedIds);
  collapsedRef.current = collapsedIds;

  // Measured heights of the section headers (see HeaderHeightContext).
  const [headerHeights, setHeaderHeights] = useState<ReadonlyMap<string, number>>(
    () => new Map(),
  );
  const headerHeightsRef = useRef(headerHeights);
  headerHeightsRef.current = headerHeights;
  const reportHeaderHeight = useCallback((sectionId: string, height: number) => {
    setHeaderHeights((prev) =>
      prev.get(sectionId) === height ? prev : new Map(prev).set(sectionId, height),
    );
  }, []);

  // A folded section shrinks to its header band (+ border), a folded
  // subtopic hides the cards hanging under it.
  const displayNodes = useMemo<CatalogFlowNode[]>(() => {
    if (collapsedIds.size === 0 && collapsedSubtopicIds.size === 0) return computedNodes;
    return computedNodes.map((node) => {
      if (node.type === "section" && collapsedIds.has(node.id)) {
        return {
          ...node,
          height: (headerHeights.get(node.id) ?? HEADER_HEIGHT) + 2,
          data: { ...node.data, collapsed: true },
        };
      }
      if (node.type === "subtopic" && collapsedSubtopicIds.has(node.id)) {
        return { ...node, data: { ...node.data, collapsed: true } };
      }
      if (node.type !== "section" && node.type !== "subtopic" && node.parentId) {
        const subtopicId = (node.data as VizCardData).subtopicId;
        if (subtopicId && collapsedSubtopicIds.has(subtopicId)) {
          return { ...node, hidden: true };
        }
      }
      if (node.parentId && collapsedIds.has(node.parentId)) {
        return { ...node, hidden: true };
      }
      return node;
    });
  }, [computedNodes, collapsedIds, collapsedSubtopicIds, headerHeights]);

  const [nodes, setNodes, onNodesChange] = useNodesState<CatalogFlowNode>(displayNodes);
  // A header that grew or shrank moves the rows of its section.
  useEffect(() => {
    setNodes((prev) => stackChildren(prev, collapsedRef.current, headerHeights) ?? prev);
  }, [headerHeights, setNodes]);

  // Links between cards follow the board: a fold, a drag or a search changes
  // the boxes they are drawn from.
  const cardLinks = useMemo(() => layoutCardLinks(ALL_CARD_LINKS, cardBoxes(nodes)), [nodes]);

  // Kept in a ref so the scheduled fit passes read the post-measurement
  // bounds instead of the estimates this render closed over.
  const boundsRef = useRef(initialBounds);

  // The canvas has a known CSS height, so the tree bounds alone determine the
  // fit viewport — React Flow's own fitView would wait for DOM measurement.
  const fitCanvas = useCallback(
    (animated: boolean) => {
      const el = canvasRef.current;
      const width = el?.clientWidth || window.innerWidth - 64;
      const height = el?.clientHeight || Math.min(window.innerHeight * 0.62, 660);
      const viewport = viewportForBounds(boundsRef.current, width, height);
      rf.setViewport(viewport, animated ? { duration: 420 } : undefined);
    },
    [rf],
  );

  // After React Flow measures a node, re-stack the containers so rows fit the
  // real card heights and no content pokes out of a container.
  const handleNodesChange = useCallback(
    (changes: NodeChange<CatalogFlowNode>[]) => {
      onNodesChange(changes);
      if (changes.some((change) => change.type === "dimensions")) {
        setNodes((prev) => {
          const stacked = stackChildren(prev, collapsedRef.current, headerHeightsRef.current);
          if (stacked) boundsRef.current = computeBoundsFromNodes(stacked);
          return stacked ?? prev;
        });
      }
    },
    [onNodesChange, setNodes],
  );

  const initialViewport = useMemo(
    () =>
      viewportForBounds(
        initialBounds,
        typeof window === "undefined" ? 1280 : window.innerWidth - 48,
        typeof window === "undefined" ? 620 : Math.min(window.innerHeight * 0.62, 660),
      ),
    // Only the very first viewport comes from window metrics; effects refine it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  useEffect(() => {
    fitCanvas(false);
    // Late layout settling (fonts, styles) changes the canvas box; re-fit at a
    // few delays instead of relying on ResizeObserver delivery.
    const timers = [100, 400, 1000, 1800].map((delay) =>
      window.setTimeout(() => fitCanvas(false), delay),
    );
    window.addEventListener("resize", handleResize);
    function handleResize() {
      fitCanvas(true);
    }
    return () => {
      timers.forEach((timer) => window.clearTimeout(timer));
      window.removeEventListener("resize", handleResize);
    };
    // Bounds only change with the catalog content, not per render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Recomputed layouts keep dragged positions and measurements; labels
  // refresh on locale change, collapse state reapplies. Stacking runs here
  // too: folding a subtopic hides cards without a dimension change, so the
  // container must compact right away.
  useEffect(() => {
    setNodes((prev) => {
      const prevById = new Map(prev.map((node) => [node.id, node]));
      const merged = displayNodes.map((node) => ({
        ...node,
        position: prevById.get(node.id)?.position ?? node.position,
        measured: prevById.get(node.id)?.measured ?? node.measured,
      }));
      return stackChildren(merged, collapsedRef.current, headerHeightsRef.current) ?? merged;
    });
  }, [displayNodes, setNodes]);

  const onNodeClick = useCallback(
    (_: React.MouseEvent, node: CatalogFlowNode) => {
      if (node.type === "section") {
        // Fold/unfold the container: children hide, the box shrinks to the
        // header band. Drag still works — a click only fires without one.
        setCollapsedIds((prev) => {
          const next = new Set(prev);
          if (next.has(node.id)) next.delete(node.id);
          else next.add(node.id);
          return next;
        });
        return;
      }
      if (node.type === "subtopic") {
        // Fold/unfold the cards hanging under this row.
        setCollapsedSubtopicIds((prev) => {
          const next = new Set(prev);
          if (next.has(node.id)) next.delete(node.id);
          else next.add(node.id);
          return next;
        });
        return;
      }
      if (node.type === "viz") {
        const entry = getVisualizationById(node.id as VisualizationId);
        if (entry) navigate(entry.path);
      } else if (node.type === "theory") {
        const block = getTheoryById(node.id.slice("theory:".length));
        if (block) navigate(block.path);
      }
    },
    [navigate],
  );

  return (
    <div
      className="catalog-graph"
      style={{ "--edge-dash": `${EDGE_DASH / zoom} ${EDGE_DASH / zoom}` } as CSSProperties}
    >
      <div ref={canvasRef} className="catalog-graph-canvas">
        <HeaderHeightContext.Provider value={reportHeaderHeight}>
        <ReactFlow
          nodes={nodes}
          edges={computedEdges}
          nodeTypes={catalogNodeTypes}
          onNodesChange={handleNodesChange}
          onNodeClick={onNodeClick}
          defaultViewport={initialViewport}
          minZoom={MIN_ZOOM}
          maxZoom={MAX_ZOOM}
          nodesConnectable={false}
          elementsSelectable={false}
          zoomOnDoubleClick={false}
          proOptions={{ hideAttribution: true }}
        >
          <Background gap={24} size={1} color="var(--nn-border)" />
          <Controls showInteractive={false} position="bottom-right" />
          <CatalogCardLinks links={cardLinks} />
        </ReactFlow>
        </HeaderHeightContext.Provider>
        {noMatches && <p className="catalog-graph-empty">{t("catalogSearchEmpty")}</p>}
      </div>
    </div>
  );
}

export function CatalogTopicGraph(props: CatalogTopicGraphProps) {
  return (
    <ReactFlowProvider>
      <CatalogTopicGraphInner {...props} />
    </ReactFlowProvider>
  );
}
