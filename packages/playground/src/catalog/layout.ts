import { getTheoryById, type TheoryId } from "../theory";
import { getVisualizationById, type VisualizationId } from "../visualizations";
import { SECTION_LINKS, catalogKnowledgeTree } from "./tree";

export function withAlpha(hex: string, alpha: number): string {
  const value = hex.replace("#", "");
  if (value.length !== 6) return hex;
  const r = parseInt(value.slice(0, 2), 16);
  const g = parseInt(value.slice(2, 4), 16);
  const b = parseInt(value.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export type CatalogNodeKind = "section" | "subtopic";

/** A section rendered as a container block on the canvas. */
export interface CatalogSectionPlacement {
  id: string;
  kind: "section";
  accent: string;
  /** Visualizations in the whole subtree — shown on the container header. */
  vizCount: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * A subtopic placed inside its section container. x/y are relative to the
 * container's top-left corner (React Flow `parentId` children).
 */
export interface CatalogTreePlacement {
  id: string;
  containerId: string;
  kind: "subtopic";
  accent: string;
  /** Number of visualization cards hanging off this node. */
  vizCount: number;
  x: number;
  y: number;
}

/** A card inside its section container, under its subtopic row. */
export interface CatalogCardPlacement {
  kind: "viz" | "theory";
  /** A visualization id or a theory block id. */
  id: string;
  nodeId: string;
  containerId: string;
  accent: string;
  x: number;
  y: number;
}

/** Container border an edge attaches to (handle id on the section node). */
export type CatalogAnchor = "top" | "right" | "bottom" | "left";

/** A progression edge between two section containers. */
export interface CatalogSectionLink {
  source: string;
  target: string;
  sourceAnchor: CatalogAnchor;
  targetAnchor: CatalogAnchor;
  accent: string;
}

export interface CatalogTreeLayout {
  containers: CatalogSectionPlacement[];
  nodes: CatalogTreePlacement[];
  cards: CatalogCardPlacement[];
  links: CatalogSectionLink[];
}

/* Container geometry (keep in sync with network-playground.css). */
const CONTAINER_PAD = 18;
const HEADER_HEIGHT = 46;
const HEADER_GAP = 12;
/** Columns by depth: section containers → subtopics → visualization cards. */
const SUBTOPIC_WIDTH = 300;
const SUBTOPIC_HEIGHT = 46;
const SUBTOPIC_GAP = 12;
const CARD_WIDTH = 268;
const CARD_HEIGHT = 88;
const CARD_GAP = 8;
const CARD_INDENT = 16;
/** Gap between section containers, both axes. */
const CONTAINER_GAP = 80;
/** Number of vertical columns the sections are split into. */
const COLUMNS = 5;

export const SUBTOPIC_SIZE = { width: SUBTOPIC_WIDTH, height: SUBTOPIC_HEIGHT };
export const CARD_SIZE = { width: CARD_WIDTH, height: CARD_HEIGHT };


/**
 * Re-flow containers down their columns after the measured heights replace
 * the estimates: same column (x), same order, each starts below the previous
 * one. Returns the containers whose y changed.
 */
export function restackColumns<T extends { x: number; y: number; height: number }>(
  containers: T[],
): T[] {
  const next = [...containers];
  const columns = new Map<number, number[]>();
  containers.forEach((container, index) => {
    const column = columns.get(container.x);
    if (column) column.push(index);
    else columns.set(container.x, [index]);
  });
  for (const column of columns.values()) {
    column.sort((a, b) => containers[a].y - containers[b].y);
    let y = containers[column[0]].y;
    for (const index of column) {
      const container = containers[index];
      if (container.y !== y) next[index] = { ...container, y };
      y += container.height + CONTAINER_GAP;
    }
  }
  return next;
}

/**
 * Vertical rhythm inside a container, shared with the measured restack in
 * CatalogTopicGraph.tsx: content starts under the header, a card hangs 8px
 * under its row, everything else is 12px apart, pad the bottom.
 */
export const CONTAINER_STACK = {
  contentTop: HEADER_HEIGHT + HEADER_GAP,
  cardGap: CARD_GAP,
  subtopicGap: SUBTOPIC_GAP,
  bottomPad: CONTAINER_PAD,
};

/**
 * Grid of section containers: each chapter becomes a block, its subtopics
 * and their visualization cards live inside. The root of the knowledge tree
 * is not drawn. Chapters flow top → bottom in columns, left → right, the
 * way a multi-column table of contents reads. Columns are contiguous runs
 * of chapters, split so the tallest column is as short as possible.
 */
export function computeKnowledgeTreeLayout(
  resolveCard: (kind: "viz" | "theory", id: string) => { exists: boolean } = (kind, id) => ({
    exists:
      kind === "viz"
        ? getVisualizationById(id as VisualizationId) !== undefined
        : getTheoryById(id) !== undefined,
  }),
): CatalogTreeLayout {
  const containers: CatalogSectionPlacement[] = [];
  const nodes: CatalogTreePlacement[] = [];
  const cards: CatalogCardPlacement[] = [];

  const sections = catalogKnowledgeTree.children ?? [];
  const containerWidth = CONTAINER_PAD * 2 + SUBTOPIC_WIDTH;

  // Stack rows inside the container: a subtopic takes one slot, its cards
  // indent below it, gaps collapse before the bottom padding.
  const packed = sections.map((section) => {
    let cursorY = HEADER_HEIGHT + HEADER_GAP;
    let subtreeViz = 0;
    const rows: Array<{ node: CatalogTreePlacement; cards: CatalogCardPlacement[] }> = [];
    for (const subtopic of section.children ?? []) {
      // Theory blocks come first: a subtopic reads as text, then as practice.
      const materials = [
        ...(subtopic.theoryIds ?? []).map((id: TheoryId) => ({ kind: "theory" as const, id })),
        ...(subtopic.vizIds ?? []).map((id: VisualizationId) => ({ kind: "viz" as const, id })),
      ];
      subtreeViz += materials.length;
      const node: CatalogTreePlacement = {
        id: subtopic.id,
        containerId: section.id,
        kind: "subtopic",
        accent: section.accent ?? "#334155",
        vizCount: materials.length,
        x: CONTAINER_PAD,
        y: cursorY,
      };
      cursorY += SUBTOPIC_HEIGHT;
      const cards: CatalogCardPlacement[] = [];
      for (const material of materials) {
        if (!resolveCard(material.kind, material.id).exists) continue;
        cursorY += CARD_GAP;
        cards.push({
          ...material,
          nodeId: subtopic.id,
          containerId: section.id,
          accent: section.accent ?? "#334155",
          x: CONTAINER_PAD + CARD_INDENT,
          y: cursorY,
        });
        cursorY += CARD_HEIGHT;
      }
      cursorY += SUBTOPIC_GAP;
      rows.push({ node, cards });
    }
    return { section, rows, height: cursorY - SUBTOPIC_GAP + CONTAINER_PAD, vizCount: subtreeViz };
  });

  // Linear partition: cut the chapter sequence into COLUMNS contiguous runs
  // minimising the tallest run. best[k][n] is that minimum for the first n
  // chapters in k columns; the cuts are replayed from `split`.
  const count = packed.length;
  const columnCount = Math.min(COLUMNS, count);
  const prefix = [0];
  for (const item of packed) prefix.push(prefix[prefix.length - 1] + item.height + CONTAINER_GAP);
  const runHeight = (from: number, to: number) => prefix[to] - prefix[from] - CONTAINER_GAP;
  const best: number[][] = Array.from({ length: columnCount + 1 }, () => Array(count + 1).fill(Infinity));
  const split: number[][] = Array.from({ length: columnCount + 1 }, () => Array(count + 1).fill(0));
  best[0][0] = 0;
  for (let k = 1; k <= columnCount; k++) {
    for (let n = k; n <= count; n++) {
      for (let m = k - 1; m < n; m++) {
        const cost = Math.max(best[k - 1][m], runHeight(m, n));
        if (cost < best[k][n]) {
          best[k][n] = cost;
          split[k][n] = m;
        }
      }
    }
  }
  const starts: number[] = [];
  for (let k = columnCount, n = count; k > 0; n = split[k][n], k--) starts.push(split[k][n]);
  starts.reverse();

  for (let column = 0; column < columnCount; column++) {
    const x = column * (containerWidth + CONTAINER_GAP);
    let y = 0;
    for (let index = starts[column]; index < (starts[column + 1] ?? count); index++) {
      const { section, rows, height, vizCount } = packed[index];
      for (const row of rows) {
        nodes.push(row.node);
        for (const card of row.cards) {
            cards.push(card);
        }
      }
      containers.push({
        id: section.id,
        kind: "section",
        accent: section.accent ?? "#334155",
        vizCount,
        x,
        y,
        width: containerWidth,
        height,
      });
      y += height + CONTAINER_GAP;
    }
  }

  // Progression edges between containers: attach to the facing borders —
  // bottom→top inside a column, left↔right across columns.
  const containerById = new Map(containers.map((c) => [c.id, c]));
  const links: CatalogSectionLink[] = [];
  for (const link of SECTION_LINKS) {
    const from = containerById.get(link.from);
    const to = containerById.get(link.to);
    if (!from || !to) continue;
    let sourceAnchor: CatalogAnchor;
    let targetAnchor: CatalogAnchor;
    if (Math.abs(from.y - to.y) < 1) {
      [sourceAnchor, targetAnchor] = to.x > from.x ? ["right", "left"] : ["left", "right"];
    } else {
      [sourceAnchor, targetAnchor] = to.y > from.y ? ["bottom", "top"] : ["top", "bottom"];
    }
    links.push({ source: from.id, target: to.id, sourceAnchor, targetAnchor, accent: from.accent });
  }

  return { containers, nodes, cards, links };
}
