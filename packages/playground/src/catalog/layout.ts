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
/** Masonry: containers flow left → right in rows of four. */
const COLUMNS = 4;
const CONTAINER_GAP = 80;

export const SUBTOPIC_SIZE = { width: SUBTOPIC_WIDTH, height: SUBTOPIC_HEIGHT };
export const CARD_SIZE = { width: CARD_WIDTH, height: CARD_HEIGHT };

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
 * Grid of section containers: each big theme becomes a block, its subtopics
 * and their visualization cards live inside. The root of the knowledge tree
 * is not drawn. Containers flow left → right in fixed-size rows, each row
 * starting below the tallest container of the previous one.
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

  let column = 0;
  let rowY = 0;
  let nextRowY = 0;

  for (const section of sections) {
    if (column === COLUMNS) {
      column = 0;
      rowY = nextRowY;
    }
    const accent = section.accent ?? "#334155";
    const x = column * (containerWidth + CONTAINER_GAP);

    // Stack rows inside the container: a subtopic takes one slot, its cards
    // indent below it, gaps collapse before the bottom padding.
    let cursorY = HEADER_HEIGHT + HEADER_GAP;
    let subtreeViz = 0;
    for (const subtopic of section.children ?? []) {
      // Theory blocks come first: a subtopic reads as text, then as practice.
      const materials = [
        ...(subtopic.theoryIds ?? []).map((id: TheoryId) => ({ kind: "theory" as const, id })),
        ...(subtopic.vizIds ?? []).map((id: VisualizationId) => ({ kind: "viz" as const, id })),
      ];
      subtreeViz += materials.length;
      nodes.push({
        id: subtopic.id,
        containerId: section.id,
        kind: "subtopic",
        accent,
        vizCount: materials.length,
        x: CONTAINER_PAD,
        y: cursorY,
      });
      cursorY += SUBTOPIC_HEIGHT;
      for (const material of materials) {
        if (!resolveCard(material.kind, material.id).exists) continue;
        cursorY += CARD_GAP;
        cards.push({
          ...material,
          nodeId: subtopic.id,
          containerId: section.id,
          accent,
          x: CONTAINER_PAD + CARD_INDENT,
          y: cursorY,
        });
        cursorY += CARD_HEIGHT;
      }
      cursorY += SUBTOPIC_GAP;
    }
    const height = cursorY - SUBTOPIC_GAP + CONTAINER_PAD;

    containers.push({
      id: section.id,
      kind: "section",
      accent,
      vizCount: subtreeViz,
      x,
      y: rowY,
      width: containerWidth,
      height,
    });

    nextRowY = Math.max(nextRowY, rowY + height + CONTAINER_GAP);
    column += 1;
  }

  // Progression edges between containers: attach to the facing borders —
  // left↔right inside a row, bottom→top across rows — so curves run through
  // the gaps instead of over neighbouring containers.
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
