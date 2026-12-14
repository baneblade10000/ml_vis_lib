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
const CONTAINER_PAD = 62;
export const HEADER_HEIGHT = 86;
const HEADER_GAP = 20;
/**
 * Columns by depth: section containers → subtopics → visualization cards.
 * A subtopic row stands CARD_INDENT out on both sides of its cards.
 */
const CARD_WIDTH = 660;
const CARD_HEIGHT = 150;
const CARD_GAP = 14;
export const CARD_INDENT = 26;
const SUBTOPIC_WIDTH = CARD_WIDTH + CARD_INDENT * 2;
const SUBTOPIC_HEIGHT = 86;
const SUBTOPIC_GAP = 20;
/** Gap between section containers, both axes. */
const CONTAINER_GAP = 130;

/**
 * Hand-tuned freeform placement of the section containers — a board of
 * clusters instead of a column grid: dl-architectures sits top-centre,
 * generative to its upper right, dl-intro centre-left with supervised far
 * left, optimization far right with math under it, rl lower-centre,
 * evaluation lower-left and theory at the bottom — mirroring the dependency
 * flow (top → bottom) with wide whitespace between the clusters. The spots
 * are the base positions: a container that outgrows its room is pushed
 * down by resolveOverlaps once its height is measured.
 */
const SECTION_SPOTS: Record<string, { x: number; y: number }> = {
  "dl-architectures": { x: 2438, y: 0 },
  generative: { x: 3702, y: 540 },
  "dl-intro": { x: 1360, y: 758 },
  supervised: { x: 76, y: 1012 },
  optimization: { x: 4670, y: 1446 },
  math: { x: 4670, y: 2792 },
  rl: { x: 2588, y: 3062 },
  evaluation: { x: 1076, y: 2906 },
  theory: { x: 1966, y: 4104 },
};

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
 * Push containers down until none sits on top of another. They keep their x
 * and their top-to-bottom order; the lower one of an overlapping pair moves
 * below the upper one with a gap. Runs on the measured heights, after the
 * column restack — a no-op while the spots still leave each container room.
 */
export function resolveOverlaps<T extends { x: number; y: number; width: number; height: number }>(
  containers: T[],
): T[] {
  const next = [...containers];
  const order = containers
    .map((_, index) => index)
    .sort((a, b) => containers[a].y - containers[b].y || containers[a].x - containers[b].x);
  const placed: number[] = [];
  for (const index of order) {
    const { x, width, height } = next[index];
    let y = next[index].y;
    // Pushing past one container can reach another one further down.
    for (let moved = true; moved; ) {
      moved = false;
      for (const other of placed) {
        const settled = next[other];
        const sharesColumn = x < settled.x + settled.width && settled.x < x + width;
        const touches = y < settled.y + settled.height + CONTAINER_GAP && settled.y < y + height;
        if (sharesColumn && touches) {
          y = settled.y + settled.height + CONTAINER_GAP;
          moved = true;
        }
      }
    }
    if (y !== next[index].y) next[index] = { ...next[index], y };
    placed.push(index);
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
 * Freeform board of section containers: each chapter becomes a block placed
 * at its hand-tuned spot (see SECTION_SPOTS), its subtopics and their
 * visualization cards live inside. The root of the knowledge tree is not
 * drawn. Sections appear in tree order; a section without a spot falls back
 * to a stacked position under the previous one.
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

  // Place each chapter at its hand-tuned spot; the rows and cards were laid
  // out inside while packing. A section without a spot stacks under the
  // previous one at the previous x.
  const count = packed.length;
  let fallbackX = 0;
  let fallbackY = 0;
  for (let index = 0; index < count; index++) {
    const { section, rows, height, vizCount } = packed[index];
    const spot = SECTION_SPOTS[section.id] ?? { x: fallbackX, y: fallbackY };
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
      x: spot.x,
      y: spot.y,
      width: containerWidth,
      height,
    });
    fallbackX = spot.x;
    fallbackY = spot.y + height + CONTAINER_GAP;
  }

  // Progression edges between containers: attach to the facing borders. The
  // dominant axis of the offset picks the pair — horizontal when |dx| ≥ |dy|
  // (right↔left), vertical otherwise (bottom↔top).
  const containerById = new Map(containers.map((c) => [c.id, c]));
  const links: CatalogSectionLink[] = [];
  for (const link of SECTION_LINKS) {
    const from = containerById.get(link.from);
    const to = containerById.get(link.to);
    if (!from || !to) continue;
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    let sourceAnchor: CatalogAnchor;
    let targetAnchor: CatalogAnchor;
    if (Math.abs(dx) >= Math.abs(dy)) {
      [sourceAnchor, targetAnchor] = dx > 0 ? ["right", "left"] : ["left", "right"];
    } else {
      [sourceAnchor, targetAnchor] = dy > 0 ? ["bottom", "top"] : ["top", "bottom"];
    }
    links.push({ source: from.id, target: to.id, sourceAnchor, targetAnchor, accent: from.accent });
  }

  return { containers, nodes, cards, links };
}
