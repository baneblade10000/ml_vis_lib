import { theoryNodeKey } from "./search";

/**
 * Dependencies between individual cards, drawn as thin arrows under the cards
 * in the graph view. «A → B» reads as «B builds on A», like SECTION_LINKS.
 * A card is addressed by its node id: a visualization id, or a theory block
 * as `theory:<id>`. A link whose card is not on the board is not drawn.
 *
 * The cards are opaque, so a link only reads where nothing covers it: keep
 * the pairs inside one section or in neighbouring ones, where the line runs
 * along a container margin or through the gap between two containers. A link
 * across other sections is left to SECTION_LINKS.
 */
export const CARD_LINKS: readonly CardLink[] = [
  { from: "neural-network", to: "approx-playground" },
  { from: "transformer", to: "transformer-constructor" },
  { from: theoryNodeKey("dlbook-ch4-numerical"), to: "gradient-playground" },
];

export interface CardLink {
  from: string;
  to: string;
}

/** A card on the board, in flow coordinates. */
export interface CardLinkBox {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  accent: string;
  dimmed: boolean;
}

/** One drawn link: SVG paths in flow coordinates. */
export interface CardLinkGeometry {
  id: string;
  /** The line. It ends at the border of the target card. */
  path: string;
  /** The filled arrowhead, tip on the end of the line. */
  head: string;
  accent: string;
  /** Neither end is lit by the search. */
  dimmed: boolean;
}

/** How far a link steps into the margin beside the cards of one column. */
const LANE_OFFSET = 27;
const LANE_RADIUS = 14;
/**
 * Control offset of a link between two columns. It grows with the vertical
 * distance, so the line keeps to the space between the columns and enters the
 * card flat instead of diving under the cards above it.
 */
const REACH_MIN = 32;
const REACH_MAX = 160;
const REACH_SPREAD = 6;
const HEAD_LENGTH = 9;
const HEAD_HALF_WIDTH = 3.5;
const HEAD_NOTCH = 3;

type Side = "left" | "right";

interface Point {
  x: number;
  y: number;
}

/** Where a link meets a card. Filled with the point once the slots are known. */
interface End extends Point {
  /** The link enters the card here (otherwise it leaves it). */
  enters: boolean;
  /** Top of the card at the other end — orders the links sharing a side. */
  otherY: number;
}

type Shape = [path: string, head: string];

const n = (value: number) => Math.round(value * 10) / 10;

/**
 * A slim arrowhead pointing along `dir` (+1 right, −1 left), its tip on the
 * card's border.
 */
function arrow(tip: Point, dir: 1 | -1): string {
  const base = tip.x - dir * HEAD_LENGTH;
  const notch = tip.x - dir * HEAD_NOTCH;
  return [
    `M${n(tip.x)} ${n(tip.y)}`,
    `L${n(base)} ${n(tip.y - HEAD_HALF_WIDTH)}`,
    `L${n(notch)} ${n(tip.y)}`,
    `L${n(base)} ${n(tip.y + HEAD_HALF_WIDTH)}`,
    "Z",
  ].join(" ");
}

/** Cards of one column: out to the margin beside them, along it, back in. */
function bracket(from: Point, to: Point): Shape {
  const lane = from.x + LANE_OFFSET;
  const down = to.y >= from.y ? 1 : -1;
  const radius = Math.min(LANE_RADIUS, Math.abs(to.y - from.y) / 2);
  return [
    [
      `M${n(from.x)} ${n(from.y)}`,
      `L${n(lane - radius)} ${n(from.y)}`,
      `Q${n(lane)} ${n(from.y)} ${n(lane)} ${n(from.y + radius * down)}`,
      `L${n(lane)} ${n(to.y - radius * down)}`,
      `Q${n(lane)} ${n(to.y)} ${n(lane - radius)} ${n(to.y)}`,
      `L${n(to.x)} ${n(to.y)}`,
    ].join(" "),
    arrow(to, -1),
  ];
}

/**
 * Cards of two columns: an S-curve between the facing sides. The control
 * points lie on the horizontal through each end, so the line leaves and
 * enters the cards flat and stays between the two columns.
 */
function curve(from: Point, to: Point): Shape {
  const dx = to.x - from.x;
  const reach = Math.min(
    Math.max(REACH_SPREAD * Math.sqrt(Math.abs(to.y - from.y)), REACH_MIN),
    REACH_MAX,
    Math.abs(dx) * 3,
  );
  const c1 = from.x + Math.sign(dx) * reach;
  const c2 = to.x - Math.sign(dx) * reach;
  return [
    `M${n(from.x)} ${n(from.y)} C${n(c1)} ${n(from.y)} ${n(c2)} ${n(to.y)} ${n(to.x)} ${n(to.y)}`,
    arrow(to, dx < 0 ? -1 : 1),
  ];
}

/**
 * Geometry of every link whose both cards are on the board. Cards of one
 * column are linked along the margin beside them, cards of two columns by a
 * curve between their facing sides. Several links on one side of a card get a
 * point each: those leaving the card take its upper part, those entering the
 * lower one.
 */
export function layoutCardLinks(
  links: readonly CardLink[],
  boxes: readonly CardLinkBox[],
): CardLinkGeometry[] {
  const boxById = new Map(boxes.map((box) => [box.id, box]));
  const ends = new Map<CardLinkBox, Map<Side, End[]>>();
  const note = (box: CardLinkBox, side: Side, end: End) => {
    const bySide = ends.get(box) ?? new Map<Side, End[]>();
    const list = bySide.get(side) ?? [];
    list.push(end);
    bySide.set(side, list);
    ends.set(box, bySide);
  };

  const placed: Array<{ link: CardLink; from: CardLinkBox; to: CardLinkBox; out: End; inn: End }> = [];
  for (const link of links) {
    const from = boxById.get(link.from);
    const to = boxById.get(link.to);
    // A folded section or subtopic takes its cards, and their links, off the board.
    if (!from || !to) continue;
    const sameColumn = from.x === to.x && from.width === to.width;
    const fromSide: Side = sameColumn || from.x < to.x ? "right" : "left";
    const toSide: Side = sameColumn ? "right" : from.x < to.x ? "left" : "right";
    const out: End = { x: 0, y: 0, enters: false, otherY: to.y };
    const inn: End = { x: 0, y: 0, enters: true, otherY: from.y };
    note(from, fromSide, out);
    note(to, toSide, inn);
    placed.push({ link, from, to, out, inn });
  }

  for (const [box, bySide] of ends) {
    for (const [side, list] of bySide) {
      list.sort((a, b) => Number(a.enters) - Number(b.enters) || a.otherY - b.otherY);
      list.forEach((end, slot) => {
        end.x = side === "right" ? box.x + box.width : box.x;
        end.y = box.y + (box.height * (slot + 1)) / (list.length + 1);
      });
    }
  }

  return placed.map(({ link, from, to, out, inn }) => {
    const sameColumn = from.x === to.x && from.width === to.width;
    const [path, head] = sameColumn ? bracket(out, inn) : curve(out, inn);
    return {
      id: `${link.from}->${link.to}`,
      path,
      head,
      accent: from.accent,
      dimmed: from.dimmed && to.dimmed,
    };
  });
}
