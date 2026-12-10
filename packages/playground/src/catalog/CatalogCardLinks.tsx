import type { CSSProperties } from "react";
import { ViewportPortal } from "@xyflow/react";
import type { CardLinkGeometry } from "./cardLinks";

/**
 * Links between the cards of the board, drawn in React Flow's viewport portal.
 * The portal comes after the nodes in DOM order, so the layer covers the
 * section containers but stays under every card and subtopic row.
 */
export function CatalogCardLinks({ links }: { links: CardLinkGeometry[] }) {
  return (
    <ViewportPortal>
      <svg className="catalog-card-links" aria-hidden="true">
        {links.map((link) => (
          <g
            key={link.id}
            className={`catalog-card-link${link.dimmed ? " is-dimmed" : ""}`}
            style={{ "--link-accent": link.accent } as CSSProperties}
          >
            <path className="catalog-card-link-line" d={link.path} />
            <path className="catalog-card-link-head" d={link.head} />
          </g>
        ))}
      </svg>
    </ViewportPortal>
  );
}
