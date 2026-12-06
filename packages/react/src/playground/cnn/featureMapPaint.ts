import { useLayoutEffect } from "react";
import { paintAllBoundaries, registerBoundaryPainter } from "../network/boundaryPaint";

/**
 * The convolutional playground reuses the network playground's imperative
 * painter registry (a module-level `Map<nodeId, Set<Painter>>`) rather than
 * duplicating it. These thin wrappers keep call sites within the `cnn/` folder
 * self-documenting while sharing the exact same plumbing.
 */

/** Paint every registered feature-map tile now — once per worker tick. */
export function paintAllFeatureMaps(): void {
  paintAllBoundaries();
}

/**
 * Imperative tile painting. `paint` runs when the tile mounts and whenever it
 * changes (topology, receptive-field selection); a worker tick re-runs it
 * through the registry instead of a re-render, so live pixels never pass
 * through React. Tiles read their values late — at paint time — from the
 * feature-map ref.
 */
export function useTilePainter(layerId: string, paint: () => void): void {
  useLayoutEffect(() => {
    paint();
    return registerBoundaryPainter(layerId, paint);
  }, [layerId, paint]);
}
