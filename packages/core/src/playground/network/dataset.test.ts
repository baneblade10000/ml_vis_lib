import { describe, expect, it } from "vitest";
import {
  classifyEllipseData,
  ELLIPSE_AXIS_RATIO,
  ELLIPSE_TILT,
  isDataset2DClassificationId,
  NUM_SAMPLES,
  type Example2D,
} from "./dataset";

/** Coordinates of a point in the ellipse's own frame: u along the long axis, v along the short one. */
function toEllipseFrame(p: Example2D) {
  const cos = Math.cos(ELLIPSE_TILT);
  const sin = Math.sin(ELLIPSE_TILT);
  return { u: p.x * cos + p.y * sin, v: -p.x * sin + p.y * cos };
}

describe("ellipse dataset", () => {
  it("is a classification dataset", () => {
    expect(isDataset2DClassificationId("ellipse")).toBe(true);
  });

  it("nests a filled ellipse inside an elliptical ring", () => {
    const points = classifyEllipseData(NUM_SAMPLES, 0);
    expect(points).toHaveLength(NUM_SAMPLES);
    for (const p of points) {
      const { u, v } = toEllipseFrame(p);
      const scaledRadius = Math.hypot(u, v / ELLIPSE_AXIS_RATIO) / 5;
      if (p.label === 1) expect(scaledRadius).toBeLessThan(0.5);
      else {
        expect(p.label).toBe(-1);
        expect(scaledRadius).toBeGreaterThanOrEqual(0.7);
        expect(scaledRadius).toBeLessThanOrEqual(1);
      }
    }
  });

  it("is strongly elongated along the tilted axis and stays inside the canvas domain", () => {
    const points = classifyEllipseData(NUM_SAMPLES, 0);
    let longAxis = 0;
    let shortAxis = 0;
    for (const p of points) {
      expect(Math.abs(p.x)).toBeLessThanOrEqual(6);
      expect(Math.abs(p.y)).toBeLessThanOrEqual(6);
      const { u, v } = toEllipseFrame(p);
      longAxis = Math.max(longAxis, Math.abs(u));
      shortAxis = Math.max(shortAxis, Math.abs(v));
    }
    // Semi-axes 5 × (5 · ratio); with 500 samples the outer ring reaches close to both.
    expect(longAxis).toBeGreaterThan(4.7);
    expect(shortAxis).toBeLessThanOrEqual(5 * ELLIPSE_AXIS_RATIO);
    expect(longAxis / shortAxis).toBeGreaterThan(0.8 / ELLIPSE_AXIS_RATIO);
  });

  it("keeps a share of both classes at every noise level", () => {
    for (const noise of [0, 0.1, 0.5]) {
      const points = classifyEllipseData(NUM_SAMPLES, noise);
      const inner = points.filter((p) => p.label === 1).length;
      expect(inner).toBeGreaterThan(0);
      expect(inner).toBeLessThan(points.length);
    }
  });
});
