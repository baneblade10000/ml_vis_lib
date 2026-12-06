/**
 * Shared message protocol for playground train workers.
 * Worker owns the engine; main thread paints from snapshots.
 */

import type { CnnConfig, FeatureMapSnapshot, TrainingStats } from "../cnn/engine";
import type { LayerKind, LayerShape } from "../cnn/layers/base";
import type { ImageExample, SignalExample } from "../cnn/gallery";
import type { LossHistoryPoint, NetworkPlaygroundConfig } from "../network/engine";
import type { BoundaryTile } from "../network/graph";
import type { PlaygroundConfig, PlaygroundPayload } from "../types";

export type TrainRebuildReason = "topology" | "dataset" | "reset" | "resetWeights" | "mode";

/** Serializable CNN layer row for React Flow (no live Layer instances). */
export interface CnnLayerView {
  id: string;
  kind: LayerKind;
  label: string;
  shape: LayerShape;
  params: number;
  weightMag: number | null;
}

/** Fields of a CNN snapshot that a play / inspect tick may leave out. */
export type CnnCarriedFields =
  | "config"
  | "layers"
  | "galleryExamples"
  | "galleryPredictions"
  | "kernels";

/**
 * CNN snapshot as consumers see it: every field present. Play and inspect
 * ticks omit the {@link CnnCarriedFields} — they only change on a full snapshot
 * (`kernels`: whenever the worker refreshes them) — and `CnnTrainClient` fills
 * them in from the latest snapshot that carried each one, by reference, so a
 * field that did not change keeps its identity across ticks.
 */
export interface CnnTrainSnapshot {
  kind: "cnn";
  config: CnnConfig;
  stats: TrainingStats;
  /** Bounded by the engine: past a cap, epochs are averaged into equal-width buckets. */
  lossHistory: LossHistoryPoint[];
  layers: CnnLayerView[];
  featureMaps: FeatureMapSnapshot[];
  kernels: Record<string, number[][] | number[][][]>;
  galleryExamples: Array<ImageExample | SignalExample>;
  galleryPredictions: number[];
  inspectedExampleIndex: number;
  loss: number;
  probability: number;
}

/**
 * Wire form of {@link CnnTrainSnapshot}: what the worker posts. Full snapshots
 * (ready / rebuilt / pause / step / command) carry every field; play and
 * inspect ticks leave out what did not change. Re-cloning the gallery's pixels
 * on every tick was the larger half of each tick's payload.
 */
export type CnnTrainWireSnapshot = Omit<CnnTrainSnapshot, CnnCarriedFields> &
  Partial<Pick<CnnTrainSnapshot, CnnCarriedFields>>;

export interface NetworkTrainSnapshot {
  kind: "network";
  config: NetworkPlaygroundConfig;
  epoch: number;
  lossTrain: number;
  lossTest: number;
  lossHistory: LossHistoryPoint[];
  /**
   * Paused-size node heatmaps — only sent on full snapshots
   * (ready/rebuilt/pause/step). Play ticks send {@link boundaryTiles} instead:
   * a full-store structural clone per tick was the dominant cost of Play.
   */
  boundary?: Record<string, number[][]>;
  /**
   * Play-density tiles (2D), transferred zero-copy on play ticks. Keyed like
   * {@link boundary}; input-feature nodes are absent (their surfaces are
   * static while training).
   */
  boundaryTiles?: Record<string, BoundaryTile>;
  /** Node id → activation curve samples. */
  curves: Record<string, number[]>;
  targetCurve: number[] | null;
  /** Full graph weights/topology for syncing the main-thread display engine. */
  graphSnapshot: import("../network/graph/types").GraphSnapshot;
  /**
   * Train/test data — only sent on full snapshots (ready/rebuilt/pause/step),
   * NOT on high-frequency ticks. The main-thread engine is the source of truth
   * for data; cloning these every paint tick (≤30 Hz) was pure waste.
   */
  trainData?: Array<{ x: number; y: number; label: number }>;
  testData?: Array<{ x: number; y: number; label: number }>;
}

export interface MlpTrainSnapshot {
  kind: "mlp";
  config: PlaygroundConfig;
  epoch: number;
  playing: boolean;
  payload: PlaygroundPayload;
}

export type TrainSnapshot = CnnTrainWireSnapshot | NetworkTrainSnapshot | MlpTrainSnapshot;

export type ToTrainWorker =
  | { type: "init"; config: unknown }
  | { type: "setConfig"; patch: Record<string, unknown> }
  | { type: "rebuild"; reason: TrainRebuildReason; payload?: unknown }
  | { type: "play"; epochsPerSec: number }
  | { type: "pause" }
  | { type: "step" }
  | { type: "inspect"; exampleIndex?: number }
  | { type: "command"; name: string; args?: unknown }
  | { type: "dispose" };

/**
 * Loss-curve delta, posted from the CNN play loop between snapshot ticks so
 * the chart redraws at display rate instead of tick rate. `from` is an index
 * into the loss-history view sent with the last snapshot: replace the tail
 * from `from` with `points`. The view's epoch buckets are stable, so only the
 * tail ever differs — a bucket-width change sends `from: 0` (a full replace).
 */
export interface LossTail {
  type: "loss-tail";
  from: number;
  points: LossHistoryPoint[];
  stats: TrainingStats;
}

export type FromTrainWorker =
  | { type: "ready"; snapshot: TrainSnapshot }
  | { type: "tick"; snapshot: TrainSnapshot }
  | { type: "rebuilt"; reason: TrainRebuildReason; snapshot: TrainSnapshot }
  | LossTail
  | { type: "error"; message: string };

/** Buffers inside a snapshot that should move (not copy) across postMessage. */
export function snapshotTransferables(snapshot: TrainSnapshot): Transferable[] {
  if (snapshot.kind !== "network" || !snapshot.boundaryTiles) return [];
  return Object.values(snapshot.boundaryTiles)
    .map((tile: BoundaryTile) => tile.data.buffer)
    .filter((buffer): buffer is ArrayBuffer => buffer.byteLength > 0);
}
