import type { LossHistoryPoint } from "@ml-vis/core/cnn";
import { createLiveStore, type LiveStore } from "./liveStore";

/** What the loss chart shows. Replaced on every train-worker tick. */
export type LossChartData = {
  history: LossHistoryPoint[];
  lossTrain: number;
  lossTest: number;
};

export type LossChartStore = LiveStore<LossChartData>;

export function createLossChartStore(): LossChartStore {
  return createLiveStore<LossChartData>({ history: [], lossTrain: 0, lossTest: 0 });
}
