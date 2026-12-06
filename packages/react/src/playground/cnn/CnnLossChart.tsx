import { memo } from "react";
import { NetworkLossChart } from "../network/NetworkLossChart";
import { useLiveStore } from "./liveStore";
import type { LossChartStore } from "./lossChartStore";

export interface CnnLossChartProps {
  store: LossChartStore;
  title: string;
  trainLabel: string;
  testLabel: string;
}

/** The learning curve, subscribed to worker ticks on its own. */
export const CnnLossChart = memo(function CnnLossChart({
  store,
  title,
  trainLabel,
  testLabel,
}: CnnLossChartProps) {
  const { history, lossTrain, lossTest } = useLiveStore(store);
  return (
    <NetworkLossChart
      history={history}
      title={title}
      trainLabel={trainLabel}
      testLabel={testLabel}
      lossTrain={lossTrain}
      lossTest={lossTest}
    />
  );
});
