import { describe, expect, it } from "vitest";
import type { CnnConfig } from "../cnn/engine";
import type { PlaygroundConfig } from "../types";
import { CnnTrainClient } from "./CnnTrainClient";
import { MlpTrainClient } from "./MlpTrainClient";
import { NetworkTrainClient } from "./NetworkTrainClient";
import { TrainWorkerClient } from "./TrainWorkerClient";
import type {
  CnnTrainSnapshot,
  CnnTrainWireSnapshot,
  FromTrainWorker,
  LossTail,
  MlpTrainSnapshot,
  NetworkTrainSnapshot,
  TrainSnapshot,
} from "./protocol";
import { FakeWorker } from "./test-helpers/FakeWorker";

function asWorker(w: FakeWorker): Worker {
  return w as unknown as Worker;
}

/**
 * Build an INITIALIZED transport backed by a FakeWorker. The fake acks `init`
 * with a ready snapshot; init must complete because TrainWorkerClient.post is a
 * no-op until the worker is set during init (commands/rebuilds would vanish).
 */
async function makeTransport(readySnapshot: TrainSnapshot): Promise<{
  transport: TrainWorkerClient;
  fake: FakeWorker;
}> {
  const fake = new FakeWorker();
  fake.onPost = (msg) => {
    if ((msg as { type: string }).type === "init") {
      fake.emit({ type: "ready", snapshot: readySnapshot } satisfies FromTrainWorker);
    }
  };
  const transport = new TrainWorkerClient({ createWorker: () => asWorker(fake) });
  await transport.init({});
  return { transport, fake };
}

/** Push a worker→main snapshot tick through the transport. */
function emitTick(fake: FakeWorker, snapshot: TrainSnapshot): void {
  fake.emit({ type: "tick", snapshot } satisfies FromTrainWorker);
}

const cnnSnap = { kind: "cnn" } as unknown as CnnTrainSnapshot;
/** Sparse wire snapshot: only the listed fields, as a play tick posts it. */
const cnnWire = (fields: object): TrainSnapshot =>
  ({ kind: "cnn", ...fields }) as CnnTrainWireSnapshot;
const netSnap = { kind: "network" } as unknown as NetworkTrainSnapshot;
const mlpSnap = { kind: "mlp" } as unknown as MlpTrainSnapshot;

describe("CnnTrainClient", () => {
  it("onTick fires only for cnn snapshots", async () => {
    const { transport, fake } = await makeTransport(cnnSnap);
    const ticks: CnnTrainSnapshot[] = [];
    new CnnTrainClient({ client: transport, onTick: (s) => ticks.push(s) });

    emitTick(fake, netSnap);
    emitTick(fake, mlpSnap);
    expect(ticks).toHaveLength(0);

    emitTick(fake, cnnSnap);
    expect(ticks).toHaveLength(1);
    expect(ticks[0]!.kind).toBe("cnn");
  });

  it("command() delegates name + args to the transport", async () => {
    const { transport, fake } = await makeTransport(cnnSnap);
    const cnn = new CnnTrainClient({ client: transport, onTick: () => {} });
    cnn.command("setDataset", { dataset: "digits" as CnnConfig["dataset"] });
    cnn.command("regenerateData");

    const commands = fake.messages.filter((m) => (m as { type: string }).type === "command");
    expect(commands).toEqual([
      { type: "command", name: "setDataset", args: { dataset: "digits" } },
      { type: "command", name: "regenerateData", args: undefined },
    ]);
  });

  it("rebuild('mode', ...) delegates reason + payload", async () => {
    const { transport, fake } = await makeTransport(cnnSnap);
    const cnn = new CnnTrainClient({ client: transport, onTick: () => {} });
    cnn.rebuild("mode", "1d");
    const rebuilds = fake.messages.filter((m) => (m as { type: string }).type === "rebuild");
    expect(rebuilds).toEqual([{ type: "rebuild", reason: "mode", payload: "1d" }]);
  });

  it("carries fields a tick omitted over from the latest snapshot that had them", async () => {
    const { transport, fake } = await makeTransport(cnnSnap);
    const ticks: CnnTrainSnapshot[] = [];
    const cnn = new CnnTrainClient({ client: transport, onTick: (s) => ticks.push(s) });

    const config = { learningRate: 0.1 } as unknown as CnnConfig;
    const galleryExamples: CnnTrainSnapshot["galleryExamples"] = [];
    const kernels = { conv1: [[0]] };
    emitTick(
      fake,
      cnnWire({ config, layers: [], galleryExamples, galleryPredictions: [0.25], kernels }),
    );
    // A play tick: live values only.
    const tick = cnnWire({ loss: 0.5, probability: 0.75 });
    emitTick(fake, tick);

    // Completed in place — consumers and the getter share the wire object…
    expect(ticks.at(-1)).toBe(tick);
    expect(cnn.snapshot).toBe(tick);
    expect(ticks.at(-1)).toMatchObject({
      loss: 0.5,
      probability: 0.75,
      layers: [],
      galleryPredictions: [0.25],
    });
    // …and an unchanged field keeps its reference, so memoized consumers bail out.
    expect(ticks.at(-1)!.config).toBe(config);
    expect(ticks.at(-1)!.galleryExamples).toBe(galleryExamples);
    expect(ticks.at(-1)!.kernels).toBe(kernels);
  });

  it("loss-tail messages reach onLossTail without touching ticks or snapshot", async () => {
    const { transport, fake } = await makeTransport(cnnSnap);
    const ticks: CnnTrainSnapshot[] = [];
    const tails: LossTail[] = [];
    const cnn = new CnnTrainClient({
      client: transport,
      onTick: (s) => ticks.push(s),
      onLossTail: (t) => tails.push(t),
    });

    const tail: LossTail = {
      type: "loss-tail",
      from: 1190,
      points: [{ epoch: 1190, train: 0.4, test: 0.5 }],
      stats: { epoch: 1191 } as LossTail["stats"],
    };
    fake.emit(tail);

    expect(tails).toEqual([tail]);
    expect(ticks).toHaveLength(0);
    expect(cnn.snapshot).toBe(cnnSnap);
  });

  it("a later full snapshot replaces the carried fields it carries", async () => {
    const { transport, fake } = await makeTransport(cnnSnap);
    const ticks: CnnTrainSnapshot[] = [];
    new CnnTrainClient({ client: transport, onTick: (s) => ticks.push(s) });

    const first = { learningRate: 0.1 } as unknown as CnnConfig;
    const galleryExamples: CnnTrainSnapshot["galleryExamples"] = [];
    emitTick(fake, cnnWire({ config: first, galleryExamples }));
    const second = { learningRate: 0.5 } as unknown as CnnConfig;
    emitTick(fake, cnnWire({ config: second, kernels: {} }));
    emitTick(fake, cnnWire({}));

    expect(ticks.at(-1)!.config).toBe(second);
    expect(ticks.at(-1)!.kernels).toEqual({});
    // Fields the later snapshot left out keep their last value.
    expect(ticks.at(-1)!.galleryExamples).toBe(galleryExamples);
  });
});

describe("NetworkTrainClient", () => {
  it("onTick fires only for network snapshots", async () => {
    const { transport, fake } = await makeTransport(netSnap);
    const ticks: NetworkTrainSnapshot[] = [];
    new NetworkTrainClient({ client: transport, onTick: (s) => ticks.push(s) });

    emitTick(fake, cnnSnap);
    emitTick(fake, mlpSnap);
    expect(ticks).toHaveLength(0);

    emitTick(fake, netSnap);
    expect(ticks).toHaveLength(1);
  });
});

describe("MlpTrainClient", () => {
  it("onTick fires only for mlp snapshots", async () => {
    const { transport, fake } = await makeTransport(mlpSnap);
    const ticks: MlpTrainSnapshot[] = [];
    new MlpTrainClient({ client: transport, onTick: (s) => ticks.push(s) });

    emitTick(fake, cnnSnap);
    emitTick(fake, netSnap);
    expect(ticks).toHaveLength(0);

    emitTick(fake, mlpSnap);
    expect(ticks).toHaveLength(1);
  });

  it("rebuild('reset', config) delegates reason + payload", async () => {
    const { transport, fake } = await makeTransport(mlpSnap);
    const mlp = new MlpTrainClient({ client: transport, onTick: () => {} });
    const cfg = { kind: "cfg" } as unknown as PlaygroundConfig;
    mlp.rebuild("reset", cfg);
    const rebuilds = fake.messages.filter((m) => (m as { type: string }).type === "rebuild");
    expect(rebuilds).toEqual([{ type: "rebuild", reason: "reset", payload: cfg }]);
  });
});
