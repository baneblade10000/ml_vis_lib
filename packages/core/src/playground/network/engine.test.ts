import { describe, expect, it } from "vitest";
// @ts-expect-error -- core has no Node types; the test runner provides the module.
import { readFileSync } from "node:fs";
import { reduceMatrix } from "../../charts/mini-heatmap";
import { boundaryToGridPoints, computeBoundaries } from "./boundary";
import {
  NUMERIC_NEGATIVE,
  NUMERIC_POSITIVE,
  NUMERIC_ZERO,
  numericScaleGradient,
  rgbToCss,
  scaleInk,
  scaleText,
  valueToRgb,
} from "./colors";
import { CURVE_DENSITY, DENSITY, HEATMAP_PRESETS, NODE_BOUNDARY_DENSITY, PLAY_BOUNDARY_STRIDE, PLAY_DISPLAY_DENSITY } from "./constants";
import { PlaygroundEngine } from "./engine";
import { forwardPropGraph } from "./graph";
import { constructInput } from "./inputs";
import { Activations } from "./nn";

describe("PlaygroundEngine", () => {
  it("trains and reduces loss on circle data", () => {
    const engine = new PlaygroundEngine({ dataset: "circle", networkShape: [4], numHiddenLayers: 1 });
    const initialLoss = engine.lossTrain;
    for (let i = 0; i < 20; i++) engine.step();
    expect(engine.epoch).toBe(20);
    expect(engine.lossTrain).toBeLessThanOrEqual(initialLoss);
    expect(engine.boundary[engine.outputNodeId]).toBeDefined();
  });

  it("trains and reduces loss on ellipse data", () => {
    const engine = new PlaygroundEngine({ dataset: "ellipse", networkShape: [4], numHiddenLayers: 1 });
    const initialLoss = engine.lossTrain;
    for (let i = 0; i < 20; i++) engine.step();
    expect(engine.epoch).toBe(20);
    expect(engine.lossTrain).toBeLessThanOrEqual(initialLoss);
    expect(engine.boundary[engine.outputNodeId]).toBeDefined();
  });

  it("keeps lastGradient after step() so multi-layer edge viz survives loss refresh", () => {
    const engine = new PlaygroundEngine({
      dataset: "circle",
      networkShape: [3, 3],
      numHiddenLayers: 2,
    });
    engine.step();
    const links = engine.graph.getAllLinks();
    expect(links.length).toBeGreaterThan(0);
    const withGrad = links.filter((l) => l.lastGradient !== 0);
    expect(withGrad.length).toBeGreaterThan(0);
    // Both early (into first hidden) and late (into output) edges should retain signal.
    // (Link.dest is typed as the nn.Node base, but the graph stores GraphNodes which
    // carry a `kind` discriminator at runtime.)
    const intoHidden = withGrad.filter(
      (l) => (l.dest as unknown as { kind: string }).kind === "dense",
    );
    const intoOutput = withGrad.filter(
      (l) => (l.dest as unknown as { kind: string }).kind === "output",
    );
    expect(intoHidden.length).toBeGreaterThan(0);
    expect(intoOutput.length).toBeGreaterThan(0);
  });

  it("stores coarse boundary grids for hidden nodes and full res for output", () => {
    const engine = new PlaygroundEngine({ networkShape: [3], numHiddenLayers: 1 });
    const outputId = engine.graph.outputId;
    const hiddenId = [...engine.graph.nodes.keys()].find(
      (id) => id !== "x" && id !== "y" && id !== outputId,
    );
    expect(engine.boundary[outputId].length).toBe(DENSITY);
    expect(hiddenId && engine.boundary[hiddenId].length).toBe(NODE_BOUNDARY_DENSITY);
  });

  it("paused hidden density divides output density; play output divides the paused grid", () => {
    expect(DENSITY % NODE_BOUNDARY_DENSITY).toBe(0);
    expect(DENSITY / PLAY_BOUNDARY_STRIDE).toBe(PLAY_DISPLAY_DENSITY);
  });

  it("heatmap presets keep output/hidden/play grids divisible", () => {
    for (const preset of Object.values(HEATMAP_PRESETS)) {
      expect(preset.output % preset.hidden).toBe(0);
      expect(preset.output % preset.playOutput).toBe(0);
    }
  });

  it("setHeatmapPreset resizes output and hidden boundary stores", () => {
    const engine = new PlaygroundEngine({
      networkShape: [3],
      numHiddenLayers: 1,
      heatmapPreset: "low",
    });
    const outputId = engine.graph.outputId;
    const hiddenId = [...engine.graph.nodes.keys()].find(
      (id) => id !== "x" && id !== "y" && id !== outputId,
    );
    expect(engine.boundary[outputId].length).toBe(HEATMAP_PRESETS.low.output);
    expect(hiddenId && engine.boundary[hiddenId].length).toBe(HEATMAP_PRESETS.low.hidden);
    engine.setHeatmapPreset("medium");
    expect(engine.boundary[outputId].length).toBe(HEATMAP_PRESETS.medium.output);
    expect(hiddenId && engine.boundary[hiddenId].length).toBe(HEATMAP_PRESETS.medium.hidden);
    engine.refreshOutputBoundaryFast();
    engine.refreshHiddenBoundariesFast();
    expect(engine.boundary[outputId].length).toBe(HEATMAP_PRESETS.medium.output);
    expect(hiddenId && engine.boundary[hiddenId].length).toBe(HEATMAP_PRESETS.medium.hidden);
  });

  it("play boundary refresh keeps paused store sizes", () => {
    const engine = new PlaygroundEngine({ networkShape: [3], numHiddenLayers: 1 });
    const outputId = engine.graph.outputId;
    const hiddenId = [...engine.graph.nodes.keys()].find(
      (id) => id !== "x" && id !== "y" && id !== outputId,
    );
    engine.refreshOutputBoundaryFast();
    engine.refreshHiddenBoundariesFast();
    expect(engine.boundary[outputId].length).toBe(DENSITY);
    expect(hiddenId && engine.boundary[hiddenId].length).toBe(NODE_BOUNDARY_DENSITY);
  });

  it("addNeuron fills the new hidden heatmap without a full-resolution sweep", () => {
    const engine = new PlaygroundEngine({ networkShape: [3], numHiddenLayers: 1 });
    engine.addNeuron(0);
    const hidden = [...engine.graph.nodes.values()].filter((n) => n.kind === "dense");
    expect(hidden).toHaveLength(4);
    for (const node of hidden) {
      const grid = engine.boundary[node.id];
      expect(grid.length).toBe(NODE_BOUNDARY_DENSITY);
      expect(grid[0]!.some((v) => Number.isFinite(v))).toBe(true);
    }
    expect(engine.boundary[engine.outputNodeId].length).toBe(DENSITY);
  });

  it("rebuilds boundary keys after applyTopologySnapshot (worker init path)", () => {
    const main = new PlaygroundEngine({ dataset: "circle", networkShape: [4], numHiddenLayers: 1 });
    main.addNeuron(0);
    main.addNeuron(0);
    main.addLayer();
    const snap = main.graph.toSnapshot();
    const worker = new PlaygroundEngine({ dataset: "xor", networkShape: [2], numHiddenLayers: 1 });
    // Simulate the old bug: bootstrap store for a smaller net, then swap topology.
    worker.applyTopologySnapshot(snap, {
      trainData: main.trainData,
      testData: main.testData,
    });
    for (const id of main.graph.nodes.keys()) {
      expect(worker.boundary[id], `missing boundary for ${id}`).toBeDefined();
    }
    expect(worker.boundary[worker.outputNodeId]?.length).toBe(DENSITY);
    expect(worker.trainData).toEqual(main.trainData);
  });

  it("maps boundary values to probabilities in [0, 1]", () => {
    const engine = new PlaygroundEngine();
    const matrix = engine.boundary[engine.outputNodeId];
    const grid = boundaryToGridPoints(matrix, [-6, 6], true);
    expect(grid.length).toBeGreaterThan(0);
    for (const point of grid) {
      expect(point.probability).toBeGreaterThanOrEqual(0);
      expect(point.probability).toBeLessThanOrEqual(1);
    }
  });
});

describe("mini-heatmap helpers", () => {
  it("reduceMatrix averages blocks", () => {
    const matrix = [
      [0, 1],
      [2, 3],
    ];
    expect(reduceMatrix(matrix, 2)[0][0]).toBe(1.5);
  });
});

describe("numeric color scale", () => {
  type Rgb = { r: number; g: number; b: number };
  const dist = (a: Rgb, b: Rgb) => Math.hypot(a.r - b.r, a.g - b.g, a.b - b.b);
  const hex = ({ r, g, b }: Rgb) =>
    `#${[r, g, b].map((c) => c.toString(16).padStart(2, "0")).join("")}`;

  it("maps −1, 0 and +1 to the negative, zero and positive tokens", () => {
    expect(valueToRgb(-1)).toEqual(NUMERIC_NEGATIVE);
    expect(valueToRgb(0)).toEqual(NUMERIC_ZERO);
    expect(valueToRgb(1)).toEqual(NUMERIC_POSITIVE);
  });

  it("blends each side toward the white zero", () => {
    expect(dist(valueToRgb(0.5), NUMERIC_ZERO)).toBeLessThan(dist(NUMERIC_POSITIVE, NUMERIC_ZERO) * 0.4);
    expect(dist(valueToRgb(-0.5), NUMERIC_ZERO)).toBeLessThan(dist(NUMERIC_NEGATIVE, NUMERIC_ZERO) * 0.4);
  });

  it("samples the legend gradient from the same mapping as the canvases", () => {
    expect(numericScaleGradient(3)).toBe(
      `linear-gradient(to right, ${rgbToCss(NUMERIC_NEGATIVE)} 0%, ${rgbToCss(NUMERIC_ZERO)} 50%, ${rgbToCss(NUMERIC_POSITIVE)} 100%)`,
    );
  });

  it("takes the ink with the higher contrast: dark on white and on cyan-blue, white on indigo", () => {
    expect(scaleInk(0)).toBe("#0f172a");
    expect(scaleInk(0.5)).toBe("#0f172a");
    expect(scaleInk(1)).toBe("#0f172a");
    expect(scaleInk(-1)).toBe("#ffffff");
  });

  it("writes a value on a white surface in the saturated token of its side", () => {
    expect(scaleText(-0.01)).toBe(hex(NUMERIC_NEGATIVE));
    expect(scaleText(0.01)).toBe(hex(NUMERIC_POSITIVE));
    expect(scaleText(0)).toBe("#0f172a");
    expect(scaleText(Number.NaN)).toBe("#0f172a");
  });

  it("keeps the playground's token file on the same three scale tokens", () => {
    // The pages in public/ read the scale as custom properties of tokens.css;
    // a canvas here cannot import them, hence the same three constants.
    const css = readFileSync(
      new URL("../../../../../packages/playground/public/tokens.css", import.meta.url),
      "utf8",
    );
    const token = (name: string) =>
      new RegExp(`--scale-${name}:\\s*(#[0-9a-fA-F]{6})`).exec(css)?.[1]?.toLowerCase();
    expect({ negative: token("negative"), zero: token("zero"), positive: token("positive") }).toEqual({
      negative: hex(NUMERIC_NEGATIVE),
      zero: hex(NUMERIC_ZERO),
      positive: hex(NUMERIC_POSITIVE),
    });
  });

  it("keeps the Transformer constructor on that token file: no color of its own, no token missing", () => {
    const publicDir = new URL("../../../../../packages/playground/public/", import.meta.url);
    const read = (file: string) => readFileSync(new URL(file, publicDir), "utf8");
    const definitions = (css: string) => [...css.matchAll(/(--[\w-]+)\s*:/g)].map((match) => match[1]);
    // --font-* and --tint-* are the page's own; every other token is shared.
    const tokens = new Set([...definitions(read("tokens.css")), ...definitions(read("transformer/style.css"))]);
    const files = [
      "transformer-constructor.html",
      "transformer/style.css",
      "transformer/palette.js",
      "constructor/constructor.css",
      "constructor/app.js",
    ];
    for (const file of files) {
      // Comments may name a color; only code has to stay free of one.
      const source = read(file).replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
      // A color written out, as opposed to one assembled from a token.
      expect(source, file).not.toMatch(
        /#[0-9a-fA-F]{3,8}\b|rgba?\(\s*\d[\d.]*\s*(,\s*[\d.]+\s*){2,3}\)|(?<![-\w])(?:white|black)(?![-\w])/,
      );
      for (const [, name] of source.matchAll(/var\((--[\w-]+)/g)) {
        expect(tokens.has(name), `${file}: ${name}`).toBe(true);
      }
    }
  });
});

describe("weight initialization", () => {
  it("zeros init sets all weights and biases to zero", () => {
    const engine = new PlaygroundEngine({ weightInit: "zeros", networkShape: [3], numHiddenLayers: 1 });
    for (const node of engine.graph.nodes.values()) {
      if (node.kind === "input") continue;
      expect(node.bias).toBe(0);
      for (const link of node.inputLinks) {
        expect(link.weight).toBe(0);
      }
    }
  });

  it("setWeightInit re-samples weights and resets epoch", () => {
    const engine = new PlaygroundEngine({ weightInit: "uniform", networkShape: [2], numHiddenLayers: 1 });
    engine.step();
    expect(engine.epoch).toBe(1);
    engine.setWeightInit("zeros");
    expect(engine.config.weightInit).toBe("zeros");
    expect(engine.epoch).toBe(0);
    for (const node of engine.graph.nodes.values()) {
      if (node.kind === "input") continue;
      for (const link of node.inputLinks) {
        expect(link.weight).toBe(0);
      }
    }
  });
});

describe("1D data mode", () => {
  it("builds curve store and trains on gauss1d", () => {
    const engine = new PlaygroundEngine({
      dataMode: "1d",
      problemType: "classification",
      dataset: "gauss1d",
      networkShape: [4],
      numHiddenLayers: 1,
    });
    expect(engine.config.dataMode).toBe("1d");
    expect(Object.keys(engine.curves).length).toBeGreaterThan(0);
    expect(engine.curves[engine.outputNodeId]?.length).toBe(CURVE_DENSITY);
    const initialLoss = engine.lossTrain;
    for (let i = 0; i < 25; i++) engine.step();
    expect(engine.lossTrain).toBeLessThanOrEqual(initialLoss + 1e-6);
  });

  it("setDataMode switches features and datasets", () => {
    const engine = new PlaygroundEngine();
    engine.setDataMode("1d");
    expect(engine.config.enabledFeatures.y).toBe(false);
    expect(engine.config.enabledFeatures.x).toBe(true);
    engine.setProblemType("regression");
    expect(engine.config.dataset).toBe("sine");
    expect(engine.targetCurve?.length).toBe(CURVE_DENSITY);
    engine.setDataMode("2d");
    expect(engine.config.problemType).toBe("regression");
    expect(engine.config.dataset).toBe("sinSin");
    expect(engine.config.enabledFeatures.y).toBe(true);
  });

  it("resetToInitial keeps the active 1D layout", () => {
    const engine = new PlaygroundEngine();
    engine.setDataMode("1d");
    engine.setProblemType("regression");
    engine.setDataset("cubic");
    engine.resetToInitial();
    expect(engine.config.dataMode).toBe("1d");
    expect(engine.config.problemType).toBe("regression");
    expect(engine.config.dataset).toBe("cubic");
  });
});

describe("2D regression", () => {
  it("setProblemType enables sinSin with linear output", () => {
    const engine = new PlaygroundEngine();
    engine.setProblemType("regression");
    expect(engine.config.dataMode).toBe("2d");
    expect(engine.config.dataset).toBe("sinSin");
    expect(engine.graph.getOutputNode().activation).toBe(Activations.LINEAR);
    expect(engine.trainData.every((p) => Number.isFinite(p.label))).toBe(true);
  });

  it("trains on sin(x)·sin(y)", () => {
    const engine = new PlaygroundEngine({
      problemType: "regression",
      dataset: "sinSin",
      networkShape: [8, 8],
      numHiddenLayers: 2,
      learningRate: 0.1,
    });
    const initialLoss = engine.lossTrain;
    for (let i = 0; i < 40; i++) engine.step();
    expect(engine.lossTrain).toBeLessThan(initialLoss);
    // 2x boundary resolution (DENSITY 200→400) makes each step's full boundary
    // refresh ~4x heavier, so this real-training test needs a larger budget.
  }, 20000);
});

describe("regularization", () => {
  it("setRegularization attaches L2 to every link", () => {
    const engine = new PlaygroundEngine({ networkShape: [2], numHiddenLayers: 1 });
    engine.setRegularization("L2");
    expect(engine.config.regularization).toBe("L2");
    expect(engine.graph.regularization).not.toBeNull();
    for (const link of engine.graph.getAllLinks()) {
      expect(link.regularization).toBe(engine.graph.regularization);
    }
  });

  it("strong L1 drives some weights to zero over training", () => {
    const engine = new PlaygroundEngine({
      networkShape: [4],
      numHiddenLayers: 1,
      regularization: "L1",
      regularizationRate: 10,
      learningRate: 0.3,
    });
    for (let i = 0; i < 40; i++) engine.step();
    const deadOrZero = engine.graph.getAllLinks().filter((l) => l.isDead || l.weight === 0);
    expect(deadOrZero.length).toBeGreaterThan(0);
  });
});

describe("computeBoundaries", () => {
  it("returns per-node matrices", () => {
    const engine = new PlaygroundEngine({ networkShape: [3], numHiddenLayers: 1 });
    const boundary = computeBoundaries(engine.network, engine.config.enabledFeatures, 20);
    const outputId = engine.outputNodeId;
    expect(boundary[outputId].length).toBe(20);
    expect(boundary[outputId][0].length).toBe(20);
  });
});

describe("sampleBoundaryTiles", () => {
  it("returns play-density Float32 tiles for output and hidden nodes, skipping input features", () => {
    const engine = new PlaygroundEngine({ networkShape: [3], numHiddenLayers: 1 });
    const preset = engine.heatmap();
    const tiles = engine.sampleBoundaryTiles();
    const outputId = engine.graph.outputId;

    expect(tiles[outputId]).toBeDefined();
    expect(tiles[outputId]!.res).toBe(preset.playOutput);
    expect(tiles[outputId]!.data.length).toBe(preset.playOutput ** 2);

    const hiddenIds = [...engine.graph.nodes.keys()].filter(
      (id) => id !== outputId && engine.graph.nodes.get(id)?.kind !== "input",
    );
    expect(hiddenIds.length).toBeGreaterThan(0);
    for (const id of hiddenIds) {
      expect(tiles[id]).toBeDefined();
      expect(tiles[id]!.res).toBe(preset.playHidden);
      expect(tiles[id]!.data.length).toBe(preset.playHidden ** 2);
    }
    // Input-feature nodes have no tiles — their surfaces are static in Play.
    for (const id of engine.graph.inputIds) {
      expect(tiles[id]).toBeUndefined();
    }
  });

  it("matches forward-prop values at the sampled grid points", () => {
    const engine = new PlaygroundEngine({ networkShape: [3], numHiddenLayers: 1 });
    const tiles = engine.sampleBoundaryTiles();
    const outputId = engine.graph.outputId;
    const res = tiles[outputId]!.res;

    // Corner + center samples, using the same domain mapping as the sampler.
    const domain: [number, number] = [-6, 6];
    const toX = (i: number) => domain[0] + (i / (res - 1)) * (domain[1] - domain[0]);
    const toY = (j: number) => domain[1] - (j / (res - 1)) * (domain[1] - domain[0]);
    for (const [i, j] of [
      [0, 0],
      [res - 1, res - 1],
      [Math.floor(res / 2), Math.floor(res / 2)],
    ]) {
      const input = constructInput(toX(i), toY(j), engine.config.enabledFeatures);
      forwardPropGraph(engine.graph, input, false);
      // Float32 tile storage → ~7 significant digits.
      expect(tiles[outputId]!.data[i! * res + j!]).toBeCloseTo(
        engine.graph.getOutputNode().output,
        6,
      );
    }
  });

  it("does not mutate the paused-size boundary store", () => {
    const engine = new PlaygroundEngine({ networkShape: [3], numHiddenLayers: 1 });
    const before = structuredClone(engine.boundary);
    engine.sampleBoundaryTiles();
    expect(engine.boundary).toEqual(before);
  });
});
