// Writes js_engine.json: what the page's JavaScript engine produced for a
// fixed plan, context and training run, before the engine moved to Rust.
// Run from the repo root: node crates/transformer_blocks/tests/fixtures/make_js_reference.mjs <engine.js>,
// where engine.js is the JavaScript engine from a commit before the move to Rust (it was
// public/tflow/engine.js). The committed fixture is the reference; regenerate only to
// re-derive it, never to make a failing test pass.
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";

const require = createRequire(import.meta.url);
const T = require(process.argv[2]);
const { Model, CATALOG, math } = T;

const types = ["position", "learned", "attention", "ffn", "linear", "norm", "activation", "dropout", "scale", "pool"];
const plan = [];
for (const type of types) {
  const spec = { ...CATALOG.find((item) => item.type === type).defaults, type, name: type };
  if (type === "dropout") spec.rate = 0.25;
  if (type === "scale") spec.factor = 0.5;
  if (type === "attention" || type === "ffn" || type === "linear") spec.residual = true;
  plan.push(spec);
}
const [position, attention] = plan;
// Every kind of block in one chain, the pooling block last so the output is one row.
const chain = [plan[0], plan[2], plan[3], plan[5], plan[6], plan[7], plan[8], plan[4], plan[1], plan[9]];
const vocab = 40, D = 8, seed = 42;
const data = { vocab: Array.from({ length: vocab }, (_, i) => (i < 2 ? ["<PAD>", "<UNK>"][i] : "w" + i)) };
const samples = Array.from({ length: 32 }, (_, k) => ({ ids: [2 + (k * 7) % 30, 3 + (k * 5) % 29, 4 + (k * 3) % 28, 5 + (k * 11) % 27], target: 6 + (k * 13) % 30 }));

const model = new Model(data, chain, D, seed);
const ids = [3, 17, 9, 40 % 30 + 2];
const f = model.forward(ids, { temperature: 1.3 });
const out = {
  plan: chain, vocab: vocab, D, seed, ids, samples,
  weights: model.params.flatMap((p) => p.value.flat()),
  probs: f.probs,
  output: f.output,
  caches: f.caches.map((c) => ({ input: c.input, output: c.output, Q: c.Q, K: c.K, V: c.V, joined: c.joined, A: c.heads?.map((h) => h.A), pre: c.pre, hidden: c.hidden, normalized: c.normalized, mask: c.mask })),
};
// One example on its own: its loss and the gradient of every weight.
const probe = new Model(data, chain, D, seed);
const g = probe.gradients(samples[0].ids, samples[0].target, "ce");
out.oneGradient = { loss: g.loss, grads: [...g.grads.entries()].flatMap(([, value]) => value.flat()) };
model.train(samples.slice(0, 16), { lr: 0.02, batch: 0 });
out.afterFirst = model.params.flatMap((p) => p.value.flat());
out.batchSeed = model.seed;
// The gradient of the first, full-batch step, summed over its examples.
{
  const sum = new Model(data, chain, D, seed);
  const total = new Map(sum.params.map((p) => [p.key, p.value.map((row) => row.map(() => 0))]));
  for (const sample of samples.slice(0, 16)) {
    const g = sum.gradients(sample.ids, sample.target, "ce");
    for (const [value, gradient] of g.grads) {
      const key = sum.params.find((p) => p.value === value).key;
      for (let i = 0; i < gradient.length; i++) for (let j = 0; j < gradient[i].length; j++) total.get(key)[i][j] += gradient[i][j];
    }
  }
  out.batchGradient = [...total.values()].flat(2);
  // Per example: the value at one embedding weight and the norm of its
  // gradient, to find the example where two engines first disagree.
  const path = new Model(data, chain, D, seed);
  out.samplePath = samples.map((sample) => {
    const g = path.gradients(sample.ids, sample.target, "ce");
    const all = [...g.grads.values()].flat(2);
    return [all[25], Math.sqrt(all.reduce((s, v) => s + v * v, 0)), g.loss, path.seed];
  });
}
model.train(samples, { lr: 0.02, batch: 16 });
out.steps = [
  model.params.flatMap((p) => p.value.flat()),
  [...model.moments.values()].flatMap((m) => m.m.flat()),
  [...model.moments.values()].flatMap((m) => m.v.flat()),
];
out.eval = [model.evaluate(samples, "ce"), model.evaluate(samples, "mse")];
out.probsAfter = model.forward(ids).probs;
out.math = Object.keys(math);
writeFileSync(new URL("./js_engine.json", import.meta.url), JSON.stringify(out));
console.log("ok", out.weights.length, "weights");
