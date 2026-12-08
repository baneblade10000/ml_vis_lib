# autoencoder

Autoencoder and VAE on planar distributions: Rust CPU, hand-written
forward/backward and Adam. Powers the training of the playground page
`packages/playground/public/autoencoder.html`; the data (Gaussian mixtures)
and the drawing stay in the page's JavaScript.

- encoder `2 → H × depth → (latent | 2·latent)`, decoder `latent → H × depth → 2`;
  `depth` 2 to 4, `latent` 1 to 3 (the ranges offered by the page)
- hidden layers `tanh`, linear output, loss `½‖x − x̂‖²/σₓ² + β·KL(q(z|x) ‖ N(0, I))`

## Build

```bash
cargo test -p autoencoder                       # gradients vs finite differences, convergence
cargo run --release -p autoencoder --example speed -- 128 4 2      # ms per step
pnpm wasm:build:autoencoder                     # → packages/playground/public/autoencoder/wasm
```

The page is static, so the WASM lives under `public/` and is loaded by
`autoencoder/model.js`; it is committed, like the other WASM packages.

## Layout and kernels

- Activations are stored per layer as `[dim * width + point]` (a row per
  neuron, points side by side) and padded to a multiple of 16 points, so one
  point's neighbours sit in the same vector lanes.
- Forward, `d_in` and `∇W` are register-blocked kernels: 16 points × 4 neurons
  at a time (`TILE` × `ROWS`), which keeps the accumulators in registers and
  cuts the loads per multiply-add.
- The WASM build enables `+simd128` (`scripts/build-autoencoder-wasm.sh`), so
  the 16-wide strips compile to `f64x2` lanes.
- `tanh` is a branch-free rational approximation (Padé-like, degree 6/6 in
  `(x/8.3)²`, clamped at ±8.3): max error 3.7e-8, slope at 0 within 1.6e-7.
  It took about half of the step time in the scalar version.
- Batches pass in chunks of 128 points (`CHUNK`), gradients accumulate across
  chunks; the result does not depend on `batch`.

## Speed

One training step (batch 128, measured 2026-12):

| network | JS (former) | Rust, scalar | Rust, batched SIMD |
|---|---|---|---|
| 2×32 | 0.7–1 ms | 0.45 ms | 0.20 ms |
| 2×128 | 9 ms | 4.3 ms | 2.3 ms |
| 4×128 | 21–25 ms | 11 ms | 6.5–6.8 ms |

Native AVX2 gives a further 1.7–1.9×. The redraw (latent heat map, 800 points
through both networks) takes 12 ms for 2×128 and 34 ms for 4×128 in WASM;
while a network trains, the page redraws only every Nth frame, N chosen from
the previous frame's cost (`REDRAW_BUDGET_MS` in `main.js`). On 4×128 the page
now does about 47 steps/s per network, against about 10 with the JS model.

## API

`Model::new(vae, hidden, depth, latent, seed)`, then `train_step`, `encode`
(μ of all points, then σ of all points), `decode`, `evaluate`, `point_kl`.
`examples/train.rs` trains on a dataset from a file and prints the metrics — it
compares the crate with another implementation on the same data.
`examples/speed.rs` times a step and a redraw for both models.
