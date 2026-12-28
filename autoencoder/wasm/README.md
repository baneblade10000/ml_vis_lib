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
pnpm wasm:build:autoencoder                     # → packages/playground/public/autoencoder/wasm
```

The page is static, so the WASM lives under `public/` and is loaded by
`autoencoder/model.js`; it is committed, like the other WASM packages.

## Speed

One training step (batch 128, measured 2026-12): `2×32` 0.45 ms, `2×128` 4.3 ms,
`4×128` 11 ms — about twice as fast as the former JavaScript model, both in node
and in the browser. The kernels are scalar and bound by memory traffic (two loads
and one store per multiply-add), so `-C target-cpu=native` changes nothing; a
further gain needs batched SIMD kernels (points side by side, WASM `f64x2`).

## API

`Model::new(vae, hidden, depth, latent, seed)`, then `train_step`, `encode`
(μ of all points, then σ of all points), `decode`, `evaluate`, `point_kl`.
`examples/train.rs` trains on a dataset from a file and prints the metrics — it
compares the crate with another implementation on the same data.
