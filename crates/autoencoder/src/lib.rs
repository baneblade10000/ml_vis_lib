//! Autoencoder and VAE on planar distributions: Rust CPU, hand-written
//! forward/backward and Adam.
//!
//! The data (Gaussian mixtures) and the drawing stay in the page's JavaScript;
//! this crate is the part that runs thousands of times per session.
//!
//! Everything is computed a batch at a time. Inside the buffers a batch is
//! stored measurement-major — `value[dim * width + point]` — so that the inner
//! loops walk contiguous memory and vectorise.

#[cfg(feature = "wasm")]
mod wasm;

use std::iter::once;

/// Bounds of `log σ²`; outside them the gradient is zeroed, so σ neither
/// vanishes nor grows without limit.
const LOG_VAR_MIN: f64 = -9.0;
const LOG_VAR_MAX: f64 = 4.0;

const B1: f64 = 0.9;
const B2: f64 = 0.999;
const EPS_ADAM: f64 = 1e-8;
const MAX_HIDDEN: usize = 1024;
/// Points per pass when a whole set is encoded or decoded.
const CHUNK: usize = 128;

/* ---------- mulberry32 and the standard normal (same as the page) ---------- */

/// mulberry32: a 32-bit state, a uniform number in [0, 1).
fn next_random(state: &mut u32) -> f64 {
    *state = state.wrapping_add(0x6d2b79f5);
    let mut t = *state;
    t = (t ^ (t >> 15)).wrapping_mul(t | 1);
    t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 0x61));
    f64::from(t ^ (t >> 14)) / 4294967296.0
}

/// Standard normal by the Box–Muller transform; `u` and `v` are redrawn at 0.
fn randn(state: &mut u32) -> f64 {
    let mut u = 0.0;
    let mut v = 0.0;
    while u == 0.0 {
        u = next_random(state);
    }
    while v == 0.0 {
        v = next_random(state);
    }
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

/// `tanh` as a branch-free rational approximation — one division and a dozen
/// fused multiply-adds instead of a library call, so that it vectorises with
/// the rest of the kernel. For `|x| < 8.3`: `tanh(x) ≈ x·N(t²)/D(t²)` with
/// `t = x/8.3`; beyond, tanh differs from ±1 by less than 1.3e-7 and the
/// argument is clamped. Maximum absolute error 3.8e-8 inside the range (a
/// weighted least-squares fit, degree 6 over degree 6, in the variable t).
const TANH_CLAMP: f64 = 8.3;
const TANH_NUM: [f64; 6] = [
    3.46607993991825958e-02, 2.94174048932646703e-01, 3.34185915791046728e-01,
    -2.48115810838874101e-01, -2.41543253501937449e-01, -2.34275319109152544e-02,
];
const TANH_DEN: [f64; 7] = [
    3.46608048457511947e-02, 1.09010065779107812e+00, 3.43401277017091244e+00,
    3.83696718938401904e-01, -2.84168506770717633e+00, -8.37310112836190279e-01,
    -1.90220232219513417e-02,
];

#[inline]
fn fast_tanh(x: f64) -> f64 {
    let x = x.clamp(-TANH_CLAMP, TANH_CLAMP);
    let t = x * (1.0 / TANH_CLAMP);
    let z = t * t;
    let poly = |c: &[f64]| c.iter().rev().fold(0.0, |acc, &k| acc * z + k);
    x * poly(&TANH_NUM) / poly(&TANH_DEN)
}

/// Points per tile and rows per block of the blocked kernels: a block holds
/// `ROWS × TILE` accumulators in registers for the whole inner loop, so a value
/// of the input is loaded once per `ROWS` multiply-adds. Every buffer is a
/// multiple of `TILE` points wide.
const TILE: usize = 16;
const ROWS: usize = 4;

/// `acc[r] += k · a` for every row of the block.
#[inline(always)]
fn add_scaled<const N: usize>(acc: &mut [[f64; N]; ROWS], a: &[f64; N], k: [f64; ROWS]) {
    for (r, row) in acc.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = k[r] * a[j] + *v;
        }
    }
}

/// Block `(r0..r0 + ROWS, t0..t0 + TILE)` of `out = Σ_k coef(k, r) · input[k]`:
/// `input` is `[k][width]`, `out` is `[rows][width]`, the full block lies
/// the buffers; a block that runs past `rows` computes the missing rows on
/// the last row's coefficients and drops them.
#[inline(always)]
fn combine(input: &[f64], out: &mut [f64], width: usize, rows: usize, r0: usize, t0: usize, k_count: usize, coef: impl Fn(usize, usize) -> f64) {
    let mut acc = [[0.0; TILE]; ROWS];
    let last = rows - 1;
    for k in 0..k_count {
        let a: &[f64; TILE] = input[k * width + t0..][..TILE].try_into().unwrap();
        let c = [coef(k, r0), coef(k, (r0 + 1).min(last)), coef(k, (r0 + 2).min(last)), coef(k, (r0 + 3).min(last))];
        add_scaled(&mut acc, a, c);
    }
    for (r, row) in acc.iter().enumerate() {
        if r0 + r < rows {
            out[(r0 + r) * width + t0..][..TILE].copy_from_slice(row);
        }
    }
}

/// Block `(r0..r0 + ROWS, t0..t0 + TILE)` of the outer product
/// `acc[r][t] += a[r][t] · b[t]`, summed over the points of the tile.
#[inline(always)]
fn outer(a: &[f64], b: &[f64], width: usize, r0: usize, rows: usize, t0: usize, out: &mut [[f64; TILE]; ROWS]) {
    let b: &[f64; TILE] = b[t0..][..TILE].try_into().unwrap();
    for (r, row) in out.iter_mut().enumerate().take(rows) {
        let a: &[f64; TILE] = a[(r0 + r) * width + t0..][..TILE].try_into().unwrap();
        for j in 0..TILE {
            row[j] = a[j] * b[j] + row[j];
        }
    }
}

/// `v *= 1 − a²` elementwise.
#[inline]
fn tanh_grad(v: &mut [f64], a: &[f64]) {
    for (v, &x) in v.iter_mut().zip(a) {
        *v *= 1.0 - x * x;
    }
}

/* ---------- Multilayer perceptron: tanh inside, linear output ---------- */

/// A fully connected layer: `w` is `in × out` row by row (`w[i·out + o]`),
/// `b` is the bias; `gw`/`gb` hold the accumulated gradient of a batch,
/// `mw`/`vw`/`mb`/`vb` are the Adam moments.
struct Layer {
    out_dim: usize,
    w: Vec<f64>,
    b: Vec<f64>,
    gw: Vec<f64>,
    gb: Vec<f64>,
    mw: Vec<f64>,
    vw: Vec<f64>,
    mb: Vec<f64>,
    vb: Vec<f64>,
}

impl Layer {
    fn new(in_dim: usize, out_dim: usize, state: &mut u32) -> Self {
        // Xavier initialisation for tanh with the 5/3 gain: without the gain the
        // signal fades with depth and a 4 × 128 net trains with loss jumps.
        let std = (5.0 / 3.0) * (1.0 / in_dim as f64).sqrt();
        let w = (0..in_dim * out_dim).map(|_| randn(state) * std).collect();
        Self {
            out_dim,
            w,
            b: vec![0.0; out_dim],
            gw: vec![0.0; in_dim * out_dim],
            gb: vec![0.0; out_dim],
            mw: vec![0.0; in_dim * out_dim],
            vw: vec![0.0; in_dim * out_dim],
            mb: vec![0.0; out_dim],
            vb: vec![0.0; out_dim],
        }
    }

    fn in_dim(&self) -> usize {
        self.w.len() / self.out_dim
    }

    /// Writes the output of the layer into `out`; `input` is `[in][width]`,
    /// `out` is `[out][width]`. Every layer but the last of a network ends in tanh.
    fn forward(&self, input: &[f64], out: &mut [f64], width: usize, tanh: bool) {
        let (id, od) = (self.in_dim(), self.out_dim);
        for o0 in (0..od).step_by(ROWS) {
            for t0 in (0..width).step_by(TILE) {
                combine(input, out, width, od, o0, t0, id, |i, o| self.w[i * od + o]);
            }
            for o in o0..(o0 + ROWS).min(od) {
                let acc = &mut out[o * width..][..width];
                for v in acc.iter_mut() {
                    *v += self.b[o];
                    if tanh {
                        *v = fast_tanh(*v);
                    }
                }
            }
        }
    }

    /// Adds the gradients of the loss w.r.t. this layer's parameters and
    /// writes the derivative w.r.t. its input into `d_in`; `input` is
    /// `[in][width]`, `d_out` is `[out][width]`.
    fn backward(&mut self, input: &[f64], d_out: &[f64], d_in: &mut [f64], width: usize, tanh: bool) {
        let (id, od) = (self.in_dim(), self.out_dim);
        for (g, d) in self.gb.iter_mut().zip(d_out.chunks_exact(width)) {
            *g += d.iter().sum::<f64>();
        }
        // d_in[i] = Σ_o w[i, o] · d_out[o], and gw[i, o] = Σ_points input[i] · d_out[o].
        for i0 in (0..id).step_by(ROWS) {
            for t0 in (0..width).step_by(TILE) {
                combine(d_out, d_in, width, id, i0, t0, od, |o, i| self.w[i * od + o]);
            }
            for i in i0..(i0 + ROWS).min(id) {
                let acc = &mut d_in[i * width..][..width];
                if tanh {
                    tanh_grad(acc, &input[i * width..][..width]);
                }
            }
            for o in 0..od {
                let mut acc = [[0.0; TILE]; ROWS];
                for t0 in (0..width).step_by(TILE) {
                    outer(input, &d_out[o * width..], width, i0, (id - i0).min(ROWS), t0, &mut acc);
                }
                for (r, row) in acc.iter().enumerate() {
                    if i0 + r < id {
                        self.gw[(i0 + r) * od + o] += row.iter().sum::<f64>();
                    }
                }
            }
        }
    }

    fn zero_grads(&mut self) {
        self.gw.iter_mut().for_each(|g| *g = 0.0);
        self.gb.iter_mut().for_each(|g| *g = 0.0);
    }

    fn adam_step(&mut self, lr: f64, batch: f64, c1: f64, c2: f64) {
        for (p, g, m, v) in [
            (&mut self.w, &self.gw, &mut self.mw, &mut self.vw),
            (&mut self.b, &self.gb, &mut self.mb, &mut self.vb),
        ] {
            for i in 0..p.len() {
                let gi = g[i] / batch;
                m[i] = B1 * m[i] + (1.0 - B1) * gi;
                v[i] = B2 * v[i] + (1.0 - B2) * gi * gi;
                p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + EPS_ADAM);
            }
        }
    }
}

struct Mlp {
    layers: Vec<Layer>,
    /// Activations: `acts[l]` is the input of layer `l`, the last is the output.
    acts: Vec<Vec<f64>>,
    /// `d[l]` takes the derivative w.r.t. `acts[l]`; `d[0]` is a scratch slot.
    d: Vec<Vec<f64>>,
    /// Rows of every buffer: at least [`CHUNK`], or the last training batch.
    width: usize,
}

impl Mlp {
    fn new(sizes: &[usize], state: &mut u32) -> Self {
        let layers: Vec<Layer> = sizes.windows(2).map(|pair| Layer::new(pair[0], pair[1], state)).collect();
        let acts = sizes.iter().map(|&n| vec![0.0; n * Self::tiles(CHUNK)]).collect();
        let d = sizes.iter().map(|&n| vec![0.0; n * Self::tiles(CHUNK)]).collect();
        Self { layers, acts, d, width: Self::tiles(CHUNK) }
    }

    /// Index of the output buffer in `acts` and `d` (they hold one more
    /// entry than there are layers).
    fn last(&self) -> usize {
        self.layers.len()
    }

    /// Rounds a width up to a whole number of tiles.
    fn tiles(width: usize) -> usize {
        width.div_ceil(TILE) * TILE
    }

    /// Makes the buffers `width` rows wide; they never shrink.
    fn fit(&mut self, width: usize) {
        let width = Self::tiles(width);
        if width <= self.width {
            return;
        }
        let sizes: Vec<usize> = once(self.layers[0].in_dim()).chain(self.layers.iter().map(|l| l.out_dim)).collect();
        for (l, &n) in sizes.iter().enumerate() {
            self.acts[l] = vec![0.0; n * width];
            self.d[l] = vec![0.0; n * width];
        }
        self.width = width;
    }

    /// Runs the network on `[in][width]` of the `self.width`-wide buffers.
    fn forward(&mut self, input: &[f64]) {
        self.acts[0].copy_from_slice(input);
        let last = self.layers.len() - 1;
        for l in 0..self.layers.len() {
            let (before, after) = self.acts.split_at_mut(l + 1);
            self.layers[l].forward(&before[l], &mut after[0], self.width, l < last);
        }
    }

    /// Adds the parameter gradients for the derivative `d_top` (`[out][width]`)
    /// w.r.t. the output of the network.
    fn backward(&mut self, d_top: &[f64]) {
        let last = self.last();
        let width = self.width;
        self.d[last].copy_from_slice(d_top);
        for l in (0..self.layers.len()).rev() {
            // The input of every layer but the first passed through tanh.
            let (d_in, d_out) = self.d.split_at_mut(l + 1);
            self.layers[l].backward(&self.acts[l], &d_out[0], &mut d_in[l], width, l > 0);
        }
    }
}

/* ---------- Model ---------- */

/// Scratch of one pass: the points (`[2][width]`), the code, the noise, the
/// clamped σ and the derivatives at the outputs of both networks.
struct Buffers {
    x: Vec<f64>,
    z: Vec<f64>,
    eps: Vec<f64>,
    s: Vec<f64>,
    d_top: Vec<f64>,
    dxh: Vec<f64>,
}

/// An autoencoder or a VAE: the encoder is `2 → H × depth → (latent | 2·latent)`,
/// the decoder is `latent → H × depth → 2`, where `latent` is the dimension of
/// the code and `depth` the number of hidden layers of `hidden` neurons each.
/// The encoder of a VAE outputs μ and log σ² for every dimension of the code;
/// the encoder of an AE outputs the code z itself.
pub struct Model {
    vae: bool,
    latent: usize,
    enc: Mlp,
    dec: Mlp,
    buf: Buffers,
    /// Number of Adam updates made.
    step: u32,
    t: u32,
    /// Draws the batch indices and the reparameterisation noise.
    rng: u32,
}

impl Model {
    /// `depth` is 2 to 4, `latent` is 1 to 3 — the ranges offered by the page.
    pub fn new(vae: bool, hidden: usize, depth: usize, latent: usize, seed: u32) -> Result<Self, String> {
        if hidden == 0 || hidden > MAX_HIDDEN {
            return Err(format!("hidden must be 1..={MAX_HIDDEN}, got {hidden}"));
        }
        if !(2..=4).contains(&depth) {
            return Err(format!("depth must be 2..=4, got {depth}"));
        }
        if !(1..=3).contains(&latent) {
            return Err(format!("latent must be 1..=3, got {latent}"));
        }
        let mut state = seed;
        let mut enc_sizes = vec![2];
        enc_sizes.extend(vec![hidden; depth]);
        enc_sizes.push(if vae { 2 * latent } else { latent });
        let mut dec_sizes = vec![latent];
        dec_sizes.extend(vec![hidden; depth]);
        dec_sizes.push(2);
        let rows = |r| r * Mlp::tiles(CHUNK);
        Ok(Self {
            vae,
            latent,
            enc: Mlp::new(&enc_sizes, &mut state),
            dec: Mlp::new(&dec_sizes, &mut state),
            buf: Buffers {
                x: vec![0.0; rows(2)],
                z: vec![0.0; rows(latent)],
                eps: vec![0.0; rows(latent)],
                s: vec![0.0; rows(latent)],
                d_top: vec![0.0; rows(if vae { 2 * latent } else { latent })],
                dxh: vec![0.0; rows(2)],
            },
            step: 0,
            t: 0,
            rng: seed ^ 0x9e37_79b9,
        })
    }

    pub fn step(&self) -> u32 {
        self.step
    }

    /// Number of trainable parameters.
    pub fn param_count(&self) -> usize {
        let count = |m: &Mlp| m.layers.iter().map(|l| l.w.len() + l.b.len()).sum::<usize>();
        count(&self.enc) + count(&self.dec)
    }

    /// Width of every buffer after a batch of `batch` points.
    fn width(&self) -> usize {
        self.enc.width
    }

    /// Makes the buffers wide enough for `batch` points and zeroes the scratch.
    fn fit(&mut self, batch: usize) {
        let width = Mlp::tiles(batch.max(CHUNK));
        let grown = width > self.width();
        self.enc.fit(width);
        self.dec.fit(width);
        if grown {
            let rows = |r: usize| vec![0.0; r * width];
            let d = self.latent;
            self.buf = Buffers {
                x: rows(2),
                z: rows(d),
                eps: rows(d),
                s: rows(d),
                d_top: rows(if self.vae { 2 * d } else { d }),
                dxh: rows(2),
            };
        }
        let buf = &mut self.buf;
        buf.x.fill(0.0);
        buf.z.fill(0.0);
        buf.eps.fill(0.0);
    }

    /// Forward pass of a batch without touching the gradients: the points `idx`
    /// of `x` (points are `x0, x1` pairs), `eps` holds `latent` numbers per
    /// point. Returns the sums `[½‖x − x̂‖², kl]` over the batch. The loss of a
    /// point is w·recon + β·kl with w = 1/σₓ².
    fn forward(&mut self, x: &[f64], idx: &[u32], eps: &[f64]) -> Result<[f64; 2], String> {
        let (d, batch) = (self.latent, idx.len());
        if eps.len() < batch * d {
            return Err(format!("eps must hold {} numbers, got {}", batch * d, eps.len()));
        }
        for &i in idx {
            if i as usize >= x.len() / 2 {
                return Err(format!("point index {i} is out of range ({} points)", x.len() / 2));
            }
        }
        if batch == 0 {
            return Ok([0.0; 2]);
        }
        self.fit(batch);
        let width = self.width();
        {
            let buf = &mut self.buf;
            for (s, &i) in idx.iter().enumerate() {
                buf.x[s] = x[2 * i as usize];
                buf.x[width + s] = x[2 * i as usize + 1];
                for j in 0..d {
                    buf.eps[j * width + s] = eps[s * d + j];
                }
            }
        }
        // The padding points stay zero: they add nothing to the gradients.
        self.enc.forward(&self.buf.x);
        let mut kl = 0.0;
        if self.vae {
            let out = &self.enc.acts[self.enc.last()];
            let buf = &mut self.buf;
            for j in 0..d {
                for p in 0..batch {
                    let mu = out[j * width + p];
                    let raw = out[(d + j) * width + p];
                    let lv = raw.clamp(LOG_VAR_MIN, LOG_VAR_MAX);
                    let s = (0.5 * lv).exp();
                    buf.s[j * width + p] = s;
                    buf.z[j * width + p] = mu + s * buf.eps[j * width + p];
                    kl += 0.5 * (mu * mu + s * s - 1.0 - lv);
                }
            }
        } else {
            let out = &self.enc.acts[self.enc.last()];
            let z = out[..d * width].to_vec();
            self.buf.z[..].copy_from_slice(&z);
        }
        self.dec.forward(&self.buf.z);
        let mut recon = 0.0;
        let xh = &self.dec.acts[self.dec.last()];
        let buf = &self.buf;
        for p in 0..batch {
            let r0 = xh[p] - buf.x[p];
            let r1 = xh[width + p] - buf.x[width + p];
            recon += 0.5 * (r0 * r0 + r1 * r1);
        }
        Ok([recon, kl])
    }

    /// Backward pass of the batch just run by [`Model::forward`]: adds the
    /// parameter gradients of the sum of w·recon + β·kl over the points.
    fn backward(&mut self, batch: usize, w: f64, beta: f64) {
        let (d, width) = (self.latent, self.width());
        {
            let buf = &mut self.buf;
            buf.dxh.fill(0.0);
            buf.d_top.fill(0.0);
            let xh = &self.dec.acts[self.dec.last()];
            for p in 0..batch {
                buf.dxh[p] = w * (xh[p] - buf.x[p]);
                buf.dxh[width + p] = w * (xh[width + p] - buf.x[width + p]);
            }
        }
        self.dec.backward(&self.buf.dxh);
        {
            let dz = &self.dec.d[0];
            let out = &self.enc.acts[self.enc.last()];
            let buf = &mut self.buf;
            for j in 0..d {
                for p in 0..batch {
                    if self.vae {
                        // Reparameterisation z = μ + σ⊙ε: dμ = dz, d log σ² = dz·ε·σ/2; plus the KL.
                        let s = buf.s[j * width + p];
                        let dz = dz[j * width + p];
                        buf.d_top[j * width + p] = dz + beta * out[j * width + p];
                        let raw = out[(d + j) * width + p];
                        buf.d_top[(d + j) * width + p] = if raw.clamp(LOG_VAR_MIN, LOG_VAR_MAX) != raw {
                            0.0
                        } else {
                            dz * buf.eps[j * width + p] * 0.5 * s + beta * 0.5 * (s * s - 1.0)
                        };
                    } else {
                        buf.d_top[j * width + p] = dz[j * width + p];
                    }
                }
            }
        }
        self.enc.backward(&self.buf.d_top);
    }

    /// Forward and backward passes over the points `idx` of `x`: the gradients
    /// are accumulated as a sum over the points. Returns the mean
    /// `[½‖x − x̂‖², kl]`. `eps` holds `latent` numbers per point.
    pub fn accumulate(&mut self, x: &[f64], idx: &[u32], eps: &[f64], w: f64, beta: f64) -> Result<[f64; 2], String> {
        for layer in self.enc.layers.iter_mut().chain(&mut self.dec.layers) {
            layer.zero_grads();
        }
        let [recon, kl] = self.forward(x, idx, eps)?;
        let n = idx.len() as f64;
        if n > 0.0 {
            self.backward(idx.len(), w, beta);
        }
        Ok([recon / n, kl / n])
    }

    /// One Adam update from the gradients accumulated by [`Model::accumulate`].
    pub fn adam_step(&mut self, batch: usize, lr: f64) {
        self.t += 1;
        let c1 = 1.0 - B1.powi(self.t as i32);
        let c2 = 1.0 - B2.powi(self.t as i32);
        for layer in self.enc.layers.iter_mut().chain(&mut self.dec.layers) {
            layer.adam_step(lr, batch as f64, c1, c2);
        }
        self.step += 1;
    }

    /// One step over a random mini-batch of `batch` points, each drawn with
    /// replacement and with its own reparameterisation noise.
    pub fn train_step(&mut self, x: &[f64], lr: f64, w: f64, beta: f64, batch: usize) -> Result<[f64; 2], String> {
        let n = x.len() / 2;
        if n == 0 {
            return Err("the training set is empty".into());
        }
        let idx: Vec<u32> = (0..batch)
            // floor(u · n) may give n for u next to 1: the last point stands in.
            .map(|_| (next_random(&mut self.rng) * n as f64).floor().min(n as f64 - 1.0) as u32)
            .collect();
        let eps: Vec<f64> = (0..batch * self.latent).map(|_| randn(&mut self.rng)).collect();
        let out = self.accumulate(x, &idx, &eps, w, beta)?;
        self.adam_step(batch.max(1), lr);
        Ok(out)
    }

    /// Loads the points `start..start + count` of `x` into the buffers and
    /// returns how many there are; the rest of the chunk stays zero.
    fn load_points(&mut self, x: &[f64], start: usize, count: usize) -> (usize, usize) {
        self.fit(count);
        let width = self.width();
        let buf = &mut self.buf;
        buf.x.fill(0.0);
        buf.z.fill(0.0);
        for p in 0..count {
            buf.x[p] = x[2 * (start + p)];
            buf.x[width + p] = x[2 * (start + p) + 1];
        }
        (count, width)
    }

    /// Codes of all points: `latent` numbers of μ, then `latent` numbers of σ
    /// per point (σ = 0 for an AE).
    pub fn encode(&mut self, x: &[f64]) -> Vec<f64> {
        let d = self.latent;
        let n = x.len() / 2;
        let mut out = vec![0.0; 2 * d * n];
        for start in (0..n).step_by(CHUNK) {
            let (count, width) = self.load_points(x, start, CHUNK.min(n - start));
            self.enc.forward(&self.buf.x);
            let o = &self.enc.acts[self.enc.last()];
            for p in 0..count {
                for j in 0..d {
                    out[d * (start + p) + j] = o[j * width + p];
                    if self.vae {
                        out[d * n + d * (start + p) + j] = (0.5 * o[(d + j) * width + p].clamp(LOG_VAR_MIN, LOG_VAR_MAX)).exp();
                    }
                }
            }
        }
        out
    }

    /// Images of the points of the latent space: `x0, x1` per point.
    pub fn decode(&mut self, z: &[f64]) -> Vec<f64> {
        let d = self.latent;
        let n = z.len() / d;
        let mut out = Vec::with_capacity(2 * n);
        for start in (0..n).step_by(CHUNK) {
            let count = CHUNK.min(n - start);
            self.fit(count);
            let width = self.width();
            let buf = &mut self.buf;
            buf.z.fill(0.0);
            for p in 0..count {
                for j in 0..d {
                    buf.z[j * width + p] = z[d * (start + p) + j];
                }
            }
            self.dec.forward(&buf.z);
            let o = &self.dec.acts[self.dec.last()];
            for p in 0..count {
                out.push(o[p]);
                out.push(o[width + p]);
            }
        }
        out
    }

    /// Metrics over the whole set without noise: `mse` is the mean ‖x − D(E(x))‖²,
    /// `kl` the mean per point, `loss = ½·mse/σₓ² + β·kl`, `sigma` the mean σ.
    pub fn evaluate(&mut self, x: &[f64], w: f64, beta: f64) -> [f64; 4] {
        let d = self.latent;
        let n = x.len() / 2;
        let code = self.encode(x);
        let mu = &code[..d * n];
        let sigma = &code[d * n..];
        let xh = self.decode(mu);
        let (mut mse, mut kl, mut sigma_sum) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let d0 = xh[2 * i] - x[2 * i];
            let d1 = xh[2 * i + 1] - x[2 * i + 1];
            mse += d0 * d0 + d1 * d1;
            kl += Self::point_kl(mu, sigma, i, d);
            sigma_sum += sigma[d * i..d * i + d].iter().sum::<f64>();
        }
        mse /= n as f64;
        kl /= n as f64;
        [mse, kl, w * 0.5 * mse + beta * kl, sigma_sum / (d * n) as f64]
    }

    /// KL(q(z|x) ‖ N(0, I)) of point `i`: `mu` and `sigma` hold `latent`
    /// numbers per point, σ = 0 means the dimension carries no KL (an AE).
    pub fn point_kl(mu: &[f64], sigma: &[f64], i: usize, latent: usize) -> f64 {
        let mut kl = 0.0;
        for j in 0..latent {
            let m = mu[latent * i + j];
            let s = sigma[latent * i + j];
            if s == 0.0 {
                continue;
            }
            kl += 0.5 * (m * m + s * s - 1.0 - 2.0 * s.ln());
        }
        kl
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Model {
        fn params(&mut self) -> impl Iterator<Item = &mut Vec<f64>> {
            self.enc.layers.iter_mut().chain(&mut self.dec.layers).flat_map(|l| [&mut l.w, &mut l.b])
        }

        fn gradients(&self) -> Vec<f64> {
            let mut out = Vec::new();
            for layer in self.enc.layers.iter().chain(&self.dec.layers) {
                out.extend_from_slice(&layer.gw);
                out.extend_from_slice(&layer.gb);
            }
            out
        }
    }

    fn ring(n: usize, seed: u32) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .flat_map(|_| {
                let a = std::f64::consts::TAU * next_random(&mut state);
                [2.0 * a.cos() + 0.2 * randn(&mut state), 2.0 * a.sin() + 0.2 * randn(&mut state)]
            })
            .collect()
    }

    fn fixed_batch(n: usize, latent: usize, batch: usize, seed: u32) -> (Vec<u32>, Vec<f64>) {
        let mut state = seed;
        let idx = (0..batch).map(|_| (next_random(&mut state) * n as f64) as u32).collect();
        let eps = (0..batch * latent).map(|_| randn(&mut state)).collect();
        (idx, eps)
    }

    /// Mean loss `w·recon + β·kl` of the batch, gradients untouched.
    fn mean_loss(model: &mut Model, x: &[f64], idx: &[u32], eps: &[f64], w: f64, beta: f64) -> f64 {
        let [recon, kl] = model.forward(x, idx, eps).unwrap();
        (w * recon + beta * kl) / idx.len() as f64
    }

    /// Worst relative error of every gradient against a central finite
    /// difference of the mean loss over a fixed batch.
    fn check_gradients(vae: bool, hidden: usize, depth: usize, latent: usize, batch: usize) -> f64 {
        let x = ring(40, 7);
        let (w, beta) = (1.0 / 0.09, 1.0);
        let (idx, eps) = fixed_batch(40, latent, batch, 11);
        let mut model = Model::new(vae, hidden, depth, latent, 3).unwrap();
        model.accumulate(&x, &idx, &eps, w, beta).unwrap();
        let n = idx.len() as f64;
        let analytic: Vec<f64> = model.gradients().into_iter().map(|g| g / n).collect();
        let h = 1e-5;
        let mut worst = 0.0f64;
        let nudge = |model: &mut Model, k: usize, delta: f64| {
            for (i, p) in model.params().flatten().enumerate() {
                if i == k {
                    *p += delta;
                }
            }
        };
        for (k, &g) in analytic.iter().enumerate() {
            nudge(&mut model, k, h);
            let plus = mean_loss(&mut model, &x, &idx, &eps, w, beta);
            nudge(&mut model, k, -2.0 * h);
            let minus = mean_loss(&mut model, &x, &idx, &eps, w, beta);
            nudge(&mut model, k, h);
            let numeric = (plus - minus) / (2.0 * h);
            let scale = g.abs().max(numeric.abs()).max(1.0);
            worst = worst.max((g - numeric).abs() / scale);
        }
        worst
    }

    #[test]
    fn gradients_match_finite_differences() {
        for vae in [false, true] {
            for depth in 2..=4 {
                for latent in 1..=3 {
                    let worst = check_gradients(vae, 5, depth, latent, 16);
                    assert!(worst < 1e-4, "vae {vae} depth {depth} latent {latent}: relative error {worst:e}");
                }
            }
        }
    }

    /// The padded tail of a chunk and a batch wider than a chunk must not leak
    /// into the gradients or the metrics.
    #[test]
    fn batch_size_does_not_change_the_result() {
        let x = ring(300, 5);
        for vae in [false, true] {
            for batch in [1, 7, 127, 128, 129, 300] {
                let worst = check_gradients(vae, 4, 3, 3, batch);
                assert!(worst < 1e-4, "vae {vae} batch {batch}: relative error {worst:e}");
            }
            let idx: Vec<u32> = (0..300).collect();
            let eps: Vec<f64> = (0..300 * 3).map(|i| ((i % 7) - 3) as f64 * 0.1).collect();
            let mut model = Model::new(vae, 8, 2, 3, 1).unwrap();
            let once = model.accumulate(&x, &idx, &eps, 1.0, 1.0).unwrap();
            let all = model.gradients();
            for part in [1usize, 5, 128, 300] {
                let mut model = Model::new(vae, 8, 2, 3, 1).unwrap();
                let mut grads = vec![0.0; all.len()];
                let (mut mean, mut count) = ([0.0; 2], 0);
                for chunk in idx.chunks(part) {
                    let e: Vec<f64> = chunk.iter().flat_map(|&i| eps[i as usize * 3..i as usize * 3 + 3].iter().copied()).collect();
                    let [r, k] = model.accumulate(&x, chunk, &e, 1.0, 1.0).unwrap();
                    mean[0] += r * chunk.len() as f64;
                    mean[1] += k * chunk.len() as f64;
                    count += chunk.len();
                    // accumulate() restarts the gradients on every call.
                    for (sum, g) in grads.iter_mut().zip(model.gradients()) {
                        *sum += g;
                    }
                }
                assert_eq!(grads.len(), all.len());
                for (a, b) in grads.iter().zip(&all) {
                    assert!((a - b).abs() < 1e-8 * (1.0 + b.abs()), "vae {vae} part {part}: {a:e} vs {b:e}");
                }
                for (a, b) in mean.iter().zip(&once) {
                    assert!((a / count as f64 - b).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn tanh_approximation_is_close_to_the_library() {
        let mut worst_inside = 0.0f64;
        let mut worst_outside = 0.0f64;
        for i in -200_000..=200_000 {
            let x = 12.0 * f64::from(i) / 200_000.0;
            let e = (fast_tanh(x) - x.tanh()).abs();
            if x.abs() < TANH_CLAMP {
                worst_inside = worst_inside.max(e);
            } else {
                worst_outside = worst_outside.max(e);
            }
        }
        assert!(worst_inside < 4e-8, "max abs error inside: {worst_inside:e}");
        assert!(worst_outside < 1.3e-7, "max abs error outside: {worst_outside:e}");
        for x in [0.0, 1e-12, -1e-300, f64::MAX, f64::MIN, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            assert_eq!(fast_tanh(x).is_nan(), x.tanh().is_nan(), "x = {x}");
        }
        assert!(((fast_tanh(1e-12) - 1e-12) / 1e-12).abs() < 1e-6, "slope at 0");
    }

    #[test]
    fn arguments_are_checked() {
        assert!(Model::new(false, 32, 2, 2, 1).is_ok());
        assert!(Model::new(false, 32, 1, 2, 1).is_err());
        assert!(Model::new(false, 32, 5, 2, 1).is_err());
        assert!(Model::new(false, 32, 2, 4, 1).is_err());
        assert!(Model::new(false, 0, 2, 2, 1).is_err());
    }

    #[test]
    fn autoencoder_learns_the_ring() {
        let x = ring(800, 2024);
        for (depth, hidden) in [(2, 32), (4, 128)] {
            let mut model = Model::new(false, hidden, depth, 2, 5).unwrap();
            for _ in 0..1500 {
                model.train_step(&x, 0.01, 1.0, 1.0, 128).unwrap();
            }
            let [mse, kl, _, sigma] = model.evaluate(&x, 1.0, 1.0);
            assert_eq!((kl, sigma), (0.0, 0.0));
            assert!(mse < 0.06, "{depth}×{hidden}: mse {mse}");
            assert_eq!(model.step(), 1500);
        }
    }

    #[test]
    fn vae_learns_the_ring_and_keeps_sigma_in_bounds() {
        let x = ring(800, 2024);
        let mut model = Model::new(true, 32, 2, 2, 5).unwrap();
        for _ in 0..1500 {
            let [recon, kl] = model.train_step(&x, 0.01, 1.0 / 0.3 / 0.3, 1.0, 128).unwrap();
            assert!(recon.is_finite() && kl.is_finite());
        }
        let [mse, kl, _, sigma] = model.evaluate(&x, 1.0 / 0.3 / 0.3, 1.0);
        assert!(mse < 0.1, "mse {mse}");
        assert!(kl > 0.5 && kl.is_finite(), "kl {kl}");
        assert!((f64::from(1e-9f32).sqrt()..f64::from(1e4f32).sqrt()).contains(&sigma), "sigma {sigma}");
    }

    #[test]
    fn codes_and_images_have_the_documented_layout() {
        let x = ring(300, 3);
        for latent in 1..=3 {
            let mut model = Model::new(true, 8, 2, latent, 1).unwrap();
            let code = model.encode(&x);
            assert_eq!(code.len(), 2 * latent * 300);
            assert!(code[..latent * 300].iter().all(|v| v.is_finite()));
            assert!(code[latent * 300..].iter().all(|&s| s > 0.0));
            let images = model.decode(&code[..latent * 300]);
            assert_eq!(images.len(), 600);
            assert_eq!(model.param_count() % 2, 0);
        }
        let mut model = Model::new(false, 8, 2, 2, 1).unwrap();
        assert!(model.encode(&x)[600..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn seeds_are_reproducible() {
        let x = ring(20, 3);
        let mut a = Model::new(false, 16, 3, 2, 9).unwrap();
        let mut b = Model::new(false, 16, 3, 2, 9).unwrap();
        assert_eq!(a.encode(&x), b.encode(&x));
        a.train_step(&x, 0.01, 1.0, 1.0, 8).unwrap();
        assert_ne!(a.encode(&x), b.encode(&x));
    }

    #[test]
    fn bad_batches_are_rejected() {
        let x = ring(4, 3);
        let mut model = Model::new(false, 8, 2, 2, 1).unwrap();
        assert!(model.accumulate(&x, &[0, 4], &[0.0; 4], 1.0, 1.0).is_err());
        assert!(model.accumulate(&x, &[0, 1], &[0.0; 2], 1.0, 1.0).is_err());
        assert!(model.train_step(&[], 0.01, 1.0, 1.0, 8).is_err());
    }
}
