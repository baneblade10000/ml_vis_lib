//! Bindings for the page `packages/playground/public/autoencoder.html`.
//! Points travel as flat `f64` arrays (`x0, x1` per point), codes as two
//! blocks — μ of all points, then σ of all points, `latent` numbers each.

use crate::Model;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Autoencoder(Model);

#[wasm_bindgen]
impl Autoencoder {
    /// `depth` is 2 to 4, `latent` is 1 to 3.
    #[wasm_bindgen(constructor)]
    pub fn new(vae: bool, hidden: usize, depth: usize, latent: usize, seed: u32) -> Result<Autoencoder, JsValue> {
        console_error_panic_hook::set_once();
        Model::new(vae, hidden, depth, latent, seed)
            .map(Autoencoder)
            .map_err(|e| JsValue::from_str(&e))
    }

    #[wasm_bindgen(getter)]
    pub fn step(&self) -> u32 {
        self.0.step()
    }

    /// Number of trainable parameters.
    #[wasm_bindgen(getter)]
    pub fn param_count(&self) -> usize {
        self.0.param_count()
    }

    /// One Adam step over a random mini-batch; returns the mean `[recon, kl]`.
    pub fn train_step(&mut self, x: &[f64], lr: f64, w: f64, beta: f64, batch: usize) -> Result<Vec<f64>, JsValue> {
        self.0.train_step(x, lr, w, beta, batch).map(|out| out.to_vec()).map_err(|e| JsValue::from_str(&e))
    }

    /// Codes of all points: μ of all points, then σ of all points.
    pub fn encode(&mut self, x: &[f64]) -> Vec<f64> {
        self.0.encode(x)
    }

    /// Images `x0, x1` of the given points of the latent space.
    pub fn decode(&mut self, z: &[f64]) -> Vec<f64> {
        self.0.decode(z)
    }

    /// Metrics over the whole set without noise: `[mse, kl, loss, sigma]`.
    pub fn evaluate(&mut self, x: &[f64], w: f64, beta: f64) -> Vec<f64> {
        self.0.evaluate(x, w, beta).to_vec()
    }
}

/// KL(q(z|x) ‖ N(0, I)) of point `i`; `mu` and `sigma` hold `latent` numbers per point.
#[wasm_bindgen]
pub fn point_kl(mu: &[f64], sigma: &[f64], i: usize, latent: usize) -> f64 {
    Model::point_kl(mu, sigma, i, latent)
}
