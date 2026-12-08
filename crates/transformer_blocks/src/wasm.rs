//! WASM bindings for the Transformer constructor page.
//!
//! The page owns the vocabulary, the data split and the training session;
//! the engine owns the weights and every forward, backward and optimizer
//! computation. Weights travel as one flat `Float64Array` in both directions.

use wasm_bindgen::prelude::*;

use crate::model::Model;

fn to_js_value<T: serde::Serialize + ?Sized>(value: &T) -> Result<JsValue, JsValue> {
    let serializer = serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
    value.serialize(&serializer).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[derive(serde::Serialize)]
struct StepOut {
    loss: f64,
    #[serde(rename = "gradientNorm")]
    gradient_norm: f64,
}

#[derive(serde::Serialize)]
struct MetricsOut {
    loss: f64,
    accuracy: f64,
}

#[derive(serde::Serialize)]
struct ForwardOut {
    base: Vec<Vec<f64>>,
    logits: Vec<f64>,
    output: Vec<Vec<f64>>,
    probs: Vec<f64>,
    caches: Vec<crate::model::Cache>,
}

#[wasm_bindgen]
pub struct WasmBlocksEngine {
    model: Model,
}

#[wasm_bindgen]
impl WasmBlocksEngine {
    /// `plan_json` is the builder's chain of blocks.
    #[wasm_bindgen(constructor)]
    pub fn new(plan_json: &str, dimension: u32, vocab_size: u32, seed: u32) -> Result<WasmBlocksEngine, JsValue> {
        console_error_panic_hook::set_once();
        let model =
            Model::new(plan_json, dimension as usize, vocab_size as usize, seed).map_err(|e| JsValue::from_str(&e))?;
        Ok(Self { model })
    }

    /// Every weight, end to end in creation order.
    pub fn weights(&self) -> Vec<f64> {
        self.model.weights.clone()
    }

    pub fn set_weights(&mut self, flat: &[f64]) -> Result<(), JsValue> {
        if flat.len() != self.model.weights.len() || flat.iter().any(|v| !v.is_finite()) {
            return Err(JsValue::from_str("Размерности весов не совпадают."));
        }
        self.model.weights.copy_from_slice(flat);
        Ok(())
    }

    /// Adam's moments: the first moments, then the second, each laid out like the weights.
    pub fn moments(&self) -> Vec<f64> {
        self.model.moments()
    }

    /// Whether the optimizer has taken a step since the last reset.
    pub fn has_moments(&self) -> bool {
        self.model.has_moments()
    }

    pub fn set_moments(&mut self, flat: &[f64]) -> Result<(), JsValue> {
        self.model.set_moments(flat).map_err(|e| JsValue::from_str(&e))
    }

    pub fn step(&self) -> u32 {
        self.model.step
    }

    pub fn set_step(&mut self, step: u32) {
        self.model.step = step;
    }

    pub fn seed(&self) -> i32 {
        self.model.seed.0
    }

    /// Reseed the batch and dropout generator.
    pub fn set_seed(&mut self, seed: i32) {
        self.model.reseed(seed);
    }

    /// The training examples, then the validation ones: ids of each sample
    /// end to end, the token count of each, and the target of each.
    pub fn set_data(
        &mut self,
        ids: &[u32],
        lens: &[u32],
        targets: &[u32],
        validation_len: u32,
    ) -> Result<(), JsValue> {
        let ids = ids.iter().map(|&i| i as usize).collect::<Vec<_>>();
        let lens = lens.iter().map(|&i| i as usize).collect::<Vec<_>>();
        let targets = targets.iter().map(|&i| i as usize).collect::<Vec<_>>();
        self.model.set_data(ids, lens, targets, validation_len as usize).map_err(|e| JsValue::from_str(&e))
    }

    /// One optimizer step on a random minibatch of `batch` examples
    /// (0 is every example).
    pub fn train_step(
        &mut self,
        lr: f64,
        objective: &str,
        optimizer: &str,
        clip: f64,
        batch: u32,
    ) -> Result<JsValue, JsValue> {
        let step = self
            .model
            .train_step(lr, objective, optimizer, clip, batch as usize)
            .map_err(|e| JsValue::from_str(&e))?;
        to_js_value(&StepOut { loss: step.loss, gradient_norm: step.gradient_norm })
    }

    /// Loss and next-word accuracy of the validation (`which = 1`) or training (`0`) set.
    pub fn evaluate(&mut self, which: u32, objective: &str) -> Result<JsValue, JsValue> {
        let metrics = self.model.evaluate(which == 1, objective).map_err(|e| JsValue::from_str(&e))?;
        to_js_value(&MetricsOut { loss: metrics.loss, accuracy: metrics.accuracy })
    }

    /// The chain's caches and the next-word distribution of a context.
    pub fn forward(&mut self, ids: &[u32], training: bool, temperature: f64) -> Result<JsValue, JsValue> {
        let ids = ids.iter().map(|&i| i as usize).collect::<Vec<_>>();
        let f = self.model.forward(&ids, training, temperature).map_err(|e| JsValue::from_str(&e))?;
        to_js_value(&ForwardOut { base: f.base, logits: f.logits, output: f.output, probs: f.probs, caches: f.caches })
    }
}
