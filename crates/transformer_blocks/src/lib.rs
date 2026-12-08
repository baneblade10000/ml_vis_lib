//! Block-constructor language model — Rust CPU.
//!
//! A decoder built from a user-assembled chain of blocks (positions,
//! attention, feed-forward, norms, dropout, pooling, …) trained to predict
//! the next word. Manual forward/backward, Adam, and per-block caches for
//! the playground's visualisation.

pub mod model;

#[cfg(feature = "wasm")]
mod wasm;
