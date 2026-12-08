#!/usr/bin/env bash
# Build the autoencoder WASM into packages/playground/public/autoencoder/wasm (the page is static).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CRATE="$ROOT/crates/autoencoder"
OUT="$ROOT/packages/playground/public/autoencoder/wasm"

if ! command -v rustc >/dev/null 2>&1; then
  echo "error: rustc not found. Install Rust via https://rustup.rs" >&2
  exit 1
fi

if ! command -v wasm-pack >/dev/null 2>&1; then
  echo "wasm-pack not found — installing via cargo..."
  cargo install wasm-pack --locked
fi

rustup target add wasm32-unknown-unknown >/dev/null

mkdir -p "$OUT"
cd "$CRATE"

# 128-bit SIMD (f64x2): every browser since 2021 has it, and the blocked
# kernels of the crate rely on the compiler vectorising their inner loops.
export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128"

echo "Building autoencoder (wasm32)..."
wasm-pack build \
  --target web \
  --release \
  --out-dir "$OUT" \
  --out-name autoencoder \
  --no-default-features \
  --features "wasm"

# wasm-pack drops a .gitignore that would hide the pkg from git — keep assets trackable.
rm -f "$OUT/.gitignore"

echo "OK → $OUT"
ls -lh "$OUT"/*.wasm "$OUT"/*.js 2>/dev/null || ls -lh "$OUT"
