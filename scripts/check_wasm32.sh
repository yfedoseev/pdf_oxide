#!/usr/bin/env bash
# Type-check the library for both wasm32 targets with the feature sets the
# wasm build ships. Catches a cfg gate on a helper that an ungated caller
# still uses, which no host build can see. Needs the targets installed:
#   rustup target add wasm32-unknown-unknown wasm32-wasip1
# Set CARGO_BUILD_JOBS to bound the parallelism on a shared machine.
set -euo pipefail
cd "$(dirname "$0")/.."
for target in wasm32-unknown-unknown wasm32-wasip1; do
  echo "== cargo check --lib --target $target --features wasm"
  cargo check --lib --target "$target" --features wasm
  for features in wasm wasm,rendering,barcodes; do
    echo "== cargo check --lib --target $target --no-default-features --features $features"
    cargo check --lib --target "$target" --no-default-features --features "$features"
  done
done
# The OCR and ML features build only for the browser target (tract and the
# wasm_js random source).
for features in wasm-ocr wasm-ml; do
  echo "== cargo check --lib --target wasm32-unknown-unknown --features $features"
  cargo check --lib --target wasm32-unknown-unknown --features "$features"
  echo "== cargo check --lib --target wasm32-unknown-unknown --no-default-features --features $features"
  cargo check --lib --target wasm32-unknown-unknown --no-default-features --features "$features"
done
