#!/usr/bin/env bash
# Build the WebAssembly module that ships as the `pdf-oxide-wasm` npm package,
# optimise it, and gate its size. The release workflow (build-wasm) ships the
# file this prints; CI (wasm-build) runs it for the size gate and binds the
# same file for the Node consumer suite, so the measured, tested and shipped
# module are one build.
#
#   scripts/build_wasm_release.sh            # build + wasm-opt + size gate
#
# Prints the path of the optimised module on the last line of stdout.
# Needs: the wasm32-unknown-unknown target, wasm-opt (binaryen) and
# wasm-tools. Set CARGO_BUILD_JOBS to bound the parallelism.
#
# `[lib] crate-type` is `rlib`, so `cargo build --lib` emits no .wasm: the
# cdylib is requested on the command line, as for the native libraries.
set -euo pipefail
cd "$(dirname "$0")/.."

# The shipped feature set: the default features (icc, legacy-crypto: colour
# management and R<=4 decryption, which the package has always carried) plus
# the WASM surface, page rendering and barcodes.
FEATURES="wasm,rendering,barcodes"

IN="target/wasm32-unknown-unknown/release/pdf_oxide.wasm"
OUT="target/wasm32-unknown-unknown/release/pdf_oxide.opt.wasm"

for tool in wasm-opt wasm-tools; do
  command -v "$tool" > /dev/null || { echo "build_wasm_release: $tool is not on PATH" >&2; exit 1; }
done

cargo rustc --release --lib --crate-type cdylib --target wasm32-unknown-unknown --features "$FEATURES" >&2

# Rustc emits several post-MVP features for wasm32 — enable each explicitly
# or wasm-opt's validator rejects the input module. --enable-simd: the
# image/rendering code uses v128 SIMD intrinsics.
wasm-opt -Oz --converge \
  --enable-nontrapping-float-to-int \
  --enable-bulk-memory \
  --enable-sign-ext \
  --enable-mutable-globals \
  --enable-reference-types \
  --enable-simd \
  "$IN" -o "$OUT" >&2
wasm-tools validate "$OUT" >&2

before_kb=$(( $(wc -c < "$IN") / 1024 ))
after_kb=$(( $(wc -c < "$OUT") / 1024 ))
echo "Before wasm-opt: ${before_kb} KB" >&2
echo "After  wasm-opt: ${after_kb} KB" >&2

# Size regression gate, on the optimised module. History (after -Oz; the
# reasons for each raise are in the history of .github/workflows/ci.yml):
#   v0.3.47 ~11.25 MB; v0.3.48 ~13.23 MB (office writers + bundled fallback
#   fonts); v0.3.52 ~14.15 MB (Markdown->PDF per-run styling); ~15.05 MB
#   (transparency compositing); ~16.01 MB (search-index exports); v0.3.78
#   ~17.54 MB (17959 KB, not attributed; ceiling 18 MB as a stopgap), the
#   last three measured on the gate's former `--no-default-features` build.
#   v0.3.79: the gate now measures the shipped build. Measured locally
#   (wasm-opt 129): 22499 KB shipped, 22415 KB for the former gate's feature
#   set, so the default features add 84 KB and the ~4.4 MB over v0.3.78's
#   figure came from changes since, in both feature sets; it is not yet
#   attributed. Ceiling 22.5 MB, ~2.4% above the shipped measurement.
#   Later in v0.3.79: 27062 KB with binaryen version_133 (27096 KB with
#   wasm-opt 129: the optimiser is not the cause). The code section grew
#   4983 KB over the 22.5 MB build, attributed by function from the name
#   sections of the two unstripped modules: 1137 KB the standard library's
#   sorts, one copy per element type and comparison of the sorts added in
#   the speed work; ~380 KB text shaping (harfrust) and ~230 KB its font
#   tables (read-fonts), both new; 276 KB ZIP writing for the office
#   formats; ~160 KB the encrypted-container formats (cms, pkcs5); the rest
#   the library's own modules (document +507, pipeline +280, compliance
#   +230, structure +148, html_css +131, extractors +110 KB). Ceiling 27 MB,
#   ~2.2% above the measurement.
MAX_KB=27648
if [ "$after_kb" -gt "$MAX_KB" ]; then
  echo "::error::wasm bundle ${after_kb} KB exceeds ceiling ${MAX_KB} KB" >&2
  exit 1
fi
echo "$OUT"
