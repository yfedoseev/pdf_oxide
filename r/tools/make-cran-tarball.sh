#!/usr/bin/env bash
# Make the CRAN source tarball: the Rust source bundle (uploaded with the
# release), r/tools/rsrc.txt pointing at it with its checksum, and
# `R CMD build` of the package.
#
#   r/tools/make-cran-tarball.sh OUT_DIR
#
# Then check it as CRAN does, building from the local bundle:
#   PDF_OXIDE_RSRC=OUT_DIR/pdf_oxide-rsrc.tar.xz R CMD check --as-cran OUT_DIR/pdfoxide_*.tar.gz
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="$(mkdir -p "$1" && cd "$1" && pwd)"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/Cargo.toml" | head -1)"
sum="$("$repo/r/tools/make-rust-source.sh" "$out" | tail -1 | cut -d' ' -f1)"
rust="$(sed -n 's/^rust-version = "\(.*\)"/\1/p' "$repo/Cargo.toml" | head -1)"
cat > "$repo/r/tools/rsrc.txt" <<TXT
url: https://github.com/yfedoseev/pdf_oxide/releases/download/v$version/pdf_oxide-rsrc.tar.xz
sha256: $sum
rust-version: $rust
TXT
(cd "$out" && R CMD build --no-build-vignettes "$repo/r")
echo "bundle: $out/pdf_oxide-rsrc.tar.xz ($sum)"
