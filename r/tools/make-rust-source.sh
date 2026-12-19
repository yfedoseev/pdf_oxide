#!/usr/bin/env bash
# Make the Rust source bundle the R package builds its native library from:
# the pdf_oxide crate as Cargo packages it, every crate it depends on
# (vendored, so the build runs offline), and the Cargo configuration that
# points the build at the vendored copies. Also lists the vendored crates'
# authors and licences in inst/AUTHORS, which CRAN requires.
#
#   r/tools/make-rust-source.sh OUT_DIR
#
# Writes OUT_DIR/pdf_oxide-rsrc.tar.xz and prints its SHA-256; the release
# uploads the file, and r/tools/rsrc.txt records its URL and checksum.
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="$(mkdir -p "$1" && cd "$1" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/Cargo.toml" | head -1)"
# The crate as published: `cargo package` applies Cargo.toml's include list.
# The lock's crates are fetched first: on a fresh machine the local index
# holds none of them, and an offline package step cannot resolve them.
(cd "$repo" && cargo fetch -q && cargo package --no-verify --allow-dirty --offline -q)
tar -xzf "$repo/target/package/pdf_oxide-$version.crate" -C "$work"
mv "$work/pdf_oxide-$version" "$work/pdf_oxide"
cp "$repo/Cargo.lock" "$work/pdf_oxide/Cargo.lock"
# The packaged crate's manifest is not the workspace's, so its lock is
# brought up to date from the workspace lock (versions kept) while vendoring.
(cd "$work/pdf_oxide" && cargo vendor --versioned-dirs "$work/vendor" 2>/dev/null > "$work/vendor-config.toml")
cp "$work/vendor-config.toml" "$work/cargo-config.toml"
grep -q "vendored-sources" "$work/cargo-config.toml" || { echo "cargo vendor wrote no source replacement" >&2; exit 1; }
# Vendored crates' bundled test data and docs are not needed to build.
find "$work/vendor" -type d \( -name tests -o -name benches -o -name examples \) -prune \
  -exec sh -c 'for d; do rm -rf "$d"; mkdir "$d"; done' _ {} +
python3 - "$work/vendor" <<'PY'
import json, pathlib, sys
for f in pathlib.Path(sys.argv[1]).glob("*/.cargo-checksum.json"):
    package = json.loads(f.read_text()).get("package")
    f.write_text(json.dumps({"files": {}, "package": package}))
PY

# inst/AUTHORS: every vendored crate, its authors and licence.
{
  echo "pdfoxide bundles the pdf_oxide Rust library and the Rust crates it depends on."
  echo "Their authors and licences, from each crate's Cargo.toml:"
  echo
  for toml in "$work"/vendor/*/Cargo.toml; do
    name=$(sed -n 's/^name = "\(.*\)"/\1/p' "$toml" | head -1)
    ver=$(sed -n 's/^version = "\(.*\)"/\1/p' "$toml" | head -1)
    lic=$(sed -n 's/^license = "\(.*\)"/\1/p' "$toml" | head -1)
    authors=$(awk '/^authors = \[/{f=1} f{print} /\]/{if(f){exit}}' "$toml" | tr -d '\n' \
      | sed -e 's/^authors = \[//' -e 's/\]$//' -e 's/"//g' -e 's/ *, */, /g' -e 's/<[^>]*>//g')
    echo "$name $ver (${lic:-see its licence file}): ${authors:-the $name authors}"
  done
} > "$repo/r/inst/AUTHORS"

tar -C "$work" -cf - pdf_oxide vendor cargo-config.toml | xz -T2 -9 > "$out/pdf_oxide-rsrc.tar.xz"
(cd "$out" && (sha256sum pdf_oxide-rsrc.tar.xz 2>/dev/null || shasum -a 256 pdf_oxide-rsrc.tar.xz))
