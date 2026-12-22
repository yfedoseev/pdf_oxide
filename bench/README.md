# Cross-language performance benchmark

A tiny harness that runs the same operations — `Open`, `ExtractText`
(page 0), `ExtractText` (all pages), `SearchAll`, the list reads
`ExtractWords`, `ExtractChars`, `ExtractTextLines` and `ExtractTables` over
every page, and page 0 rendered to PNG — against each language binding and
emits one NDJSON line per fixture, so the numbers are directly comparable.
The text reads return one string per call; the list reads marshal one value
per word, character, line or table, which is where a binding's per-item cost
shows; the render returns one byte buffer. Runners exist for Rust, Go, C#,
JS, Python (`bench/python_bench.py`) and Java (`bench/JavaBench.java`). A
runner whose library was built without rendering leaves the render out.

All four runners report **UTF-8 byte count** for `textLen`, regardless of the
host language's native string encoding, so a consistency check is trivial:

```bash
target/release/rust_bench bench_fixtures/*.pdf | jq -r '[.fixture,.textLen]|@tsv'
target/go_bench               bench_fixtures/*.pdf | jq -r '[.fixture,.textLen]|@tsv'
csharp/PdfOxide.Bench/bin/Release/net10.0/csharp_bench bench_fixtures/*.pdf | jq -r '[.fixture,.textLen]|@tsv'
node js/tests/bench.mjs       bench_fixtures/*.pdf | jq -r '[.fixture,.textLen]|@tsv'
```

All four columns should match; divergence means an extraction bug.

## Setup

```bash
# 1. Build the Rust cdylib — all bindings load it at runtime
cargo build --release --lib -p pdf_oxide

# 2. Stage fixture PDFs (not in git — they're large). A synthetic dense
#    fixture needs no corpus and no network (this is the one CI reads):
python3 bench/make_fixture.py bench_fixtures/dense.pdf --pages 20
#    Or four documents of
#    increasing size from your own corpus; the reference numbers below were
#    taken with a one-page form (tiny), and arXiv papers 2510.24054 (small),
#    2510.25591 (medium) and 2510.25507 (large).
mkdir -p bench_fixtures
cp <a one-page document>.pdf   bench_fixtures/tiny.pdf
cp arxiv_2510.24054v1.pdf      bench_fixtures/small.pdf
cp arxiv_2510.25591v1.pdf      bench_fixtures/medium.pdf
cp arxiv_2510.25507v1.pdf      bench_fixtures/large.pdf

# 3. Stage the cdylib where each binding expects it
mkdir -p go/lib/linux_amd64 lib
cp target/release/libpdf_oxide.so go/lib/linux_amd64/
cp target/release/libpdf_oxide.so lib/
```

## Build each runner

```bash
# Rust
cargo build --release --bin rust_bench -p pdf_oxide

# Go
cd go && go build -o ../target/go_bench ./cmd/bench && cd ..

# C#
dotnet build csharp/PdfOxide.Bench/PdfOxide.Bench.csproj -c Release

# JS (requires node-gyp + the compiled cdylib in ./lib)
cd js && npm install --ignore-scripts && npx tsc && node scripts/fix-esm-imports.js && npx node-gyp rebuild && cd ..

# Python (the wheel of the binding)
maturin develop --release --features python

# Java (the JNI library, then the binding's classes)
cargo build --release -p pdf_oxide_jni
(cd java && mvn -q -P'!dev' compile dependency:build-classpath -Dmdep.includeScope=runtime -Dmdep.outputFile=$PWD/../java_cp.txt)
```

## Run

```bash
FIXTURES="bench_fixtures/tiny.pdf bench_fixtures/small.pdf bench_fixtures/medium.pdf bench_fixtures/large.pdf"
export LD_LIBRARY_PATH=$(pwd)/target/release

target/release/rust_bench                                                             $FIXTURES
target/go_bench                                                                       $FIXTURES
csharp/PdfOxide.Bench/bin/Release/net10.0/csharp_bench                                 $FIXTURES
node js/tests/bench.mjs                                                               $FIXTURES
python3 bench/python_bench.py                                                         $FIXTURES
java -cp "java/target/classes:$(cat java_cp.txt)" -Dfyi.oxide.pdf.lib.path=$PWD/target/release/libpdf_oxide_jni.so \
     bench/JavaBench.java                                                             $FIXTURES
```

Each command prints one NDJSON line per fixture with the schema:

```json
{
  "language":       "rust" | "go" | "csharp" | "js",
  "fixture":        "tiny.pdf",
  "sizeBytes":      1659,
  "openNs":         152926,
  "extractPage0Ns": 1516958,
  "extractAllNs":   1636347,
  "searchNs":       287197,
  "pageCount":      1,
  "textLen":        648
}
```

Check the runs against each other — equal counts across languages (text
bytes, words, characters, lines, tables, PNG bytes), and no binding's list
read or render more than `--max-ratio` (default 3) times Rust's:

```bash
cat *.ndjson | python3 bench/check_runs.py --max-ratio 3
```

CI runs this check (the `bench-marshal` job in `.github/workflows/bindings.yml`)
on the 20-page synthetic fixture with the Rust, Go, JS, Python and Java
runners. The job fails when the input is empty, a runner or the Rust run is
missing, a run lacks a timing key (only the Python wheel, built without
rendering, may leave the render out: `--no-render python`), two languages
read different counts, a read is past 10 × Rust's, or a binding's ratio to
Rust is more than double the committed baseline's (`bench/baseline.json`,
`--tolerance 1.0`). One run's ratio moves by up to twice between runs on a
busy machine, which sets the tolerance; the per-item marshalling this gate
guards cost 5 to 30 times Rust's per read, so a regression of that kind
fails it. The baseline holds the largest ratio of three runs; record a new
one with `--write-baseline bench/baseline.json` (and keep the larger of
several runs) when a change makes a binding faster, so the next regression
is measured from there.

Every install the job makes is pinned: the actions by commit, Go modules by
`go.sum`, the JS packages by `package-lock.json` (`npm ci`), Maven plugins
and dependencies by the versions `pom.xml` names (cached in `~/.m2`), and
the Python package is the wheel the `python` job built.

## Interpretation

`textLen` is always the UTF-8 byte count of page 0's extracted text. The
four bindings should report identical values — any mismatch is a real
extraction divergence.

On the maintainer's machine (Linux x64, 2026-04), the average `extractAll`
ratio vs the Rust baseline across `small.pdf`, `medium.pdf`, and `large.pdf`
is:

| Binding | Ratio vs Rust | Notes |
|---------|---------------|-------|
| Go      | ~1.15x        | CGo per-call overhead |
| C#      | ~0.77x        | Often faster — the native-path `Mutex<PdfDocument>` overhead doesn't apply at the FFI boundary where the handle is already exclusive |
| JS/TS   | ~1.23x        | N-API marshaling |

Re-run after any Rust FFI change to confirm no regression. A ratio worse
than ~2x on `extractAll` for a real-size fixture warrants profiling.
