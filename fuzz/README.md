# Fuzz targets

Each target feeds untrusted bytes to the library and must never panic, only
return an error. The crate is its own workspace, so the nightly toolchain
cargo-fuzz needs never touches the normal build.

| Target | Input | Reaches | Oracle beside "no panic" |
|---|---|---|---|
| `fuzz_parse` | a PDF | the parser, the stream filters, decryption and text extraction | the same page extracts the same text twice |
| `fuzz_render` | a PDF | page rendering, with the DCT, CCITT, JBIG2 (`hayro-jbig2`) and JPEG 2000 (`hayro-jpeg2000`) image decoders when a seed carries those images | the same page renders the same pixels twice |
| `fuzz_signatures` | `/Contents` bytes, and a PDF | the BER, CMS, certificate, timestamp and `/ByteRange` parsers | every parser gives the same answer twice |
| `fuzz_roundtrip` | a PDF | the writer, on the object graph a hostile file leaves after repair | the saved file opens again with the same page count and the same text on every page |
| `fuzz_image_decoders` | a 4-byte header and an image stream | the DCT, CCITT (Group 3 and 4), JBIG2 (with and without globals) and JPEG 2000 decoders, through extraction and rendering | the image renders the same pixels twice |
| `fuzz_encryption` | a password, or a whole encryption dictionary | password authentication at R2-R6, SASLprep, the R6 hash, stream and string decryption | each seed's own passwords authenticate; any password gets the same answer twice |

The page-level targets start from `fuzz/seeds/`: small synthetic PDFs, one
construct each, among them an image of each filter (`dct_image.pdf`,
`ccitt_group4_and_group3_images.pdf`, `jbig2_mmr_and_arithmetic_images.pdf`,
`jpx_image.pdf`) and a document encrypted at each revision
(`encrypted_*.pdf`, empty user password, owner password `owner`). The two
targets that read something other than a PDF start from
`fuzz/seeds_raw/<target>/`. All of them are written by
`tools/gen_fuzz_seeds.py` (no third-party file), and
`tests/test_fuzz_seeds_reach_their_decoders.rs` checks that each image seed
decodes to its known picture and each encrypted seed decrypts — a seed
rejected one step before its decoder would otherwise go unnoticed.

`Cargo.toml` here enables the `rendering` and `signatures` features. Without
`rendering` the renderer is not compiled, and the JBIG2 and JPEG 2000
decoders, external crates that read the two most complex codecs a PDF
carries, would go unfuzzed. Keep the feature when editing the manifest.

The library's cryptography comes in two mutually exclusive builds, and the
fuzz crate builds either: the default (`legacy-crypto`, which reads R2-R4
with MD5 and RC4) and FIPS (`--no-default-features --features fips`, which
installs the AWS-LC provider in each target's `init` and refuses R2-R4). The
nightly workflow runs both.

Run a target locally, with the nightly named in `tools/run_fuzz.py`
(`rustup toolchain install nightly-2026-12-28`):

    tools/run_fuzz.py --replay
    cargo +nightly-2026-12-28 fuzz run fuzz_render fuzz/corpus/fuzz_render fuzz/seeds -- -max_total_time=300
    cargo +nightly-2026-12-28 fuzz run fuzz_encryption fuzz/corpus/fuzz_encryption fuzz/seeds_raw/fuzz_encryption
    CFLAGS=-fno-sanitize=address CXXFLAGS=-fno-sanitize=address \
      cargo +nightly-2026-12-28 fuzz run --no-default-features --features fips fuzz_encryption

The FIPS module cannot be built with the address sanitizer, which `cc` passes
on to C code; the Rust code keeps it. `tools/run_fuzz.py` sets these flags.

## What a red fuzz job means

`tools/run_fuzz.py` runs the targets in CI, in two parts.

**Replay** (`--replay`) runs every file of `fuzz/regressions/<target>/` once:
each is an input that failed and was fixed. Nothing random is involved, so a
failure here means the change broke something that worked.

**Exploration** (`--explore SECONDS`) looks for new inputs and depends on
chance. On a pull request each find is run again on the base commit: the job
fails only for one the change brought in, and reports one the base has too as
a warning. The nightly run fails on any find. Either way the run goes on after
a find, so it reports all it found, and leaves the inputs in the artifact.

A slow input is a find too: its cost is out of proportion to its size, the
denial-of-service class `src/limits.rs` exists to stop. libFuzzer reports one
over 5 seconds; the script times it three times and counts it when the best
is over half of that, so a busy runner does not decide.

To fix a find: write a synthetic unit test for its cause, fix it, and commit
the input to `fuzz/regressions/<target>/`.
