# Seed corpus for `fuzz_render`

Inputs that reach the rendering paths quickly, so the fuzzer starts from the
shapes this target exists to find rather than rediscovering the PDF grammar.
The committed seeds are written by `tools/gen_fuzz_seeds.py` into
`fuzz/seeds`; the corpus each run grows is cached between runs.

Keep these small. libFuzzer prefers short inputs and a large seed is a slow
seed.
