#![no_main]

mod provider;

use libfuzzer_sys::fuzz_target;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// Pages rendered per input. Pages after the first are loaded lazily, so
/// their resources are reached only by rendering them; `/Count` is
/// attacker-controlled, so the walk is capped.
const MAX_PAGES: usize = 4;

// Rasterise arbitrary bytes.
//
// `fuzz_parse` stops at `extract_text`, so it never enters `src/rendering/` —
// and until this crate named the `rendering` feature, that code was not even
// compiled into a fuzz binary. The whole category of rendering defects was
// therefore unreachable by construction: a zero-dimension soft mask, an array
// colour space indexed out of range, unguarded form-XObject and tiling-pattern
// recursion, a self-referential `/FunctionType 3` reached from a shading.
//
// That last one is why this matters more than coverage arithmetic. The crate
// builds with `panic = "abort"`, so an overflowed stack is a SIGSEGV rather
// than a catchable error — a dead host process, not a rejected file — and a
// 400-byte document can cause it.
//
// The contract is the same as the parse target's: no input may panic, abort or
// hang. A malformed document must surface as `Err`.
//
// Rendered at a low DPI so a hostile `/MediaBox` cannot turn a fuzz case into
// an allocation the fuzzer reads as a hang rather than a bug, and at a small
// pixel budget for the same reason: a page may name any size, and encoding even
// a million pixels twice takes seconds when instrumented. A Letter page has
// thirty thousand at this DPI.
fuzz_target!(init: provider::install(), |data: &[u8]| {
    let Ok(doc) = PdfDocument::from_bytes(data.to_vec()) else {
        return;
    };
    let mut options = RenderOptions::default();
    options.dpi = 18;
    options.max_output_pixels = 250_000;
    for page in 0..doc.page_count().unwrap_or(0).min(MAX_PAGES) {
        render_twice(&doc, page, &options);
    }
});

fn render_twice(doc: &PdfDocument, page: usize, options: &RenderOptions) {
    let first = render_page(doc, page, options);

    // A second oracle beside the panic one.
    //
    // A panic-only oracle is blind by construction to every defect where a
    // hostile value produces a *plausible wrong answer* — an out-of-range
    // identifier truncating onto a valid one, a cross-reference stride
    // wrapping to 1 — and a target can run for a CPU-year reporting success
    // throughout.
    //
    // Rendering the same bytes twice must give the same pixels. This cannot
    // see a wrong answer, but it does see an *unstable* one, and instability
    // is how uninitialised memory, iteration over an unordered collection
    // inside a single call, and dependence on time or address layout show
    // themselves. The process-level half of this — two processes, so two hash
    // seeds — is `tests/differential_render_stable.rs`; a fuzz target shares
    // one seed and so is the wrong place for it.
    let second = render_page(doc, page, options);
    match (first, second) {
        (Ok(a), Ok(b)) => {
            assert_eq!(a.width, b.width, "width differed between two renders");
            assert_eq!(a.height, b.height, "height differed between two renders");
            assert!(
                a.data == b.data,
                "the same bytes rendered differently twice ({} vs {} bytes)",
                a.data.len(),
                b.data.len()
            );
        },
        (Err(_), Err(_)) => {},
        (a, b) => panic!(
            "rendering the same bytes succeeded once and failed once: {} then {}",
            if a.is_ok() { "ok" } else { "err" },
            if b.is_ok() { "ok" } else { "err" }
        ),
    }
}
