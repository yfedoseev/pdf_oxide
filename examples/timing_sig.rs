//! Per-document, per-surface timing for a two-arm regression sweep.
//!
//! Writes `path<TAB>pages<TAB>open_ms<TAB>text_ms<TAB>md_ms<TAB>html_ms<TAB>text_len<TAB>md_len<TAB>html_len<TAB>status`.
//!
//! Deliberately mirrors `dump_corpus`'s calls exactly — same `from_bytes`,
//! same `authenticate`, same `page_count().min(max_pages)`, same
//! `extract_text` / `to_markdown` / `to_html` per page with
//! `ConversionOptions::default()` — so a timing difference cannot be a
//! difference in what was asked for. Only API that exists in both v0.3.78 and
//! this release is used, which is what lets one probe source build against
//! each arm.
//!
//! Lengths are emitted alongside the times because a surface that got faster
//! by producing less is not faster. Compare both columns or neither.
//!
//! Each document is read from disk into memory before the clock starts on the
//! surfaces, and `open_ms` is reported separately, so page-cache warmth and
//! parse cost do not hide inside the surface numbers.
//!
//! Usage: timing_sig <manifest> <out.tsv> [max_pages]
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;
use std::io::Write;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: timing_sig <manifest> <out.tsv> [max_pages]");
        std::process::exit(2);
    }
    let manifest = std::fs::read_to_string(&args[1]).expect("manifest");
    let max_pages: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut out = std::fs::File::create(&args[2]).expect("out");
    writeln!(
        out,
        "path\tpages\topen_ms\ttext_ms\tmd_ms\thtml_ms\ttext_len\tmd_len\thtml_len\tstatus"
    )
    .unwrap();

    for line in manifest.lines() {
        let path = line.trim();
        if path.is_empty() {
            continue;
        }
        let Ok(bytes) = std::fs::read(path) else {
            writeln!(out, "{path}\t0\t0\t0\t0\t0\t0\t0\t0\tunreadable").unwrap();
            continue;
        };

        let t0 = Instant::now();
        let doc = match PdfDocument::from_bytes(bytes) {
            Ok(d) => d,
            Err(_) => {
                writeln!(out, "{path}\t0\t0\t0\t0\t0\t0\t0\t0\tparse_error").unwrap();
                out.flush().ok();
                continue;
            },
        };
        let _ = doc.authenticate(b"");
        let pages = doc.page_count().unwrap_or(0);
        let open_ms = t0.elapsed().as_millis();
        let n = pages.min(max_pages);
        let opts = ConversionOptions::default();

        // One surface at a time, each over the same page range. Separate loops
        // rather than one interleaved loop: the per-page caches are shared, so
        // interleaving would charge the first surface for warming them and
        // credit the other two.
        let t = Instant::now();
        let mut text_len = 0usize;
        for p in 0..n {
            if let Ok(s) = doc.extract_text(p) {
                text_len += s.len();
            }
        }
        let text_ms = t.elapsed().as_millis();

        let t = Instant::now();
        let mut md_len = 0usize;
        for p in 0..n {
            if let Ok(s) = doc.to_markdown(p, &opts) {
                md_len += s.len();
            }
        }
        let md_ms = t.elapsed().as_millis();

        let t = Instant::now();
        let mut html_len = 0usize;
        for p in 0..n {
            if let Ok(s) = doc.to_html(p, &opts) {
                html_len += s.len();
            }
        }
        let html_ms = t.elapsed().as_millis();

        writeln!(
            out,
            "{path}\t{pages}\t{open_ms}\t{text_ms}\t{md_ms}\t{html_ms}\t{text_len}\t{md_len}\t{html_len}\tok"
        )
        .unwrap();
        out.flush().ok();
    }
}
