//! Joining a page's text runs into spans costs time in proportion to the
//! number of runs. A page of many short words, each its own text object one
//! word gap from the next on its line, makes every neighbouring pair a merge
//! candidate; asking each candidate whether some other glyph lies in its gap
//! must not scan every run on the page.
//!
//! The page holds rows of 40 two-letter words in Helvetica at 10 pt, each
//! word drawn by its own `BT … ET`, 14 pt from the start of the next (a
//! 2.9 pt gap). Two pages are measured, one with eight times the runs of
//! the other. Expected: the larger page costs about eight times the smaller
//! (linear work), not about sixty-four times (quadratic work), and both
//! finish well within a generous bound.
//!
//! A ratio, not only a duration (as in the marked-content nesting cost test):
//! eight times the runs is eight times linear work and sixty-four times
//! quadratic.
//!
//! ISO 32000-1:2008 §9.4.4 places each run by its own text matrix; nothing
//! in assembling text from them needs every run compared with every other.

mod common;

use common::cost::thread_cpu;
use pdf_oxide::PdfDocument;
use std::time::Duration;

const WORDS_PER_ROW: usize = 40;

fn page(runs: usize) -> Vec<u8> {
    let rows = runs.div_ceil(WORDS_PER_ROW);
    let height = 72 + rows * 12;
    let mut c = String::with_capacity(runs * 40);
    for k in 0..runs {
        let x = 20 + 14 * (k % WORDS_PER_ROW);
        let y = height - 36 - 12 * (k / WORDS_PER_ROW);
        c.push_str(&format!("BT /F1 10 Tf {x} {y} Td (ab) Tj ET\n"));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {height}] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn cost(runs: usize, tries: usize) -> Duration {
    let pdf = page(runs);
    (0..tries)
        .map(|_| {
            let doc = PdfDocument::from_bytes(pdf.clone()).expect("open");
            let start = thread_cpu();
            let spans = doc.extract_spans(0).expect("spans");
            let elapsed = thread_cpu().saturating_sub(start);
            assert!(!spans.is_empty(), "no spans on a page of {runs} runs");
            elapsed
        })
        .min()
        .expect("at least one try")
}

#[test]
fn test_merging_the_runs_of_a_dense_page_is_linear() {
    let (small, large) = common::cost::least_costs(|| cost(3_000, 1), || cost(24_000, 1));
    // Linear work: about 8x. Quadratic work: about 64x.
    let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-6);
    assert!(
        ratio < 20.0 || large < Duration::from_millis(250),
        "3,000 runs took {small:?}, 24,000 took {large:?}: ratio {ratio:.1}"
    );
    assert!(
        large < Duration::from_secs(30),
        "24,000 runs took {large:?}, beyond any linear cost"
    );
}
