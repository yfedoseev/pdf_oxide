//! Rebuilding a cross-reference table costs time in proportion to the file.
//!
//! A file whose table cannot be read is rebuilt by scanning it (§7.5.4 gives
//! no recovery procedure; this one is ours). Two scans were quadratic:
//!
//! - every `trailer <<` was parsed as a dictionary running on to the end of
//!   the file, so a file of many unterminated `trailer <<` parsed the rest of
//!   the file once for each;
//! - reading an object line by line searched everything read so far for
//!   `endobj` after every line, so an object of many short lines searched it
//!   once per line.
//!
//! A ratio, not a duration (see `test_page_cost_does_not_grow_with_page_count`):
//! four times the file is four times linear work and sixteen times quadratic.

mod common;

use pdf_oxide::PdfDocument;
use std::time::Duration;

fn open_cost(pdf: &[u8], runs: usize) -> Duration {
    (0..runs)
        .map(|_| {
            let start = common::cost::thread_cpu();
            let _ = PdfDocument::from_bytes(pdf.to_vec());
            common::cost::thread_cpu().saturating_sub(start)
        })
        .min()
        .expect("at least one run")
}

fn assert_linear(small: &[u8], large: &[u8]) {
    let (single, quadruple) = (open_cost(small, 3), open_cost(large, 1));
    let ratio = quadruple.as_secs_f64() / single.as_secs_f64().max(1e-6);
    assert!(
        ratio < 8.0 || quadruple < Duration::from_millis(50),
        "{} bytes took {single:?}, {} took {quadruple:?}: ratio {ratio:.1}",
        small.len(),
        large.len()
    );
}

/// No cross-reference table, and `count` unterminated `trailer <<`.
fn many_trailers(count: usize) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n".to_vec();
    pdf.extend_from_slice("trailer << 1 ".repeat(count).as_bytes());
    pdf
}

/// No cross-reference table, and an object 1 of `lines` one-letter lines
/// before the page tree.
fn long_object(lines: usize) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n1 0 obj\n".to_vec();
    pdf.extend_from_slice("t\n".repeat(lines).as_bytes());
    pdf.extend_from_slice(
        b"2 0 obj\n<< /Type /Catalog /Pages 3 0 R >>\nendobj\n\
          3 0 obj\n<< /Type /Pages /Count 0 /Kids [] >>\nendobj\n",
    );
    pdf
}

#[test]
fn test_many_unterminated_trailers_cost_linear_time() {
    assert_linear(&many_trailers(1_000), &many_trailers(4_000));
}

#[test]
fn test_an_object_of_many_lines_costs_linear_time() {
    assert_linear(&long_object(20_000), &long_object(80_000));
}
