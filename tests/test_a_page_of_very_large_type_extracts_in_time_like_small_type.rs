//! A page of runs set in very large type extracts in time comparable to the
//! same page in small type.
//!
//! Each run is placed by its own text matrix (ISO 32000-1 §9.4.4); nothing
//! in assembling lines needs every pair of runs compared. The passes that
//! gathered runs near a baseline widened their window by the font size, so
//! once the type was tall enough every run on the page fell in every window
//! and the cost grew with the square of the run count.
//!
//! The bound here is a loose guard against that square coming back: timing
//! varies with the machine's load, so the exact work is held by a unit test
//! that counts the runs row snapping measures (`utils` tests).

mod common;

use pdf_oxide::PdfDocument;

/// The largest page (14,400 units a side) with `runs` two-letter runs at
/// `size` points, each at a point of its own.
fn page(runs: usize, size: f32) -> Vec<u8> {
    let mut content = String::new();
    for i in 0..runs {
        let x = (i * 7919) % 14_000;
        let y = 200 + (i * 104_729) % 13_900;
        content.push_str(&format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm (ab) Tj ET\n"));
    }
    let stream = format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1);
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 14400 14400] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream.into_bytes()),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

fn spans_time(pdf: Vec<u8>) -> (std::time::Duration, usize) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let start = common::cost::thread_cpu();
    let spans = doc.extract_spans(0).unwrap();
    (common::cost::thread_cpu().saturating_sub(start), spans.len())
}

#[test]
fn test_six_thousand_runs_in_very_large_type_cost_about_what_small_type_costs() {
    const RUNS: usize = 6000;
    let (small, small_spans) = spans_time(page(RUNS, 10.0));
    let (large, large_spans) = spans_time(page(RUNS, 2500.0));
    eprintln!("10 pt: {small:?} ({small_spans} spans); 2500 pt: {large:?} ({large_spans} spans)");
    assert!(small_spans > 0 && large_spans > 0);
    assert!(
        large <= small * 20 + std::time::Duration::from_secs(5),
        "large type took {large:?} against {small:?} for small type"
    );
}
