//! Deeply nested marked content costs time in proportion to the stream.
//!
//! Every `BMC`/`BDC` and `EMC`, and every text-showing operator inside marked
//! content, looked through the whole stack of open sequences — for an artifact
//! or excluded layer anywhere above, for the nearest `/MCID`, for the nearest
//! `/ActualText`. A stream that opens n sequences therefore cost O(n²). Each
//! sequence now carries what it inherits from those around it.
//!
//! A ratio, not a duration (see `test_page_cost_does_not_grow_with_page_count`):
//! four times the nesting is four times linear work and sixteen times
//! quadratic.

mod common;

use pdf_oxide::PdfDocument;
use std::time::Duration;

/// A page whose content opens `depth` marked-content sequences, shows text
/// `depth` times inside them, and closes them.
fn nested(depth: usize) -> Vec<u8> {
    let content = format!(
        "{}BT /F1 12 Tf 72 700 Td {}ET\n{}",
        "/S BMC\n".repeat(depth),
        "(x)Tj\n".repeat(depth),
        "EMC\n".repeat(depth)
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn cost(depth: usize, runs: usize) -> Duration {
    let pdf = nested(depth);
    (0..runs)
        .map(|_| {
            let doc = PdfDocument::from_bytes(pdf.clone()).expect("open");
            let start = common::cost::thread_cpu();
            doc.extract_spans(0).expect("spans");
            common::cost::thread_cpu().saturating_sub(start)
        })
        .min()
        .expect("at least one run")
}

#[test]
fn test_nested_marked_content_costs_linear_time() {
    // Both streams stay under the 256 KB at which the text prescan takes
    // over and skips marked content outside text.
    let (single, quadruple) = common::cost::least_costs(|| cost(3_000, 1), || cost(12_000, 1));
    let ratio = quadruple.as_secs_f64() / single.as_secs_f64().max(1e-6);
    assert!(
        ratio < 8.0 || quadruple < Duration::from_millis(50),
        "depth 3000 took {single:?}, 12000 took {quadruple:?}: ratio {ratio:.1}"
    );
}
