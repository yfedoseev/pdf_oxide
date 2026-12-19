//! A page with a hidden layer runs its content operators as they are parsed.
//!
//! Text on an optional content group the document's default configuration
//! turns off (ISO 32000-1:2008 §8.11.4.3) is left out of the extraction, so
//! such a page is walked by the full content parser, which reads the colour
//! and marked-content operators the text-only parser skips. That parser
//! built the whole page's operators into a list before running the first of
//! them. The work is counted, not timed: the operators collected.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const LINES: usize = 300;

/// One page whose odd lines are on a layer the default configuration hides.
fn page_with_a_hidden_layer() -> Vec<u8> {
    let mut content = String::new();
    for l in 0..LINES {
        let line = format!("BT /F1 2 Tf 40 {} Td (line {l}) Tj ET", 780.0 - 2.5 * l as f64);
        if l % 2 == 1 {
            content.push_str(&format!("/OC /L1 BDC {line} EMC\n"));
        } else {
            content.push_str(&format!("{line}\n"));
        }
    }
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> >> >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /Properties << /L1 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (6, 0, b"<< /Type /OCG /Name (Hidden) >>".to_vec()),
    ];
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_a_page_with_a_hidden_layer_collects_no_operators_before_running_them() {
    let doc = PdfDocument::from_bytes(page_with_a_hidden_layer()).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("line 298"), "the visible lines are read: {text:.200}");
    assert!(!text.contains("line 299"), "the hidden layer is left out: {text:.200}");
    assert_eq!(
        pdf_oxide::work::count(pdf_oxide::work::Work::OperatorsCollected),
        0,
        "operators collected into a list before they were run"
    );
}
