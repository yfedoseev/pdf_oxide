//! A `/Differences` name that is no standard glyph name tells no character
//! (ISO 32000-1 §9.10.2). The code keeps the base encoding's character, as
//! producers that rename a subset's glyphs rely on, and the guess is reported.

mod common;

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

fn doc(differences: &str, font: &str) -> PdfDocument {
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", b"BT /F1 12 Tf 72 700 Td (Ooce) Tj ET")),
        (
            5,
            0,
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /{font} \
                 /Encoding << /Type /Encoding /Differences [{differences}] >> >>"
            )
            .into_bytes(),
        ),
    ]);
    PdfDocument::from_bytes(pdf).expect("opens")
}

fn reports(doc: &PdfDocument) -> usize {
    doc.take_structured_warnings()
        .iter()
        .filter(|w| w.category == WarningCategory::ToUnicodeMissing)
        .filter(|w| w.message.contains("/Differences"))
        .count()
}

#[test]
fn test_a_guess_from_the_base_encoding_is_reported_once() {
    let doc = doc("111 /g999", "InventedOne");
    assert_eq!(doc.extract_text(0).expect("text").trim(), "Ooce");
    assert_eq!(reports(&doc), 1);
}

#[test]
fn test_a_name_not_shown_or_a_standard_one_is_not_reported() {
    let unshown = doc("65 /g999", "InventedTwo");
    assert_eq!(unshown.extract_text(0).expect("text").trim(), "Ooce");
    assert_eq!(reports(&unshown), 0);
    let standard = doc("111 /a", "InventedThree");
    assert_eq!(standard.extract_text(0).expect("text").trim(), "Oace");
    assert_eq!(reports(&standard), 0);
}
