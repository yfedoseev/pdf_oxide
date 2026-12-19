//! A form XObject whose text selects no font draws in the font current
//! where the form is drawn: the form begins with the graphics state of its
//! `Do`, the text font among it (ISO 32000-1:2008 §8.10.1, §9.3.1). The
//! form's resources name another font `/F1` too; they apply to a `Tf` in
//! the form, and the form has none. The run is decoded and named in the
//! page's font.

mod common;

use pdf_oxide::PdfDocument;

/// The page selects `/F1`, Courier, and draws a form whose own resources
/// name Times-Roman `/F1` and whose content is `form`.
fn pdf_with_form(form: &[u8]) -> Vec<u8> {
    let page =
        b"BT /F1 12 Tf 72 700 Td (Page line) Tj ET BT /F1 12 Tf ET q 1 0 0 1 0 0 cm /Fm1 Do Q \
                 BT 72 300 Td (Page after) Tj ET";
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /XObject << /Fm1 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", page)),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec()),
        (
            6,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 7 0 R >> >>",
                form,
            ),
        ),
        (7, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_vec()),
    ])
}

#[test]
fn test_a_form_run_with_no_font_of_its_own_is_named_for_the_page_s_font() {
    let doc = PdfDocument::from_bytes(pdf_with_form(b"BT 72 500 Td (Form line) Tj ET")).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let font_of = |text: &str| {
        spans
            .iter()
            .find(|s| s.text.contains(text))
            .map(|s| s.font_name.clone())
    };
    assert_eq!(font_of("Page line").as_deref(), Some("Courier"), "{spans:?}");
    assert_eq!(font_of("Form line").as_deref(), Some("Courier"), "{spans:?}");
}

#[test]
fn test_a_state_the_form_saves_and_restores_keeps_the_font_current_at_its_do() {
    // `q` saves the graphics state, the text font among it, and `Q` gives
    // that font back (§8.4.2): the font object current at the `Do`, not the
    // font the form's resources name `/F1`.
    let doc = PdfDocument::from_bytes(pdf_with_form(
        b"q 1 0 0 1 0 0 cm Q BT 72 500 Td (Form line) Tj ET",
    ))
    .unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let font_of = |text: &str| {
        spans
            .iter()
            .find(|s| s.text.contains(text))
            .map(|s| s.font_name.clone())
    };
    assert_eq!(font_of("Form line").as_deref(), Some("Courier"), "{spans:?}");
}

#[test]
fn test_a_form_s_own_font_ends_with_its_q_and_with_the_form() {
    // Inside the form `/F1` selects Times-Roman until the `Q`; after the
    // form the page draws in Courier again.
    let doc = PdfDocument::from_bytes(pdf_with_form(
        b"q BT /F1 10 Tf 72 520 Td (Form own) Tj ET Q BT 72 500 Td (Form line) Tj ET",
    ))
    .unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let font_of = |text: &str| {
        spans
            .iter()
            .find(|s| s.text.contains(text))
            .map(|s| s.font_name.clone())
    };
    assert_eq!(font_of("Form own").as_deref(), Some("Times-Roman"), "{spans:?}");
    assert_eq!(font_of("Form line").as_deref(), Some("Courier"), "{spans:?}");
    assert_eq!(font_of("Page after").as_deref(), Some("Courier"), "{spans:?}");
}
