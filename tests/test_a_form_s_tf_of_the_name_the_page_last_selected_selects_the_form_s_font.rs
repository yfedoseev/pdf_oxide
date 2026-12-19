//! A `Tf` selects the font its name names in the resources in effect where it
//! runs (ISO 32000-1:2008 §9.3.1, §7.8.3): inside a form XObject with fonts of
//! its own, the form's. A `Tf` that repeats the name and size the page last
//! selected selects the form's font, not the page's one of that name.
//!
//! The page selects `/F1`, Helvetica, at 12 pt and draws a form whose own
//! `/F1` is Courier; the form selects `/F1` at 12 pt and shows its line. The
//! line is read in Courier: its characters and its span name Courier.

mod common;

use pdf_oxide::PdfDocument;

fn pdf(form: &[u8]) -> Vec<u8> {
    let page = b"BT /F1 12 Tf 72 700 Td (Page line) Tj ET q 1 0 0 1 0 0 cm /Fm1 Do Q";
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
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (
            6,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 7 0 R >> >>",
                form,
            ),
        ),
        (7, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec()),
    ])
}

fn fonts_of(doc: &PdfDocument, text: &str) -> (Vec<String>, Vec<String>) {
    let spans = doc
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .filter(|s| s.text.contains(text))
        .map(|s| s.font_name)
        .collect();
    let first = text.chars().next().unwrap();
    let chars = doc
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .filter(|c| c.char == first)
        .map(|c| c.font_name)
        .collect();
    (spans, chars)
}

#[test]
fn test_the_form_s_tf_of_the_page_s_last_name_and_size_selects_the_form_s_font() {
    let doc = PdfDocument::from_bytes(pdf(b"BT /F1 12 Tf 72 500 Td (Qx) Tj ET")).unwrap();
    let (spans, chars) = fonts_of(&doc, "Qx");
    assert_eq!(spans, vec!["Courier".to_string()], "the form's run");
    assert_eq!(chars, vec!["Courier".to_string()], "the form's characters");
    let (spans, _) = fonts_of(&doc, "Page line");
    assert_eq!(spans, vec!["Helvetica".to_string()]);
}

#[test]
fn test_the_form_s_tf_after_its_q_and_q_selects_the_form_s_font() {
    // The form's state saves and restores first, as a producer's figure does.
    let doc =
        PdfDocument::from_bytes(pdf(b"q q Q q Q BT ET BT /F1 12 Tf 72 500 Td (Qx) Tj ET")).unwrap();
    let (spans, chars) = fonts_of(&doc, "Qx");
    assert_eq!(spans, vec!["Courier".to_string()], "the form's run");
    assert_eq!(chars, vec!["Courier".to_string()], "the form's characters");
}
