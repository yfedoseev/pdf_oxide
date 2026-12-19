//! After a form XObject that has fonts of its own, text the page shows with
//! the font it selected before the form, without a new `Tf`, is read with
//! the page's font: the form's resources apply only while it runs (ISO
//! 32000-1:2008 §8.10.1, which restores the graphics state, text state and
//! font included).
//!
//! The page's /F1 draws code `a` as the glyph `Z`; the form names another
//! font /F1 of its own, the plain face. The form is drawn without `q`/`Q`.

mod common;

use pdf_oxide::PdfDocument;

#[test]
fn test_text_after_a_form_with_its_own_f1_reads_with_the_page_s_f1() {
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /XObject << /Fm 6 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            common::stream_body(
                "",
                b"BT /F1 12 Tf 72 700 Td (a) Tj ET /Fm Do BT 72 600 Td (a) Tj ET",
            ),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
              /Encoding << /Differences [97 /Z] >> >>"
                .to_vec(),
        ),
        (
            6,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F1 7 0 R >> >>",
                b"BT /F1 10 Tf 72 500 Td (b) Tj ET",
            ),
        ),
        (7, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ]);
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert_eq!(
        text.matches('Z').count(),
        2,
        "both page runs read with the page's /F1: {text:?}"
    );
}
