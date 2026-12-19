//! A font of the page's resources that a form's content selects keeps
//! selecting it after the form: the form's own resources hold other fonts,
//! and the page's stay visible inside it and unchanged after it (ISO
//! 32000-1:2008 §8.10.1, §7.8.3).
//!
//! The page's /F2 draws code `a` as the glyph `Z` (its `/Differences`), so
//! the text shows which font read each run: a run read without the page's
//! font reads `a`.

mod common;

use pdf_oxide::PdfDocument;

const PAGE_FONT: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
                         /Encoding << /Differences [97 /Z] >> >>";
const PLAIN: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";

#[test]
fn test_the_page_font_a_form_selects_by_its_page_name_selects_it_after_the_form() {
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F2 5 0 R >> /XObject << /Fm 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", b"q /Fm Do Q BT /F2 12 Tf 72 600 Td (a) Tj ET")),
        (5, 0, PAGE_FONT.as_bytes().to_vec()),
        (
            6,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F9 7 0 R >> >>",
                b"BT /F2 10 Tf 72 700 Td (a) Tj ET",
            ),
        ),
        (7, 0, PLAIN.as_bytes().to_vec()),
    ]);
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert_eq!(
        text.matches('Z').count(),
        2,
        "both runs read with the page's /F2, in the form and after it: {text:?}"
    );
    assert!(!text.contains('a'), "{text:?}");
}
