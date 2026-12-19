//! A form XObject drawn at one place on many pages names its runs for the
//! form's own fonts on every page, including the pages whose form is read
//! from the cache of forms already drawn (ISO 32000-1:2008 §7.8.3: a form's
//! resources are its own).
//!
//! Four pages give `/F1` four different fonts; each draws, at the same
//! place, a form whose own `/F1` is Times-Roman, and a line of its own.

mod common;

use pdf_oxide::PdfDocument;

const PAGE_FONTS: [&str; 4] = ["Helvetica", "Courier", "Helvetica-Oblique", "Courier-Bold"];

fn pdf() -> Vec<u8> {
    let font =
        |base: &str| format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} >>").into_bytes();
    let form = b"BT /F1 10 Tf 72 500 Td (Form line) Tj ET";
    let page = b"q 1 0 0 1 0 0 cm /Fm1 Do Q BT /F1 12 Tf 72 700 Td (Page line) Tj ET";
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [10 0 R 11 0 R 12 0 R 13 0 R] /Count 4 >>".to_vec()),
        (3, 0, common::stream_body("", page)),
        (
            4,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >>",
                form,
            ),
        ),
        (5, 0, font("Times-Roman")),
    ];
    for (i, base) in PAGE_FONTS.iter().enumerate() {
        let (page_id, font_id) = (10 + i as u32, 20 + i as u32);
        objects.push((
            page_id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R \
                 /Resources << /Font << /F1 {font_id} 0 R >> /XObject << /Fm1 4 0 R >> >> >>"
            )
            .into_bytes(),
        ));
        objects.push((font_id, 0, font(base)));
    }
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_each_page_reads_the_form_s_run_in_the_form_s_font() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    for (page, page_font) in PAGE_FONTS.iter().enumerate() {
        let spans = doc.extract_spans(page).unwrap();
        let font_of = |text: &str| {
            spans
                .iter()
                .find(|s| s.text.contains(text))
                .map(|s| s.font_name.clone())
        };
        assert_eq!(font_of("Form line").as_deref(), Some("Times-Roman"), "page {page}: {spans:?}");
        assert_eq!(font_of("Page line").as_deref(), Some(*page_font), "page {page}: {spans:?}");
    }
}
