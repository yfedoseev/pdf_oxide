//! A form XObject that selects no font draws in the font current at its
//! `Do` (ISO 32000-1:2008 §8.10.1, §9.3.1), and that font is the one each
//! page selects: pages that name different fonts `/F1` draw one form at
//! one place, and each page reads the form's run in its own font, though
//! the form is read from the cache of forms already drawn. The form has
//! resources of its own (a font its content does not select), as a form
//! must for its spans to be cached.

mod common;

use pdf_oxide::PdfDocument;

const PAGE_FONTS: [&str; 3] = ["Helvetica", "Helvetica", "Courier"];

fn pdf() -> Vec<u8> {
    let font =
        |base: &str| format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} >>").into_bytes();
    let page = b"BT /F1 12 Tf 72 700 Td (Page line) Tj ET q 1 0 0 1 0 0 cm /Fm1 Do Q";
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [10 0 R 11 0 R 12 0 R] /Count 3 >>".to_vec()),
        (3, 0, common::stream_body("", page)),
        (
            4,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F9 20 0 R >> >>",
                b"BT 72 500 Td (Form line) Tj ET",
            ),
        ),
        (20, 0, font("Helvetica")),
        (21, 0, font("Courier")),
    ];
    for (i, base) in PAGE_FONTS.iter().enumerate() {
        let font_id = if *base == "Courier" { 21 } else { 20 };
        objects.push((
            10 + i as u32,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R \
                 /Resources << /Font << /F1 {font_id} 0 R >> /XObject << /Fm1 4 0 R >> >> >>"
            )
            .into_bytes(),
        ));
    }
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_each_page_reads_the_form_s_run_in_the_font_the_page_selects() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    for (page, page_font) in PAGE_FONTS.iter().enumerate() {
        let spans = doc.extract_spans(page).unwrap();
        let font_of = |text: &str| {
            spans
                .iter()
                .find(|s| s.text.contains(text))
                .map(|s| s.font_name.clone())
        };
        assert_eq!(font_of("Page line").as_deref(), Some(*page_font), "page {page}: {spans:?}");
        assert_eq!(font_of("Form line").as_deref(), Some(*page_font), "page {page}: {spans:?}");
    }
}
