//! A document set in small print still has its headings found.
//!
//! The heading base size was taken from the text at 9 pt and above, page by
//! page. A proceedings template sets its body at 8 pt: the only text above
//! the floor is the headings themselves, which then became the base, so no
//! line on the page was larger than "the body" and none was a heading. The
//! document's own body size — the size most of its characters are set in,
//! as pymupdf4llm measures it — is used when that body is small print. Small
//! print sets its headings in bold, and only bold text counts as a heading
//! against that base: a quotation or a lead-in a point larger than the body
//! is not one.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One page: `heading` at `size` pt in Helvetica-Bold (`/F2`) when `bold`,
/// else regular, above twenty lines of 8 pt body text.
fn small_print_page(heading: &str, size: f32, bold: bool) -> Vec<u8> {
    let font = if bold { "F2" } else { "F1" };
    let mut content = format!("BT /{font} {size} Tf 72 740 Td ({heading}) Tj ET\n");
    for i in 0..20 {
        content.push_str(&format!(
            "BT /F1 8 Tf 72 {} Td (Body line {i} of the small print proceedings text runs on.) Tj ET\n",
            720 - i * 11
        ));
    }
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, content.as_bytes());
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

fn markdown(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    doc.to_markdown(0, &ConversionOptions::default()).unwrap()
}

#[test]
fn test_a_bold_heading_over_8pt_body_text_is_a_heading() {
    let md = markdown(small_print_page("Materials and Methods", 12.0, true));
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Methods")),
        "{md}"
    );
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("Body line")),
        "{md}"
    );
}

/// **The control.** A regular-weight line a little larger than the small
/// print — a quotation, a lead-in, two points up — stays body text. A lone
/// regular line half again the body's size is the page's title, as a
/// size-only reader (pymupdf4llm) also takes it; that case is the markdown
/// converter's `test_a_small_print_pages_lone_large_line_is_a_heading`.
#[test]
fn test_a_regular_line_over_8pt_body_text_is_not_a_heading() {
    let md = markdown(small_print_page("A larger quotation", 10.0, false));
    assert!(!md.lines().any(|l| l.starts_with('#')), "{md}");
}
