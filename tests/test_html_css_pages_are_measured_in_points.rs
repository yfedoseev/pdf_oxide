//! A page converted from HTML has its size in PDF points, not CSS pixels.
//!
//! CSS lays a page out in px, and a px is three quarters of a point (CSS
//! Values 4 §6.2: 1in = 96px = 72pt). The painter handed its px coordinates
//! to the writer as points, so an A4 page came out 794 × 1123 pt, a third too
//! large each way, and 16px text was set at 16pt.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn convert(html: &str, css: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, css, DEJAVU.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("re-open")
}

fn page_size(doc: &PdfDocument) -> (f32, f32) {
    let (x0, y0, x1, y1) = doc.get_page_media_box(0).expect("media box");
    (x1 - x0, y1 - y0)
}

#[test]
fn test_page_and_text_sizes_are_in_points() {
    // A4 is 210 × 297 mm = 595.28 × 841.89 pt.
    let (w, h) = page_size(&convert("<p>A4</p>", ""));
    assert!((w - 595.28).abs() < 0.5 && (h - 841.89).abs() < 0.5, "A4 page is {w} × {h}");

    // Letter is 8.5 × 11 in = 612 × 792 pt.
    let (w, h) = page_size(&convert("<p>Letter</p>", "@page { size: letter }"));
    assert!((w - 612.0).abs() < 0.5 && (h - 792.0).abs() < 0.5, "letter page is {w} × {h}");

    // 16px is 12pt.
    let doc = convert("<p>Sized</p>", "p { font-size: 16px }");
    let spans = doc.extract_spans(0).expect("spans");
    let span = spans
        .iter()
        .find(|s| s.text.contains("Sized"))
        .expect("span");
    assert!((span.font_size - 12.0).abs() < 0.05, "16px text set at {}", span.font_size);
}
