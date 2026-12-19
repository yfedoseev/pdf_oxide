//! A Type 3 glyph description may show text in its own font (ISO 32000-1:2008
//! §9.6.5 lets a glyph description use any operator a content stream may, text
//! included), and the depth bound alone does not bound the work: a glyph that
//! shows ten of itself, nested eight deep, is 10^8 glyph descriptions. A render
//! of such a page — composite and separation plates alike — stops running glyph
//! descriptions past a per-render budget, says so, and returns in seconds.
#![cfg(feature = "rendering")]

mod common;

use std::sync::mpsc;
use std::time::Duration;

use common::build_pdf_from_objects;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{render_page, render_separation, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream(content: &str) -> Vec<u8> {
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// A page showing one glyph of a Type 3 font whose glyph `a` fills a square and
/// then shows `aaaaaaaaaa` in the same font at a tenth of its size.
fn self_similar_page() -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("BT 0 0 0 1 k /F1 80 Tf 10 10 Td (a) Tj ET")),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
              /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /a 6 0 R >> \
              /Encoding << /Type /Encoding /Differences [97 /a] >> \
              /FirstChar 97 /LastChar 97 /Widths [1000] \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            6,
            0,
            stream(
                "1000 0 0 0 1000 1000 d1 0 0 50 50 re f BT /F1 100 Tf 0 500 Td (aaaaaaaaaa) Tj ET",
            ),
        ),
    ])
}

/// `work` run on its own thread, with its result if it finishes in `secs`.
fn within<T: Send + 'static>(secs: u64, work: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(work());
    });
    rx.recv_timeout(Duration::from_secs(secs)).ok()
}

fn reported_skips(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_the_composite_render_of_a_self_similar_type3_font_is_bounded_and_reported() {
    let done = within(60, || {
        let doc = PdfDocument::from_bytes(self_similar_page()).unwrap();
        let mut opts = RenderOptions::default();
        opts.dpi = 72;
        opts.format = ImageFormat::RawRgba8;
        render_page(&doc, 0, &opts).unwrap();
        reported_skips(&doc)
    });
    let skips = done.expect("the render returns within a minute");
    assert!(
        skips
            .iter()
            .any(|m| m.contains("Type 3") && m.contains("budget")),
        "the spent budget is reported: {skips:?}"
    );
}

#[test]
fn test_the_plates_of_a_self_similar_type3_font_are_bounded_and_reported() {
    let done = within(60, || {
        let doc = PdfDocument::from_bytes(self_similar_page()).unwrap();
        render_separation(&doc, 0, "Black", 72).unwrap();
        reported_skips(&doc)
    });
    let skips = done.expect("the plate render returns within a minute");
    assert!(
        skips
            .iter()
            .any(|m| m.contains("Type 3") && m.contains("budget")),
        "the spent budget is reported: {skips:?}"
    );
}

/// The budget is per render, through either entry point: one renderer that
/// spends it on the self-similar page draws a plain Type 3 glyph of the next
/// page it renders.
#[test]
fn test_a_reused_renderer_starts_each_render_with_a_full_type3_budget() {
    use pdf_oxide::rendering::PageRenderer;
    let done = within(60, || {
        let mut opts = RenderOptions::default();
        opts.dpi = 72;
        opts.format = ImageFormat::RawRgba8;
        let mut renderer = PageRenderer::new(opts);
        let heavy = PdfDocument::from_bytes(self_similar_page()).unwrap();
        renderer.render_page_with_options(0, &heavy).unwrap();
        // The self-similar page's first glyph alone: a plain square, no nesting.
        // Same length, so the cross-reference offsets stay valid.
        let mut plain = self_similar_page();
        let nested: &[u8] = b"BT /F1 100 Tf 0 500 Td (aaaaaaaaaa) Tj ET";
        let at = plain
            .windows(nested.len())
            .position(|w| w == nested)
            .unwrap();
        plain[at..at + nested.len()].fill(b' ');
        let plain = PdfDocument::from_bytes(plain).unwrap();
        let img = renderer.render_page_with_options(0, &plain).unwrap();
        // The square fills (10, 10)..(14, 14) of the page: row 100 - 12, column 12.
        img.data[((88 * img.width + 12) * 4) as usize]
    });
    let red = done.expect("both renders return");
    assert!(red < 40, "the second render draws its Type 3 glyph: red {red}");
}
