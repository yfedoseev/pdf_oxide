//! Annotations drawn without an appearance stream of their own leave the page
//! visible:
//!
//! - a link whose border is wider than its rectangle draws no border — stroked
//!   inside the rectangle, such a border spilled into a solid block over the
//!   text around the link;
//! - a text annotation's icon keeps its own size at the top-left of its
//!   rectangle (ISO 32000-1:2008 §12.5.6.4: it behaves as if NoZoom and
//!   NoRotate were set), so a page-sized rectangle is not painted over.

#![cfg(feature = "rendering")]

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200 x 200 page with a line of text and `annot` as its one annotation.
fn page(annot: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /Annots [6 0 R] >>",
    );
    stream(&mut buf, &mut off, 4, b"BT /F1 12 Tf 20 100 Td (Visible text) Tj ET\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, annot);
    write_xref(&mut buf, &off);
    buf
}

/// Share of the rendered page's pixels that are not near white.
fn painted_share(pdf: Vec<u8>) -> f64 {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let png = render_page(&doc, 0, &RenderOptions::default())
        .expect("render")
        .data;
    let img = image::load_from_memory(&png).expect("png").to_rgb8();
    let painted = img
        .pixels()
        .filter(|p| p.0.iter().any(|&c| c < 200))
        .count();
    painted as f64 / (img.width() * img.height()) as f64
}

#[test]
fn test_a_link_border_wider_than_its_rect_paints_no_block() {
    let share = painted_share(page(
        "<< /Type /Annot /Subtype /Link /Rect [20 90 180 110] /Border [0 0 112] /C [0 0 1] \
         /A << /S /URI /URI (https://example.org) >> >>",
    ));
    assert!(share < 0.05, "only the text is painted, no border block: {share:.3}");
}

#[test]
fn test_a_note_on_a_page_sized_rect_keeps_its_icon_size() {
    let share = painted_share(page("<< /Type /Annot /Subtype /Text /Rect [0 0 200 200] /F 4 >>"));
    assert!(share < 0.05, "the icon stays icon-sized, the page stays visible: {share:.3}");
}
