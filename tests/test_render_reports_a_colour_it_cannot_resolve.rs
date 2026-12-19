//! A colour the renderer cannot resolve is reported, not only guessed.
//!
//! A Separation colour space maps its tint through a function into its
//! alternate space (ISO 32000-1 §8.6.6.4). When the function cannot be read,
//! the renderer paints an approximation so the page still renders — the
//! right recovery — but said nothing, so every element in that colour came
//! out in a colour the file does not describe, with no record of it.

#![cfg(feature = "rendering")]

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{PageRenderer, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page filling a square in a spot colour whose tint transform is a string,
/// not a function.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 5];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
         /Resources << /ColorSpace << /CS0 [/Separation /Spot /DeviceRGB (not a function)] >> >> \
         /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"/CS0 cs 1 scn 10 10 100 100 re f");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_an_unreadable_tint_transform_is_reported() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    PageRenderer::new(RenderOptions::default())
        .render_page(&doc, 0)
        .expect("the page still renders");
    let notes: Vec<String> = doc
        .take_structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect();
    assert!(
        notes.iter().any(|m| m.contains("Separation")),
        "the unresolved spot colour was not reported: {notes:?}"
    );
}
