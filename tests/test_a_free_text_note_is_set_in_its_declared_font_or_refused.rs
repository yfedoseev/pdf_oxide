//! A FreeText note without an appearance is set in the `/DA` font its form's
//! default resources declare (Table 174, §12.7.3.3), or its text is not drawn
//! and the render says why: a declared TrueType font that has no glyph for a
//! character of the note is not replaced by Helvetica.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page with one FreeText note, black text `contents` at 24 pt in `/Tt`, a
/// TrueType font of the default resources with a glyph for 'i' only.
fn page(contents: &str) -> Vec<u8> {
    build_pdf_from_objects(&[
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [] \
              /DR << /Font << /Tt 5 0 R >> >> >> >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [4 0 R] >>".to_vec(),
        ),
        (
            4,
            0,
            format!(
                "<< /Type /Annot /Subtype /FreeText /Rect [10 10 190 90] \
                 /Contents ({contents}) /DA (/Tt 24 Tf 0 g) >>"
            )
            .into_bytes(),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /TrueType /BaseFont /Arial /FirstChar 105 \
              /LastChar 105 /Widths [500] /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

/// The darkest red value on the page and the render's skip reports.
fn render(pdf: Vec<u8>) -> (u8, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    let darkest = img.data.chunks(4).map(|p| p[0]).min().unwrap_or(255);
    let skips = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect();
    (darkest, skips)
}

#[test]
fn test_a_note_its_declared_font_cannot_show_is_refused_and_reported() {
    let (darkest, skips) = render(page("iM"));
    assert!(darkest > 200, "text was drawn in some face: darkest red {darkest}");
    assert!(
        skips
            .iter()
            .any(|m| m.contains("/Tt") && m.contains("not drawn")),
        "the refusal is reported: {skips:?}"
    );
}
