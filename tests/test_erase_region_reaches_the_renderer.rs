//! An erased region is not painted.
//!
//! `PdfDocument::erase_region` had **four** consumers and every one of them was
//! a span filter in the text pipeline;
//! `git grep erase_regions src/rendering/` returned nothing. So all four text
//! surfaces lost the content while the rasterised page came back
//! byte-identical. A caller building redaction on this API and exporting the
//! page image shipped exactly what they meant to remove — and both bindings
//! dropped even the Rust method's "subsequent text extractions" caveat, leaving
//! only *"Erase multiple rectangular regions on a page."*
//!
//! **No ISO 32000-1 clause governs this.** The spec defines no erase operation
//! on a consumer's in-memory model. §12.5.6.23's redaction *annotation* is a
//! marker in the file, not a caller-supplied rectangle, and citing it would be
//! citing a different construct. The contract is the crate's own, and the
//! defect is that the feature was built as an extraction-time filter and named
//! as a document mutation.
//!
//! **Two fields share the name and must not be confused.**
//! `PdfDocument::erase_regions` is the extraction-time filter this issue is
//! about. `DocumentEditor::erase_regions` is a separate field consumed
//! destructively at save — that collision is the whole defect.
//!
//! **This masks, it does not redact.** White fill, matching what the save path
//! already emitted, so text, raster and saved bytes give one answer. The glyphs
//! stay in the content stream; `test_masked_text_is_still_present_in_the_saved_file`
//! in the editor's suite states the same limit from the other side.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::geometry::Rect;
use pdf_oxide::rendering::{ImageFormat, PageRenderer, RenderOptions};

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Body text high on the page, footer text near the bottom.
fn page_with_a_footer() -> Vec<u8> {
    let content = "BT /F1 24 Tf 1 0 0 1 60 700 Tm (BODYTEXT) Tj ET\n\
                   BT /F1 24 Tf 1 0 0 1 60 40 Tm (FOOTERTEXT) Tj ET\n";
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

/// Fraction of pixels carrying ink.
fn ink(rgba: &[u8]) -> f64 {
    let total = rgba.len() / 4;
    let dark = rgba
        .chunks(4)
        .filter(|c| c[0] < 200 || c[1] < 200 || c[2] < 200)
        .count();
    dark as f64 / total.max(1) as f64
}

/// Render the fixture, optionally erasing the footer band first.
fn render(erase: Option<Rect>) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(page_with_a_footer()).expect("open");
    if let Some(r) = erase {
        doc.erase_region(0, r).expect("erase");
    }
    let mut opts = RenderOptions::default();
    opts.format = ImageFormat::RawRgba8;
    PageRenderer::new(opts)
        .render_page(&doc, 0)
        .expect("render")
        .data
}

const FOOTER_BAND: Rect = Rect {
    x: 0.0,
    y: 0.0,
    width: 612.0,
    height: 100.0,
};

#[test]
fn test_erased_region_is_not_painted() {
    let plain = render(None);
    let erased = render(Some(FOOTER_BAND));

    // Premise: the fixture must paint something, or "less ink" is satisfied by
    // a blank page either way.
    assert!(ink(&plain) > 0.0, "premise: the unerased page must carry ink");
    assert_ne!(
        plain, erased,
        "the rasterised page was byte-identical after erase_region — the \
         renderer had no knowledge of the mask"
    );
    assert!(
        ink(&erased) < ink(&plain),
        "erasing a band that contains text must remove ink: {:.5} -> {:.5}",
        ink(&plain),
        ink(&erased)
    );
}

#[test]
fn test_region_containing_nothing_leaves_the_ink_alone() {
    // The control. Erasing an empty band must not reduce ink — otherwise
    // "paint the whole page white" would pass the test above.
    let plain = render(None);
    let erased = render(Some(Rect::new(0.0, 300.0, 612.0, 100.0)));
    assert!(
        (ink(&erased) - ink(&plain)).abs() < 1e-9,
        "erasing a blank band changed the ink: {:.5} -> {:.5}",
        ink(&plain),
        ink(&erased)
    );
}

#[test]
fn test_text_and_raster_agree_about_an_erased_region() {
    // The differential the analysis calls the durable artefact: it encodes no
    // expected coverage, only that the two surfaces reach the same conclusion.
    let doc = PdfDocument::from_bytes(page_with_a_footer()).expect("open");
    doc.erase_region(0, FOOTER_BAND).expect("erase");

    let text_has_footer = doc
        .extract_text(0)
        .unwrap_or_default()
        .contains("FOOTERTEXT");

    let mut opts = RenderOptions::default();
    opts.format = ImageFormat::RawRgba8;
    let erased = PageRenderer::new(opts)
        .render_page(&doc, 0)
        .expect("render")
        .data;
    let raster_has_footer = ink(&erased) >= ink(&render(None));

    assert_eq!(
        text_has_footer, raster_has_footer,
        "the text surface says the footer is {} while the raster says {} — \
         four defects in this release were two surfaces disagreeing",
        text_has_footer, raster_has_footer
    );
}

#[test]
fn test_clearing_the_regions_restores_the_paint() {
    // The inverse, so the mask is not sticky.
    let doc = PdfDocument::from_bytes(page_with_a_footer()).expect("open");
    doc.erase_region(0, FOOTER_BAND).expect("erase");
    doc.clear_erase_regions(0).expect("clear");

    let mut opts = RenderOptions::default();
    opts.format = ImageFormat::RawRgba8;
    let after = PageRenderer::new(opts)
        .render_page(&doc, 0)
        .expect("render")
        .data;
    assert!(
        (ink(&after) - ink(&render(None))).abs() < 1e-9,
        "after clear_erase_regions the page must paint as it did before: \
         {:.5} vs {:.5}",
        ink(&after),
        ink(&render(None))
    );
}
