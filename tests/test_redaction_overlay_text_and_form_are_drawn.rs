//! Applying a redaction draws its overlay: the /RO form, else /OverlayText in
//! its /DA, over the /IC fill.
//!
//! ISO 32000-1:2008 §12.5.6.23, Table 192: after the redacted content is
//! removed, /RO "specifies the overlay appearance", and without it
//! /OverlayText is drawn in /DA (with /Q and /Repeat) over the region filled
//! with /IC. Only the /IC fill was drawn.
#![cfg(feature = "rendering")]

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::{PdfDocument, RedactionOptions};

/// A page with secret text under a Redact annotation `redact`; object 6 is a
/// form XObject filling its 10 × 10 box red.
fn page(redact: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 60 145 Td (Secret words here) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> \
         /Annots [5 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        redact.to_string(),
        "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length 23 >>\nstream\n\
         1 0 0 rg 0 0 10 10 re f\nendstream"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn redacted(pdf: Vec<u8>) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor.apply_all_redactions().unwrap();
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    editor
        .save_to_bytes_with_options(pdf_oxide::editor::SaveOptions::full_rewrite())
        .unwrap()
}

/// White and red pixels in the region [50, 130) × [140, 165), at 72 dpi.
fn colours(pdf: Vec<u8>) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let (mut white, mut red) = (0, 0);
    for y in 140..165 {
        for x in 50..130 {
            let i = ((h - 1 - y) * w + x) * 4;
            let (r, g, b) = (img.data[i], img.data[i + 1], img.data[i + 2]);
            white += usize::from(r > 200 && g > 200 && b > 200);
            red += usize::from(r > 200 && g < 60 && b < 60);
        }
    }
    (white, red)
}

#[test]
fn test_overlay_text_is_drawn_over_the_fill() {
    let out = redacted(page(
        "<< /Type /Annot /Subtype /Redact /Rect [50 140 250 165] /IC [0 0 0] \
         /OverlayText (WITHHELD) /DA (/Helv 14 Tf 1 1 1 rg) >>",
    ));
    let (white, _) = colours(out.clone());
    assert!(white > 20, "the white overlay text is missing ({white} px)");
    let text = PdfDocument::from_bytes(out)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(!text.contains("Secret"), "{text:?}");
    assert!(text.contains("WITHHELD"), "{text:?}");
}

#[test]
fn test_overlay_form_is_drawn_over_the_region() {
    let (_, red) = colours(redacted(page(
        "<< /Type /Annot /Subtype /Redact /Rect [50 140 250 165] /IC [0 0 0] /RO 6 0 R >>",
    )));
    assert!(red > 1500, "the /RO form is missing ({red} px)");
}

#[test]
fn test_without_overlay_the_region_is_the_fill() {
    // The control.
    let (white, red) = colours(redacted(page(
        "<< /Type /Annot /Subtype /Redact /Rect [50 140 250 165] /IC [0 0 0] >>",
    )));
    assert_eq!((white, red), (0, 0));
}
