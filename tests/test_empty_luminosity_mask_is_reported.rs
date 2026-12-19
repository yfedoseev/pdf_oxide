//! An empty luminosity soft mask is discarded visibly, or applied on request.
//!
//! ISO 32000-1 §11.6.5.2, Table 144: a luminosity mask's group is composited
//! over its /BC backdrop, black by default, so a group that paints nothing
//! masks everything. MuPDF, pdfium, poppler and Ghostscript discard such a
//! mask as a producer's mistake, and so does this renderer; it now says so in
//! a warning, and `RenderOptions::strict_soft_masks` applies the mask as the
//! clause reads. A group that paints black is a deliberate full mask and is
//! applied either way.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A red square under a luminosity soft mask whose group's stream is `group`.
fn pdf(group: &str) -> Vec<u8> {
    let content = "/M gs 1 0 0 rg 0 0 50 50 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ExtGState << /M << /SMask << /S /Luminosity /G 5 0 R >> >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency /CS /DeviceRGB /I true >> /Length {} >>\nstream\n{group}\nendstream",
            group.len()
        ),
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

/// The centre of the square's RGB, and whether a §11.6.5.2 warning was raised.
fn render(group: &str, strict: bool) -> ([u8; 3], bool) {
    let doc = PdfDocument::from_bytes(pdf(group)).unwrap();
    let mut opts = RenderOptions::with_dpi(72).as_raw();
    opts.strict_soft_masks = strict;
    let img = render_page(&doc, 0, &opts).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let off = ((h - 1 - 25) * w + 25) * 4;
    let warned = doc
        .structured_warnings()
        .iter()
        .any(|w| w.spec_section == Some("11.6.5.2"));
    ([img.data[off], img.data[off + 1], img.data[off + 2]], warned)
}

#[test]
fn test_an_empty_group_is_discarded_and_reported() {
    let (rgb, warned) = render("q Q", false);
    assert_eq!(rgb, [255, 0, 0], "drawn unmasked");
    assert!(warned);
}

#[test]
fn test_strict_rendering_applies_the_empty_mask() {
    let (rgb, _) = render("q Q", true);
    assert_eq!(rgb, [255, 255, 255], "masked out");
}

/// **The control.** A group painting black is a full mask, not a mistake.
#[test]
fn test_a_black_group_masks_and_is_not_reported() {
    let (rgb, warned) = render("0 g 0 0 100 100 re f", false);
    assert_eq!(rgb, [255, 255, 255]);
    assert!(!warned);
}
