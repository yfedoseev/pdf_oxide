//! A luminosity soft mask without /BC is composited over opaque black.
//!
//! ISO 32000-1 §11.6.5.2 and Table 144: a Luminosity mask's group is
//! composited with a fully opaque backdrop whose colour is /BC, which
//! defaults to the colour space's initial value, black. The backdrop was
//! written only when /BC was present; without it the mask surface stayed
//! transparent, so a non-isolated group's members blended against nothing.
//! White in Multiply over black is black (mask 0, nothing painted); over
//! transparency it stayed white (mask 1, the paint unmasked).
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A red square painted under a luminosity soft mask whose group (not
/// isolated) paints opaque white in Multiply; the mask carries `bc`.
fn pdf(bc: &str) -> Vec<u8> {
    let content = "/M gs 1 0 0 rg 0 0 50 50 re f";
    let mask = "/GS1 gs 1 1 1 rg 0 0 50 50 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /M << /SMask << /S /Luminosity {bc} /G 5 0 R >> >> >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency /CS /DeviceRGB >> \
             /Resources << /ExtGState << /GS1 << /BM /Multiply >> >> >> /Length {} >>\n\
             stream\n{mask}\nendstream",
            mask.len()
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

/// The RGB of the pixel at (25, 25) in page space, inside the square.
fn centre(bc: &str) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf(bc)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let off = ((h - 1 - 25) * w + 25) * 4;
    [img.data[off], img.data[off + 1], img.data[off + 2]]
}

#[test]
fn test_mask_without_bc_blends_over_black() {
    // Multiply of white over black is black: luminosity 0, the red square
    // is masked out and the page stays white.
    assert_eq!(centre(""), [255, 255, 255]);
}

/// **The control.** An explicit black /BC gives the same.
#[test]
fn test_explicit_black_bc_gives_the_same() {
    assert_eq!(centre("/BC [0 0 0]"), centre(""));
}
