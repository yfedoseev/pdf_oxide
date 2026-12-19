//! An image's `/SMask` is its only mask: it replaces `/Mask` and the
//! graphics state's soft mask.
//!
//! ISO 32000-1:2008 Table 89: when `/SMask` is present, `/Mask` "shall be
//! ignored"; §11.6.5.3: an image's soft mask overrides the current soft mask
//! in the graphics state while the image is painted. Both were applied on
//! top of the `/SMask`: a colour key matching every sample, or an
//! all-transparent graphics-state mask, cleared an image its own `/SMask`
//! made opaque.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 100x100 page painting a 4x4 black DeviceGray image across 40..80 with
/// an all-opaque `/SMask`, `image_extra` in the image dictionary, under the
/// graphics state `gs` (empty for none).
fn page(image_extra: &str, gs: &str) -> Vec<u8> {
    let content = format!("q {gs} 40 0 0 40 40 40 cm /Im Do Q");
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut obj = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /XObject << /Im 5 0 R >> /ExtGState << /GS0 7 0 R >> >> >>",
    );
    obj(
        &mut pdf,
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).as_bytes(),
    );
    let mut s = format!(
        "<< /Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /SMask 6 0 R {image_extra} /Length 16 >>\nstream\n"
    )
    .into_bytes();
    s.extend_from_slice(&[0u8; 16]);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let mut s = b"<< /Type /XObject /Subtype /Image /Width 4 /Height 4 /BitsPerComponent 8 \
                  /ColorSpace /DeviceGray /Length 16 >>\nstream\n"
        .to_vec();
    s.extend_from_slice(&[255u8; 16]);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    // A luminosity soft mask whose group paints nothing: all transparent.
    obj(
        &mut pdf,
        b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 8 0 R /BC [0] >> >>",
    );
    obj(
        &mut pdf,
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency \
          /CS /DeviceGray >> /Length 0 >>\nstream\n\nendstream",
    );
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn centre(pdf: Vec<u8>) -> u8 {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    img.data[(40 * w + 60) * 4]
}

#[test]
fn test_smask_alone_paints_the_image() {
    assert!(centre(page("", "")) < 50);
}

#[test]
fn test_mask_is_ignored_when_smask_is_present() {
    assert!(centre(page("/Mask [0 0]", "")) < 50, "the colour key must not clear it");
}

#[test]
fn test_graphics_state_soft_mask_is_replaced_by_the_smask() {
    assert!(centre(page("", "/GS0 gs")) < 50, "the gs soft mask must not clear it");
}
