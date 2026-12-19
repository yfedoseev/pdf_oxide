//! A CalRGB image paints its samples through the colour space, as a CalRGB
//! fill does.
//!
//! ISO 32000-1:2008 §8.6.5.3: CalRGB components are decoded through
//! `/Gamma` and `/Matrix` into CIE XYZ. Vector fills applied that; image
//! samples in the same space were painted as raw sRGB, so an image and a
//! rectangle of the same CalRGB colour came out different.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page with a CalRGB (Gamma 2.2, identity matrix) rectangle of 0.5 0.5 0.5 on the left and
/// a 1x1 CalRGB image of samples 128 128 128 on the right.
fn page(indexed: bool) -> Vec<u8> {
    let content = "/CS0 cs 0.5 0.5 0.5 sc 0 0 50 50 re f q 50 0 0 50 50 0 cm /Im Do Q";
    let cs = "[/CalRGB << /WhitePoint [0.9505 1 1.089] /Gamma [2.2 2.2 2.2] \
              /Matrix [1 0 0 0 1 0 0 0 1] >>]";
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
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] /Contents 4 0 R \
             /Resources << /ColorSpace << /CS0 {cs} >> /XObject << /Im 5 0 R >> >> >>"
        )
        .as_bytes(),
    );
    obj(
        &mut pdf,
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).as_bytes(),
    );
    let (image_cs, samples): (String, &[u8]) = if indexed {
        (format!("[/Indexed {cs} 0 <808080>]"), &[0])
    } else {
        (cs.to_string(), &[128, 128, 128])
    };
    let mut s = format!(
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
         /ColorSpace {image_cs} /Length {} >>\nstream\n",
        samples.len()
    )
    .into_bytes();
    s.extend_from_slice(samples);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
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

fn assert_image_matches_fill(indexed: bool) {
    let doc = PdfDocument::from_bytes(page(indexed)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    let at = |x: usize| {
        let i = (25 * w + x) * 4;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    };
    let (fill, image) = (at(25), at(75));
    for c in 0..3 {
        assert!(fill[c].abs_diff(image[c]) <= 3, "fill {fill:?}, image {image:?}");
    }
}

#[test]
fn test_calrgb_image_matches_the_calrgb_fill() {
    assert_image_matches_fill(false);
}

#[test]
fn test_indexed_calrgb_image_matches_the_calrgb_fill() {
    assert_image_matches_fill(true);
}
