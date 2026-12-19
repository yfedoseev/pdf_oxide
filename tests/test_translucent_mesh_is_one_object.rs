//! A translucent mesh shading is one object: its overlapping triangles do
//! not composite with each other.
//!
//! ISO 32000-1:2008 §11.6.2: a graphics object is one element of the
//! transparency stack, and portions of it are not composited with each
//! other. A mesh painted at alpha 0.5 composited each triangle at 0.5, so
//! where two triangles overlap the page was darker than where one lies.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 30x30 page painted at alpha 0.5 by a Type 4 DeviceGray shading with `bits_per_flag`
/// and 8-bit coordinates and component, Decode `[0 255 0 255 0 1]`, whose
/// stream is `data`.
fn page(bits_per_flag: u32, data: &[u8]) -> Vec<u8> {
    let content = b"/GS0 gs /Sh0 sh";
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
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 30 30] /Contents 4 0 R \
          /Resources << /Shading << /Sh0 5 0 R >> /ExtGState << /GS0 << /ca 0.5 >> >> >> >>",
    );
    let mut s = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    s.extend_from_slice(content);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let mut s = format!(
        "<< /ShadingType 4 /ColorSpace /DeviceGray /BitsPerCoordinate 8 \
         /BitsPerComponent 8 /BitsPerFlag {bits_per_flag} /Decode [0 255 0 255 0 1] \
         /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    s.extend_from_slice(data);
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

/// The grey levels at PDF points (8, 8), inside one triangle only, and
/// (15, 12), inside both.
fn levels() -> (u8, u8) {
    // Two black triangles: (2,2) (20,2) (2,20) and (10,5) (28,5) (10,25).
    let mut data = Vec::new();
    for (x, y) in [(2u8, 2u8), (20, 2), (2, 20), (10, 5), (28, 5), (10, 25)] {
        data.extend_from_slice(&[0, x, y, 0]);
    }
    let doc = PdfDocument::from_bytes(page(8, &data)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let at = |x: usize, y: usize| img.data[((h - 1 - y) * w + x) * 4];
    (at(5, 5), at(12, 8))
}

#[test]
fn test_overlap_is_no_darker_than_a_single_triangle() {
    let (single, overlap) = levels();
    assert!(single.abs_diff(128) <= 8, "half black over white: {single}");
    assert!(overlap.abs_diff(single) <= 4, "one object: {single} vs {overlap}");
}
