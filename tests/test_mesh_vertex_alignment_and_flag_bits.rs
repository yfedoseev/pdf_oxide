//! Free-form mesh vertices start on a byte boundary, and only the low two
//! bits of an edge flag count.
//!
//! ISO 32000-1:2008 §8.7.4.5.5: "Each set of vertex data shall occupy a whole
//! number of bytes", the last byte padded; Table 84: of `BitsPerFlag` bits
//! "only the least significant 2 bits in each flag value shall be used". The
//! decoder read vertices back to back across the padding, and stopped at a
//! flag byte whose low bits are 0 but whose value is not.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 30x30 page painted by a Type 4 DeviceGray shading with `bits_per_flag`
/// and 8-bit coordinates and component, Decode `[0 255 0 255 0 1]`, whose
/// stream is `data`.
fn page(bits_per_flag: u32, data: &[u8]) -> Vec<u8> {
    let content = b"/Sh0 sh";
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
          /Resources << /Shading << /Sh0 5 0 R >> >> >>",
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

/// The grey level at PDF point (15, 13), inside the triangle
/// (10,10) (20,10) (15,20).
fn inside(bits_per_flag: u32, data: &[u8]) -> u8 {
    let doc = PdfDocument::from_bytes(page(bits_per_flag, data)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    img.data[((h - 1 - 13) * w + 15) * 4]
}

const VERTICES: [(u8, u8); 3] = [(10, 10), (20, 10), (15, 20)];

#[test]
fn test_flag_uses_only_its_low_two_bits() {
    // An 8-bit flag of 4 is flag 0: a new triangle.
    let mut data = Vec::new();
    for (i, (x, y)) in VERTICES.iter().enumerate() {
        data.extend_from_slice(&[if i == 0 { 4 } else { 0 }, *x, *y, 0]);
    }
    assert!(inside(8, &data) < 50, "a black triangle");
}

#[test]
fn test_each_vertex_starts_on_a_byte_boundary() {
    // Flag 2 bits + x 8 + y 8 + grey 8 = 26 bits, padded to 32: the flag
    // in the top two bits of each 4-byte record.
    let mut data = Vec::new();
    for (x, y) in VERTICES {
        let v: u32 = (u32::from(x) << 22) | (u32::from(y) << 14);
        data.extend_from_slice(&v.to_be_bytes());
    }
    assert!(inside(2, &data) < 50, "a black triangle");
}
