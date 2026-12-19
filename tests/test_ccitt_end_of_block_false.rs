//! A CCITT image with `/EndOfBlock false` decodes all its rows.
//!
//! ISO 32000-1:2008 Table 11: `/EndOfBlock false` says the data has no
//! end-of-block pattern, so the image ends after `/Rows` lines, not at a
//! pattern that looks like one. The flag was read and never applied: an
//! end-of-block pattern stopped the image, and the rows after it painted
//! white.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// Pack an MSB-first bit string, ignoring spaces.
fn bits(s: &str) -> Vec<u8> {
    let b: Vec<u8> = s
        .bytes()
        .filter(|c| *c == b'0' || *c == b'1')
        .map(|c| c - b'0')
        .collect();
    b.chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |a, (i, &v)| a | (v << (7 - i)))
        })
        .collect()
}

/// A 100x100 page filled by an 8x2 Group 4 image: row 0 white, an
/// end-of-block pattern, row 1 black; `/EndOfBlock` as given.
fn page(end_of_block: &str) -> Vec<u8> {
    let data = bits("1 000000000001 001 00110101 000101");
    let content = b"q 100 0 0 100 0 0 cm /Im Do Q";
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
          /Resources << /XObject << /Im 5 0 R >> >> >>",
    );
    let mut s = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    s.extend_from_slice(content);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let mut s = format!(
        "<< /Type /XObject /Subtype /Image /Width 8 /Height 2 /BitsPerComponent 1 \
         /ColorSpace /DeviceGray /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 8 \
         /Rows 2 {end_of_block} >> /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    s.extend_from_slice(&data);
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

/// The grey level at the page's centre column, in its top and bottom
/// quarters (image rows 0 and 1).
fn top_and_bottom(end_of_block: &str) -> (u8, u8) {
    let doc = PdfDocument::from_bytes(page(end_of_block)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    let at = |y: usize| img.data[(y * w + 50) * 4];
    (at(25), at(75))
}

#[test]
fn test_end_of_block_false_paints_the_row_after_the_pattern() {
    let (top, bottom) = top_and_bottom("/EndOfBlock false");
    assert!(top > 200 && bottom < 50, "white row then black row: {top}, {bottom}");
}

#[test]
fn test_default_end_of_block_ends_the_image_at_the_pattern() {
    let (top, bottom) = top_and_bottom("");
    assert!(top > 200 && bottom > 200, "{top}, {bottom}");
}
