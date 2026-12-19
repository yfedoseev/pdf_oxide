//! A JPEG 2000 image used as an image mask paints through its 1-bit samples.
//!
//! ISO 32000-1:2008 §7.4.9: for an `/ImageMask true` image under
//! `/JPXDecode`, "the JPEG2000 data shall provide a single colour channel
//! with 1-bit samples", and `/Decode` applies as for any mask (§8.9.6.2). The
//! stream decoder passes the codestream through for the image path, and the
//! stencil read the codestream bytes as if they were the samples.
//!
//! The fixture `fixtures/jpx/mask_1bit.jp2` is generated, not taken from a
//! report: a 16x16 single-channel 1-bit JP2 written by OpenJPEG, whose left
//! half is 0 and right half 1.

#![cfg(all(feature = "jpeg2000", feature = "rendering"))]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const MASK_JP2: &[u8] = include_bytes!("fixtures/jpx/mask_1bit.jp2");

/// A page filling the JPX mask in red over 100 × 100 pt, with `decode` (a
/// `/Decode` entry, or nothing) in its dictionary.
fn page(decode: &str) -> Vec<u8> {
    let content = "1 0 0 rg q 100 0 0 100 0 0 cm /Im0 Do Q";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ];
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width 16 /Height 16 /ImageMask true \
         /Filter /JPXDecode {decode} /Length {} >>\nstream\n",
        MASK_JP2.len()
    )
    .into_bytes();
    image.extend_from_slice(MASK_JP2);
    image.extend_from_slice(b"\nendstream");
    objects.push(image);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// Whether the pixel at (x, y), from the top left at 72 dpi, is red.
fn red_at(pdf: &[u8], x: usize, y: usize) -> bool {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = (y * img.width as usize + x) * 4;
    let (r, g, b) = (img.data[i], img.data[i + 1], img.data[i + 2]);
    r > 200 && g < 60 && b < 60
}

#[test]
fn test_jpx_mask_paints_where_its_samples_are_zero() {
    // The default /Decode [0 1]: a 0 sample paints.
    let pdf = page("");
    assert!(red_at(&pdf, 25, 50), "the left half's samples are 0");
    assert!(!red_at(&pdf, 75, 50), "the right half's samples are 1");
}

#[test]
fn test_jpx_mask_decode_array_inverts_the_stencil() {
    let pdf = page("/Decode [1 0]");
    assert!(!red_at(&pdf, 25, 50));
    assert!(red_at(&pdf, 75, 50));
}
