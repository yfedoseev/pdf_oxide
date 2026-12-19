//! Unfiltered inline image data is as long as the image's samples, even when
//! it contains the bytes ` EI `.
//!
//! ISO 32000-1:2008 §8.9.7: the bytes between `ID` and `EI` are the image's
//! data. Without a filter their length is fixed by `/W`, `/H`, `/BPC` and the
//! colour space, so the `EI` that ends the image is the one after that many
//! bytes. The parser ended the data at the first white space + `EI` +
//! delimiter, cutting a sample sequence that happened to spell ` EI ` and
//! reading the rest as operators.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(content: &[u8]) -> Vec<u8> {
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_vec(),
        stream,
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// A 6×1 grey image whose six samples are the bytes `A EI B` (all darker
/// than mid-grey), drawn over the bottom strip of the page, then a line of
/// text.
const CONTENT: &[u8] = b"q 100 0 0 10 0 0 cm BI /W 6 /H 1 /CS /G /BPC 8 ID A EI B\nEI Q \
    BT /F1 12 Tf 10 60 Td (After the image) Tj ET";

#[test]
fn test_inline_image_containing_ei_is_drawn_whole() {
    let doc = PdfDocument::from_bytes(page(CONTENT)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let row = h - 5; // inside the 10-pixel strip at the bottom
    let dark = (0..w)
        .filter(|&x| {
            let i = (row * w + x) * 4;
            u32::from(img.data[i]) + u32::from(img.data[i + 1]) + u32::from(img.data[i + 2])
                < 3 * 128
        })
        .count();
    assert!(dark > w * 9 / 10, "the image was not drawn across the strip: {dark}/{w}");
}

#[test]
fn test_content_after_an_inline_image_containing_ei_is_read() {
    let doc = PdfDocument::from_bytes(page(CONTENT)).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("After the image"), "{text:?}");
}
