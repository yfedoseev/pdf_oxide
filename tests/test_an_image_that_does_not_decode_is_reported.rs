//! An image that cannot be decoded is reported, not dropped in silence.
//!
//! `extract_images` returned the images it could decode and left out the
//! rest without a word, so a caller could not tell a page whose image failed
//! from a page with no image (ISO 32000-1:2008 §8.9.5 defines the image
//! XObject; §7.4 its filters). An image that is left out is now reported as
//! skipped content, naming the image and why. The page's text is unaffected.
//!
//! The page: a line of text and one image XObject whose data is not a
//! JPEG 2000 codestream, so it does not decode with or without the
//! `jpeg2000` feature.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content =
        b"BT /F1 12 Tf 72 700 Td (Sample caption) Tj ET q 100 0 0 100 72 500 cm /Im1 Do Q";
    let image = b"not a codestream";
    let objects: [Vec<u8>; 6] = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        [
            format!(
                "<< /Type /XObject /Subtype /Image /Width 16 /Height 16 /ColorSpace /DeviceGray \
                 /BitsPerComponent 8 /Filter /JPXDecode /Length {} >>\nstream\n",
                image.len()
            )
            .into_bytes(),
            image.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        off.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for o in &off {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_an_image_that_does_not_decode_is_reported() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert!(images.is_empty(), "the image does not decode: {}", images.len());
    let skipped: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped && w.message.contains("image"))
        .map(|w| w.message)
        .collect();
    assert_eq!(skipped.len(), 1, "the dropped image is reported once: {skipped:?}");
    assert!(skipped[0].contains("6 0 R"), "the report names the image: {skipped:?}");
}

#[test]
fn test_a_page_with_an_image_that_does_not_decode_keeps_its_text() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let _ = doc.extract_images(0);
    assert!(doc.extract_text(0).unwrap().contains("Sample caption"));
}

#[test]
fn test_an_image_that_does_not_decode_is_reported_once_however_often_it_is_asked_for() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    for _ in 0..40 {
        let _ = doc.extract_images(0);
    }
    let skipped = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped && w.message.contains("image"))
        .count();
    assert_eq!(skipped, 1);
}
