//! Separation plates take images of every bit depth.
//!
//! ISO 32000-1:2008 §8.9.5: an image's /BitsPerComponent is 1, 2, 4, 8 or
//! 16. The separation renderer routed an image's samples to its ink plates
//! only at 8 bits; any other depth left every plate empty under the image.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::render_separations;
use pdf_oxide::PdfDocument;

/// A 100 × 100 page painting image `image` (a dictionary-and-data object)
/// over its whole area, with colour space `/CS0` = `cs`.
fn page(cs: &str, image: &str) -> Vec<u8> {
    let content = "q 100 0 0 100 0 0 cm /Im0 Do Q";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /XObject << /Im0 5 0 R >> /ColorSpace << /CS0 {cs} >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        image.to_string(),
        "<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >>".to_string(),
        "<< /FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1 0 1] /Length 15 >>\nstream\n\
         {pop 0 0 0 4 1 roll}\nendstream"
            .to_string(),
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

/// The tint of `ink`'s plate at the left and right quarter points.
fn left_right(pdf: Vec<u8>, ink: &str) -> (u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let plates = render_separations(&doc, 0, 72).unwrap();
    let p = plates
        .iter()
        .find(|p| p.ink_name == ink)
        .unwrap_or_else(|| panic!("no {ink} plate"));
    let row = (p.height as usize / 2) * p.width as usize;
    (p.data[row + p.width as usize / 4], p.data[row + 3 * p.width as usize / 4])
}

#[test]
fn test_a_4_bit_devicen_image_reaches_its_plates() {
    // Two pixels, (15, 0) then (0, 15): left all Spot1, right all Spot2.
    let cs = "[/DeviceN [/Spot1 /Spot2] /DeviceCMYK 7 0 R]";
    let image = "<< /Type /XObject /Subtype /Image /Width 2 /Height 1 /ColorSpace /CS0 \
                 /BitsPerComponent 4 /Filter /ASCIIHexDecode /Length 5 >>\nstream\nF00F>\nendstream";
    let p = page(cs, image);
    assert_eq!(left_right(p.clone(), "Spot1"), (255, 0));
    assert_eq!(left_right(p, "Spot2"), (0, 255));
}

#[test]
fn test_a_1_bit_separation_image_reaches_its_plate() {
    // Eight pixels, the first four on: the left half is full tint.
    let cs = "[/Separation /Spot1 /DeviceGray 6 0 R]";
    let image = "<< /Type /XObject /Subtype /Image /Width 8 /Height 1 /ColorSpace /CS0 \
                 /BitsPerComponent 1 /Filter /ASCIIHexDecode /Length 3 >>\nstream\nF0>\nendstream";
    assert_eq!(left_right(page(cs, image), "Spot1"), (255, 0));
}
