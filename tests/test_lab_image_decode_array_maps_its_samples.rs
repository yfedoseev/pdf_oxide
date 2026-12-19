//! A Lab image's /Decode array maps its samples.
//!
//! ISO 32000-1:2008 §8.9.5.2: /Decode "shall be a linear transformation"
//! from a stored sample to its colour component, and Table 90 gives Lab the
//! default `[0 100 amin amax bmin bmax]`. A Lab image's samples were always
//! read through that default, whatever its /Decode said.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page painting a one-pixel Lab image whose samples are `L=0 a=128
/// b=128`, with `decode` in its dictionary.
fn page(decode: &str) -> Vec<u8> {
    let content = "q 100 0 0 100 0 0 cm /Im0 Do Q";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 \
             /ColorSpace [/Lab << /WhitePoint [0.9505 1 1.089] >>] /BitsPerComponent 8 \
             {decode} /Filter /ASCIIHexDecode /Length 7 >>\nstream\n008080>\nendstream"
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

fn centre(pdf: Vec<u8>) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = (50 * img.width as usize + 50) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

#[test]
fn test_the_default_decode_reads_a_zero_lightness_as_black() {
    let px = centre(page(""));
    assert!(px.iter().all(|&c| c < 20), "{px:?}");
}

#[test]
fn test_an_inverting_decode_reads_a_zero_lightness_as_white() {
    // L* runs from 100 at sample 0 to 0 at sample 255.
    let px = centre(page("/Decode [100 0 -100 100 -100 100]"));
    assert!(px.iter().all(|&c| c > 235), "{px:?}");
}
