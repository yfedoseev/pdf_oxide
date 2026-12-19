//! A sampled function's /Encode and /Decode map its input and its samples.
//!
//! ISO 32000-1:2008 §7.10.2, Table 39: /Encode maps each input, once
//! clipped to its domain, onto the sample grid, and /Decode maps each sample
//! to its output; either may differ from its default. The colour resolver
//! declined any sampled function whose /Encode or /Decode was not the
//! default, and painted the Separation's `1 − tint` grey instead.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page filling tint 1 of a Separation whose tint transform is a two-sample
/// function over DeviceGray holding the hex samples `samples`, with `extra`
/// (an /Encode or /Decode) in its dictionary.
fn page(samples: &str, extra: &str) -> Vec<u8> {
    let content = "/CS0 cs 1 sc 0 0 100 100 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ColorSpace << /CS0 [/Separation /Spot /DeviceGray 5 0 R] >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /FunctionType 0 /Domain [0 1] /Range [0 1] /Size [2] /BitsPerSample 8 {extra} \
             /Filter /ASCIIHexDecode /Length {} >>\nstream\n{samples}>\nendstream",
            samples.len() + 1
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

fn grey(pdf: Vec<u8>) -> u8 {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    img.data[(50 * img.width as usize + 50) * 4]
}

#[test]
fn test_encode_maps_the_input_onto_the_samples() {
    // Samples 0.5 and 1.0; /Encode [1 0] sends tint 1 to the first: 0.5.
    let g = grey(page("80FF", "/Encode [1 0]"));
    assert!(g.abs_diff(128) <= 3, "{g}");
}

#[test]
fn test_decode_maps_the_samples_onto_the_output() {
    // Samples 0 and 1; tint 1 reads the second, which /Decode [0 0.5] makes 0.5.
    let g = grey(page("00FF", "/Decode [0 0.5]"));
    assert!(g.abs_diff(128) <= 3, "{g}");
}

#[test]
fn test_default_encode_and_decode_read_the_samples_as_stored() {
    let g = grey(page("80FF", ""));
    assert_eq!(g, 255);
}
