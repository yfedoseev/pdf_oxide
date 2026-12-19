//! A sampled function honours /Order 3 and every /BitsPerSample.
//!
//! ISO 32000-1 Table 39: /Order 3 specifies cubic spline interpolation
//! (linear where a dimension's /Size is below 4), and /BitsPerSample may be
//! 1, 2, 4, 8, 12, 16, 24 or 32. Order 3 was interpolated linearly, and the
//! colour resolver dropped every function whose samples were not 8 or 16 bits
//! wide.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// The grey a page shows when filled with tint `tint` of a /Separation whose
/// tint transform to DeviceGray is a sampled function with `entries` and
/// `samples`.
fn grey(entries: &str, samples: &[u8], tint: f32) -> u8 {
    let content = format!("/CS0 cs {tint} scn 0 0 10 10 re f");
    let mut func = format!(
        "<< /FunctionType 0 /Domain [0 1] /Range [0 1] {entries} /Length {} >>\nstream\n",
        samples.len()
    )
    .into_bytes();
    func.extend_from_slice(samples);
    func.extend_from_slice(b"\nendstream");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Contents 4 0 R \
          /Resources << /ColorSpace << /CS0 [/Separation /Ink /DeviceGray 5 0 R] >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        func,
    ];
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
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    img.data[(5 * w + 5) * 4]
}

#[test]
fn test_order_3_interpolates_a_cubic_between_samples() {
    // Samples 0, 64, 128, 255, 255; tint 0.375 is midway between the second
    // and third. Linear gives 96; the cubic through the neighbours,
    // (-0 + 9·64 + 9·128 - 255) / 16, gives 92.
    let g = grey("/Size [5] /BitsPerSample 8 /Order 3", &[0, 64, 128, 255, 255], 0.375);
    assert!((g as i32 - 92).abs() <= 1, "{g}");
}

/// **The control.** Fewer than four samples take linear interpolation.
#[test]
fn test_order_3_with_three_samples_is_linear() {
    let g = grey("/Size [3] /BitsPerSample 8 /Order 3", &[0, 64, 255], 0.25);
    assert!((g as i32 - 32).abs() <= 1, "{g}");
}

#[test]
fn test_every_bits_per_sample_is_read() {
    // Two samples, 0 and the largest value: tint 1 is white.
    assert!(grey("/Size [2] /BitsPerSample 4", &[0x0F], 1.0) >= 254);
    assert!(grey("/Size [2] /BitsPerSample 12", &[0x00, 0x0F, 0xFF], 1.0) >= 254);
    assert!(grey("/Size [2] /BitsPerSample 32", &[0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF], 1.0) >= 254);
    // And tint 0 is black.
    assert!(grey("/Size [2] /BitsPerSample 4", &[0x0F], 0.0) <= 1);
}
