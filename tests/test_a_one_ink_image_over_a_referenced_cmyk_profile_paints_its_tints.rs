//! A one-ink `/DeviceN` image whose alternate space is a four-component ICC
//! profile held at a reference, as documents store a profile: its tints go
//! through the tint transform onto the profile's black, and a half tint is a
//! mid grey. The profile's component count is in the referenced stream's
//! dictionary; read as an unread profile's three, the transform's four
//! outputs `(0, 0, 0, tint)` were written as the RGB triple `(0, 0, 0)`, and
//! every tint, the zero ones too, was painted black.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

/// The tint onto the fourth (black) component of four.
const ONTO_BLACK: &str = "{ 0 0 0 4 -1 roll }";

const SIDE: usize = 8;

/// One page covered by a `SIDE × SIDE` image: its left half tint 0, its
/// right half tint 128.
fn page() -> Vec<u8> {
    let samples: Vec<u8> = (0..SIDE * SIDE)
        .map(|i| if i % SIDE < SIDE / 2 { 0 } else { 128 })
        .collect();
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q".to_vec();
    let stream = |head: String, body: &[u8]| {
        [
            format!("{head}\nstream\n").into_bytes(),
            body.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat()
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 7 0 R >> >> >>"
            .to_vec(),
        stream(format!("<< /Length {} >>", content.len()), &content),
        stream(
            format!(
                "<< /FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1] /Length {} >>",
                ONTO_BLACK.len()
            ),
            ONTO_BLACK.as_bytes(),
        ),
        stream("<< /N 4 /Alternate /DeviceCMYK /Length 0 >>".to_string(), b""),
        stream(
            format!(
                "<< /Type /XObject /Subtype /Image /Width {SIDE} /Height {SIDE} \
                 /ColorSpace [/DeviceN [/Black] [/ICCBased 6 0 R] 5 0 R] \
                 /BitsPerComponent 8 /Length {} >>",
                samples.len()
            ),
            &samples,
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

#[test]
fn test_a_one_ink_image_over_a_referenced_cmyk_profile_paints_its_tints() {
    let doc = PdfDocument::from_bytes(page()).expect("the fixture must parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let image = render_page(&doc, 0, &opts).expect("render page 0");
    let width = image.width as usize;
    let at = |x: usize, y: usize| {
        let i = (y * width + x) * 4;
        [image.data[i], image.data[i + 1], image.data[i + 2]]
    };
    let (left, right) = (at(25, 50), at(75, 50));
    assert!(left.iter().all(|&c| c >= 245), "a zero tint is paper white, got {left:?}");
    assert!(
        right.iter().all(|&c| (64..=210).contains(&c)),
        "a half tint of black is a mid grey, got {right:?}"
    );
}
