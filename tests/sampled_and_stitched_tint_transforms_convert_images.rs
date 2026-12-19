//! Separation and DeviceN images convert through tint transforms of every
//! function type.
//!
//! ISO 32000-1:2008 §8.6.6.4–5: the tint transform is a function (Table 38)
//! of any type. Image extraction evaluated Type 4, and Type 2 for one ink;
//! a sampled (Type 0) or stitching (Type 3) transform — Type 0 being the
//! usual one in Separation and DeviceN images — left the image as raw ink
//! samples.

use pdf_oxide::extractors::images::{ColorSpace, ImageData};
use pdf_oxide::PdfDocument;

const SIDE: usize = 8;

fn checker(left: &[u8], right: &[u8]) -> Vec<u8> {
    let mut row = Vec::new();
    for x in 0..SIDE {
        row.extend_from_slice(if x < SIDE / 2 { left } else { right });
    }
    row.repeat(SIDE)
}

/// One page drawing a `SIDE × SIDE` image in colour space `color_space`
/// (object 6), whose tint transform is object 5 (`function`).
fn document(color_space: &str, function: Vec<u8>, samples: &[u8]) -> Vec<u8> {
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q".to_vec();
    let image = [
        format!(
            "<< /Type /XObject /Subtype /Image /Width {SIDE} /Height {SIDE} \
             /ColorSpace 6 0 R /BitsPerComponent 8 /Length {} >>\nstream\n",
            samples.len()
        )
        .into_bytes(),
        samples.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 7 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        function,
        color_space.as_bytes().to_vec(),
        image,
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

/// A Type 0 function stream with `size` samples per input and 8-bit RGB
/// outputs `table`.
fn type0(domain: &str, size: &str, table: &[u8]) -> Vec<u8> {
    [
        format!(
            "<< /FunctionType 0 /Domain [{domain}] /Range [0 1 0 1 0 1] /Size [{size}] \
             /BitsPerSample 8 /Length {} >>\nstream\n",
            table.len()
        )
        .into_bytes(),
        table.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

fn extracted(pdf: Vec<u8>) -> (ColorSpace, Vec<u8>, Vec<u8>) {
    let doc = PdfDocument::from_bytes(pdf).expect("the fixture must parse");
    let images = doc.extract_images(0).expect("extract images");
    let image = images.first().expect("the page has one image");
    let pixels = match image.data() {
        ImageData::Raw { pixels, .. } => pixels.clone(),
        ImageData::Jpeg(_) => panic!("the fixture stores raw samples"),
    };
    assert_eq!(pixels.len(), SIDE * SIDE * 3, "three bytes per pixel in the alternate space");
    (
        *image.color_space(),
        pixels[0..3].to_vec(),
        pixels[SIDE / 2 * 3..SIDE / 2 * 3 + 3].to_vec(),
    )
}

#[test]
fn test_separation_with_a_sampled_tint_transform() {
    // Tint 0 → white, tint 1 → blue.
    let (space, left, right) = extracted(document(
        "[/Separation /Spot /DeviceRGB 5 0 R]",
        type0("0 1", "2", &[255, 255, 255, 0, 0, 255]),
        &checker(&[0], &[255]),
    ));
    assert_eq!(space, ColorSpace::DeviceRGB);
    assert_eq!((left, right), (vec![255, 255, 255], vec![0, 0, 255]));
}

#[test]
fn test_separation_with_a_stitching_tint_transform() {
    // [0, 0.5] white → red, [0.5, 1] red → black; tint 1 is black.
    let function = b"<< /FunctionType 3 /Domain [0 1] /Bounds [0.5] /Encode [0 1 0 1] \
        /Functions [<< /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >> \
        << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 0] /N 1 >>] >>"
        .to_vec();
    let (space, left, right) = extracted(document(
        "[/Separation /Spot /DeviceRGB 5 0 R]",
        function,
        &checker(&[0], &[255]),
    ));
    assert_eq!(space, ColorSpace::DeviceRGB);
    assert_eq!((left, right), (vec![255, 255, 255], vec![0, 0, 0]));
}

#[test]
fn test_two_ink_devicen_with_a_sampled_tint_transform() {
    // A 2×2 table: (0,0) white, (1,0) red, (0,1) green, (1,1) black.
    let (space, left, right) = extracted(document(
        "[/DeviceN [/A /B] /DeviceRGB 5 0 R]",
        type0("0 1 0 1", "2 2", &[255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 0]),
        &checker(&[255, 0], &[0, 255]),
    ));
    assert_eq!(space, ColorSpace::DeviceRGB);
    assert_eq!((left, right), (vec![255, 0, 0], vec![0, 255, 0]));
}
