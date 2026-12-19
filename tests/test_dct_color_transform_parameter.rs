//! A DCT stream's /ColorTransform decides the colour conversion when the JPEG
//! carries no Adobe marker.
//!
//! ISO 32000-1 §7.4.8, Table 13: an Adobe APP14 marker in the encoded data
//! decides whether the samples are converted from YUV (YUVK); without one the
//! dictionary's /ColorTransform does, and only without both does the default
//! apply (1 for three components, 0 otherwise). The parameter was never read:
//! a three-component JPEG holding RGB samples under /ColorTransform 0 was
//! converted from YCbCr, and a four-component one holding YCCK samples under
//! /ColorTransform 1 was read as plain CMYK.

use jpeg_encoder::{ColorType, Encoder};
use pdf_oxide::PdfDocument;

/// A 16 × 16 JPEG of one repeated pixel, encoded as `color`.
fn jpeg(pixel: &[u8], color: ColorType) -> Vec<u8> {
    let pixels: Vec<u8> = pixel
        .iter()
        .copied()
        .cycle()
        .take(16 * 16 * pixel.len())
        .collect();
    let mut out = Vec::new();
    Encoder::new(&mut out, 100)
        .encode(&pixels, 16, 16, color)
        .expect("encode JPEG");
    out
}

/// Remove the Adobe APP14 (`FF EE`) segment.
fn strip_app14(jpeg: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(jpeg.len());
    let mut i = 0;
    while i < jpeg.len() {
        if i + 3 < jpeg.len() && jpeg[i] == 0xFF && jpeg[i + 1] == 0xEE {
            i += 2 + u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]) as usize;
            continue;
        }
        out.push(jpeg[i]);
        i += 1;
    }
    out
}

/// One page painting a 16 × 16 DCT image in `cs` with `/DecodeParms parms`.
fn pdf(data: &[u8], cs: &str, parms: &str) -> Vec<u8> {
    let content = b"q 16 0 0 16 0 0 cm /Im0 Do Q";
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut obj = |out: &mut Vec<u8>, head: String, stream: Option<&[u8]>| {
        offsets.push(out.len());
        out.extend_from_slice(head.as_bytes());
        if let Some(s) = stream {
            out.extend_from_slice(b"\nstream\n");
            out.extend_from_slice(s);
            out.extend_from_slice(b"\nendstream");
        }
        out.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut out, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>".into(), None);
    obj(&mut out, "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(), None);
    obj(
        &mut out,
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 16 16] \
         /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>"
            .into(),
        None,
    );
    obj(&mut out, format!("4 0 obj\n<< /Length {} >>", content.len()), Some(content));
    obj(
        &mut out,
        format!(
            "5 0 obj\n<< /Type /XObject /Subtype /Image /Width 16 /Height 16 \
             /ColorSpace /{cs} /BitsPerComponent 8 /Filter /DCTDecode \
             /DecodeParms {parms} /Length {} >>",
            data.len()
        ),
        Some(data),
    );
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
    );
    for o in &offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len() + 1
        )
        .as_bytes(),
    );
    out
}

/// The mean RGB of the page's one image.
fn image_rgb(pdf: Vec<u8>) -> [f64; 3] {
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    let images = doc.extract_images(0).expect("images");
    let img = images[0].to_dynamic_image().expect("decodes").to_rgb8();
    let n = f64::from(img.width() * img.height());
    let mut sum = [0.0; 3];
    for p in img.pixels() {
        for c in 0..3 {
            sum[c] += f64::from(p[c]);
        }
    }
    sum.map(|s| s / n)
}

/// Samples written as they are (the encoder's YCbCr input is stored without
/// conversion), so the stream holds the RGB values of pure red.
fn raw_rgb_red() -> Vec<u8> {
    jpeg(&[255, 0, 0], ColorType::Ycbcr)
}

#[test]
fn test_color_transform_0_keeps_three_components_as_rgb() {
    let [r, g, b] = image_rgb(pdf(&raw_rgb_red(), "DeviceRGB", "<< /ColorTransform 0 >>"));
    assert!(
        r > 240.0 && g < 15.0 && b < 15.0,
        "pure red expected, got [{r:.0}, {g:.0}, {b:.0}]"
    );
}

#[test]
fn test_three_components_default_to_the_yuv_conversion() {
    // Without the parameter the default is 1: the same samples are YCbCr.
    let [r, g, b] = image_rgb(pdf(&raw_rgb_red(), "DeviceRGB", "<< >>"));
    assert!(
        !(r > 240.0 && g < 15.0 && b < 15.0),
        "converted from YCbCr, got [{r:.0}, {g:.0}, {b:.0}]"
    );
}

#[test]
fn test_color_transform_1_reads_four_components_as_ycck() {
    // A CMYK pixel encoded as YCCK; with the marker gone only the parameter
    // says so, and the image reads as the marked copy does.
    let marked_jpeg = jpeg(&[30, 160, 220, 40], ColorType::CmykAsYcck);
    let ycck = strip_app14(&marked_jpeg);
    let marked = image_rgb(pdf(&marked_jpeg, "DeviceCMYK", "<< >>"));
    let [r, g, b] = image_rgb(pdf(&ycck, "DeviceCMYK", "<< /ColorTransform 1 >>"));
    for (got, want) in [r, g, b].iter().zip(marked) {
        assert!(
            (got - want).abs() < 3.0,
            "as the marked copy {marked:?}, got [{r:.0}, {g:.0}, {b:.0}]"
        );
    }
}

#[test]
fn test_the_adobe_marker_outranks_the_parameter() {
    // The marker says YCCK; a contradicting parameter is ignored.
    let marked = jpeg(&[30, 160, 220, 40], ColorType::CmykAsYcck);
    let with_param = image_rgb(pdf(&marked, "DeviceCMYK", "<< /ColorTransform 0 >>"));
    let without = image_rgb(pdf(&marked, "DeviceCMYK", "<< >>"));
    assert_eq!(with_param, without);
}
