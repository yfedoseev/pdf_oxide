//! An image is converted with its own `/Intent`, or else with the rendering
//! intent in the graphics state.
//!
//! ISO 32000-1:2008 §8.9.5.1, Table 89, `/Intent`: "Default value: the
//! current rendering intent in the graphics state." An image without the
//! entry was converted with the initial RelativeColorimetric whatever `ri`
//! had set. Only a colour engine that dispatches on intent can show the
//! difference, so these tests need the `icc-lcms2` backend: the profile's
//! perceptual table sends every colour to a dark grey and its
//! relative-colorimetric table to a light one.
#![cfg(all(feature = "rendering", feature = "icc-lcms2"))]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A v2 RGB → Lab LUT8 tag body sending every input to Lab(`l`, 0, 0).
fn constant_lut(l: u8) -> Vec<u8> {
    let mut lut = b"mft1\0\0\0\0".to_vec();
    lut.extend_from_slice(&[3, 3, 2, 0]);
    for v in [0x0001_0000i32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000] {
        lut.extend_from_slice(&(v as u32).to_be_bytes());
    }
    let identity: Vec<u8> = (0..=255u8).collect();
    for _ in 0..3 {
        lut.extend_from_slice(&identity);
    }
    for _ in 0..8 {
        lut.extend_from_slice(&[l, 128, 128]);
    }
    for _ in 0..3 {
        lut.extend_from_slice(&identity);
    }
    lut
}

/// An RGB input profile whose A2B0 (perceptual) is dark and A2B1
/// (relative colorimetric) light.
fn two_intent_profile() -> Vec<u8> {
    let (dark, light) = (constant_lut(60), constant_lut(230));
    let header = 128 + 4 + 2 * 12;
    let mut profile = vec![0u8; 128];
    let total = (header + dark.len() + light.len()) as u32;
    profile[0..4].copy_from_slice(&total.to_be_bytes());
    profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"scnr");
    profile[16..20].copy_from_slice(b"RGB ");
    profile[20..24].copy_from_slice(b"Lab ");
    profile[36..40].copy_from_slice(b"acsp");
    profile[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes());
    profile[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    profile[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes());
    profile.extend_from_slice(&2u32.to_be_bytes());
    for (sig, offset, len) in [
        (b"A2B0", header, dark.len()),
        (b"A2B1", header + dark.len(), light.len()),
    ] {
        profile.extend_from_slice(sig);
        profile.extend_from_slice(&(offset as u32).to_be_bytes());
        profile.extend_from_slice(&(len as u32).to_be_bytes());
    }
    profile.extend_from_slice(&dark);
    profile.extend_from_slice(&light);
    profile
}

/// A page that sets `ri` (when given) and paints a red ICCBased image
/// carrying `/Intent` (when given) over its whole area.
fn page(ri: Option<&str>, intent: Option<&str>) -> Vec<u8> {
    let profile = two_intent_profile();
    let content = format!(
        "{} q 100 0 0 100 0 0 cm /Im0 Do Q",
        ri.map(|r| format!("/{r} ri")).unwrap_or_default()
    );
    let image_intent = intent.map(|i| format!("/Intent /{i}")).unwrap_or_default();
    let red = [255u8, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0];
    let stream = |dict: String, body: &[u8]| {
        let mut s = format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes();
        s.extend_from_slice(body);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        stream(String::new(), content.as_bytes()),
        stream(
            format!(
                "/Type /XObject /Subtype /Image /Width 2 /Height 2 \
                 /ColorSpace [/ICCBased 6 0 R] /BitsPerComponent 8 {image_intent}"
            ),
            &red,
        ),
        stream("/N 3".to_string(), &profile),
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
    pdf
}

/// The grey level at the centre of the rendered page.
fn grey(ri: Option<&str>, intent: Option<&str>) -> u8 {
    let doc = PdfDocument::from_bytes(page(ri, intent)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    img.data[(50 * img.width as usize + 50) * 4]
}

#[test]
fn test_an_image_without_intent_takes_the_graphics_state_intent() {
    let (perceptual, relative) = (grey(Some("Perceptual"), None), grey(None, None));
    assert!(perceptual < 100 && relative > 200, "{perceptual} {relative}");
}

#[test]
fn test_an_image_intent_overrides_the_graphics_state() {
    let g = grey(Some("Perceptual"), Some("RelativeColorimetric"));
    assert!(g > 200, "{g}");
    let g = grey(Some("RelativeColorimetric"), Some("Perceptual"));
    assert!(g < 100, "{g}");
}
