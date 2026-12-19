//! The non-separable blend modes apply to images and transparency groups,
//! not only to paths.
//!
//! ISO 32000-1:2008 Table 137: Hue, Saturation, Color and Luminosity are
//! blend modes like the others, and §11.6.3 uses a recognised `/BM` name.
//! The image blit mapped the four names to Normal, so a blue image under
//! `/BM /Hue` over red stayed blue.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A red page, then `paint` under `mode`: `/Im` is a 1x1 blue DeviceRGB
/// image, `/Fm` a transparency group filling its 50x50 box with blue.
fn page_with(mode: &str, paint: &str) -> Vec<u8> {
    let content = format!("1 0 0 rg 0 0 100 100 re f /GS0 gs {paint}");
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut obj = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /XObject << /Im 5 0 R /Fm 6 0 R >> /ExtGState << /GS0 << /BM /{mode} >> >> >> >>"
        )
        .as_bytes(),
    );
    obj(
        &mut pdf,
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).as_bytes(),
    );
    let mut s = b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
                  /ColorSpace /DeviceRGB /Length 3 >>\nstream\n"
        .to_vec();
    s.extend_from_slice(&[0, 0, 255]);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let form = "0 0 1 rg 0 0 50 50 re f";
    obj(
        &mut pdf,
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 50 50] /Group << /S /Transparency >> \
             /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        )
        .as_bytes(),
    );
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn page(mode: &str) -> Vec<u8> {
    page_with(mode, "q 50 0 0 50 25 25 cm /Im Do Q")
}

fn centre_of(pdf: Vec<u8>) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = (50 * img.width as usize + 50) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

fn centre(mode: &str) -> [u8; 3] {
    centre_of(page(mode))
}

#[test]
fn test_hue_takes_the_backdrops_saturation_and_luminosity() {
    // SetLum(SetSat(blue, Sat(red)), Lum(red)) ≈ (0.213, 0.213, 1).
    let p = centre("Hue");
    assert!(p[0].abs_diff(54) <= 10 && p[1].abs_diff(54) <= 10 && p[2] > 240, "{p:?}");
}

#[test]
fn test_luminosity_takes_the_sources_luminosity() {
    // SetLum(red, Lum(blue)) ≈ (0.37, 0, 0).
    let p = centre("Luminosity");
    assert!(p[0].abs_diff(94) <= 12 && p[1] <= 10 && p[2] <= 10, "{p:?}");
}

#[test]
fn test_group_composite_takes_the_mode() {
    let p = centre_of(page_with("Hue", "q 1 0 0 1 25 25 cm /Fm Do Q"));
    assert!(p[0].abs_diff(54) <= 10 && p[1].abs_diff(54) <= 10 && p[2] > 240, "{p:?}");
}
