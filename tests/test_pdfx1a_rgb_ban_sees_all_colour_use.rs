//! PDF/X-1a's RGB ban sees every use of an RGB colour.
//!
//! PDF/X-1a allows only DeviceCMYK, DeviceGray and spot colours (ISO 15930-4
//! §6.2.3). The check read the named colour spaces of each page's own,
//! direct `/Resources` and nothing else: an indirect `/Resources 5 0 R` was
//! skipped entirely, and the `rg`/`RG` operators (which set DeviceRGB without
//! naming it), RGB images, inline images, shadings and everything inside a
//! Form XObject were never looked at.

use pdf_oxide::compliance::{validate_pdf_x, PdfXLevel, XErrorCode};
use pdf_oxide::PdfDocument;

fn pdf(page_extra: &str, content: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /TrimBox [0 0 612 792] /Contents 4 0 R {page_extra} >>"),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend_from_slice(extra);
    let mut out = b"%PDF-1.3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn rgb_reported(bytes: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    validate_pdf_x(&doc, PdfXLevel::X1a2001)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.code == XErrorCode::RgbColorNotAllowed)
}

fn image(space: &str) -> String {
    format!("<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace {space} /BitsPerComponent 8 /Length 3 >>\nstream\nabc\nendstream")
}

#[test]
fn test_every_use_of_rgb_is_found() {
    let form = "0 0 1 rg 0 0 5 5 re f";
    let cases = [
        ("rg operator", pdf("/Resources << >>", "1 0 0 rg 0 0 10 10 re f", &[])),
        (
            "named space in indirect resources",
            pdf("/Resources 5 0 R", "/CS0 cs 1 0 0 sc 0 0 10 10 re f", &["<< /ColorSpace << /CS0 /DeviceRGB >> >>".to_string()]),
        ),
        ("RGB image", pdf("/Resources << /XObject << /Im1 5 0 R >> >>", "q 10 0 0 10 0 0 cm /Im1 Do Q", &[image("/DeviceRGB")])),
        ("inline image", pdf("/Resources << >>", "q BI /W 1 /H 1 /CS /RGB /BPC 8 ID abc EI Q", &[])),
        (
            "rg inside a form",
            pdf(
                "/Resources << /XObject << /Fm1 5 0 R >> >>",
                "/Fm1 Do",
                &[format!("<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length {} >>\nstream\n{form}\nendstream", form.len())],
            ),
        ),
    ];
    let missed: Vec<_> = cases
        .into_iter()
        .filter(|(_, b)| !rgb_reported(b.clone()))
        .map(|(n, _)| n)
        .collect();
    assert!(missed.is_empty(), "RGB not reported: {missed:?}");
}

/// **The control.** CMYK and grey content raises nothing.
#[test]
fn test_cmyk_and_grey_are_allowed() {
    let bytes = pdf(
        "/Resources << /XObject << /Im1 5 0 R >> >>",
        "0 0 0 1 k 0.5 g 0 0 10 10 re f q 10 0 0 10 0 0 cm /Im1 Do Q",
        &[image("/DeviceCMYK")],
    );
    assert!(!rgb_reported(bytes));
}
