//! PDF/A's device-colour check sees a colour set through `sc`/`scn` and one
//! an image carries.
//!
//! ISO 19005-2 §6.2.4.3: a device colour space needs an output intent. The
//! check matched only the six operators that set DeviceGray, DeviceRGB or
//! DeviceCMYK directly, so `/CS0 cs 1 0 0 sc` on a DeviceRGB space, or a
//! DeviceRGB image, validated as conformant with no `/OutputIntents`. It now
//! shares the scan PDF/X-1a's RGB ban uses.

use pdf_oxide::compliance::{ErrorCode, PdfALevel, PdfAValidator};
use pdf_oxide::PdfDocument;

fn pdf(content: &str, resources: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
             /Resources {resources} >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend(extra.iter().map(|s| (*s).to_string()));
    let mut out = b"%PDF-1.7\n".to_vec();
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

fn device_colour_reported(bytes: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    PdfAValidator::new()
        .validate(&doc, PdfALevel::A2b)
        .expect("validate")
        .errors
        .iter()
        .any(|e| e.code == ErrorCode::DeviceColorWithoutIntent)
}

#[test]
fn test_a_colour_set_with_sc_on_a_device_space_is_seen() {
    assert!(device_colour_reported(pdf(
        "/CS0 cs 1 0 0 sc 0 0 10 10 re f",
        "<< /ColorSpace << /CS0 /DeviceRGB >> >>",
        &[],
    )));
}

#[test]
fn test_a_device_rgb_image_is_seen() {
    assert!(device_colour_reported(pdf(
        "q 10 0 0 10 0 0 cm /Im0 Do Q",
        "<< /XObject << /Im0 5 0 R >> >>",
        &[
            "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB \
           /BitsPerComponent 8 /Length 3 >>\nstream\nabc\nendstream"
        ],
    )));
}
