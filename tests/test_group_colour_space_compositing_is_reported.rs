//! A transparency group with a non-RGB blending space is reported.
//!
//! §11.6.6: when a transparency group has a /CS, painting in it is converted
//! to that space and blended there; §11.3.4 complements subtractive
//! components around the blend function. The renderer composites every group
//! in RGB. Until it blends in the group's space, a group that names a
//! DeviceCMYK, Gray or other non-RGB blending space is reported, once per
//! page, so a caller knows the result is approximated.
#![cfg(feature = "rendering")]

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn pdf(group_cs: &str) -> Vec<u8> {
    let page = "/Fm1 Do /Fm1 Do\n";
    let form = "/GS1 gs 0 0 1 0 k 0 0 50 50 re f 1 0 0 0 k 25 25 50 50 re f\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Fm1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{page}endstream", page.len()),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency {group_cs} >> \
             /Resources << /ExtGState << /GS1 << /BM /Multiply >> >> >> /Length {} >>\n\
             stream\n{form}endstream",
            form.len()
        ),
    ];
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

/// The group-space warnings the page's render raised.
fn group_warnings(group_cs: &str) -> usize {
    let doc = PdfDocument::from_bytes(pdf(group_cs)).unwrap();
    render_page(&doc, 0, &RenderOptions::with_dpi(36)).expect("render");
    doc.take_structured_warnings()
        .iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped && w.message.contains("/CS"))
        .count()
}

#[test]
fn test_a_cmyk_blending_space_is_reported_once_per_page() {
    assert_eq!(group_warnings("/CS /DeviceCMYK"), 1, "two uses of the group, one warning");
}

#[test]
fn test_an_rgb_blending_space_is_not_reported() {
    assert_eq!(group_warnings("/CS /DeviceRGB"), 0);
    assert_eq!(group_warnings(""), 0);
}
