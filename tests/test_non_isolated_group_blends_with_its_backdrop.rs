//! A non-isolated group composited under an alpha blends with its backdrop.
//!
//! ISO 32000-1 §11.6.6, Table 147: a group that is not isolated (/I false,
//! the default) composites its members against the parent's backdrop; the
//! group's own alpha and blend mode apply when the result, with the backdrop
//! removed (§11.4.4), is painted onto the parent. Under a non-default alpha
//! the group was rendered against transparency, so a Multiply inside it saw
//! nothing to multiply: green over red at 0.5 came out half green, where
//! green multiplied by red is black, and black at 0.5 over red is dark red.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A red page, then under `/ca 0.5` a group (`group_extra` in its /Group)
/// whose only paint is opaque green in Multiply.
fn pdf(group_extra: &str) -> Vec<u8> {
    let content = "1 0 0 rg 0 0 200 200 re f /Half gs /G Do";
    let form = "/GS1 gs 0 1 0 rg 0 0 200 200 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /ExtGState << /Half << /ca 0.5 >> >> /XObject << /G 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 200 200] \
             /Group << /S /Transparency {group_extra} >> \
             /Resources << /ExtGState << /GS1 << /BM /Multiply >> >> >> /Length {} >>\n\
             stream\n{form}\nendstream",
            form.len()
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

fn centre(group_extra: &str) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf(group_extra)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    let off = (100 * w + 100) * 4;
    [img.data[off], img.data[off + 1], img.data[off + 2]]
}

fn near(a: [u8; 3], b: [u8; 3]) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| (*x as i32 - y as i32).abs() <= 2)
}

#[test]
fn test_non_isolated_group_multiplies_with_the_page() {
    // Black (green × red) at 0.5 over red.
    let c = centre("");
    assert!(near(c, [128, 0, 0]), "{c:?}");
}

/// **The control.** An isolated group has a transparent backdrop: green
/// in Multiply over nothing is green, at 0.5 over red.
#[test]
fn test_isolated_group_is_blended_alone() {
    let c = centre("/I true");
    assert!(near(c, [128, 128, 0]), "{c:?}");
}
