//! An image hidden by optional content shows its first visible alternate.
//!
//! ISO 32000-1:2008 §8.9.5.4: when an image XObject has both /Alternates and
//! /OC and its own /OC makes it invisible, "the first alternate containing
//! an OC entry specifying that its content should be visible shall be
//! shown"; alternates with no /OC are not shown. /Alternates was never read,
//! so the hidden image was skipped and nothing took its place.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderIntent, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page drawing image 5 (red, in the group 8, off unless `base_on`) over
/// its whole area.
/// `alternates` is its /Alternates array: image 6 (green, no /OC) and image
/// 7 (blue, in the on group 9) are available.
fn page(alternates: &str) -> Vec<u8> {
    page_with(alternates, false)
}

fn page_with(alternates: &str, base_on: bool) -> Vec<u8> {
    let off = if base_on { "" } else { "/OFF [8 0 R]" };
    let content = "q 100 0 0 100 0 0 cm /Im0 Do Q";
    let image = |rgb: &str, oc: &str, extra: &str| {
        format!(
            "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB \
             /BitsPerComponent 8 {oc} {extra} /Filter /ASCIIHexDecode /Length 7 >>\nstream\n{rgb}>\nendstream"
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [8 0 R 9 0 R] \
         /D << {off} >> >> >>"
            .replace("{off}", off),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        image("FF0000", "/OC 8 0 R", &format!("/Alternates {alternates}")),
        image("00FF00", "", ""),
        image("0000FF", "/OC 9 0 R", ""),
        "<< /Type /OCG /Name (Off) >>".to_string(),
        "<< /Type /OCG /Name (On) >>".to_string(),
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

fn centre(pdf: Vec<u8>) -> [u8; 3] {
    centre_for(pdf, RenderIntent::Display)
}

fn centre_for(pdf: Vec<u8>, intent: RenderIntent) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let mut options = RenderOptions::with_dpi(72).as_raw();
    options.intent = intent;
    let img = render_page(&doc, 0, &options).unwrap();
    let i = (50 * img.width as usize + 50) * 4;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

#[test]
fn test_the_first_visible_alternate_replaces_the_hidden_image() {
    // The green alternate has no /OC, so it is passed over for the blue one.
    let px = centre(page("[ << /Image 6 0 R >> << /Image 7 0 R >> ]"));
    assert_eq!(px, [0, 0, 255]);
}

#[test]
fn test_a_hidden_image_with_no_visible_alternate_paints_nothing() {
    let px = centre(page("[ << /Image 6 0 R >> ]"));
    assert_eq!(px, [255, 255, 255]);
}

#[test]
fn test_printing_uses_the_alternate_marked_for_printing() {
    // §8.9.5.4, Table 91: /DefaultForPrinting names the version to print. The
    // base image is shown, so a display render keeps it.
    let alternates = "[ << /Image 6 0 R /DefaultForPrinting true >> ]";
    assert_eq!(centre(page_with(alternates, true)), [255, 0, 0]);
    assert_eq!(centre_for(page_with(alternates, true), RenderIntent::Print), [0, 255, 0]);
}
