//! A blend mode over bare page blends with nothing: the page group is
//! isolated and composited onto the paper afterwards.
//!
//! ISO 32000-1:2008 §11.4.7: the page group "shall be treated as an isolated
//! group, whose results shall then be composited with a backdrop colour
//! appropriate for the medium" with the Normal blend mode. The renderer filled
//! the page white first, so a paint under `/BM /Difference` over bare page
//! blended with the paper and came out as its own complement — a crimson
//! transparency group drew teal, where MuPDF and pdfium draw it crimson.
//! Over paint already on the page the blend is unchanged.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200 × 100 page. A blue square covers the right half; then `body` is
/// painted under the ExtGState `/B`, whose blend mode is `bm`. Object 6 is a
/// non-isolated transparency group filling the page with red.
fn page(bm: &str, body: &str) -> Vec<u8> {
    page_with(bm, "", body)
}

/// [`page`] with `state` added to the blend mode's ExtGState dictionary.
fn page_with(bm: &str, state: &str, body: &str) -> Vec<u8> {
    let content = format!("0 0 1 rg 100 0 100 100 re f /B gs {body}");
    let group = "1 0 0 rg 0 0 200 100 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /ExtGState << /B 5 0 R >> /XObject << /G 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!("<< /Type /ExtGState /BM /{bm} {state} >>"),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 200 100] \
             /Group << /S /Transparency /I false /K false >> /Length {} >>\nstream\n{group}\nendstream",
            group.len()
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

/// (left half over bare page, right half over blue) at 72 dpi.
fn halves(bm: &str, body: &str) -> ([u8; 3], [u8; 3]) {
    halves_of(page(bm, body))
}

fn halves_of(pdf: Vec<u8>) -> ([u8; 3], [u8; 3]) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let at = |x: usize| {
        let i = (50 * img.width as usize + x) * 4;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    };
    (at(50), at(150))
}

const RED: [u8; 3] = [255, 0, 0];
const MAGENTA: [u8; 3] = [255, 0, 255];

#[test]
fn test_a_difference_fill_over_bare_page_keeps_its_colour() {
    let (bare, over_blue) = halves("Difference", "1 0 0 rg 0 0 200 100 re f");
    assert_eq!(bare, RED, "over bare page");
    assert_eq!(over_blue, MAGENTA, "|red - blue| over the blue square");
}

#[test]
fn test_a_difference_group_over_bare_page_keeps_its_colour() {
    let (bare, over_blue) = halves("Difference", "/G Do");
    assert_eq!(bare, RED, "over bare page");
    assert_eq!(over_blue, MAGENTA, "|red - blue| over the blue square");
}

#[test]
fn test_a_screen_fill_over_bare_page_keeps_its_colour() {
    let (bare, over_blue) = halves("Screen", "1 0 0 rg 0 0 200 100 re f");
    assert_eq!(bare, RED, "over bare page, not screened with the paper");
    assert_eq!(over_blue, MAGENTA, "red screened with blue");
}

#[test]
fn test_a_normal_page_is_painted_on_the_paper() {
    let (bare, over_blue) = halves("Normal", "1 0 0 rg 0 0 100 100 re f");
    assert_eq!(bare, RED);
    assert_eq!(over_blue, [0, 0, 255]);
}

#[test]
fn test_an_overprinting_difference_fill_over_bare_page_keeps_its_colour() {
    let pdf = page_with("Difference", "/OP true /op true", "1 0 0 rg 0 0 200 100 re f");
    let (bare, _) = halves_of(pdf);
    assert_eq!(bare, RED, "over bare page, not blended with the paper");
}

#[test]
fn test_an_overprinting_cmyk_difference_fill_over_bare_page_keeps_its_colour() {
    let fill = "0 1 1 0 k 0 0 200 100 re f";
    let (bare, _) = halves_of(page_with("Difference", "/OP true /op true", fill));
    let (process_red, _) = halves_of(page_with("Normal", "/OP true /op true", fill));
    assert_ne!(process_red, [0, 255, 255], "the control is not the complement");
    assert_eq!(bare, process_red, "over bare page, not blended with the paper");
}
