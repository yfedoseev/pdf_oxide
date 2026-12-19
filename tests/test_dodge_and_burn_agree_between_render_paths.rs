//! ColorDodge and ColorBurn give the same result on the separation plates as
//! on the composite render, at the corners where ISO 32000-1 and 32000-2
//! differ.
//!
//! ISO 32000-2 §11.3.5.2 corrected Table 136: a backdrop of 0 dodges to 0 and
//! one of 1 burns to 1, whatever the source; 32000-1 gave 1 and 0. The RGB
//! path (the W3C compositing modes, as pdf.js and MuPDF compute them) follows
//! 32000-2, and the spot plates followed 32000-1, so the two render paths
//! disagreed on the same page. A spot plate blends the ink tints themselves.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, render_separations, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page drawing `content`, with `/GS0` setting `/BM mode` and `/Cs0` a
/// spot ink over CMYK.
fn with_content(mode: &str, content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /GS0 << /BM /{mode} >> >> \
             /ColorSpace << /Cs0 [/Separation /Spot /DeviceCMYK << /FunctionType 2 \
             /Domain [0 1] /C0 [0 0 0 0] /C1 [0 1 0 0] /N 1 >>] >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// The spot plate's ink at the page centre (0..255) after the spot ink is
/// filled at tint `backdrop`, then at tint `source` under `/BM mode`.
fn spot_ink(mode: &str, backdrop: u8, source: u8) -> u8 {
    let pdf = with_content(
        mode,
        &format!("/Cs0 cs {backdrop} scn 0 0 100 100 re f /GS0 gs {source} scn 0 0 100 100 re f"),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let plates = render_separations(&doc, 0, 72).unwrap();
    let spot = plates
        .iter()
        .find(|p| p.ink_name == "Spot")
        .expect("a Spot plate");
    spot.data[((spot.height / 2) * spot.width + spot.width / 2) as usize]
}

/// The composite render's red channel at the page centre for RGB paint:
/// `backdrop` grey, then `source` grey under `/BM mode`.
fn composite_red(mode: &str, backdrop: u8, source: u8) -> u8 {
    let pdf = with_content(
        mode,
        &format!(
            "{backdrop} {backdrop} {backdrop} rg 0 0 100 100 re f \
             /GS0 gs {source} {source} {source} rg 0 0 100 100 re f"
        ),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = ((img.height as usize / 2) * img.width as usize + img.width as usize / 2) * 4;
    img.data[i]
}

#[test]
fn test_dodge_over_an_empty_spot_plate_leaves_it_empty() {
    // Backdrop 0, source 1: 32000-2 dodges to 0.
    let ink = spot_ink("ColorDodge", 0, 1);
    assert!(ink <= 5, "the spot plate stays empty: {ink}");
}

#[test]
fn test_burn_over_a_full_spot_plate_leaves_it_full() {
    // Backdrop 1, source 0: 32000-2 burns to 1.
    let ink = spot_ink("ColorBurn", 1, 0);
    assert!(ink >= 250, "the spot plate keeps its full ink: {ink}");
}

#[test]
fn test_composite_corners_match_the_plates() {
    // The RGB path at the same corners: black dodged stays black, white
    // burned stays white.
    assert!(composite_red("ColorDodge", 0, 1) <= 5);
    assert!(composite_red("ColorBurn", 1, 0) >= 250);
}
