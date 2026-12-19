//! A graphics state that sets only undercolour removal still separates a black
//! RGB fill into ink.
//!
//! Page: 100 x 100 pt. The ExtGState `/U` sets `/UCR` to the identity function
//! and no `/BG`. The content is `/U gs 0 0 0 rg 20 20 60 60 re f`. A second,
//! unused ExtGState with `/ca 0.5` makes the page take the composite separation
//! path, where the RGB fill is separated through BG/UCR. At the centre (50, 50)
//! at least one of the Cyan, Magenta, Yellow and Black plates carries full ink
//! (255): a black fill must not separate to bare paper.
//!
//! A control page that sets both `/BG` and `/UCR` to the identity function
//! shows the fixture reaches the conversion: its Black plate is 255 there.
//!
//! ISO 32000-1:2008 §10.3.4 (Conversion from DeviceRGB to DeviceCMYK): black is
//! `BG(k)` and each of cyan, magenta and yellow is reduced by `UCR(k)`, with
//! `k = 1` for black. "Each device shall be configured with default values"
//! for these functions (Table 58: both entries are optional and independent),
//! so a state that sets `/UCR` alone keeps the device's default black
//! generation. A default that generates no black, combined with full
//! undercolour removal, paints black as no ink at all.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

const IDENTITY: &str = "<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >>";

fn build(objects: &[String]) -> Vec<u8> {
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

/// A page filling a black square under the ExtGState `/U`, whose entries
/// besides `/Type` are `state`.
fn black_fill_page(state: &str) -> Vec<u8> {
    let content = "/U gs 0 0 0 rg 20 20 60 60 re f";
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /U << /Type /ExtGState {state} >> \
             /Half << /Type /ExtGState /ca 0.5 >> >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ])
}

/// Ink coverage (0 none, 255 full) of `ink` at the page point (50, 50).
fn ink_at_centre(pdf: &[u8], ink: &str) -> u8 {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
    let plate = render_separation(&doc, 0, ink, 72).unwrap();
    let (w, h) = (plate.width as usize, plate.height as usize);
    plate.data[(h - 1 - 50) * w + 50]
}

#[test]
fn test_black_generation_and_undercolour_removal_together_put_black_on_the_k_plate() {
    let pdf = black_fill_page(&format!("/BG {IDENTITY} /UCR {IDENTITY}"));
    let k = ink_at_centre(&pdf, "Black");
    assert!(k >= 243, "identity BG must give full black; the Black plate reads {k}");
}

#[test]
fn test_undercolour_removal_alone_does_not_separate_black_to_paper() {
    let pdf = black_fill_page(&format!("/UCR {IDENTITY}"));
    let inks: Vec<(&str, u8)> = ["Cyan", "Magenta", "Yellow", "Black"]
        .into_iter()
        .map(|ink| (ink, ink_at_centre(&pdf, ink)))
        .collect();
    assert!(
        inks.iter().any(|&(_, v)| v >= 243),
        "a black fill under /UCR alone separated to no ink: {inks:?}"
    );
}
