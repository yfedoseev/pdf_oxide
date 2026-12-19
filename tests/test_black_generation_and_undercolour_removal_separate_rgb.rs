//! A graphics state's black-generation and undercolour-removal functions
//! decide how much black an RGB paint carries when it is converted to CMYK.
//!
//! ISO 32000-1:2008 §10.3.4 and Table 58: with no CMYK output profile, RGB
//! converts to CMYK as c = 1 − red, m = 1 − green, y = 1 − blue,
//! k = min(c, m, y), then cyan = c − UCR(k), …, black = BG(k), each clamped
//! to 0..1, with `/BG` (`/BG2`) and `/UCR` (`/UCR2`) from the ExtGState.
//! They were never read, so an RGB grey always separated with no black; with
//! neither set, the nominal functions apply.
//!
//! Observed on the separation plates: a page that declares transparency is
//! separated through the composite (§11.7.3), where an RGB paint is converted
//! by §10.3.4.
#![cfg(feature = "rendering")]

use pdf_oxide::PdfDocument;

/// The identity function on [0, 1].
const IDENTITY: &str = "<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [1] /N 1 >>";

/// A page that fills RGB grey 0.5 under `/GS0` = `<< gs0 >>`. `/TP`, a
/// Multiply blend it declares, makes it a page with transparency, and a
/// DeviceCMYK mark in a corner gives it process plates.
fn page(gs0: &str) -> Vec<u8> {
    let content = "/GS0 gs 0.5 0.5 0.5 rg 0 0 100 100 re f 0 0 0 1 k 0 0 2 2 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /GS0 << {gs0} >> \
             /TP << /BM /Multiply >> >> >> >>"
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

/// The (magenta, black) plate tints at the page's centre, 0..255.
fn magenta_and_black(pdf: Vec<u8>) -> (u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let plates = pdf_oxide::rendering::render_separations(&doc, 0, 72).unwrap();
    let at = |ink: &str| {
        let p = plates.iter().find(|p| p.ink_name == ink).expect(ink);
        p.data[(p.height as usize / 2) * p.width as usize + p.width as usize / 2]
    };
    (at("Magenta"), at("Black"))
}

#[test]
fn test_full_black_generation_and_removal_make_grey_pure_black() {
    // k = 0.5: black 0.5, and magenta 0.5 − 0.5 = 0.
    let (m, k) = magenta_and_black(page(&format!("/BG {IDENTITY} /UCR {IDENTITY}")));
    assert!(m <= 3, "magenta {m}");
    assert!(k.abs_diff(128) <= 3, "black {k}");
}

#[test]
fn test_bg2_and_ucr2_take_precedence() {
    // /BG2 and /UCR2 win over /BG and /UCR (Table 58).
    let zero = "<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] /N 1 >>";
    let (m, k) = magenta_and_black(page(&format!(
        "/BG {zero} /UCR {zero} /BG2 {IDENTITY} /UCR2 {IDENTITY}"
    )));
    assert!(m <= 3, "magenta {m}");
    assert!(k.abs_diff(128) <= 3, "black {k}");
}

#[test]
fn test_black_generation_without_removal_adds_black_to_the_colour() {
    // UCR 0: magenta stays 0.5, and black 0.5 is added.
    let zero = "<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0] /N 1 >>";
    let (m, k) = magenta_and_black(page(&format!("/BG {IDENTITY} /UCR {zero}")));
    assert!(m.abs_diff(128) <= 3, "magenta {m}");
    assert!(k.abs_diff(128) <= 3, "black {k}");
}

#[test]
fn test_without_the_functions_the_grey_separates_by_the_nominal_ones() {
    // No /BG or /UCR: the nominal functions, k = min(c, m, y) and each of
    // c, m, y less k, as on the per-plate path, so the grey is black alone.
    let (m, k) = magenta_and_black(page(""));
    assert!(m <= 3, "magenta {m}");
    assert!(k.abs_diff(128) <= 3, "black {k}");
}
