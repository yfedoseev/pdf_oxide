//! Two flipped matrices compose to an upright one, and the text must follow.
//!
//! ISO 32000-1:2008 §9.4.4 (`docs/spec/pdf.md:17396`) makes the text rendering
//! matrix the product of the text matrix, the text state parameters and the
//! CTM, so every negative term participates. A producer that opens with a
//! flipped CTM — `1 0 0 -1 0 <h> cm`, the usual way of working in a
//! top-down coordinate system — and then sets an equally flipped text matrix
//! is asking for upright text: `(-1) × (-1) = +1`.
//!
//! A scanned-and-retypeset paper rendered its body text vertically mirrored
//! where all four reference engines render it upright, and the file settles
//! it without them: every run is `s 0 0 -s <x> <y> Tm` under a flipped CTM.
//!
//! **The single-flip counter-case is the guard.** One negative term must still
//! mirror, because that is what the file asks for. A fix that takes the
//! absolute value of the determinant passes the headline assertion and fails
//! that one.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

fn build_pdf(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold \
           /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// Where the ink sits relative to the text's baseline, in device rows.
///
/// Returns `(rows_above_baseline, rows_below_baseline)` counted in the
/// rendered image, with the baseline at the device row the text matrix places
/// it. `T` is used because it is heavy at the cap line and has nothing below
/// the baseline, so the two counts separate cleanly.
fn ink_about_baseline(content: &str, baseline_device_y: f32) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(build_pdf(content)).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let mut above = 0usize;
    let mut below = 0usize;
    for (_, y, p) in px.enumerate_pixels() {
        let lum = (u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) / 3;
        if p[3] == 0 || lum >= 250 {
            continue;
        }
        // Device y grows downward, so "above the baseline" is a smaller y.
        if (y as f32) < baseline_device_y - 1.0 {
            above += 1;
        } else if (y as f32) > baseline_device_y + 1.0 {
            below += 1;
        }
    }
    (above, below)
}

/// The premise: the fixture draws something at all. Without this, a page that
/// rendered blank would satisfy every ratio below.
#[test]
fn test_fixture_paints_ink() {
    let (a, b) = ink_about_baseline("BT /F1 48 Tf 1 0 0 1 40 100 Tm (T) Tj ET", 100.0);
    assert!(a + b > 50, "the control must paint a glyph, got {a} above and {b} below");
}

/// An ordinary upright run: `T` sits above its baseline.
#[test]
fn test_upright_run_paints_above_its_baseline() {
    // Device y for a PDF baseline of 100 on a 200-tall page is 200 - 100.
    let (above, below) = ink_about_baseline("BT /F1 48 Tf 1 0 0 1 40 100 Tm (T) Tj ET", 100.0);
    assert!(
        above > below * 4,
        "upright text puts its ink above the baseline, got {above} above and {below} below"
    );
}

/// **The defect.** A flipped CTM and an equally flipped text matrix compose to
/// upright, so the ink must land above the baseline exactly as it does with
/// neither flip.
#[test]
fn test_two_composed_flips_render_upright() {
    // `1 0 0 -1 0 200 cm` maps PDF y to 200 - y, so a text matrix placing the
    // baseline at y=100 in that flipped space is device row 100 either way.
    let (above, below) =
        ink_about_baseline("1 0 0 -1 0 200 cm BT /F1 48 Tf 1 0 0 -1 40 100 Tm (T) Tj ET", 100.0);
    assert!(
        above > below * 4,
        "two negative d terms compose to a positive one, so the text is \
         upright and its ink is above the baseline; got {above} above and \
         {below} below"
    );
}

/// **The guard.** One negative term must still mirror — that is what the file
/// asks for, and a fix that takes the absolute value of the determinant passes
/// the test above and fails this one.
#[test]
fn test_single_flip_still_renders_mirrored() {
    let (above, below) = ink_about_baseline("BT /F1 48 Tf 1 0 0 -1 40 100 Tm (T) Tj ET", 100.0);
    assert!(
        below > above * 4,
        "a single negative d term mirrors the glyph, so its ink is below the \
         baseline; got {above} above and {below} below"
    );
}

/// The document's own shape, which is not the same fixture as above: it folds
/// the size into the text matrix at 0.05 and selects the font at 199, so the
/// glyph is ~10 pt drawn through a scaled-and-flipped matrix rather than a
/// unit one. If the size and the matrix scale were handled by different code
/// paths, only this arrangement would show it.
#[test]
fn test_scaled_text_matrix_composes_its_flip_too() {
    let (above, below) = ink_about_baseline(
        "1 0 0 -1 0 200 cm BT /F1 199 Tf 0.24 0 0 -0.24 40 100 Tm (T) Tj ET",
        100.0,
    );
    assert!(
        above + below > 20,
        "the scaled fixture must paint a glyph, got {above} above and {below} below"
    );
    assert!(
        above > below * 4,
        "a scaled text matrix composes its flip like any other, so the ink is \
         above the baseline; got {above} above and {below} below"
    );
}

/// And its single-flip counterpart still mirrors.
#[test]
fn test_scaled_single_flip_still_renders_mirrored() {
    let (above, below) =
        ink_about_baseline("BT /F1 199 Tf 0.24 0 0 -0.24 40 100 Tm (T) Tj ET", 100.0);
    assert!(below > above * 4, "got {above} above and {below} below");
}
