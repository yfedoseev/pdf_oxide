//! PDF/A-1 validation reports the transparency a page uses.
//!
//! PDF/A-1 admits no transparency (`PdfALevel::allows_transparency` is false
//! for A-1a and A-1b), yet its check was a stub: it added a "partial check"
//! warning and never looked at the document, so a page painting through a
//! half-opaque graphics state or a soft-masked image validated as compliant
//! and the converter's transparency fix-up was unreachable.
//!
//! The ways ISO 32000-1:2008 lets a page be transparent are in its graphics
//! state and resources — `/SMask` other than `/None`, `/CA` or `/ca` below 1
//! and a blend mode other than `Normal`/`Compatible` in an ExtGState (§11.6.4.4,
//! §11.6.3), a transparency group (§11.6.6), a soft-masked image (§11.6.5.2).
//! Each fixture carries one of them; the control validates the same page at
//! PDF/A-2b, which permits transparency.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::compliance::{validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::PdfDocument;

/// One page drawing `content` with `resources` (a dictionary body) and any
/// `extra` objects numbered from 6.
fn page(resources: &str, content: &str, extra: &[&str]) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6 + extra.len()];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources {resources} /Contents 4 0 R >>"
        ),
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    for (i, body) in extra.iter().enumerate() {
        let id = 6 + i;
        if let Some(data) = body.strip_prefix("STREAM:") {
            let (dict, bytes) = data.split_once("|").expect("dict|bytes");
            off[id] = buf.len();
            buf.extend_from_slice(
                format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", bytes.len()).as_bytes(),
            );
            buf.extend_from_slice(bytes.as_bytes());
            buf.extend_from_slice(b"\nendstream\nendobj\n");
        } else {
            obj(&mut buf, &mut off, id, body);
        }
    }
    write_xref(&mut buf, &off);
    buf
}

fn transparency_errors(bytes: Vec<u8>, level: PdfALevel) -> usize {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let result = validate_pdf_a(&doc, level).expect("validate");
    result
        .errors
        .iter()
        .filter(|e| e.code == ErrorCode::TransparencyNotAllowed)
        .count()
}

fn half_opaque_fill() -> Vec<u8> {
    page(
        "<< /ExtGState << /GS1 << /Type /ExtGState /ca 0.5 >> >> >>",
        "/GS1 gs 0 0 1 rg 72 72 200 200 re f",
        &[],
    )
}

#[test]
fn test_a_half_opaque_fill_is_transparency_under_pdf_a1() {
    assert!(transparency_errors(half_opaque_fill(), PdfALevel::A1b) >= 1);
}

#[test]
fn test_a_soft_mask_in_the_graphics_state_is_transparency_under_pdf_a1() {
    let bytes = page(
        "<< /ExtGState << /GS1 << /Type /ExtGState /SMask << /S /Luminosity /G 6 0 R >> >> >> >>",
        "/GS1 gs 0 0 1 rg 72 72 200 200 re f",
        &["STREAM:/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
           /Group << /S /Transparency /CS /DeviceGray >>|1 g 0 0 612 792 re f"],
    );
    assert!(transparency_errors(bytes, PdfALevel::A1b) >= 1);
}

#[test]
fn test_a_blend_mode_is_transparency_under_pdf_a1() {
    let bytes = page(
        "<< /ExtGState << /GS1 << /Type /ExtGState /BM /Multiply >> >> >>",
        "/GS1 gs 0 0 1 rg 72 72 200 200 re f",
        &[],
    );
    assert!(transparency_errors(bytes, PdfALevel::A1b) >= 1);
}

#[test]
fn test_a_soft_masked_image_is_transparency_under_pdf_a1() {
    let bytes = page(
        "<< /XObject << /Im1 6 0 R >> >>",
        "q 100 0 0 100 72 72 cm /Im1 Do Q",
        &[
            "STREAM:/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /SMask 7 0 R|A",
            "STREAM:/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
             /BitsPerComponent 8|B",
        ],
    );
    assert!(transparency_errors(bytes, PdfALevel::A1b) >= 1);
}

#[test]
fn test_a_transparency_group_inside_a_form_is_transparency_under_pdf_a1() {
    let bytes = page(
        "<< /XObject << /Fm1 6 0 R >> >>",
        "/Fm1 Do",
        &["STREAM:/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
           /Group << /S /Transparency >>|0 0 1 rg 72 72 200 200 re f"],
    );
    assert!(transparency_errors(bytes, PdfALevel::A1b) >= 1);
}

#[test]
fn test_an_opaque_page_has_no_transparency_error() {
    let bytes = page(
        "<< /ExtGState << /GS1 << /Type /ExtGState /ca 1 /CA 1.0 /BM /Normal /SMask /None >> >> >>",
        "/GS1 gs 0 0 1 rg 72 72 200 200 re f",
        &[],
    );
    assert_eq!(transparency_errors(bytes, PdfALevel::A1b), 0);
}

#[test]
fn test_pdf_a2_permits_the_transparency_pdf_a1_refuses() {
    assert_eq!(transparency_errors(half_opaque_fill(), PdfALevel::A2b), 0);
}
