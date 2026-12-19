//! Two Type 3 cases the composite page and the separation plates must agree on:
//!
//! * a Type 3 glyph is painted under the clipping path in force where its text
//!   is shown (§8.5.4: every painting operator is clipped, a glyph
//!   description's included, §9.6.5);
//! * a Type 3 font that only a form XObject's own `/Resources` declare is a
//!   Type 3 font inside that form (§8.10.1: the form's resources are the ones
//!   its content uses), even when the page's resources give the same name to
//!   another font.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, render_separation, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream(extra: &str, content: &str) -> Vec<u8> {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// A Type 3 font whose glyph `a` is a 0.3 x 0.5 mark with a 0.6 advance in a unit
/// FontMatrix: at 14 pt marks 4.2 pt wide, 8.4 pt apart.
const TYPE3_FONT: &[u8] = b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] \
    /FontMatrix [1 0 0 1 0 0] /CharProcs << /sq 9 0 R >> \
    /Encoding << /Type /Encoding /Differences [97 /sq] >> \
    /FirstChar 97 /LastChar 97 /Widths [0.6] >>";

/// `aaaa` at 14 pt from (10, 20), black: marks at x 10, 18.4, 26.8 and 35.2,
/// under a clip that keeps x < 30 (the first three).
fn clipped_page() -> PdfDocument {
    PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Contents 4 0 R \
              /Resources << /Font << /F3 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            stream("", "q 0 0 30 50 re W n BT 0 0 0 1 k /F3 14 Tf 10 20 Td (aaaa) Tj ET Q"),
        ),
        (5, 0, TYPE3_FONT.to_vec()),
        (9, 0, stream("", ".6 0 0 0 .3 .5 d1 0 0 .3 .5 re f")),
    ]))
    .unwrap()
}

#[test]
fn test_a_type3_glyph_outside_the_clip_is_not_painted_on_the_page() {
    let doc = clipped_page();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    let red = |x: u32| img.data[((26 * img.width + x) * 4) as usize];
    assert!(red(37) > 240, "the fourth mark (x 35.2) is clipped: {}", red(37));
    assert!(red(12) < 40, "a mark inside the clip is painted: {}", red(12));
}

#[test]
fn test_a_type3_glyph_outside_the_clip_is_not_inked_on_the_plates() {
    let plate = render_separation(&clipped_page(), 0, "Black", 72).unwrap();
    let at = |x: u32| plate.data[(26 * plate.width + x) as usize];
    assert!(at(37) < 16, "the fourth mark is clipped on the plate: {}", at(37));
    assert!(at(12) > 240, "a mark inside the clip is inked: {}", at(12));
}

/// The page calls a form whose own resources map `/F3` to the Type 3 font, while
/// the page's resources map `/F3` to Helvetica.
fn form_font_page() -> PdfDocument {
    PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Contents 4 0 R \
              /Resources << /Font << /F3 6 0 R >> /XObject << /Fm 7 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("", "/Fm Do")),
        (5, 0, TYPE3_FONT.to_vec()),
        (6, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (
            7,
            0,
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 200 50] \
                 /Resources << /Font << /F3 5 0 R >> >>",
                "BT 0 0 0 1 k /F3 14 Tf 10 20 Td (aaaa) Tj ET",
            ),
        ),
        (9, 0, stream("", ".6 0 0 0 .3 .5 d1 0 0 .3 .5 re f")),
    ]))
    .unwrap()
}

#[test]
fn test_the_plates_draw_a_type3_font_declared_by_a_forms_resources() {
    let plate = render_separation(&form_font_page(), 0, "Black", 72).unwrap();
    let at = |x: f32| plate.data[(26 * plate.width + x as u32) as usize];
    for i in 0..4 {
        let x = 12.1 + 8.4 * i as f32;
        assert!(at(x) > 240, "mark {i} is inked: {}", at(x));
        assert!(at(x + 4.2) < 16, "the gap after mark {i} is clear: {}", at(x + 4.2));
    }
}

/// A form with resources of its own that do not name `/F3` (only an empty
/// `/ExtGState`): the name is the page's Type 3 font, as the composite page
/// resolves it, and its glyphs are drawn on the plates.
#[test]
fn test_the_plates_draw_a_page_type3_font_a_forms_resources_do_not_name() {
    let doc = PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Contents 4 0 R \
              /Resources << /Font << /F3 5 0 R >> /XObject << /Fm 7 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("", "/Fm Do")),
        (5, 0, TYPE3_FONT.to_vec()),
        (
            7,
            0,
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 200 50] /Resources << /ExtGState << >> >>",
                "BT 0 0 0 1 k /F3 14 Tf 10 20 Td (aaaa) Tj ET",
            ),
        ),
        (9, 0, stream("", ".6 0 0 0 .3 .5 d1 0 0 .3 .5 re f")),
    ]))
    .unwrap();
    let plate = render_separation(&doc, 0, "Black", 72).unwrap();
    let at = |x: f32| plate.data[(26 * plate.width + x as u32) as usize];
    for i in 0..4 {
        let x = 12.1 + 8.4 * i as f32;
        assert!(at(x) > 240, "mark {i} is inked: {}", at(x));
        assert!(at(x + 4.2) < 16, "the gap after mark {i} is clear: {}", at(x + 4.2));
    }
}
