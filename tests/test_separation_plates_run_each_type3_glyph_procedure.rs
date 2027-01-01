//! On the plate-by-plate separation path (a page with no transparency), text
//! in a Type 3 font is drawn by running each glyph's `/CharProcs` description
//! through `/FontMatrix` (ISO 32000-1:2008 §9.6.5), as on the composite page:
//! a run of four square glyphs inks four squares on each plate its colour
//! reaches, at that plate's tint, with the gaps between them left clear.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

fn stream(content: &str) -> Vec<u8> {
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// A 200 x 50 pt page showing `aaaa` at 14 pt from (10, 20) in a Type 3 font
/// whose glyph `a` is a 0.3 x 0.5 rectangle with a 0.6 advance in a unit
/// `/FontMatrix`: marks 4.2 pt wide, 8.4 pt apart, covering y 20..27.
fn page(colour: &str, glyph: &str) -> PdfDocument {
    page_of(&format!("BT {colour} /F3 14 Tf 10 20 Td (aaaa) Tj ET"), glyph)
}

/// The same page with this content; its `/F1` is Helvetica.
fn page_of(content: &str, glyph: &str) -> PdfDocument {
    PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Contents 4 0 R \
              /Resources << /Font << /F3 5 0 R /F1 7 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream(content)),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] \
              /FontMatrix [1 0 0 1 0 0] /CharProcs << /sq 6 0 R >> \
              /Encoding << /Type /Encoding /Differences [97 /sq] >> \
              /FirstChar 97 /LastChar 97 /Widths [0.6] >>"
                .to_vec(),
        ),
        (6, 0, stream(glyph)),
        (7, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ]))
    .unwrap()
}

const D1_SQUARE: &str = ".6 0 0 0 .3 .5 d1 0 0 .3 .5 re f";

/// The plate's value at the middle of glyph `i` (x 12.1 + 8.4 i, page y 24)
/// and in the middle of the gap after it (x 16.3 + 8.4 i), at 72 dpi.
fn glyph_and_gap(doc: &PdfDocument, ink: &str, i: u32) -> (u8, u8) {
    let plate = render_separation(doc, 0, ink, 72).unwrap();
    let row = 50 - 24;
    let at = |x: f32| plate.data[(row * plate.width + x as u32) as usize];
    let x = 12.1 + 8.4 * i as f32;
    (at(x), at(x + 4.2))
}

/// Every one of the four glyphs is inked on the plates the text colour reaches,
/// and nothing between them: in DeviceRGB red (Magenta and Yellow plates) and in
/// DeviceCMYK magenta.
#[test]
fn test_each_type3_glyph_of_a_run_is_inked_on_the_plates_at_its_own_place() {
    for (colour, ink) in [
        ("1 0 0 rg", "Magenta"),
        ("1 0 0 rg", "Yellow"),
        ("0 1 0 0 k", "Magenta"),
    ] {
        let doc = page(colour, D1_SQUARE);
        for i in 0..4 {
            let (glyph, gap) = glyph_and_gap(&doc, ink, i);
            assert!(glyph > 240, "{colour} on {ink}: glyph {i} inked at {glyph}, want full tint");
            assert!(gap < 16, "{colour} on {ink}: the gap after glyph {i} is inked at {gap}");
        }
    }
}

/// A text object in a glyph's procedure is not the end of the text around it: what that text adds
/// to the clip (§9.3.6) clips the paint after it, on the plates as on the page.
#[test]
fn test_a_text_object_in_a_glyph_leaves_the_clip_of_the_text_around_it() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let inked = |glyph: &str| {
        let content = "BT 7 Tr /F1 40 Tf 60 10 Td (I) Tj /F3 14 Tf (a) Tj ET 0 0 200 50 re f";
        let doc = page_of(content, glyph);
        let plate = render_separation(&doc, 0, "Black", 72).unwrap();
        let image = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        let corner = 45 * plate.width as usize + 180;
        (plate.data[corner], image.data[corner * 4])
    };
    assert_eq!(inked(".6 0 d0"), (0, 255));
    assert_eq!(inked(".6 0 d0 BT ET"), (0, 255));
}

/// A `d1` glyph is a mask for the text's colour: a colour the description sets
/// itself is ignored on the plates as on the page (§9.6.5), so the Cyan plate,
/// which the text's magenta does not reach, stays clear.
#[test]
fn test_a_d1_glyph_ignores_its_own_colour_on_the_plates() {
    let doc = page("0 1 0 0 k", ".6 0 0 0 .3 .5 d1 1 0 0 0 k 0 0 .3 .5 re f");
    for i in 0..4 {
        assert!(glyph_and_gap(&doc, "Magenta", i).0 > 240, "glyph {i} on Magenta");
        assert!(glyph_and_gap(&doc, "Cyan", i).0 < 16, "glyph {i} on Cyan");
    }
}

/// A `d0` glyph sets its own colour, and that colour is what reaches the plates.
#[test]
fn test_a_d0_glyph_inks_the_plates_of_its_own_colour() {
    let doc = page("0 1 0 0 k", ".6 0 d0 0 0 1 0 k 0 0 .3 .5 re f");
    for i in 0..4 {
        assert!(glyph_and_gap(&doc, "Yellow", i).0 > 240, "glyph {i} on Yellow");
        assert!(glyph_and_gap(&doc, "Magenta", i).0 < 16, "glyph {i} on Magenta");
    }
}

/// A bitmap-font glyph: a `d1` description that paints an image mask from the
/// font's own resources (§8.9.6.2: a stencil in the current fill colour). Text
/// in DeviceGray black (`0 g`) inks the Black plate only; the process colour
/// plates stay clear, as for any gray paint.
#[test]
fn test_a_gray_image_mask_glyph_inks_only_the_black_plate() {
    let mask = [0xFFu8, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
    let mut image = b"<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ImageMask true \
          /Decode [1 0] /BitsPerComponent 1 /Length 8 >>\nstream\n"
        .to_vec();
    image.extend_from_slice(&mask);
    image.extend_from_slice(b"\nendstream");
    let doc = PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 50] /Contents 4 0 R \
              /Resources << /Font << /F3 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("0 g BT /F3 14 Tf 10 20 Td (aaaa) Tj ET")),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] \
              /FontMatrix [1 0 0 1 0 0] /CharProcs << /sq 6 0 R >> \
              /Encoding << /Type /Encoding /Differences [97 /sq] >> \
              /FirstChar 97 /LastChar 97 /Widths [0.6] \
              /Resources << /XObject << /Gm 7 0 R >> >> >>"
                .to_vec(),
        ),
        (6, 0, stream(".6 0 0 0 .3 .5 d1 q .3 0 0 .5 0 0 cm /Gm Do Q")),
        (7, 0, image),
    ]))
    .unwrap();
    for i in 0..4 {
        for ink in ["Cyan", "Magenta", "Yellow"] {
            let (glyph, _) = glyph_and_gap(&doc, ink, i);
            assert!(glyph < 16, "glyph {i} on {ink} is inked at {glyph}: gray is black ink only");
        }
        let (glyph, _) = glyph_and_gap(&doc, "Black", i);
        assert!(glyph > 240, "glyph {i} on Black is inked at {glyph}, want full tint");
    }
}
