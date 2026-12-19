//! A stroke whose colour is a pattern paints that pattern.
//!
//! ISO 32000-1:2008 §8.7.4.1 (`docs/spec/pdf.md`:12899-12902) names the stroke
//! operator explicitly:
//!
//! > By setting a shading pattern as the current colour in the graphics state,
//! > a PDF content stream may use it with painting operators such as **f**
//! > (fill), **S** (stroke), **Tj** (show text) ... to paint a path, character
//! > glyph, or mask with a smooth colour transition.
//!
//! Three independent gaps lost it, any one of which is enough:
//!
//! 1. `SetStrokeColorN` destructured its operator **without binding `name`**,
//!    and `GraphicsState` had no `stroke_pattern_name` field at all — so after
//!    `/P0 SCN` nothing downstream could name the selected pattern.
//! 2. No stroke arm consulted a pattern: `create_stroke_paint` reads
//!    `gs.stroke_color_rgb` unconditionally, so `S`, `s`, `B` and `B*` painted
//!    flat even when the fill half of the same operator took its pattern.
//! 3. Glyphs were never stroked at all — covered separately in
//!    `test_text_render_mode_strokes_the_glyph_outline.rs`.
//!
//! A patterned colour is selected by `SCN` with **no numeric operands**, so
//! there is no colour to fall back to and the stale stroke colour is used: in
//! a stream whose first colour operator is that `SCN`, that is the initial
//! black. The cell here is two flat halves, red and blue, so a stroke that
//! takes the pattern shows both and any fallback shows neither.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200x100 page painting one wide-stroked rectangle, one filled rectangle,
/// or both, under the red/blue tiling pattern `/P0`.
///
/// `ops` is the content stream body, so each test states its own operators.
fn page_with_pattern(ops: &str) -> Vec<u8> {
    let content = ops.as_bytes().to_vec();
    // One 20x20 cell, x in [0,10) red and x in [10,20) blue, tiled gaplessly.
    let cell = b"1 0 0 rg 0 0 10 20 re f\n0 0 1 rg 10 0 10 20 re f\n".to_vec();

    let mut pdf: Vec<u8> = Vec::new();
    let last = 5usize;
    let mut off = vec![0usize; last + 1];
    let obj = |pdf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };

    pdf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut pdf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Pattern << /P0 5 0 R >> >> >>",
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"endstream\nendobj\n");
    off[5] = pdf.len();
    pdf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
             /BBox [0 0 20 20] /XStep 20 /YStep 20 /Matrix [1 0 0 1 0 0] \
             /Resources << >> /Length {} >>\nstream\n",
            cell.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&cell);
    pdf.extend_from_slice(b"endstream\nendobj\n");

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \r\n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

/// `(red, blue, black)` pixel counts for the painted page.
fn ink(ops: &str) -> (usize, usize, usize) {
    let doc = PdfDocument::from_bytes(page_with_pattern(ops)).expect("synthetic PDF parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let red = px
        .pixels()
        .filter(|p| p[3] > 250 && p[0] > 150 && p[2] < 100)
        .count();
    let blue = px
        .pixels()
        .filter(|p| p[3] > 250 && p[2] > 150 && p[0] < 100)
        .count();
    let black = px
        .pixels()
        .filter(|p| p[3] > 250 && p[0] < 60 && p[1] < 60 && p[2] < 60)
        .count();
    (red, blue, black)
}

/// A wide stroked rectangle under the pattern, and nothing else.
const STROKE: &str = "/Pattern CS /P0 SCN 12 w 30 25 140 50 re S\n";
/// The same rectangle filled under the pattern — the route that already worked.
const FILL: &str = "/Pattern cs /P0 scn 30 25 140 50 re f\n";
/// A stroke in a plain device colour, selected the ordinary way.
const PLAIN_STROKE: &str = "0 0 1 RG 12 w 30 25 140 50 re S\n";

// ---------------------------------------------------------------------------
// Counter-cases first: the routes that already worked and must not move.
// ---------------------------------------------------------------------------

#[test]
fn test_pattern_fill_still_paints_its_pattern() {
    let (red, blue, _) = ink(FILL);
    assert!(
        red > 0 && blue > 0,
        "a pattern *fill* must still tile both inks: {red} red, {blue} blue"
    );
}

#[test]
fn test_plain_stroke_still_paints_its_own_colour() {
    let (red, blue, _) = ink(PLAIN_STROKE);
    assert!(blue > 0, "a plain `0 0 1 RG` stroke paints blue; got {blue} blue pixels");
    assert_eq!(red, 0, "a plain blue stroke must paint no red, got {red} red pixels");
}

// ---------------------------------------------------------------------------
// The defect.
// ---------------------------------------------------------------------------

#[test]
fn test_pattern_stroke_paints_its_pattern() {
    let (red, blue, black) = ink(STROKE);
    assert!(
        red > 0 && blue > 0,
        "a stroke under a two-ink tiling pattern must show both inks; got \
         {red} red and {blue} blue (and {black} black, which is the stale \
         initial stroke colour a discarded pattern name falls back to)"
    );
}

#[test]
fn test_pattern_stroke_does_not_fall_back_to_the_stale_colour() {
    // `SCN` selecting a pattern carries no numeric operands, so the fallback
    // paints whatever the stroke colour happened to be — initial black here.
    // This is the assertion that separates taking the pattern from painting
    // *some* colour.
    let (_, _, black) = ink(STROKE);
    assert_eq!(black, 0, "{black} pixels took the stale initial black instead of the pattern");
}

#[test]
fn test_pattern_stroke_paints_only_the_outline() {
    // The stroke must not become a fill: the rectangle's interior stays white.
    // Without this a "fix" that routes the stroke through the fill path would
    // pass every assertion above.
    let stroked = ink(STROKE);
    let filled = ink(FILL);
    assert!(
        stroked.0 + stroked.1 < filled.0 + filled.1,
        "a 12 pt stroke covers less than the filled rectangle, but painted \
         {} pixels against the fill's {}",
        stroked.0 + stroked.1,
        filled.0 + filled.1
    );
}
