//! Square, Circle, Ink, Underline, StrikeOut and Squiggly annotations that
//! carry no `/AP` are drawn from their own entries.
//!
//! ISO 32000-1:2008 §12.5.5 makes the appearance stream optional, and the
//! annotation types' own tables say what the annotation is without one:
//! Table 177 gives a Square or Circle its interior colour `/IC`, Table 164 its
//! border colour `/C`, `/CA` opacity and `/Border` width (default 1), Table
//! 166 a `/BS` width and dash; Table 182 an Ink annotation its `/InkList`
//! polylines; Table 179 a text-markup annotation its `/QuadPoints`. A page
//! with one `/Square` — `/C [1 0 0] /IC [1 1 0]`, no `/AP` — painted nothing
//! where pdfium and poppler both paint a yellow box with a red border.
//!
//! The fixtures are built in code: a 200 × 200 page with one annotation and
//! no content, so every dark or coloured pixel is the annotation's.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A one-page PDF whose only mark is `annot`, an annotation dictionary body
/// without its `/Type /Annot`.
fn page_with(annot: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_string(),
        format!("<< /Type /Annot {annot} >>"),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// Render at 72 dpi, so one pixel is one PDF unit.
fn render(annot: &str) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(page_with(annot)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8()
}

/// The pixel at PDF-space (x, y) on a 200-high page.
fn at(img: &image::RgbImage, x: f32, y: f32) -> [u8; 3] {
    let p = img.get_pixel(x as u32, (200.0 - y) as u32);
    [p[0], p[1], p[2]]
}

fn is_white(p: [u8; 3]) -> bool {
    p.iter().all(|&c| c > 245)
}

fn is_yellow(p: [u8; 3]) -> bool {
    p[0] > 230 && p[1] > 230 && p[2] < 40
}

fn is_red(p: [u8; 3]) -> bool {
    p[0] > 230 && p[1] < 40 && p[2] < 40
}

const SQUARE: &str =
    "/Subtype /Square /Rect [50 50 150 150] /C [1 0 0] /IC [1 1 0] /Border [0 0 4]";

#[test]
fn test_square_paints_its_interior_colour_inside_its_border_colour() {
    let img = render(SQUARE);
    assert!(
        is_yellow(at(&img, 100.0, 100.0)),
        "interior is /IC yellow: {:?}",
        at(&img, 100.0, 100.0)
    );
    // Table 164: the border is drawn inside /Rect, 4 wide, so 2 in from the
    // edge is the middle of the stroke.
    assert!(is_red(at(&img, 52.0, 100.0)), "border is /C red: {:?}", at(&img, 52.0, 100.0));
    assert!(is_red(at(&img, 100.0, 148.0)), "border is /C red: {:?}", at(&img, 100.0, 148.0));
    assert!(
        is_white(at(&img, 40.0, 100.0)),
        "outside /Rect is untouched: {:?}",
        at(&img, 40.0, 100.0)
    );
}

#[test]
fn test_square_with_no_border_width_is_filled_but_not_stroked() {
    // pdfium's `annotation_square_fill_negative_border` shape: /Border [0 0 -1].
    let img =
        render("/Subtype /Square /Rect [50 50 150 150] /C [1 0 0] /IC [1 1 0] /Border [0 0 -1]");
    assert!(is_yellow(at(&img, 100.0, 100.0)));
    assert!(
        is_yellow(at(&img, 51.0, 100.0)),
        "the fill reaches the edge: {:?}",
        at(&img, 51.0, 100.0)
    );
}

#[test]
fn test_square_opacity_is_applied_to_fill_and_stroke() {
    let img = render(&format!("{SQUARE} /CA 0.5"));
    let interior = at(&img, 100.0, 100.0);
    // Half yellow over white: blue ends near 128, red and green stay high.
    assert!(
        interior[0] > 230 && interior[1] > 230 && (100..160).contains(&interior[2]),
        "interior is half-transparent yellow: {interior:?}"
    );
    // The appearance paints with `b`, one fill-and-stroke: §11.7.4.4 makes
    // it a single transparent object whose stroke knocks out its own fill,
    // so the border is half red over white, (255, 128, 128), not over the
    // half-yellow fill (pdfium's `transparent1` reference agrees).
    let border = at(&img, 52.0, 100.0);
    assert!(
        border[0] > 230 && (100..160).contains(&border[1]) && (100..160).contains(&border[2]),
        "border is half-transparent red over white: {border:?}"
    );
}

#[test]
fn test_hidden_square_is_not_drawn() {
    // Table 165: flag bit 2 (value 2) is Hidden.
    let img = render(&format!("{SQUARE} /F 2"));
    assert!(is_white(at(&img, 100.0, 100.0)));
}

#[test]
fn test_circle_fills_the_inscribed_ellipse_and_leaves_the_corners() {
    let img =
        render("/Subtype /Circle /Rect [50 50 150 150] /C [1 0 0] /IC [1 1 0] /Border [0 0 4]");
    assert!(
        is_yellow(at(&img, 100.0, 100.0)),
        "centre is /IC yellow: {:?}",
        at(&img, 100.0, 100.0)
    );
    assert!(
        is_red(at(&img, 52.0, 100.0)),
        "the ellipse's left edge is /C red: {:?}",
        at(&img, 52.0, 100.0)
    );
    assert!(
        is_white(at(&img, 55.0, 145.0)),
        "the corner of /Rect is outside the ellipse: {:?}",
        at(&img, 55.0, 145.0)
    );
}

#[test]
fn test_ink_strokes_its_polyline_in_its_border_width() {
    let img = render(
        "/Subtype /Ink /Rect [20 20 180 180] /C [0 0 1] /Border [0 0 6] \
         /InkList [[30 100 170 100] [100 30 100 170]]",
    );
    let on_stroke = at(&img, 60.0, 100.0);
    assert!(
        on_stroke[2] > 200 && on_stroke[0] < 60,
        "the horizontal stroke is /C blue: {on_stroke:?}"
    );
    let on_vertical = at(&img, 100.0, 60.0);
    assert!(
        on_vertical[2] > 200 && on_vertical[0] < 60,
        "the vertical stroke is /C blue: {on_vertical:?}"
    );
    assert!(
        is_white(at(&img, 60.0, 110.0)),
        "6 wide, so 10 off the line is clear: {:?}",
        at(&img, 60.0, 110.0)
    );
}

// Table 179 order: upper-left, upper-right, lower-left, lower-right.
const QUAD: &str = "/QuadPoints [40 120 160 120 40 100 160 100] /Rect [40 100 160 120] /C [0 0 0]";

#[test]
fn test_underline_runs_along_the_bottom_of_the_quad() {
    let img = render(&format!("/Subtype /Underline {QUAD}"));
    let bottom = (100..=103).any(|y| !is_white(at(&img, 100.0, y as f32)));
    assert!(bottom, "a line within the bottom few units of the quad");
    assert!(
        is_white(at(&img, 100.0, 110.0)),
        "nothing through the middle: {:?}",
        at(&img, 100.0, 110.0)
    );
    assert!(
        is_white(at(&img, 100.0, 118.0)),
        "nothing along the top: {:?}",
        at(&img, 100.0, 118.0)
    );
}

#[test]
fn test_strikeout_runs_through_the_middle_of_the_quad() {
    let img = render(&format!("/Subtype /StrikeOut {QUAD}"));
    let middle = (109..=111).any(|y| !is_white(at(&img, 100.0, y as f32)));
    assert!(middle, "a line through the middle of the quad");
    assert!(
        is_white(at(&img, 100.0, 102.0)),
        "nothing along the bottom: {:?}",
        at(&img, 100.0, 102.0)
    );
}

#[test]
fn test_squiggly_zigzags_along_the_bottom_of_the_quad() {
    let img = render(&format!("/Subtype /Squiggly {QUAD}"));
    let dark_rows: Vec<u32> = (100..120)
        .filter(|&y| (45..155).any(|x| !is_white(at(&img, x as f32, y as f32 + 0.5))))
        .collect();
    assert!(!dark_rows.is_empty(), "the zigzag leaves ink");
    assert!(
        dark_rows.iter().all(|&y| y < 106),
        "and stays within the bottom few units: {dark_rows:?}"
    );
    assert!(dark_rows.len() >= 2, "a zigzag spans more than one row: {dark_rows:?}");
}
