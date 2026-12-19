//! A radial shading under a non-uniform `/Matrix` paints an ellipse.
//!
//! ISO 32000-1:2008 §8.7.4.5.4 defines a type 3 shading by two circles in the
//! shading's own space, and Table 77 (`docs/spec/pdf.md`:12929) puts a type 2
//! pattern's coordinates in *pattern* space. The pattern `/Matrix` then maps
//! that space to the page — so a non-uniform matrix turns the circles into
//! ellipses. Nothing in the shading dictionary describes an ellipse; the
//! matrix is the only place that shape can come from.
//!
//! The renderer mapped the two centres through the matrix and reduced each
//! radius to a **scalar** Euclidean distance:
//!
//! ```text
//! let radius0 = ((edge0.x - center0.x).powi(2) + (edge0.y - center0.y).powi(2)).sqrt();
//! ```
//!
//! A scalar radius can only describe a circle. Under `[440 0 0 -200 20 220]`
//! — pdf.js's `issue7847_radial.pdf`, whose semi-axes are 220 and 100 —
//! the gradient came out circular, so points near the top and bottom edges sat
//! at about `t = 0.45` where the ellipse puts them at `t = 1.0`. That file's
//! ramp is yellow → dark green → white, so the mistake shows up as too little
//! blue and too much green: ours `122.5, 189.0, 43.0` against MuPDF's
//! `138.4, 196.8, 102.1` in the middle bands.
//!
//! The assertion here is the defining property of the ellipse rather than any
//! particular colour: half way out along x is the same `t` as half way out
//! along y, so the two must paint the same colour. For a circle they cannot.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A `w` x `h` page filled with a radial shading pattern whose `/Matrix` maps
/// the unit square onto the whole page.
///
/// The shading is two concentric circles at the unit square's centre, `r = 0`
/// to `r = 0.5`, ramping red → blue with both ends extended.
fn radial_page(w: u32, h: u32) -> Vec<u8> {
    let content = format!("/Pattern cs /Sh1 scn 0 0 {w} {h} re f\n").into_bytes();
    let matrix = format!("[{w} 0 0 {h} 0 0]");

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
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Contents 4 0 R \
             /Resources << /Pattern << /Sh1 5 0 R >> >> >>"
        ),
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"endstream\nendobj\n");
    obj(
        &mut pdf,
        &mut off,
        5,
        &format!(
            "<< /Type /Pattern /PatternType 2 /Matrix {matrix} \
             /Shading << /ShadingType 3 /ColorSpace /DeviceRGB \
             /Coords [0.5 0.5 0 0.5 0.5 0.5] /Extend [true true] \
             /Function << /FunctionType 2 /Domain [0 1] /N 1 \
             /C0 [1 0 0] /C1 [0 0 1] >> >> >>"
        ),
    );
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

fn render(w: u32, h: u32) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(radial_page(w, h)).expect("synthetic PDF parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgb8()
}

/// The colour half way out along each semi-axis: `(on x, on y)`.
///
/// Both points sit at `t = 0.5` of their own axis, so on an ellipse they are
/// the same colour whatever the aspect ratio.
fn half_way_out(w: u32, h: u32) -> ([u8; 3], [u8; 3]) {
    let px = render(w, h);
    // Derived from the RENDERED size, not the page's point size:
    // `RenderOptions::default()` is 150 dpi, so a 400x200 pt page is 833x417
    // pixels and point coordinates would sample somewhere else entirely.
    let (cx, cy) = (px.width() as f32 / 2.0, px.height() as f32 / 2.0);
    let on_x = px.get_pixel((cx + cx / 2.0) as u32, cy as u32);
    let on_y = px.get_pixel(cx as u32, (cy + cy / 2.0) as u32);
    ([on_x[0], on_x[1], on_x[2]], [on_y[0], on_y[1], on_y[2]])
}

fn max_delta(a: [u8; 3], b: [u8; 3]) -> i32 {
    (0..3)
        .map(|i| (a[i] as i32 - b[i] as i32).abs())
        .max()
        .expect("3")
}

// ---------------------------------------------------------------------------
// The counter-case first: a square page, where circle and ellipse coincide.
// This is the shape every existing radial test uses, and it must not move.
// ---------------------------------------------------------------------------

#[test]
fn test_isotropic_matrix_is_unchanged() {
    let (on_x, on_y) = half_way_out(300, 300);
    assert!(
        max_delta(on_x, on_y) <= 3,
        "on a square page the two half-way points are the same distance out, so \
         they must match under any implementation: {on_x:?} vs {on_y:?}"
    );
}

#[test]
fn test_fixture_paints_a_gradient_at_all() {
    // Premise: the ramp must actually vary, or the equality assertions below
    // could pass on a flat fill.
    let px = render(400, 200);
    let centre = px.get_pixel(px.width() / 2, px.height() / 2);
    let corner = px.get_pixel(4, 4);
    assert!(
        (centre[0] as i32 - corner[0] as i32).abs() > 60,
        "the fixture should ramp red at the centre to blue at the rim; centre \
         {centre:?}, corner {corner:?}"
    );
}

// ---------------------------------------------------------------------------
// The defect.
// ---------------------------------------------------------------------------

#[test]
fn test_two_to_one_matrix_paints_an_ellipse() {
    let (on_x, on_y) = half_way_out(400, 200);
    assert!(
        max_delta(on_x, on_y) <= 6,
        "half way out along x and half way out along y are both t = 0.5 of the \
         shading's own circle, so a correctly transformed gradient paints them \
         the same; a scalar device radius makes the gradient circular and they \
         diverge. got x {on_x:?}, y {on_y:?}"
    );
}

#[test]
fn test_one_to_four_matrix_paints_an_ellipse() {
    // The opposite aspect, so a fix that happens to suit wide pages but not
    // tall ones cannot pass both. Both aspects go red when the fix is reverted
    // — x [127,0,128] against y [191,0,64] here and y [0,0,255] at 1:4 — which
    // they did not before the sample points were derived from the rendered
    // raster rather than the page's point size.
    let (on_x, on_y) = half_way_out(160, 640);
    assert!(
        max_delta(on_x, on_y) <= 6,
        "the same equality must hold when the matrix is taller than it is wide; \
         got x {on_x:?}, y {on_y:?}"
    );
}
