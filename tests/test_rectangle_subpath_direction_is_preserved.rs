//! `re` with a negative width or height reverses the subpath's DIRECTION, and
//! the nonzero winding rule counts direction.
//!
//! ISO 32000-1:2008 §8.5.2.1, Table 59 defines `x y width height re` as the
//! subpath
//!
//! ```text
//! x y m  (x + width) y l  (x + width) (y + height) l  x (y + height) l  h
//! ```
//!
//! so the sign of each dimension decides the order those four corners are
//! visited. §8.5.3.3.2 (nonzero winding number rule) then counts, for a ray
//! from the point, "one for each time it crosses the path from left to right
//! and one for each time it crosses right to left"; a subpath traversed the
//! other way contributes the opposite sign and can cancel another.
//!
//! That cancellation is the hollow-frame idiom: an outer rectangle and an
//! inner one with one dimension's sign flipped, filled once with `f`, paint a
//! border and leave the middle untouched. Normalising both to positive extents
//! gives them the same direction, nothing cancels, and the frame fills solid —
//! which on a real page paints over whatever the frame was drawn around.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// Renders `content` on a 200x200 page at 72 dpi and returns the RGB at
/// `(x, y)` in device pixels.
fn pixel_at(content: &str, x: u32, y: u32) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(build_pdf(content.as_bytes())).expect("parse fixture");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode render")
        .to_rgb8();
    let p = px.get_pixel(x, y);
    (p[0], p[1], p[2])
}

/// An outer rectangle and an inner one whose HEIGHT sign is flipped, so the
/// two subpaths run in opposite directions, filled once with `f` (nonzero).
/// The middle must stay white and the border must be painted.
const HOLLOW_FRAME: &str = "0 0 0 rg\n\
                            180 190 -160 -160 re\n\
                            170 30 -140 140 re\n\
                            f\n";

#[test]
fn test_opposite_winding_rectangles_fill_as_a_frame() {
    // Centre of the inner rectangle: must be untouched paper.
    let (r, g, b) = pixel_at(HOLLOW_FRAME, 100, 100);
    assert!(
        r > 240 && g > 240 && b > 240,
        "the middle of a hollow frame must stay white, got ({r},{g},{b})"
    );
}

#[test]
fn test_opposite_winding_rectangles_still_paint_their_border() {
    // A point between the outer and inner edges — inside the 10 pt border.
    // Device y = 200 - user y, so user y 185 is device y 15.
    let (r, g, b) = pixel_at(HOLLOW_FRAME, 100, 15);
    assert!(
        r < 60 && g < 60 && b < 60,
        "the frame's own border must be painted black, got ({r},{g},{b})"
    );
}

#[test]
fn test_same_winding_rectangles_do_not_cancel() {
    // Guards the fix from over-correcting. Both rectangles have POSITIVE
    // extents, so both run the same way and the nonzero rule gives the
    // overlap a winding number of 2 — it stays filled. If this ever goes
    // white, direction handling has started cancelling paths that agree.
    let same = "0 0 0 rg\n\
                20 30 160 160 re\n\
                30 40 140 140 re\n\
                f\n";
    let (r, g, b) = pixel_at(same, 100, 100);
    assert!(
        r < 60 && g < 60 && b < 60,
        "two same-direction rectangles must not cancel under nonzero, got ({r},{g},{b})"
    );
}

#[test]
fn test_even_odd_fill_cancels_regardless_of_direction() {
    // §8.5.3.3.3: the even-odd rule counts crossings without regard to
    // direction, so the same two same-direction rectangles DO cancel here.
    // Pins that this change did not disturb the even-odd path.
    let same_eo = "0 0 0 rg\n\
                   20 30 160 160 re\n\
                   30 40 140 140 re\n\
                   f*\n";
    let (r, g, b) = pixel_at(same_eo, 100, 100);
    assert!(
        r > 240 && g > 240 && b > 240,
        "even-odd must cancel two nested rectangles, got ({r},{g},{b})"
    );
}

#[test]
fn test_plain_rectangle_still_fills() {
    // The ordinary case, unchanged: one rectangle with positive extents.
    let one = "0 0 0 rg\n40 40 120 120 re\nf\n";
    let (r, g, b) = pixel_at(one, 100, 100);
    assert!(r < 60 && g < 60 && b < 60, "a single rectangle must fill, got ({r},{g},{b})");
}

#[test]
fn test_negative_extent_rectangle_covers_the_same_area() {
    // `re` with negative dimensions describes the SAME region, just walked
    // the other way, so on its own it fills identically (§8.5.2.1).
    let neg = "0 0 0 rg\n160 160 -120 -120 re\nf\n";
    let (r, g, b) = pixel_at(neg, 100, 100);
    assert!(
        r < 60 && g < 60 && b < 60,
        "a negative-extent rectangle covers the same area, got ({r},{g},{b})"
    );
}

fn build_pdf(content: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offs = Vec::new();
    let add = |pdf: &mut Vec<u8>, b: &[u8], offs: &mut Vec<usize>| {
        offs.push(pdf.len());
        pdf.extend_from_slice(b);
    };
    add(&mut pdf, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n", &mut offs);
    add(
        &mut pdf,
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        &mut offs,
    );
    add(
        &mut pdf,
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
          /Contents 4 0 R /Resources << >> >>\nendobj\n",
        &mut offs,
    );
    let mut stream = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream\nendobj\n");
    add(&mut pdf, &stream, &mut offs);

    let xref_pos = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offs.len() + 1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f\r\n");
    for &off in &offs {
        pdf.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            offs.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    pdf
}
