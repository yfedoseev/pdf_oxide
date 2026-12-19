//! A Lab colour (ISO 32000-1 8.6.5.4) painted by the page renderer: values outside
//! L* 0..100 or outside the declared `/Range` are adjusted to the nearest valid
//! value without error (8.6.5.1); a `/Range` that is reversed or not usable
//! takes its default; a `/WhitePoint` that is not `[Xw 1 Zw]` with positive Xw
//! and Zw takes the default white. None of it panics, for a fill or a stroke.
//!
//! Red before the range fix (a clamp to a reversed range panicked): the reversed
//! range tests. The other clamp tests are guards on the code before that fix.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const WHITE_POINT: &str = "/WhitePoint [0.9505 1.0 1.089]";

fn space(white_point: &str, range: &str) -> String {
    format!("[/Lab << {white_point} {range} >>]")
}

/// A 100 x 100 page: the colour `components` set with `sc` in space `/CS0`, a
/// filled square on the left and a thick stroke across the right.
fn page(space: &str, components: &str) -> Vec<u8> {
    let content = format!(
        "/CS0 cs /CS0 CS {components} sc {components} SC 0 0 50 100 re f 30 w 60 50 m 100 50 l S"
    );
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << /ColorSpace << /CS0 {space} >> >> >>"
            )
            .into_bytes(),
        ),
        (
            4,
            0,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        ),
    ];
    build_pdf_from_objects(&objects)
}

/// The fill pixel and the stroke pixel.
fn paint(space: &str, components: &str) -> ([u8; 3], [u8; 3]) {
    let doc = PdfDocument::from_bytes(page(space, components)).expect("fixture parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("renders");
    let at = |x: u32, y: u32| {
        let i = ((y * img.width + x) * 4) as usize;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    };
    (at(20, 50), at(80, 50))
}

fn near(a: [u8; 3], b: [u8; 3]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= 2)
}

fn same(left: &str, right: &str, space_for: impl Fn() -> String) {
    let space = space_for();
    let (lf, ls) = paint(&space, left);
    let (rf, rs) = paint(&space, right);
    assert!(near(lf, rf), "fill: {left:?} gives {lf:?}, {right:?} gives {rf:?}");
    assert!(near(ls, rs), "stroke: {left:?} gives {ls:?}, {right:?} gives {rs:?}");
}

#[test]
fn test_lightness_outside_zero_to_one_hundred_takes_the_nearest_end() {
    let s = || space(WHITE_POINT, "/Range [-100 100 -100 100]");
    same("150 0 0", "100 0 0", s);
    same("-20 0 0", "0 0 0", s);
    same("1000000000 0 0", "100 0 0", s);
    // The ends themselves are white and black (a guard against a clamp that
    // swaps them).
    let (white, _) = paint(&s(), "100 0 0");
    let (black, _) = paint(&s(), "0 0 0");
    assert!(white.iter().all(|c| *c >= 250), "L* 100 is white: {white:?}");
    assert!(black.iter().all(|c| *c <= 5), "L* 0 is black: {black:?}");
}

#[test]
fn test_a_and_b_outside_the_declared_range_take_its_nearest_end() {
    let s = || space(WHITE_POINT, "/Range [-50 40 -30 60]");
    same("60 127 0", "60 40 0", s);
    same("60 -127 0", "60 -50 0", s);
    same("60 0 127", "60 0 60", s);
    same("60 0 -127", "60 0 -30", s);
    // The clamp is not a no-op: the two ends differ.
    let (a, _) = paint(&s(), "60 40 0");
    let (b, _) = paint(&s(), "60 -50 0");
    assert!(!near(a, b));
}

#[test]
fn test_a_and_b_with_no_range_clamp_to_the_default_range() {
    let s = || space(WHITE_POINT, "");
    same("60 400 0", "60 100 0", s);
    same("60 0 -400", "60 0 -100", s);
}

/// Red before: the clamp to a reversed range panicked.
#[test]
fn test_a_reversed_range_is_the_default_range_and_does_not_panic() {
    let reversed = || space(WHITE_POINT, "/Range [50 -50 40 -40]");
    let default = || space(WHITE_POINT, "");
    for components in ["60 127 0", "60 0 127", "60 -127 -127", "60 10 10"] {
        let a = paint(&reversed(), components);
        let b = paint(&default(), components);
        assert!(near(a.0, b.0) && near(a.1, b.1), "{components}: {a:?} against {b:?}");
    }
}

/// Red before: the clamp to a reversed pair panicked, here with one pair usable.
#[test]
fn test_one_reversed_pair_does_not_spoil_the_other() {
    let half = || space(WHITE_POINT, "/Range [-40 40 70 -70]");
    // a* keeps [-40 40]; b* is the default [-100 100].
    same("60 90 0", "60 40 0", half);
    same("60 0 150", "60 0 100", half);
}

#[test]
fn test_a_range_with_equal_ends_pins_the_component() {
    let s = || space(WHITE_POINT, "/Range [0 0 0 0]");
    same("60 90 -90", "60 0 0", s);
}

/// A range of absurd size or with too few entries is never a panic.
#[test]
fn test_unusable_ranges_render_without_a_panic() {
    for range in [
        "/Range [-1000000000000000000000000000000 1000000000000000000000000000000 -1000000000000000000000000000000 1000000000000000000000000000000]",
        "/Range [1000000000000000000000000000000 -1000000000000000000000000000000 1000000000000000000000000000000 -1000000000000000000000000000000]",
        "/Range [-100 100]",
        "/Range [(a) (b) (c) (d)]",
        "/Range []",
        "/Range 5",
        "/Range [-100 100 -100 100 7 8]",
    ] {
        for components in ["50 20 -30", "150 500 -500", "-1 -1000000000000000000000000000000 1000000000000000000000000000000", "50 20", "50"] {
            // Whatever colour it is, the page renders.
            let _ = paint(&space(WHITE_POINT, range), components);
        }
    }
}

/// Malformed white points take the D65 default, which is also what an absent one
/// takes, so each renders as the absent case does.
#[test]
fn test_a_malformed_white_point_takes_the_default_white() {
    let reference = paint("[/Lab << /Range [-100 100 -100 100] >>]", "55 30 -40");
    for white in [
        "/WhitePoint [0.9505 2.0 1.089]",
        "/WhitePoint [0.9505 0.5 1.089]",
        "/WhitePoint [0 1 1.089]",
        "/WhitePoint [-0.9505 1 1.089]",
        "/WhitePoint [0.9505 1 0]",
        "/WhitePoint [0.9505 1 -1.089]",
        "/WhitePoint [0.9505 1]",
        "/WhitePoint [0.9505 1 1.089 1]",
        "/WhitePoint [(x) (y) (z)]",
        "/WhitePoint 1",
        "/WhitePoint []",
    ] {
        let got = paint(&space(white, "/Range [-100 100 -100 100]"), "55 30 -40");
        assert!(
            near(got.0, reference.0) && near(got.1, reference.1),
            "{white}: {got:?} against the default {reference:?}"
        );
    }
}

/// A usable white point other than D65 is honoured (the colour moves), so the
/// fallback above is not simply ignoring the entry.
#[test]
fn test_a_wellformed_white_point_other_than_the_default_is_used() {
    let d65 = paint(&space(WHITE_POINT, ""), "55 30 -40");
    let d50 = paint(&space("/WhitePoint [0.9642 1.0 0.8249]", ""), "55 30 -40");
    assert!(!near(d65.0, d50.0) || !near(d65.1, d50.1));
}

#[test]
fn test_a_missing_dictionary_or_short_components_do_not_panic() {
    for space in ["[/Lab]", "[/Lab 5]", "[/Lab << >>]"] {
        for components in ["50 20 -30", "50 20", "50"] {
            let _ = paint(space, components);
        }
    }
}
