//! A clipping operator (`W` / `W*`) takes effect after the painting operator that
//! ends its path (ISO 32000-1 8.5.4), for every painting operator, on the page
//! renderer and on the separation renderer; text in a clipping render mode
//! (4-7) adds its glyph outlines to the clip at `ET` (9.3.6); nested clips keep
//! clipping past any fixed depth.
//!
//! Red before the clip-after-paint fix: only the stroke test ("its own path": the
//! outer half of a stroke was lost). Guards (they pass on the old code too): every
//! other test here, the fill, `n`, even-odd, later-content, text-mode and nesting
//! cases.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, render_separation, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    build_pdf_from_objects(&objects)
}

/// Colours in the two colour models: the stroke is red / cyan ink, the fill blue
/// / magenta ink, the later full-page fill green / yellow ink.
struct Ink {
    stroke: &'static str,
    fill: &'static str,
    later: &'static str,
}
const RGB: Ink = Ink {
    stroke: "1 0 0 RG",
    fill: "0 0 1 rg",
    later: "0 1 0 rg",
};
const CMYK: Ink = Ink {
    stroke: "1 0 0 0 K",
    fill: "0 1 0 0 k",
    later: "0 0 1 0 k",
};

/// Reads a point of the page in colour `which`: 0 stroke, 1 fill, 2 later,
/// 3 blank. `None` for a point that is neither (a different colour).
struct Probe {
    page: Option<pdf_oxide::rendering::RenderedImage>,
    plates: Vec<(&'static str, pdf_oxide::rendering::SeparationPlate)>,
}

enum Model {
    Page,
    Plates,
}

fn probe(model: &Model, content: &str) -> Probe {
    let doc = PdfDocument::from_bytes(page(content)).expect("fixture parses");
    match model {
        Model::Page => Probe {
            page: Some(render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page")),
            plates: vec![],
        },
        Model::Plates => Probe {
            page: None,
            plates: ["Cyan", "Magenta", "Yellow"]
                .iter()
                .map(|n| (*n, render_separation(&doc, 0, n, 72).expect("plate")))
                .collect(),
        },
    }
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum Seen {
    Stroke,
    Fill,
    Later,
    Blank,
    Other,
}

impl Probe {
    fn at(&self, x: u32, y_up: u32) -> Seen {
        if let Some(img) = &self.page {
            let y = img.height - 1 - y_up;
            let i = ((y * img.width + x) * 4) as usize;
            return match [img.data[i], img.data[i + 1], img.data[i + 2]] {
                [255, 0, 0] => Seen::Stroke,
                [0, 0, 255] => Seen::Fill,
                [0, 255, 0] => Seen::Later,
                [255, 255, 255] => Seen::Blank,
                _ => Seen::Other,
            };
        }
        let level = |name: &str| {
            let (_, p) = self.plates.iter().find(|(n, _)| *n == name).unwrap();
            p.data[((p.height - 1 - y_up) * p.width + x) as usize]
        };
        match (level("Cyan"), level("Magenta"), level("Yellow")) {
            (255, 0, 0) => Seen::Stroke,
            (0, 255, 0) => Seen::Fill,
            (0, 0, 255) => Seen::Later,
            (0, 0, 0) => Seen::Blank,
            _ => Seen::Other,
        }
    }
}

const PAINTING_OPERATORS: [&str; 9] = ["S", "s", "f", "F", "f*", "B", "B*", "b", "b*"];
const STROKES: [&str; 6] = ["S", "s", "B", "B*", "b", "b*"];
const FILLS: [&str; 7] = ["f", "F", "f*", "B", "B*", "b", "b*"];

/// The rectangle 30..70 under a 20 wide stroke: the band 20..40 on its left edge,
/// of which 20..30 lies outside the rectangle. The path ends with `op`.
fn carrying_clip(ink: &Ink, clip: &str, op: &str) -> String {
    format!(
        "{} {} 20 w 30 30 40 40 re {clip} {op} {} 0 0 100 100 re f",
        ink.stroke, ink.fill, ink.later
    )
}

fn each_model(check: impl Fn(&Model, &Ink)) {
    check(&Model::Page, &RGB);
    check(&Model::Plates, &CMYK);
}

#[test]
fn test_a_stroke_carrying_a_clip_is_not_clipped_by_its_own_path() {
    each_model(|model, ink| {
        for clip in ["W", "W*"] {
            for op in STROKES {
                let p = probe(model, &carrying_clip(ink, clip, op));
                // Outside the rectangle but inside the stroke band, the stroke
                // stays; the later fill is clipped to the rectangle and cannot
                // cover it.
                assert_eq!(p.at(25, 50), Seen::Stroke, "{clip} {op}: outer half of the stroke");
            }
        }
    });
}

#[test]
fn test_a_fill_carrying_a_clip_paints_its_whole_path() {
    each_model(|model, ink| {
        for clip in ["W", "W*"] {
            for op in FILLS {
                // The later fill is skipped here: read the first paint alone.
                let content =
                    format!("{} {} 20 w 30 30 40 40 re {clip} {op}", ink.stroke, ink.fill);
                let p = probe(model, &content);
                let centre = p.at(50, 50);
                // A stroking-and-filling operator strokes over its fill; the
                // centre is beyond the stroke band (30..40, so 40 is inside the
                // band edge) and shows the fill.
                assert_eq!(centre, Seen::Fill, "{clip} {op}: the fill is painted");
            }
        }
    });
}

#[test]
fn test_every_painting_operator_leaves_the_clip_for_later_content() {
    each_model(|model, ink| {
        for clip in ["W", "W*"] {
            for op in PAINTING_OPERATORS.iter().chain(["n"].iter()) {
                let p = probe(model, &carrying_clip(ink, clip, op));
                assert_eq!(p.at(50, 50), Seen::Later, "{clip} {op}: inside the clip");
                assert_eq!(p.at(5, 50), Seen::Blank, "{clip} {op}: outside the clip");
                assert_eq!(p.at(50, 95), Seen::Blank, "{clip} {op}: above the clip");
            }
        }
    });
}

#[test]
fn test_the_no_paint_operator_paints_nothing_itself() {
    each_model(|model, ink| {
        let p = probe(model, &format!("{} {} 20 w 30 30 40 40 re W n", ink.stroke, ink.fill));
        assert_eq!(p.at(25, 50), Seen::Blank);
        assert_eq!(p.at(50, 50), Seen::Blank);
    });
}

#[test]
fn test_an_even_odd_clip_keeps_its_hole_for_later_content_and_a_nonzero_one_does_not() {
    each_model(|model, ink| {
        // Two same-direction rectangles: W* leaves the inner one a hole, W does not.
        for (clip, op, hole) in [("W*", "n", true), ("W*", "f*", true), ("W", "n", false)] {
            let content = format!(
                "{} 30 30 40 40 re 45 45 10 10 re {clip} {op} {} 0 0 100 100 re f",
                ink.fill, ink.later
            );
            let p = probe(model, &content);
            assert_eq!(p.at(35, 50), Seen::Later, "{clip} {op}: the ring");
            let centre = p.at(50, 50);
            if hole {
                assert_ne!(centre, Seen::Later, "{clip} {op}: the hole is not painted later");
            } else {
                assert_eq!(centre, Seen::Later, "{clip} {op}: no hole");
            }
        }
    });
}

#[test]
fn test_a_clip_ends_with_its_graphics_state() {
    each_model(|model, ink| {
        let content = format!("q 30 30 40 40 re W n Q {} 0 0 100 100 re f", ink.later);
        let p = probe(model, &content);
        assert_eq!(p.at(5, 5), Seen::Later, "Q restores the unclipped page");
    });
}

// --------------------------------------------------------------- text clip modes

fn text_clip(ink: &Ink, mode: u8) -> String {
    format!("BT /F1 100 Tf {mode} Tr 50 20 Td (I) Tj ET {} 0 0 100 100 re f", ink.later)
}

#[test]
fn test_text_in_a_clipping_mode_confines_later_content_to_its_outline() {
    each_model(|model, ink| {
        for mode in 4..=7u8 {
            let p = probe(model, &text_clip(ink, mode));
            assert_eq!(p.at(5, 60), Seen::Blank, "mode {mode}: far left of the glyph is clipped");
            assert_eq!(p.at(95, 60), Seen::Blank, "mode {mode}: far right is clipped");
            assert_eq!(p.at(50, 5), Seen::Blank, "mode {mode}: under the baseline is clipped");
            // Somewhere along the stem the later fill shows through.
            let shows = (50..100).any(|x| (25..75).any(|y| p.at(x, y) == Seen::Later));
            assert!(shows, "mode {mode}: the glyph outline is the window");
        }
    });
}

#[test]
fn test_text_in_a_mode_without_clipping_leaves_later_content_whole() {
    each_model(|model, ink| {
        for mode in 0..=3u8 {
            let p = probe(model, &text_clip(ink, mode));
            assert_eq!(p.at(5, 60), Seen::Later, "mode {mode}: no clip");
            assert_eq!(p.at(95, 95), Seen::Later, "mode {mode}: no clip");
        }
    });
}

#[test]
fn test_a_text_clip_ends_with_its_graphics_state() {
    each_model(|model, ink| {
        let content =
            format!("q BT /F1 100 Tf 7 Tr 50 20 Td (I) Tj ET Q {} 0 0 100 100 re f", ink.later);
        let p = probe(model, &content);
        assert_eq!(p.at(5, 60), Seen::Later, "Q restores the unclipped page");
    });
}

// --------------------------------------------------------------- deep nesting

fn nested(ink: &Ink, depth: usize) -> String {
    let opens: String = (0..depth)
        .map(|i| format!("q 0 0 {0} {0} re W n ", 100 - i % 20))
        .collect();
    format!(
        "{opens}{} 0 0 100 100 re f {}{} 0 0 100 100 re f",
        ink.later,
        "Q ".repeat(depth),
        ink.fill
    )
}

#[test]
fn test_clips_nested_past_thirty_two_levels_still_clip_and_restore() {
    each_model(|model, ink| {
        for depth in [31, 33, 40, 100] {
            let p = probe(model, &nested(ink, depth));
            // After every Q the stack is back to the unclipped page, and the
            // closing fill covers all of it.
            assert_eq!(p.at(5, 5), Seen::Fill, "depth {depth}: restored");
            assert_eq!(p.at(95, 95), Seen::Fill, "depth {depth}: restored");
        }
    });
}

#[test]
fn test_content_inside_nested_clips_is_painted_where_every_level_allows_it() {
    each_model(|model, ink| {
        // Each level keeps 100 - i%20 points from the origin; no level cuts the
        // centre, and none lets the far corner through at the tightest level.
        for depth in [10, 33, 40] {
            let content = format!(
                "{} 0 0 100 100 re f",
                (0..depth)
                    .map(|_| "q 0 0 80 80 re W n ")
                    .collect::<String>()
                    + ink.later
            );
            let p = probe(model, &content);
            assert_eq!(p.at(40, 40), Seen::Later, "depth {depth}: inside every level");
            assert_eq!(p.at(90, 90), Seen::Blank, "depth {depth}: outside every level");
        }
    });
}
