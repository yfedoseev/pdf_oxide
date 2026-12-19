//! A run reflected about its baseline reports the side of the baseline it
//! paints on.
//!
//! `TextSpan::page_bbox` maps a run's stored extents into the frame it displays
//! in, and it handles a mirror as well as a rotation: `mirrored` (negative
//! determinant of the composed text-rendering matrix) reflects the across-line
//! axis instead of rotating it, so a mirrored run's box lands on the clockwise
//! side of the baseline. An earlier report's second item is that the flag is **dead at
//! `rotation_degrees == 0`**, because `page_bbox` returns `bbox` unchanged
//! before it consults `mirrored` — "which is the exact case the flag was added
//! for".
//!
//! Measured on the three matrices below, all drawing the same run at the same
//! origin, rendered at 72 dpi and read back as an ink bounding box:
//!
//! | `Tm` | rot | mirrored | reported y | ink y |
//! |---|---|---|---|---|
//! | `18 0 0 18` | 0 | no | 200 … 218 | 200 … 211 |
//! | `18 0 0 -18` | 0 | **yes** | 200 … 218 | **188 … 199** |
//! | `-18 0 0 18` | 180 | yes | 200 … 218 | 200 … 211 |
//!
//! The y-flip is the only one that disagrees, and it disagrees by the full
//! height of the box: the glyphs paint entirely below the baseline and the
//! reported rectangle sits entirely above it. The x-flip in the third row is
//! the control that says the mirror handling itself is right — its reported
//! *x* range is `48 … 100` against ink `48 … 99`, correct, and it reaches that
//! code only because its rotation is 180 rather than 0.
//!
//! The reported box is the em box, so it is taller than the ink: `Hs` at 18 pt
//! ink 200 … 211 inside a box of 200 … 218. The assertions below therefore test
//! *containment and side*, not equality — an assertion of equality would be
//! testing the font's cap height.
//!
//! Note this is **not** a defect in `snap_run_rotation`, which an earlier report also
//! suspects. `atan2(0, 1)` really is 0 for `[1 0 0 -1]`: the run is reflected,
//! not rotated, and the angle it reports is its raw angle exactly as that
//! function documents. The mirror travels in its own field, and the defect is
//! that `page_bbox` returned before reading it.

use pdf_oxide::geometry::Rect;
use pdf_oxide::PdfDocument;

fn build(tm: &str) -> Vec<u8> {
    let content = format!("BT /F1 1 Tf {tm} Tm (HHHH) Tj ET\n").into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// `(rotation_degrees, mirrored, reported rect)` for the page's single run.
fn run(tm: &str) -> (f32, bool, Rect) {
    let doc = PdfDocument::from_bytes(build(tm)).expect("fixture parses");
    let spans = doc.extract_spans(0).expect("spans");
    assert_eq!(spans.len(), 1, "one run per fixture; got {spans:?}");
    let s = &spans[0];
    (s.rotation_degrees, s.mirrored, s.page_bbox())
}

/// The baseline every fixture draws on.
const ORIGIN_Y: f32 = 200.0;

const UPRIGHT: &str = "18 0 0 18 100 200";
const Y_FLIP: &str = "18 0 0 -18 100 200";
const X_FLIP: &str = "-18 0 0 18 100 200";

#[test]
fn test_y_flip_is_detected_as_a_mirror_at_zero_rotation() {
    // The premise. If `mirrored` were false here the case below would be about
    // detection, not about `page_bbox` ignoring a flag it already has.
    let (rot, mirrored, _) = run(Y_FLIP);
    assert!(mirrored, "det([18 0 0 -18]) < 0, so the run is mirrored");
    assert_eq!(
        rot, 0.0,
        "and its angle is atan2(0, 18) = 0 — reflected, not rotated. That \
         combination is what made the flag unreachable."
    );
}

#[test]
fn test_run_reflected_about_its_baseline_reports_below_it() {
    let (_, _, rect) = run(Y_FLIP);
    assert!(
        rect.y < ORIGIN_Y,
        "`Tm [18 0 0 -18]` draws its glyphs below y={ORIGIN_Y}; the reported \
         rect starts at y={} and so describes the empty half of the page. \
         `page_bbox` returned before reading `mirrored`.",
        rect.y
    );
    assert!(
        (rect.y + rect.height - ORIGIN_Y).abs() < 0.01,
        "the box should end at the baseline, not straddle it: got {rect:?}"
    );
}

#[test]
fn test_upright_run_still_reports_above_its_baseline() {
    // The counter-case. Reflecting must be conditional on the flag, not on
    // having reached the code.
    let (rot, mirrored, rect) = run(UPRIGHT);
    assert_eq!(rot, 0.0);
    assert!(!mirrored);
    assert!(
        (rect.y - ORIGIN_Y).abs() < 0.01,
        "an unmirrored run sits on its baseline: got {rect:?}"
    );
}

#[test]
fn test_x_flip_is_unaffected() {
    // The second control, and the one that says the mirror handling itself was
    // never wrong: this run reaches it today because its rotation is 180.
    let (rot, mirrored, rect) = run(X_FLIP);
    assert_eq!(rot, 180.0);
    assert!(mirrored);
    assert!(
        (rect.x + rect.width - 100.0).abs() < 0.01,
        "an x-flipped run advances backwards from x=100: got {rect:?}"
    );
    assert!((rect.y - ORIGIN_Y).abs() < 0.01, "and it is not displaced in y: got {rect:?}");
}

#[cfg(feature = "rendering")]
mod against_the_ink {
    use super::*;
    use pdf_oxide::rendering::{render_page, RenderOptions};

    /// The painted extent of the page, in PDF user space (y up), at 72 dpi.
    fn ink(tm: &str) -> (f32, f32) {
        let doc = PdfDocument::from_bytes(build(tm)).expect("fixture parses");
        let mut opts = RenderOptions::default();
        opts.dpi = 72;
        let img = render_page(&doc, 0, &opts).expect("render");
        let px = image::load_from_memory(&img.data)
            .expect("decode")
            .to_luma8();
        let (w, h) = (px.width(), px.height());
        let (mut top, mut bottom) = (h, 0u32);
        for y in 0..h {
            for x in 0..w {
                if px.get_pixel(x, y).0[0] < 200 {
                    top = top.min(y);
                    bottom = bottom.max(y);
                }
            }
        }
        assert!(bottom >= top, "the fixture painted nothing");
        // Device y is top-down; PDF user space is bottom-up.
        ((h - bottom - 1) as f32, (h - top - 1) as f32)
    }

    /// The reported rect must contain the ink. It is the em box, so it is
    /// taller — this is containment, not equality.
    fn assert_brackets(tm: &str) {
        let (_, _, rect) = run(tm);
        let (lo, hi) = ink(tm);
        assert!(
            rect.y <= lo + 0.5 && rect.y + rect.height >= hi - 0.5,
            "reported y {:.1}..{:.1} must contain the ink at {lo:.1}..{hi:.1} \
             for `Tm [{tm}]`",
            rect.y,
            rect.y + rect.height
        );
    }

    #[test]
    fn test_reported_rect_brackets_the_ink_for_every_flip() {
        assert_brackets(UPRIGHT);
        assert_brackets(X_FLIP);
        assert_brackets(Y_FLIP);
    }
}
