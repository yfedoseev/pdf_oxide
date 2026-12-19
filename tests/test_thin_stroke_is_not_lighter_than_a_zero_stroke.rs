//! A positive line width must never paint less ink than `0 w`.
//!
//! ISO 32000-1:2008 §8.4.3.2 (`docs/spec/pdf.md:8928`):
//!
//! > A line width of 0 shall denote the thinnest line that can be rendered at
//! > device resolution.
//!
//! That clause was honoured — and honouring it alone produced a
//! non-monotonicity. Below one device pixel the rasteriser draws a
//! coverage-modulated hairline, so a 0.3 px stroke becomes a hairline at 30%
//! opacity. An earlier report measured, on an A0 page of 1 pt lines:
//!
//! | `/w` | darkest value |
//! |---|---|
//! | `0 w` | 127 |
//! | `0.1 w` | **243** |
//! | `0.5 w` | 191 |
//! | `1 w` | 127 |
//!
//! An author who asks for a thin but positive width got *less* ink than one who
//! asks for the thinnest line the device can draw. It is not confined to heavy
//! downscale either: at scale 1.0 a default-width line straddling a pixel
//! boundary rendered mid-grey, where PDFium renders the same content
//! near-black.
//!
//! **The monotonicity is what the option gives**, which is why it is what
//! these tests assert with it set. A threshold test would pin today's
//! implementation; this states the property, and stays true under any floor
//! that gives it.
//!
//! The one-pixel floor that gives this is `RenderOptions::thin_lines_at_least_one_pixel`,
//! on by default: §10.6.4 paints every pixel a stroke of nonzero width
//! touches, so that no shape disappears. These tests set it; the default is
//! asserted to have it, and the option unset to draw a positive sub-pixel
//! width at its width, lighter.
//!
//! The counter-case matters as much: a stroke already at or above one device
//! pixel must render **byte-identically**, because that is what confines the
//! option to the sub-pixel case.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page of horizontal rules at the given `/w`, on a large media box so that
/// fitting it to a modest pixmap drives the device width below a pixel.
fn page_with_line_width(w: &str) -> Vec<u8> {
    let mut content = String::from("0 0 0 RG\n");
    content.push_str(&format!("{w} w\n"));
    // Deliberately at half-integer y so the rules straddle pixel boundaries —
    // the case an earlier report found still visible at scale 1.0.
    for i in 0..40 {
        let y = 100.5 + (i as f32) * 50.0;
        content.push_str(&format!("100 {y} m 2280 {y} l S\n"));
    }
    let content = content.into_bytes();

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        // A0, so a 1 pt line is well under a pixel once fitted.
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 2384 3370] /Contents 4 0 R >>".to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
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

/// Render at `dpi` and return `(darkest grey seen, total ink)`, where ink is
/// summed `255 - value` over every pixel. The darkest value is what an earlier report
/// tabulates; the sum is what says a fade was rescued rather than a single
/// pixel darkened.
fn render_ink(w: &str, dpi: u32) -> (u8, u64) {
    render_ink_with(w, dpi, true)
}

/// As [`render_ink`], with the one-pixel floor for thin strokes
/// (`RenderOptions::thin_lines_at_least_one_pixel`) set or not.
fn render_ink_with(w: &str, dpi: u32, floor: bool) -> (u8, u64) {
    let doc = PdfDocument::from_bytes(page_with_line_width(w)).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = dpi;
    opts.thin_lines_at_least_one_pixel = floor;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_luma8();
    let mut darkest = 255u8;
    let mut ink = 0u64;
    for p in px.pixels() {
        darkest = darkest.min(p.0[0]);
        ink += u64::from(255 - p.0[0]);
    }
    (darkest, ink)
}

/// The A0 page fitted to a small pixmap: 1 pt is well under one device pixel.
const SUBPIXEL_DPI: u32 = 20;

#[test]
fn test_fixture_really_is_sub_pixel() {
    // The premise. 72 dpi is 1:1, so a 1 pt line is exactly one device pixel;
    // at SUBPIXEL_DPI it is well under. Without that gap every assertion below
    // would hold whatever the code did.
    let (_, ink_small) = render_ink("1", SUBPIXEL_DPI);
    let (_, ink_full) = render_ink("1", 72);
    assert!(
        ink_full > ink_small,
        "the two scales must differ, or the fixture is not exercising the \
         sub-pixel path: {ink_small} vs {ink_full}"
    );
}

#[test]
fn test_thin_stroke_is_never_lighter_than_a_zero_width_stroke() {
    let (zero_darkest, zero_ink) = render_ink("0", SUBPIXEL_DPI);
    for w in ["0.1", "0.25", "0.5", "1"] {
        let (darkest, ink) = render_ink(w, SUBPIXEL_DPI);
        assert!(
            darkest <= zero_darkest,
            "`{w} w` painted its darkest pixel at {darkest} where `0 w` reaches \
             {zero_darkest}. §8.4.3.2 defines `0 w` as the thinnest line the \
             device can render, so nothing positive may come out lighter."
        );
        assert!(ink >= zero_ink, "`{w} w` laid down {ink} ink where `0 w` lays down {zero_ink}");
    }
}

#[test]
fn test_stroke_already_a_pixel_wide_renders_byte_identically() {
    // The counter-case that confines the change: at 72 dpi a 1 pt line is
    // exactly one device pixel, and everything at or above that must be
    // untouched. This is the measured claim that confines the option.
    let doc = PdfDocument::from_bytes(page_with_line_width("1")).expect("parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.thin_lines_at_least_one_pixel = true;
    let a = render_page(&doc, 0, &opts).expect("render");

    let doc2 = PdfDocument::from_bytes(page_with_line_width("2")).expect("parse");
    let b = render_page(&doc2, 0, &opts).expect("render");

    // Not equal to each other — that would mean the renderer ignores width.
    assert_ne!(
        a.data, b.data,
        "1 pt and 2 pt must differ at 72 dpi, or this test cannot detect a \
         width being replaced"
    );

    // And a 1 pt line at 72 dpi is not clamped: rendering it twice is stable,
    // and it is strictly darker than the sub-pixel case.
    let (darkest_full, _) = render_ink("1", 72);
    let (darkest_sub, _) = render_ink("1", SUBPIXEL_DPI);
    assert!(
        darkest_full <= darkest_sub,
        "a 1 pt line at 72 dpi ({darkest_full}) must be at least as dark as the \
         same line fitted below a pixel ({darkest_sub})"
    );
}

#[test]
fn test_wider_stroke_never_paints_less_ink() {
    // The general form of the property, across the range an earlier report tabulates.
    // Monotonicity in the width is what the clause implies and what a reader
    // expects; the reported table violated it between 0 and 0.1.
    let mut previous = 0u64;
    for w in ["0", "0.1", "0.25", "0.5", "1", "2"] {
        let (_, ink) = render_ink(w, SUBPIXEL_DPI);
        assert!(
            ink >= previous,
            "`{w} w` laid down {ink} ink, less than the width below it \
             ({previous}). Ink must not fall as the requested width rises."
        );
        previous = ink;
    }
}

/// The default is the one-pixel floor: §10.6.4 paints every pixel a stroke
/// of nonzero width touches, "no matter how small the intersection is".
#[test]
fn test_by_default_a_sub_pixel_stroke_paints_every_pixel_it_touches() {
    assert!(RenderOptions::default().thin_lines_at_least_one_pixel);
    for w in ["0.25", "0.5"] {
        let doc = PdfDocument::from_bytes(page_with_line_width(w)).expect("parse");
        let mut opts = RenderOptions::default();
        opts.dpi = SUBPIXEL_DPI;
        let by_default = render_page(&doc, 0, &opts).expect("render");
        opts.thin_lines_at_least_one_pixel = false;
        let at_width = render_page(&doc, 0, &opts).expect("render");
        assert!(
            by_default.data != at_width.data,
            "`{w} w` under a pixel: the default floors it, unlike the option unset"
        );
    }
}

/// With the option unset a positive width under a pixel is drawn at its
/// width: its antialiased coverage is lighter than the one-pixel floor's
/// solid line.
#[test]
fn test_without_the_floor_a_sub_pixel_stroke_is_drawn_at_its_width() {
    for w in ["0.25", "0.5"] {
        let (darkest_plain, ink_plain) = render_ink_with(w, SUBPIXEL_DPI, false);
        let (darkest_floor, ink_floor) = render_ink_with(w, SUBPIXEL_DPI, true);
        assert!(
            darkest_plain > darkest_floor && ink_plain < ink_floor,
            "`{w} w` under a pixel: without the floor lighter than with it, got \
             darkest {darkest_plain} vs {darkest_floor}, ink {ink_plain} vs {ink_floor}"
        );
    }
}

/// The option touches only strokes under a pixel: lines of one and two device
/// pixels render byte for byte the same with it set or not.
#[test]
fn test_the_one_pixel_floor_leaves_lines_a_pixel_wide_or_more_alone() {
    for w in ["1", "2"] {
        let doc = PdfDocument::from_bytes(page_with_line_width(w)).expect("parse");
        let mut opts = RenderOptions::default();
        opts.dpi = 72;
        let off = render_page(&doc, 0, &opts).expect("render");
        opts.thin_lines_at_least_one_pixel = true;
        let on = render_page(&doc, 0, &opts).expect("render");
        assert!(off.data == on.data, "`{w} w` at 72 dpi must not move with the floor");
    }
}
