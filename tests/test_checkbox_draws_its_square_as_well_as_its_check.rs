//! A checkbox widget paints its box, not just its checkmark.
//!
//! Reported square checkboxes missing across seven documents while MuPDF,
//! poppler and Ghostscript all draw them, and asked for one measurement to
//! decide the fix shape: does the `/AP` contain the border, or must a
//! conforming reader synthesise it from `/MK`?
//!
//! Dumped from `pdfbox/…/input/compression/acroform.pdf`, the checkbox's normal
//! appearance is:
//!
//! ```text
//! 1 g
//! 0 0 18 18 re
//! f                                    <- white background
//! 0.5 0.5 17 17 re
//! s                                    <- the border, close-and-stroke
//! q 1 1 16 16 re W n
//! 0 g BT /ZaDb 14.532 Tf 2.853 4.081 Td 13.9943 TL (4) Tj ET Q   <- the check
//! ```
//!
//! **The border is in the `/AP`.** So this was never a synthesis question — it
//! is reading (1) of the two the issue offers, and `/MK` (which carries `/BC`
//! and `/BG` on this very widget) is not needed to draw it. §12.5.6.19's
//! appearance characteristics are for *constructing* an appearance; a widget
//! that ships one is painted from it (§12.5.5).
//!
//! What was missing was the operator. Table 60 defines `s` as "the same effect
//! as the sequence `h S`", and the main operator table had no entry for it —
//! `parse_content_stream_paths_only` decomposed it, but the streaming parser
//! that annotation appearances go through dropped it silently. So the `f`
//! background painted, the `Tj` checkmark painted, and the one operator that
//! drew the square did nothing. That is why the issue's table reads "checkmark,
//! no box" rather than "nothing".
//!
//! `test_close_and_stroke_paints_widget_borders.rs` pins the operator. This pins the
//! shape it was reported through: the same three-part appearance, asserted as
//! four sides of a square rather than as a pixel count, so a fill that happened
//! to cover the same area could not satisfy it.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A one-page PDF with a single checkbox widget at (40, 40)–(58, 58), whose
/// `/AP` `/N` is the appearance measured from `acroform.pdf`.
fn checkbox_page(appearance: &str) -> Vec<u8> {
    let ap = appearance.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Annots [5 0 R] >>"
            .to_vec(),
        [
            b"<< /Length 0 >>\nstream\n".to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        // The widget. /MK carries the border and background colours, which a
        // reader would use only if it had to build the appearance itself.
        b"<< /Type /Annot /Subtype /Widget /FT /Btn /T (cb) /V /Off /AS /Off \
          /Rect [40 40 58 58] /MK << /BC [0.0] /BG [1.0] >> \
          /AP << /N << /Off 6 0 R >> >> >>"
            .to_vec(),
        [
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 18 18] /Length {} >>\nstream\n",
                ap.len()
            )
            .into_bytes(),
            ap,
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

/// The measured appearance, minus the checkmark — the box alone, so a passing
/// assertion cannot be satisfied by the glyph.
const BOX_ONLY: &str = "1 g\n0 0 18 18 re\nf\n0.5 0.5 17 17 re\ns\n";

/// The same appearance with `s` replaced by `n` (end path, no paint). This is
/// what the renderer effectively did when it had no entry for `s`, and it is
/// the control that says the assertions below are about the border.
const NO_STROKE: &str = "1 g\n0 0 18 18 re\nf\n0.5 0.5 17 17 re\nn\n";

/// Render at 72 dpi and return a `|is dark|` predicate over PDF user space.
fn dark_at(appearance: &str) -> impl Fn(u32, u32) -> bool {
    let doc = PdfDocument::from_bytes(checkbox_page(appearance)).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_luma8();
    let h = px.height();
    move |x: u32, y_pdf: u32| {
        // Device y is top-down.
        let y = h - y_pdf - 1;
        px.get_pixel(x, y).0[0] < 128
    }
}

/// Is there a dark pixel anywhere in the given PDF-space band?
fn any_dark(
    f: &impl Fn(u32, u32) -> bool,
    xs: std::ops::Range<u32>,
    ys: std::ops::Range<u32>,
) -> bool {
    xs.flat_map(|x| ys.clone().map(move |y| (x, y)))
        .any(|(x, y)| f(x, y))
}

#[test]
fn test_all_four_sides_of_the_box_are_painted() {
    let dark = dark_at(BOX_ONLY);
    // The widget sits at 40..58; its border runs at 0.5 and 17.5 inside that,
    // so 40+0.5 and 40+17.5 — sample a two-pixel band at each edge.
    for (side, xs, ys) in [
        ("left", 40..42, 42..56),
        ("right", 56..58, 42..56),
        ("bottom", 42..56, 40..42),
        ("top", 42..56, 56..58),
    ] {
        assert!(
            any_dark(&dark, xs, ys),
            "the {side} side of the checkbox must be painted — `s` closes the \
             path, so all four sides come from the one operator"
        );
    }
}

#[test]
fn test_interior_stays_light() {
    // The counter-case that distinguishes a border from a filled square: the
    // middle is the white `f` background, not ink.
    let dark = dark_at(BOX_ONLY);
    assert!(
        !any_dark(&dark, 45..53, 45..53),
        "the box is stroked, not filled — a fill would satisfy the four-sides \
         assertion above for the wrong reason"
    );
}

#[test]
fn test_without_the_stroke_operator_no_side_is_painted() {
    // The control. Replacing `s` with `n` is what the renderer effectively did
    // when the operator table had no entry for `s`: the background and the
    // checkmark still painted, and the square did not. If this were dark too,
    // the assertions above would be measuring something else.
    let dark = dark_at(NO_STROKE);
    for (side, xs, ys) in [
        ("left", 40..42, 42..56),
        ("right", 56..58, 42..56),
        ("bottom", 42..56, 40..42),
        ("top", 42..56, 56..58),
    ] {
        assert!(
            !any_dark(&dark, xs, ys),
            "with the path ended rather than stroked, the {side} side must be \
             blank — otherwise the ink is coming from somewhere other than `s`"
        );
    }
}
