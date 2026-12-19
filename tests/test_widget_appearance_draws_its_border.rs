//! ISO 32000-1:2008 §12.5.5 — a widget's border comes from its appearance
//! stream, and `/MK` is not an overlay on top of it.
//!
//! Seven documents were reported drawing no field borders where MuPDF, poppler
//! and Ghostscript all draw them. The release plan offered two readings and
//! asked for one measurement to decide between them:
//!
//! 1. the `/AP` streams contain the border and we fail to paint it, or
//! 2. the `/AP` streams do not, and a reader is expected to draw it from `/MK`.
//!
//! **The measurement says (1).** In the reported form every text widget
//! carries `/MK << /BC [0 0 0] >>` *and* an `/AP /N` whose stream strokes a
//! rectangle inset by half the line width, which is the border. In another
//! public test suite's form every widget carrying `/BC` also carries an
//! `/AP`; none has `/BC` without one.
//!
//! That also settles what `/MK` is for, and Table 189 says so directly: it is
//! "additional information for **constructing** the annotation's appearance
//! stream", not something a reader paints over an appearance that already
//! exists. Drawing an `/MK` border on top of an `/AP` would double the border
//! on every one of those widgets. So the counter-case below is as important
//! as the headline: a widget whose appearance draws no border must not be given
//! one.
//!
//! The reported symptom is resolved — the `s` (close-and-stroke) operator and
//! §12.5.5's `/BBox`-to-`/Rect` fit both landed — so these are regression
//! guards, written synthetically so they need no outside file.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream_obj(dict: &str, body: &str) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.as_bytes().to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

/// A 100x100 page carrying one widget at `/Rect [20 20 80 40]` whose `/AP /N`
/// is `ap_body` over a `/BBox [0 0 60 20]`, with the widget dictionary's extra
/// entries spelled by the caller.
fn widget_page(extra: &str, ap_body: &str) -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << >> /Annots [5 0 R] >>"
            .to_vec(),
        b"<< /Length 0 >>\nstream\n\nendstream".to_vec(),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f) /F 4 \
             /Rect [20 20 80 40] {extra} /AP << /N 6 0 R >> >>"
        )
        .into_bytes(),
        stream_obj("/Type /XObject /Subtype /Form /BBox [0 0 60 20] /Resources << >>", ap_body),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Darkness of the widget's boundary versus its interior, as `(edge, inside)`
/// counts of dark pixels. The rectangle is (20,20)-(80,40) in PDF space.
fn edge_and_interior_ink(pdf: &[u8]) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page renders");
    let (w, h) = (img.width as usize, img.height as usize);
    let dark = |x: usize, y: usize| -> bool {
        if x >= w || y >= h {
            return false;
        }
        let i = (y * w + x) * 4;
        img.data[i] < 160 && img.data[i + 1] < 160 && img.data[i + 2] < 160
    };
    // PDF y -> raster y is h - y.
    let (mut edge, mut inside) = (0, 0);
    for x in 20..80 {
        for y in 20..40 {
            let ry = h - y;
            let on_edge = x <= 21 || x >= 78 || y <= 21 || y >= 38;
            if dark(x, ry) {
                if on_edge {
                    edge += 1;
                } else {
                    inside += 1;
                }
            }
        }
    }
    (edge, inside)
}

/// The reported shape, reduced: the appearance strokes a rectangle inset by
/// half the line width, exactly as the reported form does.
#[test]
fn test_appearance_that_strokes_its_boundary_draws_a_border() {
    let (edge, _) =
        edge_and_interior_ink(&widget_page("/MK << /BC [0 0 0] >>", "q 0 G 0.5 0.5 59 19 re s Q"));
    assert!(
        edge > 40,
        "the widget's border is in its appearance stream and must be painted; \
         only {edge} dark pixels on the boundary"
    );
}

/// The same appearance written with `S` rather than `s`. The reported files use
/// `s` (close, then stroke), which is why that operator was the one that broke;
/// both must work and they must agree.
#[test]
fn test_close_and_stroke_agrees_with_stroke() {
    let (edge_s, _) =
        edge_and_interior_ink(&widget_page("/MK << /BC [0 0 0] >>", "q 0 G 0.5 0.5 59 19 re s Q"));
    let (edge_upper, _) =
        edge_and_interior_ink(&widget_page("/MK << /BC [0 0 0] >>", "q 0 G 0.5 0.5 59 19 re S Q"));
    assert!(edge_upper > 40, "`S` must stroke the border too; got {edge_upper}");
    assert!(
        edge_s.abs_diff(edge_upper) <= 8,
        "`s` and `S` differ only in the implicit closepath, which this \
         rectangle already has: {edge_s} vs {edge_upper}"
    );
}

/// **The counter-case, and it is the one the measurement makes important.**
///
/// Table 189: `/MK` is "additional information for constructing the
/// annotation's appearance stream". It is an input to appearance *generation*,
/// not a layer painted over an appearance that already exists. A widget
/// declaring `/MK << /BC [0 0 0] >>` whose `/AP` draws only an interior fill
/// must therefore render **without** a border.
///
/// Getting this wrong would not be a subtle regression: every widget in the
/// two forms above carries both `/BC` and an
/// `/AP` that already strokes the border, so synthesising from `/MK` would
/// double every one of them.
#[test]
fn test_mk_border_is_not_painted_over_an_existing_appearance() {
    let (edge, inside) = edge_and_interior_ink(&widget_page(
        "/MK << /BC [0 0 0] /BG [0.9] >>",
        // A filled interior inset well away from the boundary, no stroke.
        "q 0 g 10 5 40 10 re f Q",
    ));
    assert!(
        inside > 0,
        "the fixture must draw its interior, or this asserts nothing: {inside}"
    );
    assert_eq!(
        edge, 0,
        "the appearance strokes no border, and /MK is input to constructing an \
         appearance rather than an overlay on one, so no border may appear; \
         got {edge} dark boundary pixels"
    );
}

/// A widget with no `/MK` at all and an appearance that draws only its
/// interior. The plainest statement of the same rule.
#[test]
fn test_widget_without_mk_draws_no_border() {
    let (edge, _) = edge_and_interior_ink(&widget_page("", "q 0 g 10 5 40 10 re f Q"));
    assert_eq!(edge, 0, "no /MK and no stroke means no border; got {edge}");
}

/// A square checkbox draws its box *and* its check. The reported symptom for
/// `acroform.pdf` was a checkmark with no box around it, so both marks have to
/// be asserted — a test that only looked for ink would pass on the defect.
#[test]
fn test_square_checkbox_draws_its_box_and_its_check() {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << >> /Annots [5 0 R] >>"
            .to_vec(),
        b"<< /Length 0 >>\nstream\n\nendstream".to_vec(),
        // §12.5.5: /N is a sub-dictionary of streams keyed by appearance state,
        // selected by /AS.
        b"<< /Type /Annot /Subtype /Widget /FT /Btn /T (c) /F 4 /V /Yes /AS /Yes \
           /Rect [20 20 80 40] /MK << /BC [0 0 0] >> \
           /AP << /N << /Yes 6 0 R /Off 7 0 R >> >> >>"
            .to_vec(),
        // The "on" appearance: a stroked box plus a diagonal check inside it.
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 60 20] /Resources << >>",
            "q 0 G 0.5 0.5 59 19 re s 2 w 15 5 m 25 15 l 45 4 l S Q",
        ),
        stream_obj(
            "/Type /XObject /Subtype /Form /BBox [0 0 60 20] /Resources << >>",
            "q 0 G 0.5 0.5 59 19 re s Q",
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );

    let (edge, inside) = edge_and_interior_ink(&pdf);
    assert!(
        edge > 40,
        "the checkbox's box must be drawn, not just its check; only {edge} \
         dark pixels on the boundary"
    );
    assert!(
        inside > 10,
        "the check itself must be drawn inside the box; only {inside} dark \
         interior pixels"
    );
}
