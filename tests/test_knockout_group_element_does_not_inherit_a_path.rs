//! A knockout group replays each element on its own, and an element must not
//! inherit the path geometry of the elements before it.
//!
//! ISO 32000-1:2008 §11.4.6: a knockout group's "constituent objects shall be
//! composited with the group's initial backdrop rather than with each other",
//! so the renderer replays the operator list once per paint operator with the
//! EARLIER paints removed. Removing a path-painting operator is not the same as
//! removing its effect: §8.5.3 says a path-painting operator resets the current
//! path to empty when it completes, so deleting `f` outright leaves the
//! rectangle it would have consumed sitting in the path builder. The next
//! element's fill then covers the UNION of both, in the later element's colour.
//!
//! The fixture is `knockout_smask.pdf`'s own shape: an isolated knockout group
//! containing an opaque red rectangle and, under a 50% luminosity soft mask, a
//! blue one overlapping it. Both MuPDF and pdfium render the red rectangle's
//! exposed part opaque red; a shared path renders the whole union blue.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// Page is 200x160. The red rectangle is x 20..120, the blue x 70..170, both
/// y 30..110 in user space, so device rows 50..130.
fn knockout_two_rects_pdf() -> Vec<u8> {
    // The group's own stream: opaque red, then a soft mask, then blue.
    let form = b"q 1 0 0 rg 20 30 100 80 re f /SM gs 0 0 1 rg 70 30 100 80 re f Q";
    // The soft-mask group: a flat 0.5 grey over the whole box, so luminosity
    // gives every pixel alpha 0.5.
    let mask = b"q 0.5 g 0 0 200 160 re f Q";
    let page = b"q /G1 Do Q";

    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offs: Vec<usize> = Vec::new();
    let obj = |pdf: &mut Vec<u8>, offs: &mut Vec<usize>, body: &[u8]| {
        offs.push(pdf.len());
        pdf.extend_from_slice(body);
    };
    obj(&mut pdf, &mut offs, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    obj(
        &mut pdf,
        &mut offs,
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    );
    obj(
        &mut pdf,
        &mut offs,
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 160] \
          /Resources << /XObject << /G1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
    );
    let mut o4 = format!(
        "4 0 obj\n<< /Type /XObject /Subtype /Form /FormType 1 \
         /BBox [0 0 200 160] /Resources << /ExtGState << /SM 6 0 R >> >> \
         /Group << /Type /Group /S /Transparency /CS /DeviceRGB /I true /K true >> \
         /Length {} >>\nstream\n",
        form.len()
    )
    .into_bytes();
    o4.extend_from_slice(form);
    o4.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o4);

    let mut o5 = format!("5 0 obj\n<< /Length {} >>\nstream\n", page.len()).into_bytes();
    o5.extend_from_slice(page);
    o5.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o5);

    obj(
        &mut pdf,
        &mut offs,
        b"6 0 obj\n<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity \
          /G 7 0 R /BC [0] >> >>\nendobj\n",
    );
    let mut o7 = format!(
        "7 0 obj\n<< /Type /XObject /Subtype /Form /FormType 1 /BBox [0 0 200 160] \
         /Resources << >> /Group << /Type /Group /S /Transparency /CS /DeviceGray >> \
         /Length {} >>\nstream\n",
        mask.len()
    )
    .into_bytes();
    o7.extend_from_slice(mask);
    o7.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut pdf, &mut offs, &o7);

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offs.len() + 1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f\r\n");
    for off in &offs {
        pdf.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offs.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn render_rgb() -> image::RgbImage {
    let doc = PdfDocument::from_bytes(knockout_two_rects_pdf()).expect("parse fixture");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    image::load_from_memory(&img.data)
        .expect("decode render")
        .to_rgb8()
}

#[test]
fn test_first_element_keeps_its_own_colour_where_the_second_does_not_cover_it() {
    // x=40 is inside the red rectangle (20..120) and outside the blue (70..170).
    // Device y 90 is inside both rectangles' row span (50..130).
    let px = render_rgb();
    let p = px.get_pixel(40, 90);
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        r > 200 && g < 90 && b < 90,
        "the exposed part of the red rectangle must stay red, got ({r},{g},{b}) \
         — a blue-ish value here means the second element's fill inherited the \
         first element's path and covered their union"
    );
}

#[test]
fn test_second_element_paints_its_own_area_through_the_soft_mask() {
    // x=150 is inside the blue rectangle only. The 0.5 luminosity mask puts it
    // at half opacity over white paper, so blue dominates but is not saturated.
    let px = render_rgb();
    let p = px.get_pixel(150, 90);
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        b > r + 60 && b > g + 60,
        "the blue rectangle's own area must be blue, got ({r},{g},{b})"
    );
}

#[test]
fn test_nothing_is_painted_outside_both_rectangles() {
    // x=185 is right of both rectangles; the soft mask covers the whole box but
    // masks nothing into existence on its own.
    let px = render_rgb();
    let p = px.get_pixel(185, 90);
    let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
    assert!(
        r > 240 && g > 240 && b > 240,
        "paper right of both rectangles must stay white, got ({r},{g},{b})"
    );
}
