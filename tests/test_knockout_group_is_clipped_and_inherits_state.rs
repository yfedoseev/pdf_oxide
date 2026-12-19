//! A knockout transparency group is painted like any form: clipped to its
//! `/BBox` and to the clip in force at `Do`, in the graphics state it
//! inherits.
//!
//! ISO 32000-1:2008 §8.10.1: a form XObject inherits the graphics state in
//! effect at `Do`; §8.10.2: its content is clipped to its `/BBox`. §11.4.6
//! makes a knockout group a form with `/K true`; nothing in it lifts those
//! rules. The knockout branch ran the form with no `/BBox` clip, no caller
//! clip and a fresh graphics state, so it filled the page in black.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(knockout: bool) -> Vec<u8> {
    let content = "1 0 0 rg 10 10 50 50 re W n /Fm0 Do";
    let form = "0 0 500 500 re f";
    let group = if knockout {
        "/Group << /S /Transparency /K true >>"
    } else {
        "/Group << /S /Transparency >>"
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Fm0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 20 20] {group} /Length {} >>\n\
             stream\n{form}\nendstream",
            form.len()
        ),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// RGB at PDF points, y up, 72 dpi.
fn pixels(pdf: Vec<u8>, points: &[(usize, usize)]) -> Vec<(u8, u8, u8)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    points
        .iter()
        .map(|&(x, y)| {
            let i = ((h - 1 - y) * w + x) * 4;
            (img.data[i], img.data[i + 1], img.data[i + 2])
        })
        .collect()
}

fn check(knockout: bool) {
    // Inside both clips (10..20): red, the inherited fill colour. Inside the
    // caller's clip but outside the BBox (30, 30), and outside both (80, 80):
    // the white page.
    let p = pixels(page(knockout), &[(15, 15), (30, 30), (80, 80)]);
    let red = |(r, g, b): (u8, u8, u8)| r > 200 && g < 60 && b < 60;
    let white = |(r, g, b): (u8, u8, u8)| r > 240 && g > 240 && b > 240;
    assert!(red(p[0]), "the inherited fill colour inside both clips: {p:?}");
    assert!(white(p[1]), "outside the form's /BBox: {p:?}");
    assert!(white(p[2]), "outside the caller's clip: {p:?}");
}

#[test]
fn test_knockout_group_is_clipped_and_inherits_the_fill_colour() {
    check(true);
}

#[test]
fn test_non_knockout_group_is_clipped_and_inherits_the_fill_colour() {
    // The control.
    check(false);
}
