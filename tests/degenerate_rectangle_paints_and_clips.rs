//! A rectangle of zero width or height is still a path: stroked it paints a
//! line, and as a clip it hides everything.
//!
//! ISO 32000-1:2008 Table 59: `re` appends `x y m`, `(x+w) y l`, `(x+w)
//! (y+h) l`, `x (y+h) l`, `h`, whatever w and h are. §8.5.4: `W n` sets the
//! clip to the path's interior, which for a zero-area path is empty, and the
//! clip lasts until the graphics state is restored.
//!
//! The renderer skipped such a rectangle. A stroked table rule
//! (`x y w 0 re S`) painted nothing; an empty clip clipped nothing; and the
//! clip it left pending outlived `Q` and turned the next fill into a clip of
//! its own.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

/// Is the pixel at PDF coordinates (x, y) dark? (72 dpi, y up.)
fn dark_at(content: &str, points: &[(usize, usize)]) -> Vec<bool> {
    let doc = PdfDocument::from_bytes(page(content)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    let h = img.height as usize;
    points
        .iter()
        .map(|&(x, y)| {
            let i = ((h - 1 - y) * w + x) * 4;
            u32::from(img.data[i]) + u32::from(img.data[i + 1]) + u32::from(img.data[i + 2])
                < 3 * 128
        })
        .collect()
}

#[test]
fn test_stroked_zero_height_rectangle_paints_a_rule() {
    let d = dark_at("4 w 20 100 160 0 re S", &[(100, 100)]);
    assert!(d[0], "a stroked zero-height rectangle is a horizontal rule");
}

#[test]
fn test_stroked_zero_width_rectangle_paints_a_rule() {
    let d = dark_at("4 w 100 20 0 160 re S", &[(100, 100)]);
    assert!(d[0], "a stroked zero-width rectangle is a vertical rule");
}

#[test]
fn test_zero_area_clip_hides_what_follows() {
    let d = dark_at("q 50 50 0 0 re W n 0 0 200 200 re f Q", &[(100, 100)]);
    assert!(!d[0], "an empty clip hides everything until Q");
}

#[test]
fn test_zero_area_clip_ends_at_q() {
    // The clip is set and restored; both squares after Q paint.
    let d = dark_at(
        "q 10 10 0 0 re W n Q 0 0 50 50 re f 100 100 50 50 re f",
        &[(25, 25), (125, 125)],
    );
    assert_eq!(d, vec![true, true], "the empty clip leaked past Q");
}

#[test]
fn test_ordinary_rectangle_still_clips() {
    // The control: a 50×50 clip keeps only its own area.
    let d = dark_at("q 0 0 50 50 re W n 0 0 200 200 re f Q", &[(25, 25), (125, 125)]);
    assert_eq!(d, vec![true, false]);
}
