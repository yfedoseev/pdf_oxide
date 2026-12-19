//! A Line annotation with leader lines draws the line proper offset by the
//! leader length, not between the `/L` points.
//!
//! Page: 300 x 200 pt, white. One `/Line` annotation, no `/AP`:
//! `/L [100 100 200 100] /LL 20 /BS << /W 3 >> /C [1 0 0]`, `/Rect [80 60 220 140]`.
//! With `/LL` present `/L` gives the leader lines' endpoints, so the leaders
//! run 20 pt perpendicular from (100, 100) and (200, 100) and the red line
//! proper joins their far ends, at y = 80 or y = 120 depending on the side.
//! The midpoint of `/L`, (150, 100), lies on neither leader nor line: it is
//! white. One of (150, 80) and (150, 120) is red (255, 0, 0).
//!
//! The side is not asserted: Table 175 says a positive `/LL` is "clockwise when
//! traversing the line", which for this left-to-right line is y = 80, but the
//! convention should be checked against other readers before it is pinned.
//!
//! ISO 32000-1:2008 §12.5.6.7, Table 175 (`/L`: "If the LL entry is present,
//! this value shall represent the endpoints of the leader lines rather than the
//! endpoints of the line itself"; `/LL`, `/LLE`) and Figure 60.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const TOL: i32 = 12;

fn build(objects: &[String]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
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

fn line_page() -> Vec<u8> {
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << >> /Annots [5 0 R] >>"
            .to_string(),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        "<< /Type /Annot /Subtype /Line /Rect [80 60 220 140] /L [100 100 200 100] \
         /LL 20 /BS << /W 3 >> /C [1 0 0] /F 4 >>"
            .to_string(),
    ])
}

fn rgb_at(img: &pdf_oxide::rendering::RenderedImage, x: usize, y: usize) -> [i32; 3] {
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    [
        i32::from(img.data[i]),
        i32::from(img.data[i + 1]),
        i32::from(img.data[i + 2]),
    ]
}

fn near(got: [i32; 3], want: [i32; 3]) -> bool {
    got.iter().zip(want).all(|(g, w)| (g - w).abs() <= TOL)
}

#[test]
fn test_a_line_with_leader_lines_is_not_drawn_between_its_l_points() {
    let doc = PdfDocument::from_bytes(line_page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let mid = rgb_at(&img, 150, 100);
    assert!(
        near(mid, [255, 255, 255]),
        "the midpoint of /L must be blank when /LL is set; got {mid:?}"
    );
    let (below, above) = (rgb_at(&img, 150, 80), rgb_at(&img, 150, 120));
    assert!(
        near(below, [255, 0, 0]) || near(above, [255, 0, 0]),
        "the line proper must be 20 pt from /L; y 80 is {below:?}, y 120 is {above:?}"
    );
}
