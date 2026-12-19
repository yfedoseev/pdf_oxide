//! A non-isolated transparency group nested inside another, both composited
//! under a blend mode, still blends its contents with the backdrop it
//! inherits.
//!
//! Page: 100 x 100 pt. The page is filled blue (0 0 1) over x 0..100,
//! y 0..100. Group A (non-isolated) is drawn under `/BM /Screen`; it paints a
//! red square at x 70..90, y 70..90 and then draws group B (non-isolated), also
//! under `/BM /Screen`. B paints, with its own `/BM /Multiply`, a yellow
//! square at x 10..40, y 10..40, and with the Normal blend mode a green square
//! at x 60..90, y 10..40.
//!
//! Every element is opaque, so each group's result is its contents composited
//! over its inherited backdrop (§11.4.4 removes nothing where the group's own
//! alpha is 1), and that result is then Screen-blended onto the parent:
//!
//! - (25, 25): yellow × blue = black inside B; Screen(blue, black) = blue in A;
//!   Screen(blue, blue) = blue on the page: (0, 0, 255). With B's backdrop
//!   lost, Multiply sees nothing and leaves yellow, and the pixel turns white.
//! - (75, 25), control for B: green; Screen(blue, green) = cyan (0, 255, 255).
//! - (80, 80), control for A: red; Screen(blue, red) = magenta (255, 0, 255).
//!
//! ISO 32000-1:2008 §11.4.4 and §11.6.6: a non-isolated group's initial
//! backdrop is the parent's accumulated colour at that point, and its
//! elements blend with it under their own blend mode, at every nesting depth.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const TOL: i32 = 12;
const SCREEN: &str = "<< /Type /ExtGState /BM /Screen >>";

fn stream(extra: &str, content: &str) -> String {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
}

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

fn group(resources: &str, content: &str) -> String {
    stream(
        &format!(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {resources} >> \
             /Group << /Type /Group /S /Transparency /I false /K false >>"
        ),
        content,
    )
}

fn nested_groups_page() -> Vec<u8> {
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /S {SCREEN} >> /XObject << /A 5 0 R >> >> >>"
        ),
        stream("", "0 0 1 rg 0 0 100 100 re f q /S gs /A Do Q"),
        group(
            &format!("/ExtGState << /S {SCREEN} >> /XObject << /B 6 0 R >>"),
            "1 0 0 rg 70 70 20 20 re f q /S gs /B Do Q",
        ),
        group(
            "/ExtGState << /M << /Type /ExtGState /BM /Multiply >> >>",
            "0 1 0 rg 60 10 30 30 re f q /M gs 1 1 0 rg 10 10 30 30 re f Q",
        ),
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

fn assert_near(got: [i32; 3], want: [i32; 3], what: &str) {
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() <= TOL),
        "{what}: got {got:?}, expected {want:?} (±{TOL})"
    );
}

#[test]
fn test_multiply_inside_a_nested_group_sees_the_inherited_backdrop() {
    let doc = PdfDocument::from_bytes(nested_groups_page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert_near(rgb_at(&img, 80, 80), [255, 0, 255], "group A drew its red square");
    assert_near(rgb_at(&img, 75, 25), [0, 255, 255], "group B drew its green square");
    assert_near(
        rgb_at(&img, 25, 25),
        [0, 0, 255],
        "yellow multiplied with the blue backdrop inside the nested group",
    );
}
