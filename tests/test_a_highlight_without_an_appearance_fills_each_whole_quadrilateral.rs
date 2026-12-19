//! A Highlight annotation with no appearance stream fills the whole of each
//! quadrilateral, whichever order its four points are written in, and reads an
//! indirect `/C`.
//!
//! Page: 300 x 200 pt, white. One `/Highlight` with `/Rect [100 100 200 110]`
//! and `/C [1 1 0]` (yellow), no `/AP`.
//!
//! - `/QuadPoints [100 110 200 110 200 100 100 100]`, the four corners in order
//!   round the perimeter: the points (110, 105) and (190, 105), inside the
//!   quadrilateral near its left and right ends, are yellow (255, 255, 0).
//!   Joining the points 1-2-4-3 makes a bow tie that leaves both blank.
//! - `/QuadPoints [100 110 200 110 100 100 200 100]` with `/C 6 0 R`, object 6
//!   being `[1 1 0]`: (150, 105) is yellow.
//! - `/C [6 0 R ...]` whose numbers are indirect objects: read alike.
//! - `/C [0 0 1 0]`, four components, is DeviceCMYK (Table 164): the
//!   highlight takes the colour the page's own `0 0 1 0 k` fill takes.
//!
//! ISO 32000-1:2008 §12.5.6.10 and Table 179: `/QuadPoints` gives "the
//! coordinates of n quadrilaterals"; the region highlighted is each
//! quadrilateral. §7.3.10: `/C` (Table 164) may be an indirect array.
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

/// A page whose one annotation (object 5) is a Highlight with `quads` and
/// `colour` as `/C`; object 6 is `[1 1 0]`.
fn highlight_page(quads: &str, colour: &str) -> Vec<u8> {
    highlight_page_with(quads, colour, "", &[])
}

/// As [`highlight_page`], with `content` as the page's content stream and
/// `more` as objects 7 and on.
fn highlight_page_with(quads: &str, colour: &str, content: &str, more: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << >> /Annots [5 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Annot /Subtype /Highlight /Rect [100 100 200 110] \
             /QuadPoints [{quads}] /C {colour} /CA 1 /F 4 >>"
        ),
        "[1 1 0]".to_string(),
    ];
    objects.extend(more.iter().map(|o| o.to_string()));
    build(&objects)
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

fn render(pdf: Vec<u8>) -> pdf_oxide::rendering::RenderedImage {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap()
}

#[test]
fn test_a_quadrilateral_written_round_its_perimeter_is_filled_whole() {
    let img = render(highlight_page("100 110 200 110 200 100 100 100", "[1 1 0]"));
    assert_near(rgb_at(&img, 110, 105), [255, 255, 0], "left end of the quadrilateral");
    assert_near(rgb_at(&img, 190, 105), [255, 255, 0], "right end of the quadrilateral");
}

#[test]
fn test_a_highlight_reads_an_indirect_colour() {
    let img = render(highlight_page("100 110 200 110 100 100 200 100", "6 0 R"));
    assert_near(rgb_at(&img, 150, 105), [255, 255, 0], "centre of the quadrilateral");
}

#[test]
fn test_a_highlight_reads_indirect_numbers_in_its_colour() {
    let img = render(highlight_page_with(
        "100 110 200 110 100 100 200 100",
        "[7 0 R 7 0 R 8 0 R]",
        "",
        &["1", "0"],
    ));
    assert_near(rgb_at(&img, 150, 105), [255, 255, 0], "centre of the quadrilateral");
}

#[test]
fn test_a_cmyk_highlight_takes_the_colour_of_a_cmyk_fill() {
    // The page fills a square at 20..60 with the same CMYK yellow.
    let img = render(highlight_page_with(
        "100 110 200 110 100 100 200 100",
        "[0 0 1 0]",
        "0 0 1 0 k 20 20 40 40 re f",
        &[],
    ));
    let fill = rgb_at(&img, 40, 40);
    assert!(fill[2] < 64 && fill[0] > 192 && fill[1] > 192, "the fill is yellow: {fill:?}");
    assert_near(rgb_at(&img, 150, 105), fill, "the highlight, beside the page's own fill");
}
