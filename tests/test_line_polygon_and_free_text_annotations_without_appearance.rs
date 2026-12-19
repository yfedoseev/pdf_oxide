//! Line, Polygon, PolyLine and FreeText annotations with no appearance stream
//! are drawn from the geometry and text their dictionaries carry.
//!
//! ISO 32000-1:2008 §12.5.5 makes /AP optional. Table 175 defines a line by
//! /L (with /LE endings and /IC for closed ones), Table 178 a polygon or
//! polyline by /Vertices, and Table 174 a free-text annotation by /Contents
//! in its /DA font and colour. With no /AP none of these was drawn.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(annot: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R /Annots [5 0 R] >>"
            .to_string(),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        annot.to_string(),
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

/// The RGB pixel at PDF point (x, y), y up, at 72 dpi.
fn at(pdf: &[u8], x: usize, y: usize) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

/// Non-white pixels in [x0, x1) × [y0, y1), y up.
fn ink(pdf: &[u8], r: [usize; 4]) -> usize {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    (r[1]..r[3])
        .flat_map(|y| (r[0]..r[2]).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let i = ((h - 1 - y) * w + x) * 4;
            img.data[i] < 230 || img.data[i + 1] < 230 || img.data[i + 2] < 230
        })
        .count()
}

fn is_red(p: (u8, u8, u8)) -> bool {
    p.0 > 180 && p.1 < 90 && p.2 < 90
}

#[test]
fn test_a_line_is_stroked_along_l() {
    let pdf = page(
        "<< /Type /Annot /Subtype /Line /Rect [50 50 250 250] /L [50 150 250 150] \
         /C [1 0 0] /BS << /W 4 >> >>",
    );
    assert!(is_red(at(&pdf, 150, 150)), "{:?}", at(&pdf, 150, 150));
    assert!(!is_red(at(&pdf, 150, 160)));
}

#[test]
fn test_a_line_draws_a_closed_arrow_ending_filled_in_ic() {
    let pdf = page(
        "<< /Type /Annot /Subtype /Line /Rect [50 50 250 250] /L [50 150 250 150] \
         /C [0 0 0] /IC [1 0 0] /LE [/None /ClosedArrow] /BS << /W 1 >> >>",
    );
    // Inside the arrowhead at the end of the line, just back from its tip.
    assert!(is_red(at(&pdf, 243, 151)), "{:?}", at(&pdf, 243, 151));
}

#[test]
fn test_a_polygon_is_filled_in_ic_and_closed() {
    let pdf = page(
        "<< /Type /Annot /Subtype /Polygon /Rect [50 50 250 250] \
         /Vertices [60 60 240 60 150 240] /C [0 0 0] /IC [1 0 0] /BS << /W 2 >> >>",
    );
    assert!(is_red(at(&pdf, 150, 120)), "{:?}", at(&pdf, 150, 120));
}

#[test]
fn test_a_polyline_is_stroked_and_left_open() {
    let pdf = page(
        "<< /Type /Annot /Subtype /PolyLine /Rect [50 50 250 250] \
         /Vertices [60 60 240 60 150 240] /C [1 0 0] /BS << /W 4 >> >>",
    );
    assert!(is_red(at(&pdf, 150, 60)), "the first edge is stroked");
    // The closing edge from (150, 240) back to (60, 60) is not drawn.
    assert!(!is_red(at(&pdf, 105, 150)), "{:?}", at(&pdf, 105, 150));
}

#[test]
fn test_free_text_paints_its_contents_in_its_da() {
    let pdf = page(
        "<< /Type /Annot /Subtype /FreeText /Rect [50 200 250 240] \
         /Contents (Hello) /DA (/Helv 18 Tf 1 0 0 rg) >>",
    );
    assert!(ink(&pdf, [50, 200, 250, 240]) > 50, "the free text left its box blank");
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Hello"), "{text:?}");
}
