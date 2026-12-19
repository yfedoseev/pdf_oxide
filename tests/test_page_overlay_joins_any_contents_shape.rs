//! An editor overlay joins a page's content whatever shape `/Contents` has.
//!
//! ISO 32000-1 §7.7.3.3, Table 30: `/Contents` is optional; when present it
//! is a stream or an array of streams, and either may be given by an
//! indirect reference. Flattening appended its overlay only when the page
//! had `/Contents`, so on a page without it the flattened annotations were
//! written but drawn nowhere; and a reference to an array of streams was
//! wrapped in a new array as if it were a stream, nesting arrays.
#![cfg(feature = "rendering")]

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// One page whose `/Contents` entry is `contents` (empty for none), with an
/// annotation whose appearance fills [20 20 60 60] black. Object 6 is an
/// array of the content stream 7, which fills [100 100 140 140] black.
fn pdf(contents: &str) -> Vec<u8> {
    let ap = "0 0 0 rg 0 0 40 40 re f";
    let page = "0 0 0 rg 100 100 40 40 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] {contents} >>"),
        "<< /Type /Annot /Subtype /Square /F 4 /Rect [20 20 60 60] /AP << /N 5 0 R >> >>"
            .to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 40 40] /Length {} >>\nstream\n{ap}\nendstream",
            ap.len()
        ),
        "[7 0 R]".to_string(),
        format!("<< /Length {} >>\nstream\n{page}\nendstream", page.len()),
    ];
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

/// Whether the annotation's square and the page's own square are painted
/// after flattening.
fn painted_after_flatten(contents: &str) -> (bool, bool) {
    let mut editor = DocumentEditor::from_bytes(pdf(contents)).unwrap();
    editor.flatten_all_annotations().unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let dark = |x: usize, y: usize| img.data[((h - 1 - y) * w + x) * 4] < 128;
    (dark(40, 40), dark(120, 120))
}

#[test]
fn test_overlay_on_a_page_without_contents() {
    assert!(painted_after_flatten("").0);
}

#[test]
fn test_overlay_on_a_page_whose_contents_is_an_indirect_array() {
    assert_eq!(painted_after_flatten("/Contents 6 0 R"), (true, true));
}

/// **The controls.** A direct array and a single stream.
#[test]
fn test_overlay_on_direct_array_and_single_stream() {
    assert_eq!(painted_after_flatten("/Contents [7 0 R]"), (true, true));
    assert_eq!(painted_after_flatten("/Contents 7 0 R"), (true, true));
}
