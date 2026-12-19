//! Flattening paints only annotations that are shown.
//!
//! ISO 32000-1 §12.5.3, Table 165: an annotation with the Hidden flag is
//! neither displayed nor printed, and the Invisible flag hides one of a
//! type that is not standard. The renderer left such annotations out, but
//! flattening painted their appearances into the page, where every reader
//! then shows them. qpdf's flattening leaves them out the same way.
#![cfg(feature = "rendering")]

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// One page with an annotation of `subtype` and flags `flags` whose
/// appearance fills its rectangle black.
fn pdf(subtype: &str, flags: u32) -> Vec<u8> {
    let ap = "0 0 0 rg 0 0 40 40 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /{subtype} /F {flags} /Rect [20 20 60 60] /AP << /N 5 0 R >> >>"
        ),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 40 40] /Length {} >>\nstream\n{ap}\nendstream",
            ap.len()
        ),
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

/// Whether the annotation's rectangle is painted after flattening.
fn painted_after_flatten(subtype: &str, flags: u32) -> bool {
    let mut editor = DocumentEditor::from_bytes(pdf(subtype, flags)).unwrap();
    editor.flatten_all_annotations().unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let (x, y) = (40usize, 40usize);
    img.data[((h - 1 - y) * w + x) * 4] < 128
}

#[test]
fn test_hidden_annotation_is_not_flattened() {
    assert!(!painted_after_flatten("Square", 2 | 4));
}

#[test]
fn test_invisible_unknown_annotation_is_not_flattened() {
    assert!(!painted_after_flatten("Custom", 1 | 4));
}

/// **The controls.** A shown annotation is flattened, and so is a standard
/// one with the Invisible flag, which the renderer also shows.
#[test]
fn test_shown_annotations_are_flattened() {
    assert!(painted_after_flatten("Square", 4));
    assert!(painted_after_flatten("Square", 1 | 4));
}
