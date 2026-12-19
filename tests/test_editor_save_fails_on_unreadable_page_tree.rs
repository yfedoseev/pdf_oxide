//! A save whose source page tree cannot be read fails, rather than writing a
//! document with no pages.
//!
//! The full rewrite and page extraction rebuild `/Pages` from the source's
//! leaf pages. When the source tree could not be walked, the list of leaves
//! came back empty and the rebuilt tree had `/Count 0` and no `/Kids`: `Ok`,
//! and a valid-looking file with every page gone. A resource the save could
//! not load was left out with only a log line, while the references to it
//! were written.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};

/// A PDF of `objects` (object 1 first); `None` is an xref entry pointing at
/// bytes that are no object.
fn build(objects: &[Option<String>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        match body {
            Some(body) => {
                pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes())
            },
            None => pdf.extend_from_slice(b"%%%% not an object %%%%\n"),
        }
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

/// A page and an intermediate `/Pages` node (object 4) whose xref entry points
/// at bytes that are not an object. `/Count` 3 is not the number of kids, so
/// the walk must descend into object 4, and fails there.
fn damaged_tree() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Page) Tj ET";
    let objects = [
        Some("<< /Type /Catalog /Pages 2 0 R >>".into()),
        Some("<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 3 >>".into()),
        Some(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
                .into(),
        ),
        None, // object 4: the xref points at bytes that are no object
        Some(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())),
    ];
    build(&objects)
}

#[test]
fn test_page_extraction_from_an_unreadable_page_tree_fails() {
    let mut editor = DocumentEditor::from_bytes(damaged_tree()).expect("open");
    let result = editor.extract_pages_to_bytes(&[0]);
    assert!(
        result.is_err(),
        "extraction wrote {:?}",
        result.map(|b| String::from_utf8_lossy(&b)
            .lines()
            .filter(|l| l.contains("/Pages"))
            .collect::<Vec<_>>()
            .join(" | "))
    );
}

#[test]
fn test_full_rewrite_of_an_unreadable_page_tree_fails() {
    let mut editor = DocumentEditor::from_bytes(damaged_tree()).expect("open");
    editor.move_page(0, 1).ok();
    assert!(editor.save_to_bytes().is_err(), "the save wrote a file");
}

#[test]
fn test_a_resource_the_save_cannot_load_is_reported() {
    // The page's image (object 6) is unreadable.
    let content = "q 10 0 0 10 72 700 cm /Im1 Do Q";
    let pdf = build(&[
        Some("<< /Type /Catalog /Pages 2 0 R >>".into()),
        Some("<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
        Some(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources 5 0 R >>"
                .into(),
        ),
        Some(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())),
        Some("<< /XObject << /Im1 6 0 R >> >>".into()),
        None,
    ]);
    let _ = drain_global_warnings();
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor.save_to_bytes().expect("save");
    let warnings = drain_global_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.category == WarningCategory::ContentSkipped
                && w.message.contains("object 6 0")),
        "the unloadable image went unreported: {warnings:?}"
    );
}
