//! Page property edits reach the page they name, merged pages included.
//!
//! The editor keys its page edits by source page. A page merged from another
//! document (or duplicated) has no source page, and the setters used its
//! output index as if it were one: after an earlier removal, rotating the
//! merged page rotated a different, live page and left the merged one as
//! it was. Edits that can only be made to a source page now fail rather than
//! land on the wrong one.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn build(pages: usize, width: u32) -> Vec<u8> {
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {pages} >>",
            (0..pages)
                .map(|i| format!("{} 0 R", 3 + i))
                .collect::<Vec<_>>()
                .join(" ")
        ),
    ];
    for _ in 0..pages {
        objects.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} 300] >>"));
    }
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

/// Three 200-wide pages, the first removed, then one 400-wide page merged:
/// output pages 0 and 1 are source pages 1 and 2, output page 2 is merged.
fn editor() -> DocumentEditor {
    let mut editor = DocumentEditor::from_bytes(build(3, 200)).unwrap();
    editor.remove_page(0).unwrap();
    let mut other = PdfDocument::from_bytes(build(1, 400)).unwrap();
    editor.merge_pages_from_document(&mut other, &[0]).unwrap();
    editor
}

#[test]
fn test_rotating_a_merged_page_rotates_that_page_only() {
    let mut editor = editor();
    editor.set_page_rotation(2, 90).unwrap();
    assert_eq!(editor.get_page_rotation(2).unwrap(), 90);
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 3);
    assert_eq!(doc.get_page_rotation(0).unwrap(), 0);
    assert_eq!(doc.get_page_rotation(1).unwrap(), 0, "a live page was rotated instead");
    assert_eq!(doc.get_page_rotation(2).unwrap(), 90);
}

#[test]
fn test_boxes_of_a_merged_page_are_set_on_that_page() {
    let mut editor = editor();
    editor
        .set_page_crop_box(2, [10.0, 10.0, 390.0, 290.0])
        .unwrap();
    editor
        .set_page_media_box(2, [0.0, 0.0, 400.0, 300.0])
        .unwrap();
    assert_eq!(editor.get_page_crop_box(2).unwrap(), Some([10.0, 10.0, 390.0, 290.0]));
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    // The page dictionaries, through the flat page tree the editor writes.
    let catalog = doc.catalog().unwrap();
    let pages = doc
        .resolve_object(catalog.as_dict().unwrap().get("Pages").unwrap())
        .unwrap();
    let kids = doc
        .resolve_object(pages.as_dict().unwrap().get("Kids").unwrap())
        .unwrap();
    let crop = |i: usize| {
        let page = doc.resolve_object(&kids.as_array().unwrap()[i]).unwrap();
        page.as_dict().unwrap().get("CropBox").map(|c| {
            c.as_array()
                .unwrap()
                .iter()
                .map(|v| {
                    v.as_real()
                        .or_else(|| v.as_integer().map(|i| i as f64))
                        .unwrap()
                })
                .collect::<Vec<f64>>()
        })
    };
    assert_eq!(crop(1), None, "a live page was cropped instead");
    assert_eq!(crop(2), Some(vec![10.0, 10.0, 390.0, 290.0]));
}

#[test]
fn test_source_only_edits_on_a_merged_page_fail() {
    let mut editor = editor();
    assert!(editor.erase_region(2, [0.0, 0.0, 10.0, 10.0]).is_err());
    assert!(editor.flatten_page_annotations(2).is_err());
    assert!(editor.apply_page_redactions(2).is_err());
    assert!(!editor.is_page_marked_for_flatten(2));
    // The live pages are untouched.
    assert!(!editor.is_page_marked_for_flatten(1));
}
