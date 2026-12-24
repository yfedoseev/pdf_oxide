//! Applying a redaction removes the content under it (ISO 32000-1:2008
//! §12.5.6.23), or the call fails: it never reports success over text that is
//! still in the file. The text state is saved by `q` and restored by `Q`
//! (§8.4.1), a graphics state dictionary can select a font (Table 58), and a
//! file can bring its own `/Redact` annotations.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::PdfDocument;

const SECRET: &str = "SECRET-7788";

/// One page per content stream; a page of `redact` has a `/Redact`
/// annotation over the line at y = 700.
fn file(pages: &[&str], redact: &[usize]) -> Vec<u8> {
    let n = pages.len() as u32;
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 10 + 2 * i)).collect();
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")).into_bytes(),
        ),
        (3, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (4, 0, b"<< /Type /ExtGState /Font [3 0 R 12] >>".to_vec()),
        (5, 0, b"<< /Type /Annot /Subtype /Redact /Rect [60 690 400 715] >>".to_vec()),
    ];
    for (i, content) in pages.iter().enumerate() {
        let id = 10 + 2 * i as u32;
        let annots = if redact.contains(&i) {
            "/Annots [5 0 R]"
        } else {
            ""
        };
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R {annots} \
                 /Resources << /Font << /F1 3 0 R >> /ExtGState << /G 4 0 R >> >> >>",
                id + 1
            )
            .into_bytes(),
        ));
        objects.push((id + 1, 0, common::stream_body("", content.as_bytes())));
    }
    common::build_pdf_from_objects(&objects)
}

fn text(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("the saved file opens");
    (0..doc.page_count().expect("pages"))
        .map(|p| doc.extract_text(p).expect("text") + "\n")
        .collect()
}

fn line() -> String {
    format!("BT /F1 12 Tf 72 700 Td ({SECRET}) Tj ET BT /F1 12 Tf 72 600 Td (kept) Tj ET")
}

#[test]
fn test_the_text_state_is_restored_with_the_graphics_state() {
    for inner in ["/F1 1 Tf", "1 Tz", "300 Ts", "90 Tc"] {
        let content = format!(
            "/F1 12 Tf 100 Tz 0 Ts 0 Tc q {inner} Q BT 72 700 Td ({SECRET}) Tj ET \
             BT 72 600 Td (kept) Tj ET"
        );
        let mut editor = DocumentEditor::from_bytes(file(&[&content], &[])).unwrap();
        editor
            .add_redaction(0, [60.0, 690.0, 400.0, 715.0], None)
            .unwrap();
        let report = editor
            .apply_redactions_destructive(RedactionOptions::default())
            .unwrap();
        assert_eq!(report.glyphs_removed, SECRET.len(), "{inner}");
        let text = text(editor.save_to_bytes().unwrap());
        assert!(!text.contains(SECRET) && text.contains("kept"), "{inner}: {text}");
    }
}

#[test]
fn test_text_in_a_font_a_graphics_state_selects_is_refused() {
    let content = format!("/F1 1 Tf /G gs BT 72 700 Td ({SECRET}) Tj ET");
    let mut editor = DocumentEditor::from_bytes(file(&[&content], &[])).unwrap();
    editor
        .add_redaction(0, [60.0, 690.0, 400.0, 715.0], None)
        .unwrap();
    assert!(editor
        .apply_redactions_destructive(RedactionOptions::default())
        .is_err());
    // A font selected by name after it is measured as before.
    let content = format!("/G gs {}", line());
    let mut editor = DocumentEditor::from_bytes(file(&[&content], &[])).unwrap();
    editor
        .add_redaction(0, [60.0, 690.0, 400.0, 715.0], None)
        .unwrap();
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    assert!(!text(editor.save_to_bytes().unwrap()).contains(SECRET));
}

#[test]
fn test_the_redactions_a_file_brings_are_applied_on_every_page() {
    let l = line();
    let mut editor = DocumentEditor::from_bytes(file(&[&l, &l], &[1])).unwrap();
    editor
        .add_redaction(0, [60.0, 690.0, 400.0, 715.0], None)
        .unwrap();
    assert_eq!(editor.redaction_count(1).unwrap(), 1);
    let report = editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    assert_eq!(report.regions, 2);
    let text = text(editor.save_to_bytes().unwrap());
    assert!(!text.contains(SECRET), "{text}");
    assert_eq!(text.matches("kept").count(), 2);
}

#[test]
fn test_a_marked_page_is_saved_without_what_its_redactions_cover() {
    let l = line();
    for all in [true, false] {
        let mut editor = DocumentEditor::from_bytes(file(&[&l], &[0])).unwrap();
        if all {
            editor.apply_all_redactions().unwrap();
        } else {
            editor.apply_page_redactions(0).unwrap();
        }
        let saved = editor.save_to_bytes().unwrap();
        assert_eq!(saved, editor.save_to_bytes().unwrap(), "a second save writes the same file");
        let doc = PdfDocument::from_bytes(saved.clone()).unwrap();
        assert!(doc.get_annotations(0).unwrap().is_empty());
        let text = text(saved);
        assert!(!text.contains(SECRET) && text.contains("kept"), "{text}");
    }
    // Text that cannot be removed fails the save.
    let content = format!("/F1 1 Tf /G gs BT 72 700 Td ({SECRET}) Tj ET");
    let mut editor = DocumentEditor::from_bytes(file(&[&content], &[0])).unwrap();
    editor.apply_all_redactions().unwrap();
    assert!(editor.save_to_bytes().is_err());
    // Unmarked again, the page is written as it was.
    editor.unmark_page_for_redaction(0);
    assert!(editor.save_to_bytes().is_ok());
}
