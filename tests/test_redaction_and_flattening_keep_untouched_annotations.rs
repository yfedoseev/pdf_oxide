//! Applying a redaction, or flattening annotations, removes only the
//! annotations the edit consumed; the page's other annotations stay.
//!
//! Annotations are not page content (ISO 32000-1:2008 §12.5). Applying a
//! redaction removes its Redact annotation (§12.5.6.23) and what lies under
//! the redacted region; flattening paints an annotation's normal appearance
//! into the page and removes that annotation. Both edits dropped the page's
//! whole `/Annots`, so a link, a note or an attachment elsewhere on the page
//! went with them, and an annotation flattening could not paint (one with no
//! appearance) was neither painted nor kept.
//!
//! The page: `Secret` at the top, a Redact annotation over it, a Text note
//! over it too, a Link at the bottom, and a Stamp with a normal appearance
//! in the middle.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;
use pdf_oxide::{PdfDocument, RedactionOptions};

/// Objects: 5 Redact over the word, 6 Link at the bottom, 7 Text note over
/// the word, 8 Stamp in the middle (appearance 9).
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 11];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 10 0 R >> >> /Annots [5 0 R 6 0 R 7 0 R 8 0 R] >>",
    );
    stream(&mut buf, &mut off, 4, b"BT /F1 12 Tf 72 720 Td (Secret) Tj ET");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Annot /Subtype /Redact /Rect [60 700 200 740] /P 3 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Annot /Subtype /Link /Rect [72 100 272 130] /P 3 0 R /Border [0 0 0] \
         /A << /S /URI /URI (https://example.com/) >> >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Annot /Subtype /Text /Rect [80 710 100 730] /P 3 0 R \
         /Contents (about the secret) >>",
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Annot /Subtype /Stamp /Rect [72 400 172 450] /P 3 0 R \
         /AP << /N 9 0 R >> >>",
    );
    let ap = b"0 0 1 rg 0 0 100 50 re f";
    let mut s = format!(
        "{} 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 100 50] /Length {} >>\nstream\n",
        9,
        ap.len()
    )
    .into_bytes();
    s.extend_from_slice(ap);
    s.extend_from_slice(b"\nendstream\nendobj\n");
    off[9] = buf.len();
    buf.extend_from_slice(&s);
    obj(
        &mut buf,
        &mut off,
        10,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

/// The subtypes of the annotations on page 0 of the saved document.
fn subtypes_after(edit: impl FnOnce(&mut DocumentEditor)) -> Vec<String> {
    let mut editor = DocumentEditor::from_bytes(page()).expect("open");
    edit(&mut editor);
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().expect("save")).expect("reopen");
    let mut subtypes: Vec<String> = doc
        .get_annotations(0)
        .expect("annotations")
        .into_iter()
        .filter_map(|a| a.subtype)
        .collect();
    subtypes.sort();
    subtypes
}

#[test]
fn test_applying_a_redaction_keeps_the_annotations_outside_it() {
    let kept = subtypes_after(|e| e.apply_page_redactions(0).expect("mark"));
    assert_eq!(
        kept,
        ["Link", "Stamp"],
        "the Redact annotation and the note under it go; the link and the stamp stay"
    );
}

#[test]
fn test_a_destructive_redaction_keeps_the_annotations_outside_it() {
    let kept = subtypes_after(|e| {
        e.add_redaction(0, [60.0, 700.0, 200.0, 740.0], None)
            .expect("region");
        e.apply_redactions_destructive(RedactionOptions::default())
            .expect("redact");
    });
    assert!(kept.contains(&"Link".to_string()), "the link stays: {kept:?}");
    assert!(kept.contains(&"Stamp".to_string()), "the stamp stays: {kept:?}");
    assert!(!kept.contains(&"Text".to_string()), "the note under the region goes: {kept:?}");
}

#[test]
fn test_flattening_keeps_an_annotation_it_cannot_paint() {
    let mut editor = DocumentEditor::from_bytes(page()).expect("open");
    editor.flatten_page_annotations(0).expect("mark");
    let bytes = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(bytes).expect("reopen");
    let subtypes: Vec<String> = doc
        .get_annotations(0)
        .expect("annotations")
        .into_iter()
        .filter_map(|a| a.subtype)
        .collect();
    assert!(
        !subtypes.contains(&"Stamp".to_string()),
        "the stamp's appearance was painted into the page, so it is no longer an \
         annotation: {subtypes:?}"
    );
    assert!(
        subtypes.contains(&"Link".to_string()),
        "the link has no appearance to paint; it stays an annotation with its action: \
         {subtypes:?}"
    );
    let link = doc
        .get_annotations(0)
        .expect("annotations")
        .into_iter()
        .find(|a| a.subtype.as_deref() == Some("Link"))
        .expect("link");
    assert!(
        matches!(link.raw_dict.as_ref().and_then(|d| d.get("A")), Some(Object::Dictionary(_))),
        "the link keeps its action"
    );
}
