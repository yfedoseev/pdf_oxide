//! A destructive redaction takes the widgets in its region out of the form.
//! A kid with a `/T` of its own is a field listed in its parent's `/Kids`
//! (ISO 32000-1 §12.7.3.1), so it must leave that array too: a `/Kids`
//! entry naming an object the output no longer has is a dangling reference.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::{PdfDocument, RedactionOptions};

/// Text at the top of the page; field `grp` (5) with kids `a` (6, top) and
/// `b` (7, bottom), each a widget with its own `/T`.
fn form() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 9];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 8 0 R >> >> /Annots [6 0 R 7 0 R] >>",
    );
    stream(&mut buf, &mut off, 4, b"BT /F1 12 Tf 72 720 Td (Secret) Tj ET");
    obj(&mut buf, &mut off, 5, "<< /FT /Tx /T (grp) /Kids [6 0 R 7 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Annot /Subtype /Widget /T (a) /Parent 5 0 R /P 3 0 R \
         /Rect [72 700 272 730] >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Annot /Subtype /Widget /T (b) /Parent 5 0 R /P 3 0 R \
         /Rect [72 100 272 130] >>",
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

fn redact_top() -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(form()).expect("open");
    editor
        .add_redaction(0, [60.0, 690.0, 400.0, 740.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    PdfDocument::from_bytes(editor.save_to_bytes().expect("save")).expect("reopen")
}

#[test]
fn test_redacted_kid_leaves_no_dangling_reference_in_its_parent() {
    let doc = redact_top();
    let grp = doc
        .load_object(ObjectRef::new(5, 0))
        .expect("grp is still a field");
    let kids = grp
        .as_dict()
        .and_then(|d| d.get("Kids"))
        .and_then(Object::as_array)
        .cloned()
        .unwrap_or_default();
    for kid in &kids {
        let r = kid.as_reference().expect("a kid is a reference");
        let resolved = doc.load_object(r);
        assert!(
            matches!(resolved, Ok(Object::Dictionary(_))),
            "grp /Kids names {} {} R, which the output does not have",
            r.id,
            r.gen
        );
    }
    assert!(
        !kids.contains(&Object::Reference(ObjectRef::new(6, 0))),
        "the redacted kid is still listed: {kids:?}"
    );
    assert!(
        kids.contains(&Object::Reference(ObjectRef::new(7, 0))),
        "the kid outside the region stays a kid: {kids:?}"
    );
}
