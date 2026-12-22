use super::*;

/// `/Fields [4]`: `top` (4) has the kid `grp` (5), whose kids are the
/// widgets `a` (6) and `b` (7), each with a `/T` of its own.
fn editor() -> DocumentEditor {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [6 0 R 7 0 R] >>",
        "<< /T (top) /Kids [5 0 R] >>",
        "<< /FT /Tx /T (grp) /Parent 4 0 R /Kids [6 0 R 7 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /T (a) /Parent 5 0 R /Rect [0 0 10 10] >>",
        "<< /Type /Annot /Subtype /Widget /T (b) /Parent 5 0 R /Rect [0 20 10 30] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("fixture opens")
}

fn kids(editor: &DocumentEditor, id: u32) -> Vec<Object> {
    editor
        .current_object(ObjectRef::new(id, 0))
        .and_then(|o| o.as_dict().and_then(|d| d.get("Kids")).cloned())
        .and_then(|k| k.as_array().cloned())
        .unwrap_or_default()
}

/// §12.7.3.1: a widget with its own `/T` is listed in its parent's
/// `/Kids` and leaves it; a parent left with no kids leaves its own
/// parent, and the top field leaves `/Fields`.
#[test]
fn test_removed_kid_with_its_own_name_leaves_every_kids_array() {
    let mut editor = editor();
    let r = |id| ObjectRef::new(id, 0);
    let leaving = editor
        .remove_widgets_from_form(&[(r(6), Some(r(5)))])
        .expect("remove a");
    assert_eq!(kids(&editor, 5), vec![Object::Reference(r(7))]);
    assert!(!leaving.contains(&r(5)), "grp keeps b");

    let leaving = editor
        .remove_widgets_from_form(&[(r(7), Some(r(5)))])
        .expect("remove b");
    assert!(kids(&editor, 5).is_empty());
    assert!(leaving.contains(&r(5)) && leaving.contains(&r(4)), "{leaving:?}");
    assert!(kids(&editor, 4).is_empty(), "grp left top");
    let form = editor
        .current_object(ObjectRef::new(1, 0))
        .and_then(|c| c.as_dict().and_then(|d| d.get("AcroForm")).cloned())
        .expect("the form");
    let fields = form
        .as_dict()
        .and_then(|f| f.get("Fields"))
        .and_then(Object::as_array)
        .cloned()
        .unwrap_or_default();
    assert!(fields.is_empty(), "top left /Fields: {fields:?}");
}
