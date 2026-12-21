use super::*;

/// A page whose `/Annots` holds a Square (4), its Popup (5), a Link (6)
/// and an inline Text note.
fn editor() -> DocumentEditor {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Annots [4 0 R 5 0 R 6 0 R << /Type /Annot /Subtype /Text /Rect [0 0 9 9] >>] >>",
        "<< /Type /Annot /Subtype /Square /Rect [0 0 10 10] /Popup 5 0 R >>",
        "<< /Type /Annot /Subtype /Popup /Rect [0 20 10 30] /Parent 4 0 R >>",
        "<< /Type /Annot /Subtype /Link /Rect [0 40 10 50] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("open")
}

fn page_dict(editor: &mut DocumentEditor) -> HashMap<String, Object> {
    editor
        .load_source_object(ObjectRef::new(3, 0))
        .expect("page")
        .as_dict()
        .cloned()
        .expect("dict")
}

#[test]
fn test_a_consumed_annotation_leaves_with_its_popup_and_the_others_stay() {
    let mut editor = editor();
    let page = page_dict(&mut editor);
    let kept = editor
        .annots_without(&page, |slot, _, _| slot == 0)
        .expect("some stay");
    let kept = kept.as_array().expect("array");
    assert_eq!(kept.len(), 2, "the link and the inline note stay: {kept:?}");
    assert_eq!(kept[0].as_reference(), Some(ObjectRef::new(6, 0)));
    assert!(matches!(kept[1], Object::Dictionary(_)), "the inline note stays inline");
}

#[test]
fn test_no_annots_are_left_when_every_entry_is_consumed() {
    let mut editor = editor();
    let page = page_dict(&mut editor);
    assert!(editor.annots_without(&page, |_, _, _| true).is_none());
}
