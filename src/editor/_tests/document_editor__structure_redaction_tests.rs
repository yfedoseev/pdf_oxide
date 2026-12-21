use super::*;

/// A tagged page: MCID 0 at (100, 700) under Span 8 under P 7, MCID 1 at
/// (100, 300) under Span 10 under P 9. Every element carries replacement
/// text.
fn editor() -> DocumentEditor {
    let content = "/Span << /MCID 0 >> BDC BT /F1 12 Tf 100 700 Td (Hidden) Tj ET EMC \
                       /Span << /MCID 1 >> BDC BT /F1 12 Tf 100 300 Td (Kept) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /StructTreeRoot /K [7 0 R 9 0 R] >>".to_string(),
        "<< /Type /StructElem /S /P /P 6 0 R /ActualText (first) /E (first) /K [8 0 R] >>"
            .to_string(),
        "<< /Type /StructElem /S /Span /P 7 0 R /Pg 3 0 R /Alt (first) /K 0 >>".to_string(),
        "<< /Type /StructElem /S /P /P 6 0 R /ActualText (second) /K [10 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /Alt (second) /K 1 >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 11\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 11 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("fixture opens")
}

fn has_replacement_text(editor: &DocumentEditor, id: u32) -> bool {
    let obj = match editor.modified_objects.get(&id) {
        Some(o) => o.clone(),
        None => editor
            .source
            .load_object(ObjectRef::new(id, 0))
            .expect("element"),
    };
    let d = obj.as_dict().expect("a dictionary");
    ["ActualText", "Alt", "E"]
        .iter()
        .any(|k| d.contains_key(*k))
}

/// Replacement text stands for an element's whole subtree, so a
/// redaction of a marked-content sequence takes it from the element that
/// owns the sequence and from every element enclosing it; elements over
/// untouched content keep theirs.
#[test]
fn test_a_redaction_takes_replacement_text_from_enclosing_elements() {
    let mut editor = editor();
    editor
        .add_redaction(0, [90.0, 690.0, 200.0, 720.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
        .expect("redaction");
    assert!(!has_replacement_text(&editor, 8), "the owning span");
    assert!(!has_replacement_text(&editor, 7), "the enclosing paragraph");
    assert!(has_replacement_text(&editor, 9), "the untouched paragraph");
    assert!(has_replacement_text(&editor, 10), "the untouched span");
}
