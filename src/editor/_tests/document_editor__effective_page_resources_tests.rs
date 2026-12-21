use super::*;

/// Page 3 has no `/Resources`; its parent 2 holds `/Font /F1`.
fn editor(page_resources: &str) -> DocumentEditor {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources << /Font << /F1 4 0 R >> >> >>"
            .to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_resources} >>"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("fixture opens")
}

fn page(editor: &DocumentEditor) -> HashMap<String, Object> {
    editor
        .current_object(ObjectRef::new(3, 0))
        .and_then(|p| p.as_dict().cloned())
        .expect("the page")
}

/// §7.7.3.4: a page without its own `/Resources` uses its nearest
/// ancestor's, so new resources are merged into those.
#[test]
fn test_page_without_resources_merges_into_the_inherited_ones() {
    let editor = editor("");
    let resources = editor.effective_page_resources(&page(&editor));
    let fonts = resources
        .get("Font")
        .and_then(Object::as_dict)
        .expect("the inherited /Font");
    assert!(fonts.contains_key("F1"));
}

/// A page's own `/Resources` replaces the inherited ones.
#[test]
fn test_page_own_resources_replace_the_inherited_ones() {
    let editor = editor("/Resources << /ProcSet [/PDF] >>");
    let resources = editor.effective_page_resources(&page(&editor));
    assert!(!resources.contains_key("Font"));
    assert!(resources.contains_key("ProcSet"));
}
