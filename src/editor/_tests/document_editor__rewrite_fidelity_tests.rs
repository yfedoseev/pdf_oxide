use super::*;

/// A file from `(number, generation, body)` objects; object 1 is the catalog.
fn pdf_from(objects: &[(u32, u16, &str)]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let max = objects.iter().map(|o| o.0).max().unwrap_or(0) as usize;
    let mut offsets: Vec<Option<(usize, u16)>> = vec![None; max + 1];
    for (id, gen, body) in objects {
        offsets[*id as usize] = Some((pdf.len(), *gen));
        pdf.extend_from_slice(format!("{id} {gen} obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", max + 1).as_bytes());
    for entry in &offsets[1..] {
        match entry {
            Some((off, gen)) => {
                pdf.extend_from_slice(format!("{off:010} {gen:05} n \n").as_bytes())
            },
            None => pdf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", max + 1)
            .as_bytes(),
    );
    pdf
}

fn nested_tree() -> Vec<u8> {
    pdf_from(&[
        (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 2 >>"),
        (3, 0, "<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 5 0 R] /Count 2 /Rotate 90 >>"),
        (4, 0, "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 10 10] >>"),
        (5, 0, "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 10 10] >>"),
    ])
}

#[test]
fn test_intermediate_page_nodes_are_the_inner_pages_nodes_only() {
    let editor = DocumentEditor::from_bytes(nested_tree()).unwrap();
    let nodes = editor.intermediate_page_nodes(ObjectRef::new(2, 0));
    assert_eq!(nodes, HashSet::from([3]));
}

#[test]
fn test_flat_page_tree_has_no_intermediate_nodes() {
    let editor = DocumentEditor::from_bytes(pdf_from(&[
        (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>"),
    ]))
    .unwrap();
    assert!(editor
        .intermediate_page_nodes(ObjectRef::new(2, 0))
        .is_empty());
}

#[test]
fn test_leaf_attached_to_root_takes_inherited_entries_and_root_parent() {
    let editor = DocumentEditor::from_bytes(nested_tree()).unwrap();
    let root = ObjectRef::new(2, 0);
    let leaf = editor.source.get_page_ref(0).unwrap();
    let page = editor.source.load_object(leaf).unwrap();
    let attached = editor.attach_page_to_root(page, 0, root).unwrap();
    let dict = attached.as_dict().unwrap();
    assert_eq!(dict.get("Parent"), Some(&Object::Reference(root)));
    assert_eq!(dict.get("Rotate"), Some(&Object::Integer(90)));
    assert!(dict.contains_key("MediaBox"));
}

#[test]
fn test_save_keeps_the_generation_of_a_source_object() {
    let mut editor = DocumentEditor::from_bytes(pdf_from(&[
        (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Foo 4 2 R >>"),
        (4, 2, "<< /Bar 1 >>"),
    ]))
    .unwrap();
    editor.set_title("t");
    let out = editor.save_to_bytes().unwrap();
    let text = String::from_utf8_lossy(&out);
    assert!(text.contains("4 2 obj"), "the definition keeps generation 2");
    assert!(text.contains("00002 n"), "the cross-reference entry records it");
}

#[test]
fn test_removed_annotation_refs_names_the_annotations_the_list_dropped() {
    let mut editor = DocumentEditor::from_bytes(pdf_from(&[
        (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (
            3,
            0,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Annots [4 0 R 5 0 R] >>",
        ),
        (4, 0, "<< /Type /Annot /Subtype /Text /Rect [0 0 1 1] >>"),
        (5, 0, "<< /Type /Annot /Subtype /Text /Rect [2 2 3 3] >>"),
    ]))
    .unwrap();
    let mut page = editor.get_page(0).unwrap();
    assert_eq!(page.annotations()[1].source_ref(), Some(ObjectRef::new(5, 0)));
    page.remove_annotation(1);
    editor.save_page(page).unwrap();
    assert_eq!(editor.removed_annotation_refs(0, false), HashSet::from([ObjectRef::new(5, 0)]));
}

/// The save raises the "cannot be matched" warning once; the page write
/// asks again without reporting. The sink drops a repeat of a recent
/// warning, so other warnings are pushed between the calls to push the
/// first out of its window: a call that reported would then be kept.
#[test]
fn test_removed_annotation_refs_reports_only_when_asked() {
    let mut editor = DocumentEditor::from_bytes(pdf_from(&[
        (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (
            3,
            0,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Annots [4 0 R 5 0 R] >>",
        ),
        (4, 0, "<< /Type /Annot /Subtype /Text /Rect [0 0 1 1] >>"),
        (5, 0, "<< /Type /Annot /Subtype /Text /Rect [2 2 3 3] >>"),
    ]))
    .unwrap();
    let mut page = editor.get_page(0).unwrap();
    let copy = page.annotation(0).unwrap().original().unwrap().clone();
    page.annotations_mut()[0] = crate::editor::dom::AnnotationWrapper::from_read(copy);
    page.remove_annotation(1);
    editor.save_page(page).unwrap();
    let count = |editor: &DocumentEditor| {
        editor
            .source
            .structured_warnings()
            .iter()
            .filter(|w| w.message.contains("cannot be matched"))
            .count()
    };
    let filler = |editor: &DocumentEditor| {
        for i in 0..40 {
            editor
                .source
                .push_structured_warning(crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                    page: Some(0),
                    message: format!("filler {i}"),
                    spec_section: None,
                });
        }
    };
    editor.removed_annotation_refs(0, true);
    assert_eq!(count(&editor), 1);
    filler(&editor);
    editor.removed_annotation_refs(0, false);
    assert_eq!(count(&editor), 1, "a call that does not report adds nothing");
    // The filler really does push a repeat out of the window.
    editor.removed_annotation_refs(0, true);
    assert_eq!(count(&editor), 2);
}

#[test]
fn test_set_outline_with_a_page_out_of_range_is_an_error() {
    let mut editor = DocumentEditor::from_bytes(nested_tree()).unwrap();
    let mut outline = crate::writer::OutlineBuilder::new();
    outline.add_item(crate::writer::OutlineItem::new("x", 5));
    editor.set_outline(outline);
    assert!(editor.stage_outline_change().is_err());
    assert!(editor.outline_change.is_some(), "the request stays for the caller to fix");
}
fn tagged_destination() -> Vec<u8> {
    pdf_from(&[
        (1, 0, "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> >>"),
        (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /StructParents 0 >>"),
    ])
}

fn mark_info_of(editor: &DocumentEditor) -> HashMap<String, Object> {
    editor
        .current_object(ObjectRef::new(1, 0))
        .and_then(|c| c.as_dict().and_then(|d| d.get("MarkInfo").cloned()))
        .and_then(|m| m.as_dict().cloned())
        .expect("MarkInfo")
}

#[test]
fn test_import_into_tagged_document_stages_suspects() {
    let mut editor = DocumentEditor::from_bytes(tagged_destination()).unwrap();
    let imported = pdf_from(&[
        (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Contents 4 0 R >>"),
        (4, 0, "<< /Length 3 >>\nstream\n0 g\nendstream"),
    ]);
    editor.merge_from_bytes(&imported).unwrap();
    editor.stage_suspect_untagged_imports().unwrap();
    let mark_info = mark_info_of(&editor);
    assert_eq!(mark_info.get("Suspects"), Some(&Object::Boolean(true)));
    assert_eq!(mark_info.get("Marked"), Some(&Object::Boolean(true)));
}

#[test]
fn test_import_of_a_page_without_content_stages_no_suspects() {
    let mut editor = DocumentEditor::from_bytes(tagged_destination()).unwrap();
    let imported = pdf_from(&[
        (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>"),
    ]);
    editor.merge_from_bytes(&imported).unwrap();
    editor.stage_suspect_untagged_imports().unwrap();
    assert!(!mark_info_of(&editor).contains_key("Suspects"));
}

#[test]
fn test_tagged_document_without_imports_is_not_flagged() {
    let mut editor = DocumentEditor::from_bytes(tagged_destination()).unwrap();
    editor.stage_suspect_untagged_imports().unwrap();
    assert!(!mark_info_of(&editor).contains_key("Suspects"));
}
