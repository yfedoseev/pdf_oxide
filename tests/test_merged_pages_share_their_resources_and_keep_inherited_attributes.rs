//! Pages merged from one source name one copy of what they share, keep the
//! attributes they inherit from the source's page tree (ISO 32000-1
//! §7.7.3.4), and stay whole when another merged page is removed.

mod common;
use common::raw_pdf::{raw_pdf, stream_body, HELVETICA};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

const PROGRAM: &[u8] = b"SHARED-PROGRAM-MARK";

fn host() -> DocumentEditor {
    let pdf = common::build_pdf_with_page_extras(1, |_| String::new());
    DocumentEditor::from_bytes(pdf).expect("opens")
}

fn count(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|w| *w == needle)
        .count()
}

/// `n` pages whose size, crop, turn and font come from a node between them
/// and the root, each with a widget of its own.
fn source(n: usize) -> Vec<u8> {
    let first = 8;
    let kids: String = (0..n).map(|i| format!("{} 0 R ", first + 3 * i)).collect();
    let mut bodies = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        format!("<< /Type /Pages /Kids [3 0 R] /Count {n} >>").into_bytes(),
        format!(
            "<< /Type /Pages /Parent 2 0 R /Kids [{kids}] /Count {n} /MediaBox [0 0 300 200] \
             /CropBox [10 10 290 190] /Rotate 90 /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> >>"
        )
        .into_bytes(),
        HELVETICA.as_bytes().to_vec(),
        b"<< /Type /Font /Subtype /TrueType /BaseFont /Shared /FontDescriptor 6 0 R >>".to_vec(),
        b"<< /Type /FontDescriptor /FontName /Shared /FontFile2 7 0 R >>".to_vec(),
        stream_body("", PROGRAM),
    ];
    for i in 0..n {
        let id = first + 3 * i;
        bodies.push(
            format!(
                "<< /Type /Page /Parent 3 0 R /Contents {} 0 R /Annots [{} 0 R] >>",
                id + 1,
                id + 2
            )
            .into_bytes(),
        );
        bodies.push(stream_body(
            "",
            format!("BT /F1 12 Tf 40 100 Td (Page number {i}) Tj ET").as_bytes(),
        ));
        bodies.push(
            format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (field{i}) /Rect [20 20 80 40] \
                 /P {id} 0 R >>"
            )
            .into_bytes(),
        );
    }
    raw_pdf(&bodies, 0)
}

#[test]
fn test_a_resource_the_pages_share_is_saved_once() {
    let mut editor = host();
    editor.merge_from_bytes(&source(6)).expect("merges");
    let saved = editor.save_to_bytes().expect("saves");
    let doc = PdfDocument::from_bytes(saved.clone()).expect("reopens");
    assert_eq!(doc.page_count().unwrap(), 7);
    for i in 0..6 {
        assert!(doc
            .extract_text(i + 1)
            .unwrap()
            .contains(&format!("Page number {i}")));
    }
    assert_eq!(count(&saved, b"/FontFile2"), 1);
}

#[test]
fn test_a_merged_page_keeps_what_it_inherits() {
    let mut editor = host();
    editor.merge_from_bytes(&source(2)).expect("merges");
    let mut saved = DocumentEditor::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    for page in [1, 2] {
        assert_eq!(saved.get_page_media_box(page).unwrap(), [0.0, 0.0, 300.0, 200.0]);
        assert_eq!(saved.get_page_crop_box(page).unwrap(), Some([10.0, 10.0, 290.0, 190.0]));
        assert_eq!(saved.get_page_rotation(page).unwrap(), 90);
    }
}

#[test]
fn test_a_duplicate_keeps_what_the_page_inherits() {
    let mut editor = DocumentEditor::from_bytes(source(2)).unwrap();
    let copy = editor.duplicate_page(0).unwrap();
    let mut saved = DocumentEditor::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(saved.get_page_media_box(copy).unwrap(), [0.0, 0.0, 300.0, 200.0]);
    assert_eq!(saved.get_page_rotation(copy).unwrap(), 90);
}

#[test]
fn test_each_page_keeps_its_own_widget() {
    let mut editor = host();
    editor.merge_from_bytes(&source(3)).expect("merges");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    for i in 0..3 {
        let annotations = doc.get_annotations(i + 1).unwrap();
        let names: Vec<_> = annotations.iter().map(|a| a.field_name.clone()).collect();
        assert_eq!(names, [Some(format!("field{i}"))]);
    }
}

#[test]
fn test_removing_a_merged_page_leaves_what_the_others_use() {
    let mut editor = host();
    editor.merge_from_bytes(&source(3)).expect("merges");
    editor.remove_page(1).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 3);
    assert!(doc.extract_text(1).unwrap().contains("Page number 1"));
    assert!(doc.extract_text(2).unwrap().contains("Page number 2"));
}

#[test]
fn test_a_copy_of_a_merged_page_outlives_it() {
    let mut editor = host();
    editor.merge_from_bytes(&source(1)).expect("merges");
    editor.duplicate_page(1).unwrap();
    editor.remove_page(1).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 2);
    assert!(doc.extract_text(1).unwrap().contains("Page number 0"));
}

#[test]
fn test_objects_only_a_removed_page_used_are_not_saved() {
    let mut editor = host();
    editor.merge_from_bytes(&source(1)).expect("merges");
    editor.remove_page(1).unwrap();
    assert_eq!(count(&editor.save_to_bytes().unwrap(), b"/FontFile2"), 0);
}

#[test]
fn test_content_and_an_annotation_of_one_layer_stay_in_one_layer() {
    let page = |annot: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 5 0 R \
             /Annots [{annot} 0 R] /Resources << /Properties << /L 4 0 R >> >> >>"
        )
        .into_bytes()
    };
    let note = b"<< /Type /Annot /Subtype /Square /Rect [1 1 9 9] /OC 4 0 R >>";
    let pdf = raw_pdf(
        &[
            b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [4 0 R] /D << >> >> >>"
                .to_vec(),
            b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_vec(),
            page(7),
            b"<< /Type /OCG /Name (Only layer) >>".to_vec(),
            stream_body("", b"/OC /L BDC 0 0 9 9 re f EMC"),
            page(8),
            note.to_vec(),
            note.to_vec(),
        ],
        0,
    );
    let mut editor = host();
    editor.merge_from_bytes(&pdf).expect("merges");
    assert_eq!(count(&editor.save_to_bytes().unwrap(), b"(Only layer)"), 1);
}

/// Two pages, each with a layer of its own that the source turns off.
fn two_hidden_layers() -> Vec<u8> {
    let page = |layer: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 5 0 R \
             /Resources << /Properties << /L {layer} 0 R >> >> >>"
        )
        .into_bytes()
    };
    raw_pdf(
        &[
            b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R 7 0 R] \
              /D << /OFF [6 0 R 7 0 R] >> >> >>"
                .to_vec(),
            b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec(),
            page(6),
            page(7),
            stream_body("", b"/OC /L BDC 0 0 9 9 re f EMC"),
            b"<< /Type /OCG /Name (First layer) >>".to_vec(),
            b"<< /Type /OCG /Name (Second layer) >>".to_vec(),
        ],
        0,
    )
}

/// The names of the document's layers, and of those it turns off.
fn layers(pdf: Vec<u8>) -> (Vec<String>, usize) {
    let text = String::from_utf8_lossy(&pdf).into_owned();
    let names = ["First layer", "Second layer"]
        .into_iter()
        .filter(|n| text.contains(n))
        .map(String::from)
        .collect();
    let off = text
        .split("/OFF")
        .nth(1)
        .and_then(|t| t.split(']').next())
        .map_or(0, |list| list.matches(" R").count());
    (names, off)
}

#[test]
fn test_a_removed_page_takes_its_layer_and_a_copy_keeps_its_state() {
    let mut editor = host();
    editor.merge_from_bytes(&two_hidden_layers()).unwrap();
    editor.remove_page(1).unwrap();
    editor.duplicate_page(1).unwrap();
    editor.remove_page(1).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    assert_eq!(layers(saved), (vec!["Second layer".to_string()], 1));
}

#[test]
fn test_a_copy_of_a_page_of_the_document_outlives_it() {
    let mut editor = DocumentEditor::from_bytes(source(2)).unwrap();
    let copy = editor.duplicate_page(0).unwrap();
    assert_eq!(copy, 2);
    editor.remove_page(0).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Page number 1"));
    assert!(doc.extract_text(1).unwrap().contains("Page number 0"));
    for (page, field) in [(0, "field1"), (1, "field0")] {
        let annots = doc.get_annotations(page).unwrap();
        assert_eq!(annots.len(), 1, "page {page}");
        assert_eq!(annots[0].field_name.as_deref(), Some(field));
    }
}

#[test]
fn test_a_reference_to_an_object_the_source_lacks_does_not_stop_the_merge() {
    let bodies = common::raw_pdf::one_page_bodies(
        "/Resources << /Font << /F1 5 0 R >> >> /Annots 6 0 R",
        "BT /F1 12 Tf 40 100 Td (Still here) Tj ET",
        HELVETICA,
        Vec::new(),
    );
    let mut editor = host();
    editor.merge_from_bytes(&raw_pdf(&bodies, 1)).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(doc.extract_text(1).unwrap().contains("Still here"));
}

#[test]
fn test_an_inherited_box_held_in_an_object_of_its_own_is_read_before_the_save() {
    let pdf = raw_pdf(
        &[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox 4 0 R /CropBox 5 0 R >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /Resources << >> >>".to_vec(),
            b"[0 0 300 200]".to_vec(),
            b"[290 190 10 10]".to_vec(),
        ],
        0,
    );
    let mut editor = host();
    editor.merge_from_bytes(&pdf).unwrap();
    assert_eq!(editor.get_page_media_box(1).unwrap(), [0.0, 0.0, 300.0, 200.0]);
    assert_eq!(editor.get_page_crop_box(1).unwrap(), Some([10.0, 10.0, 290.0, 190.0]));
}

/// A page whose text stands under a redaction, and a second page.
fn with_a_redaction() -> Vec<u8> {
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] \
                /Resources << /Font << /F1 5 0 R >> >>";
    raw_pdf(
        &[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec(),
            format!("{page} /Contents 6 0 R /Annots [7 0 R] >>").into_bytes(),
            format!("{page} >>").into_bytes(),
            HELVETICA.as_bytes().to_vec(),
            stream_body("", b"BT /F1 12 Tf 40 100 Td (Withheld) Tj ET"),
            b"<< /Type /Annot /Subtype /Redact /Rect [30 90 200 120] >>".to_vec(),
        ],
        0,
    )
}

#[test]
fn test_a_redaction_on_a_copy_is_never_passed_over() {
    let open = || DocumentEditor::from_bytes(with_a_redaction()).unwrap();
    // The copy has the redaction, and no source page to apply it to.
    let mut editor = open();
    editor.duplicate_page(0).unwrap();
    editor.remove_page(0).unwrap();
    assert!(editor.apply_all_redactions().is_err());

    // The page is marked, and its copy stays: beside it, or without it.
    for remove in [false, true] {
        let mut editor = open();
        editor.duplicate_page(0).unwrap();
        editor.apply_page_redactions(0).unwrap();
        if remove {
            editor.remove_page(0).unwrap();
        }
        assert!(editor
            .apply_redactions_destructive(Default::default())
            .is_err());
        assert!(editor.save_to_bytes().is_err());
        // What the error asks for is enough.
        editor.remove_page(editor.current_page_count() - 1).unwrap();
        editor
            .apply_redactions_destructive(Default::default())
            .unwrap();
        editor.save_to_bytes().unwrap();
    }

    // A region added by the caller, not one the page has.
    let mut editor = DocumentEditor::from_bytes(source(1)).unwrap();
    editor.duplicate_page(0).unwrap();
    editor
        .add_redaction(0, [0.0, 0.0, 300.0, 200.0], None)
        .unwrap();
    assert!(editor
        .apply_redactions_destructive(Default::default())
        .is_err());

    // A page being redacted is not copied.
    let mut editor = open();
    editor.apply_page_redactions(0).unwrap();
    assert!(editor.duplicate_page(0).is_err());

    // One merged in from another document, before the pages are marked or
    // after.
    let mut editor = host();
    editor.merge_from_bytes(&with_a_redaction()).unwrap();
    assert!(editor.apply_all_redactions().is_err());
    let mut editor = host();
    editor.apply_all_redactions().unwrap();
    editor.merge_from_bytes(&with_a_redaction()).unwrap();
    assert!(editor
        .apply_redactions_destructive(Default::default())
        .is_err());
    assert!(editor.save_to_bytes().is_err());
}

#[test]
fn test_a_page_with_nothing_to_redact_is_copied_as_any_other() {
    let mut editor = DocumentEditor::from_bytes(with_a_redaction()).unwrap();
    editor.duplicate_page(1).unwrap();
    editor.apply_all_redactions().unwrap();
    editor.duplicate_page(1).unwrap();
    editor
        .apply_redactions_destructive(Default::default())
        .unwrap();
    editor.duplicate_page(1).unwrap();
    editor.remove_page(1).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    assert_eq!(count(&saved, b"Withheld"), 0);
    let doc = PdfDocument::from_bytes(saved).unwrap();
    assert_eq!(doc.page_count().unwrap(), 4);
    assert!(!doc.extract_text(0).unwrap().contains("Withheld"));
}

#[test]
fn test_a_scrub_reaches_copies_and_merged_pages() {
    let scripted = || {
        let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] \
                    /AA << /O << /S /JavaScript /JS (page-script-mark) >> >> >>";
        raw_pdf(
            &[
                b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
                page.as_bytes().to_vec(),
            ],
            0,
        )
    };
    let mut editor = DocumentEditor::from_bytes(scripted()).unwrap();
    editor.duplicate_page(0).unwrap();
    editor.merge_from_bytes(&scripted()).unwrap();
    editor.sanitize_document(Default::default()).unwrap();
    // A copy made after the scrub is one of the scrubbed page.
    editor.duplicate_page(0).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    assert_eq!(count(&saved, b"page-script-mark"), 0);
    assert_eq!(
        PdfDocument::from_bytes(saved)
            .unwrap()
            .page_count()
            .unwrap(),
        4
    );
}
