//! Edits and removals of annotations that were read from the file are saved:
//! the reloaded page shows the changed entries and no longer lists a removed
//! annotation.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::dom::AnnotationWrapper;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;

/// A page with two Text annotations. `annots_indirect` puts the page's
/// `/Annots` array in an object of its own.
fn page_with_two_annotations(annots_indirect: bool) -> Vec<u8> {
    let annots = if annots_indirect {
        "/Annots 7 0 R"
    } else {
        "/Annots [5 0 R 6 0 R]"
    };
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R {annots} >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (
            5,
            0,
            b"<< /Type /Annot /Subtype /Text /Rect [10 10 30 30] /Contents (one) /T (kept) >>"
                .to_vec(),
        ),
        (
            6,
            0,
            b"<< /Type /Annot /Subtype /Text /Rect [100 100 120 120] /Contents (two) >>".to_vec(),
        ),
    ];
    if annots_indirect {
        objects.push((7, 0, b"[5 0 R 6 0 R]".to_vec()));
    }
    build_pdf_from_objects(&objects)
}

fn edit_and_reload(source: Vec<u8>) -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(source).unwrap();
    let mut page = editor.get_page(0).unwrap();
    {
        let first = page.annotation_mut(0).expect("first annotation");
        first.set_contents("changed");
        first.set_rect(Rect::new(50.0, 60.0, 100.0, 100.0));
    }
    page.remove_annotation(1)
        .expect("second annotation removed");
    editor.save_page(page).unwrap();
    let bytes = editor.save_to_bytes().unwrap();
    PdfDocument::from_bytes(bytes).unwrap()
}

fn assert_first_edited_second_removed(doc: &PdfDocument) {
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 1, "the removed annotation is gone from /Annots");
    assert_eq!(annots[0].contents.as_deref(), Some("changed"));
    assert_eq!(annots[0].rect, Some([50.0, 60.0, 150.0, 160.0]));
    assert_eq!(annots[0].author.as_deref(), Some("kept"), "untouched entries survive");
}

#[test]
fn test_editor_saves_changed_and_removed_annotations() {
    let doc = edit_and_reload(page_with_two_annotations(false));
    assert_first_edited_second_removed(&doc);
}

#[test]
fn test_editor_saves_changed_and_removed_annotations_of_an_indirect_annots_array() {
    let doc = edit_and_reload(page_with_two_annotations(true));
    assert_first_edited_second_removed(&doc);
}

#[test]
fn test_editor_saves_a_changed_colour() {
    let mut editor = DocumentEditor::from_bytes(page_with_two_annotations(false)).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.annotation_mut(1).unwrap().set_color(1.0, 0.0, 0.0);
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 2);
    assert_eq!(annots[1].color, Some(vec![1.0, 0.0, 0.0]));
    assert_eq!(annots[0].color, None);
}

/// Opening the page for edit and saving it without touching an annotation
/// leaves both as they were.
#[test]
fn test_editor_save_without_annotation_edits_keeps_annotations() {
    let mut editor = DocumentEditor::from_bytes(page_with_two_annotations(false)).unwrap();
    let page = editor.get_page(0).unwrap();
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 2);
    assert_eq!(annots[0].contents.as_deref(), Some("one"));
    assert_eq!(annots[0].rect, Some([10.0, 10.0, 30.0, 30.0]));
    assert_eq!(annots[1].contents.as_deref(), Some("two"));
    assert_eq!(annots[1].rect, Some([100.0, 100.0, 120.0, 120.0]));
}

/// A page whose /Annots lists `annotations`, plus `others` objects.
fn page_with_annotations_and(
    catalog_extra: &str,
    annotations: &[(u32, &str)],
    others: &[(u32, &str)],
) -> Vec<u8> {
    let refs: Vec<String> = annotations
        .iter()
        .map(|(id, _)| format!("{id} 0 R"))
        .collect();
    let mut objects = vec![
        (1, 0, format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>").into_bytes()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
                 /Annots [{}] >>",
                refs.join(" ")
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (20, 0, stream_body("/Type /XObject /Subtype /Form /BBox [0 0 10 10]", b"0 g")),
    ];
    for (id, body) in annotations.iter().chain(others) {
        objects.push((*id, 0, body.as_bytes().to_vec()));
    }
    build_pdf_from_objects(&objects)
}

fn page_with_annotations(catalog_extra: &str, annotations: &[(u32, &str)]) -> Vec<u8> {
    page_with_annotations_and(catalog_extra, annotations, &[])
}

fn has_appearance(doc: &PdfDocument, index: usize) -> bool {
    doc.get_annotations(0).unwrap()[index]
        .raw_dict
        .as_ref()
        .is_some_and(|d| d.contains_key("AP"))
}

const TEXT_WITH_AP: &str = "<< /Type /Annot /Subtype /Text /Rect [10 10 30 30] /Contents (one) \
                            /AP << /N 20 0 R >> >>";

const FREE_TEXT_WITH_AP: &str = "<< /Type /Annot /Subtype /FreeText /Rect [10 10 90 30] \
                                 /Contents (one) /DA (/Helv 12 Tf 0 g) /AP << /N 20 0 R >> >>";
const STAMP_WITH_AP: &str = "<< /Type /Annot /Subtype /Stamp /Rect [10 10 90 30] /C [1 0 0] \
                             /AP << /N 20 0 R >> >>";

fn edited_appearance_survives(annotation: &str, edit: impl FnOnce(&mut AnnotationWrapper)) -> bool {
    let mut editor =
        DocumentEditor::from_bytes(page_with_annotations("", &[(5, annotation)])).unwrap();
    let mut page = editor.get_page(0).unwrap();
    edit(page.annotation_mut(0).unwrap());
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    has_appearance(&doc, 0)
}

/// A viewer can rebuild the appearance of a Text annotation from its colour.
#[test]
fn test_editor_changing_the_colour_of_a_text_annotation_drops_the_stale_appearance() {
    assert!(!edited_appearance_survives(TEXT_WITH_AP, |w| w.set_color(0.0, 1.0, 0.0)));
}

/// /Contents is the text a FreeText annotation draws.
#[test]
fn test_editor_changing_a_free_texts_contents_drops_the_stale_appearance() {
    assert!(!edited_appearance_survives(FREE_TEXT_WITH_AP, |w| w.set_contents("changed")));
}

/// A Text annotation's /Contents is its popup text, not part of its icon.
#[test]
fn test_editor_changing_contents_of_a_text_annotation_keeps_its_appearance() {
    assert!(edited_appearance_survives(TEXT_WITH_AP, |w| w.set_contents("changed")));
}

#[test]
fn test_editor_changing_contents_of_a_stamp_keeps_its_appearance() {
    assert!(edited_appearance_survives(STAMP_WITH_AP, |w| w.set_contents("changed")));
}

const LINE_WITH_CAPTION: &str = "<< /Type /Annot /Subtype /Line /Rect [0 0 100 100] \
                                 /L [0 0 100 100] /Cap true /Contents (one) \
                                 /AP << /N 20 0 R >> >>";
const LINE_WITHOUT_CAPTION: &str = "<< /Type /Annot /Subtype /Line /Rect [0 0 100 100] \
                                    /L [0 0 100 100] /Contents (one) /AP << /N 20 0 R >> >>";

/// A Line draws its /Contents as the caption when /Cap is true.
#[test]
fn test_editor_changing_a_captioned_lines_contents_drops_the_stale_appearance() {
    assert!(!edited_appearance_survives(LINE_WITH_CAPTION, |w| w.set_contents("changed")));
}

#[test]
fn test_editor_changing_an_uncaptioned_lines_contents_keeps_its_appearance() {
    assert!(edited_appearance_survives(LINE_WITHOUT_CAPTION, |w| w.set_contents("changed")));
}

/// A subtype this library does not know (a PDF 2.0 projection, a private one)
/// is shown from its appearance; nothing can rebuild it.
#[test]
fn test_editor_changing_contents_or_colour_of_an_unknown_subtype_keeps_its_appearance() {
    for subtype in ["Projection", "Frobnicate"] {
        let unknown = format!(
            "<< /Type /Annot /Subtype /{subtype} /Rect [0 0 50 50] /Contents (one) /C [1 0 0] \
             /AP << /N 20 0 R >> >>"
        );
        assert!(edited_appearance_survives(&unknown, |w| w.set_contents("changed")), "{subtype}");
        assert!(
            edited_appearance_survives(&unknown, |w| w.set_color(0.0, 1.0, 0.0)),
            "{subtype}"
        );
    }
}

#[test]
fn test_editor_changing_contents_of_a_square_drops_the_stale_appearance() {
    let square = "<< /Type /Annot /Subtype /Square /Rect [0 0 50 50] /Contents (one) \
                  /AP << /N 20 0 R >> >>";
    assert!(!edited_appearance_survives(square, |w| w.set_contents("changed")));
}

/// A stamp's appearance is its artwork; no viewer rebuilds it from a colour.
#[test]
fn test_editor_changing_the_colour_of_a_stamp_keeps_its_appearance() {
    assert!(edited_appearance_survives(STAMP_WITH_AP, |w| w.set_color(0.0, 1.0, 0.0)));
}

#[test]
fn test_editor_moving_an_annotation_keeps_its_appearance() {
    let mut editor =
        DocumentEditor::from_bytes(page_with_annotations("", &[(5, TEXT_WITH_AP)])).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.annotation_mut(0)
        .unwrap()
        .set_rect(Rect::new(50.0, 50.0, 20.0, 20.0));
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(has_appearance(&doc, 0));
}

/// A widget's appearance shows the field's value, which its /Contents does
/// not change.
#[test]
fn test_editor_changing_a_widgets_contents_keeps_its_appearance() {
    let widget = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (w) /Rect [10 10 50 30] \
                  /AP << /N 20 0 R >> >>";
    let mut editor = DocumentEditor::from_bytes(page_with_annotations("", &[(5, widget)])).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.annotation_mut(0).unwrap().set_contents("tooltip");
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(has_appearance(&doc, 0));
}

const FIELD_WIDGET: &str = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (solo) \
                            /Rect [10 10 50 30] /AP << /N 20 0 R >> /StructParent 3 >>";
const PARENT_FIELD: &str = "<< /FT /Tx /T (group) /Kids [8 0 R 9 0 R] >>";
const KID_A: &str = "<< /Type /Annot /Subtype /Widget /Parent 7 0 R /Rect [10 60 50 80] >>";
const KID_B: &str = "<< /Type /Annot /Subtype /Widget /Parent 7 0 R /Rect [10 90 50 110] >>";

/// /Annots lists 5, 8 and 9; field 7 is the parent of 8 and 9.
fn form_document() -> Vec<u8> {
    page_with_annotations_and(
        "/AcroForm << /Fields [5 0 R 7 0 R] >> /StructTreeRoot 30 0 R",
        &[(5, FIELD_WIDGET), (8, KID_A), (9, KID_B)],
        &[(7, PARENT_FIELD), (30, "<< /Type /StructTreeRoot >>")],
    )
}

fn field_refs(doc: &PdfDocument) -> Vec<u32> {
    let catalog = doc.catalog().unwrap();
    let form = doc
        .resolve_object(catalog.as_dict().unwrap().get("AcroForm").unwrap())
        .unwrap();
    let fields = form
        .as_dict()
        .and_then(|f| f.get("Fields"))
        .map(|f| doc.resolve_object(f).unwrap());
    fields
        .as_ref()
        .and_then(|f| f.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|r| r.as_reference().map(|r| r.id))
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn test_editor_removing_a_widget_takes_it_out_of_the_form() {
    let mut editor = DocumentEditor::from_bytes(form_document()).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.remove_annotation(0).unwrap();
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(field_refs(&doc), vec![7], "the removed field leaves /Fields");
    let warnings = editor.source().structured_warnings();
    assert!(
        warnings.iter().any(|w| w.message.contains("structure")),
        "a structure reference to the removed widget is reported: {warnings:?}"
    );
}

#[test]
fn test_editor_removing_a_child_widget_takes_it_out_of_its_parents_kids() {
    let mut editor = DocumentEditor::from_bytes(form_document()).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.remove_annotation(1).unwrap();
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let parent = doc
        .load_object(pdf_oxide::object::ObjectRef::new(7, 0))
        .unwrap();
    let kids: Vec<u32> = parent
        .as_dict()
        .and_then(|d| d.get("Kids"))
        .and_then(|k| k.as_array())
        .unwrap()
        .iter()
        .filter_map(|k| k.as_reference().map(|r| r.id))
        .collect();
    assert_eq!(kids, vec![9]);
    assert_eq!(field_refs(&doc), vec![5, 7]);
}

/// A list the saved annotations cannot be matched to is reported, not guessed.
#[test]
fn test_editor_reports_annotations_it_cannot_match_to_the_file() {
    let mut editor = DocumentEditor::from_bytes(page_with_annotations(
        "",
        &[(5, TEXT_WITH_AP), (6, TEXT_WITH_AP)],
    ))
    .unwrap();
    let mut page = editor.get_page(0).unwrap();
    let copy = page.annotation(0).unwrap().original().unwrap().clone();
    page.annotations_mut()[0] = AnnotationWrapper::from_read(copy);
    page.remove_annotation(1).unwrap();
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(doc.get_annotations(0).unwrap().len(), 2, "nothing is removed by guesswork");
    let warnings = editor.source().structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.message.contains("cannot be matched")),
        "{warnings:?}"
    );
}

/// An unmatched annotation list is reported once, not once per call or per save.
#[test]
fn test_editor_reports_an_unmatched_annotation_list_once_per_save() {
    let mut editor = DocumentEditor::from_bytes(page_with_annotations(
        "",
        &[(5, TEXT_WITH_AP), (6, TEXT_WITH_AP)],
    ))
    .unwrap();
    let mut page = editor.get_page(0).unwrap();
    let copy = page.annotation(0).unwrap().original().unwrap().clone();
    page.annotations_mut()[0] = AnnotationWrapper::from_read(copy);
    page.remove_annotation(1).unwrap();
    editor.save_page(page).unwrap();
    let count = |editor: &DocumentEditor| {
        editor
            .source()
            .structured_warnings()
            .iter()
            .filter(|w| w.message.contains("cannot be matched"))
            .count()
    };
    editor.save_to_bytes().unwrap();
    assert_eq!(count(&editor), 1);
    editor.save_to_bytes().unwrap();
    assert_eq!(count(&editor), 1, "a second save does not report it again");
}

/// /Fields, a field's /Kids and /CO each in an object of their own.
fn indirect_form_document() -> Vec<u8> {
    page_with_annotations_and(
        "/AcroForm << /Fields 40 0 R /CO [5 0 R 7 0 R] >> /StructTreeRoot 30 0 R",
        &[(5, FIELD_WIDGET), (8, KID_A), (9, KID_B)],
        &[
            (7, "<< /FT /Tx /T (group) /Kids 41 0 R >>"),
            (30, "<< /Type /StructTreeRoot >>"),
            (40, "[5 0 R 7 0 R]"),
            (41, "[8 0 R 9 0 R]"),
        ],
    )
}

fn calculation_order(doc: &PdfDocument) -> Vec<u32> {
    let catalog = doc.catalog().unwrap();
    let form = doc
        .resolve_object(catalog.as_dict().unwrap().get("AcroForm").unwrap())
        .unwrap();
    form.as_dict()
        .and_then(|f| f.get("CO"))
        .and_then(|f| f.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|r| r.as_reference().map(|r| r.id))
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn test_editor_removing_a_widget_edits_an_indirect_fields_array_and_the_calculation_order() {
    let mut editor = DocumentEditor::from_bytes(indirect_form_document()).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.remove_annotation(0).unwrap();
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(field_refs(&doc), vec![7]);
    assert_eq!(calculation_order(&doc), vec![7], "/CO no longer names the removed field");
}

#[test]
fn test_editor_removing_a_child_widget_edits_an_indirect_kids_array() {
    let mut editor = DocumentEditor::from_bytes(indirect_form_document()).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.remove_annotation(1).unwrap();
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let parent = doc
        .load_object(pdf_oxide::object::ObjectRef::new(7, 0))
        .unwrap();
    let kids = doc
        .resolve_object(parent.as_dict().unwrap().get("Kids").unwrap())
        .unwrap();
    let kids: Vec<u32> = kids
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|k| k.as_reference().map(|r| r.id))
        .collect();
    assert_eq!(kids, vec![9]);
}

const WATERMARK_WITH_AP: &str = "<< /Type /Annot /Subtype /Watermark /Rect [10 10 90 30] \
                                 /Contents (one) /C [1 0 0] /AP << /N 20 0 R >> >>";

/// A watermark is drawn by its appearance alone (no viewer rebuilds it), so
/// an edit of its text or colour must not delete it.
#[test]
fn test_editor_changing_a_watermarks_contents_or_colour_keeps_its_appearance() {
    assert!(edited_appearance_survives(WATERMARK_WITH_AP, |w| w.set_contents("changed")));
    assert!(edited_appearance_survives(WATERMARK_WITH_AP, |w| w.set_color(0.0, 1.0, 0.0)));
}

/// A link's border is rebuilt from its /C and /Border, so a stale appearance
/// would keep showing the old colour; the new colour is what is saved.
#[test]
fn test_editor_changing_the_colour_of_a_link_drops_its_appearance_and_sets_the_colour() {
    let link = "<< /Type /Annot /Subtype /Link /Rect [10 10 90 30] /Border [0 0 2] \
                /C [1 0 0] /AP << /N 20 0 R >> >>";
    let mut editor = DocumentEditor::from_bytes(page_with_annotations("", &[(5, link)])).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.annotation_mut(0).unwrap().set_color(0.0, 1.0, 0.0);
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(!has_appearance(&doc, 0));
    assert_eq!(doc.get_annotations(0).unwrap()[0].color, Some(vec![0.0, 1.0, 0.0]));
}

/// /RC is the rich-text form of /Contents: left behind, it shows the old text
/// when the appearance or the popup is rebuilt.
#[test]
fn test_editor_changing_a_free_texts_contents_removes_its_rich_text() {
    let free_text = "<< /Type /Annot /Subtype /FreeText /Rect [10 10 90 30] /Contents (one)                      /DA (/Helv 12 Tf 0 g) /RC (<body><p>one</p></body>)                      /AP << /N 20 0 R >> >>";
    let mut editor =
        DocumentEditor::from_bytes(page_with_annotations("", &[(5, free_text)])).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.annotation_mut(0).unwrap().set_contents("changed");
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let annot = &doc.get_annotations(0).unwrap()[0];
    let raw = annot.raw_dict.clone().unwrap();
    assert!(!raw.contains_key("RC"), "{raw:?}");
    assert!(!raw.contains_key("AP"), "{raw:?}");
    assert_eq!(annot.contents.as_deref(), Some("changed"));
}

/// So does the rich text of one that is new.
#[test]
fn test_changing_the_contents_of_a_new_free_text_drops_its_rich_text() {
    use pdf_oxide::geometry::Rect;
    use pdf_oxide::writer::FreeTextAnnotation;
    let mut editor = DocumentEditor::from_bytes(page_with_annotations("", &[])).unwrap();
    let mut page = editor.get_page(0).unwrap();
    let note = FreeTextAnnotation::new(Rect::new(10.0, 10.0, 80.0, 20.0), "one")
        .with_rich_text("<body><p>one</p></body>");
    page.add_annotation(note);
    page.annotation_mut(0).unwrap().set_contents("changed");
    editor.save_page(page).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let annot = &doc.get_annotations(0).unwrap()[0];
    assert_eq!(annot.contents.as_deref(), Some("changed"));
    assert!(!annot.raw_dict.as_ref().unwrap().contains_key("RC"));
}
