//! Output must not depend on hash-map iteration order.
//!
//! A hash map built twice from the same keys iterates in a different order
//! each time (every map gets its own random seed), so a loop over one that
//! writes objects or resolves entries leaks its order into the file: two runs
//! of the same program give different bytes. The documents here hold many
//! pages, annotations and objects so that any such order shows up; each is
//! produced twice from scratch (two writers, two editors) and compared.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::{DocumentBuilder, LinkAnnotation, PageSize, PdfWriter, TextAnnotation};

const PAGES: usize = 12;
const ANNOTATIONS_PER_PAGE: usize = 9;

/// A many-page document the writer builds: links and notes on every page.
fn written() -> Vec<u8> {
    let mut writer = PdfWriter::new();
    for p in 0..PAGES {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_text(&format!("Page {p}"), 72.0, 740.0, "Helvetica", 12.0);
        for a in 0..ANNOTATIONS_PER_PAGE {
            let y = 700.0 - 30.0 * a as f32;
            if a % 2 == 0 {
                page.add_annotation(LinkAnnotation::uri(
                    Rect::new(72.0, y, 100.0, 20.0),
                    format!("https://example.com/{p}/{a}"),
                ));
            } else {
                page.add_annotation(TextAnnotation::new(
                    Rect::new(200.0, y, 24.0, 24.0),
                    format!("note {p}.{a}"),
                ));
            }
        }
    }
    writer.finish().expect("the writer finishes")
}

/// The same kind of document through the builder, with form fields too.
fn built() -> Vec<u8> {
    let mut builder = DocumentBuilder::new();
    for p in 0..PAGES {
        let page = builder.page(PageSize::Letter);
        let mut page = page
            .at(72.0, 720.0)
            .text(&format!("Page {p}"))
            .link_url("https://example.com");
        for a in 0..ANNOTATIONS_PER_PAGE {
            page = page.sticky_note_at(300.0, 100.0 + 30.0 * a as f32, &format!("note {p}.{a}"));
            page = page.text_field(
                format!("field_{p}_{a}"),
                72.0,
                100.0 + 30.0 * a as f32,
                120.0,
                20.0,
                None,
            );
        }
        page.done();
    }
    builder.build().expect("the builder builds")
}

/// A fresh editor over `source` with an annotation added on every page.
fn edited(source: &[u8]) -> DocumentEditor {
    let mut editor = DocumentEditor::from_bytes(source.to_vec()).expect("open");
    for p in 0..PAGES {
        let mut page = editor.get_page(p).expect("page");
        for a in 0..3 {
            page.add_annotation(TextAnnotation::new(
                Rect::new(400.0, 100.0 + 30.0 * a as f32, 24.0, 24.0),
                format!("added {p}.{a}"),
            ));
        }
        editor.save_page(page).expect("save page");
    }
    editor
}

#[test]
fn test_two_writers_give_the_same_bytes() {
    assert!(written() == written(), "the writer's output depends on map order");
}

#[test]
fn test_two_builders_give_the_same_bytes() {
    assert!(built() == built(), "the builder's output depends on map order");
}

#[test]
fn test_two_editors_given_the_same_edits_save_the_same_bytes() {
    let source = written();
    let first = edited(&source).save_to_bytes().expect("save");
    let second = edited(&source).save_to_bytes().expect("save");
    assert!(first == second, "the editor's output depends on map order");
}

#[test]
fn test_one_editor_saved_twice_gives_the_same_bytes() {
    let mut editor = edited(&written());
    let first = editor.save_to_bytes().expect("save");
    let second = editor.save_to_bytes().expect("save");
    assert!(first == second);
}

#[test]
fn test_two_editors_that_flatten_the_same_annotations_save_the_same_bytes() {
    let source = written();
    let flattened = || {
        let mut editor = DocumentEditor::from_bytes(source.clone()).expect("open");
        editor.flatten_all_annotations().expect("mark");
        editor.save_to_bytes().expect("save")
    };
    assert!(flattened() == flattened(), "flattening depends on map order");
}

#[test]
fn test_two_editors_that_reorder_and_remove_pages_save_the_same_bytes() {
    let source = written();
    let reordered = || {
        let mut editor = edited(&source);
        editor.remove_page(3).expect("remove");
        editor.move_page(0, 5).expect("move");
        editor.save_to_bytes().expect("save")
    };
    assert!(reordered() == reordered(), "page edits depend on map order");
}
