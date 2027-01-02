//! Pages that share their resources (§7.8.3), or inherit them (§7.7.3.4), still do in a
//! file saved after an edit of each: a copy in every page would take the size of the
//! resources times the number of pages.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::elements::{FontSpec, TextContent, TextStyle};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;
use std::collections::{BTreeSet, HashMap};

const PAGES: u32 = 40;
/// Names of fonts in the resources, enough to tell a copy of them from a page.
const FONTS: usize = 2000;

/// Where the resources of the pages are.
#[derive(Clone, Copy, Debug)]
enum Place {
    /// An object that each page names.
    Shared,
    /// An object that the page tree names.
    Inherited,
    /// Written in the page tree.
    InheritedDirect,
    /// Written in each page, but for the category of the fonts and the XObjects.
    Categories,
}

/// Pages with an `annotation` each, and the same resources.
fn file(place: Place, annotation: &str) -> Vec<u8> {
    let fonts: String = (0..FONTS).map(|i| format!("/F{i} 6 0 R ")).collect();
    let direct = format!("<< /Font << {fonts} >> /XObject << /X 7 0 R >> >>");
    let (in_tree, in_page) = match place {
        Place::Shared => (String::new(), "/Resources 3 0 R".to_string()),
        Place::Inherited => ("/Resources 3 0 R".to_string(), String::new()),
        Place::InheritedDirect => (format!("/Resources {direct}"), String::new()),
        Place::Categories => {
            (String::new(), "/Resources << /Font 4 0 R /XObject 5 0 R >>".to_string())
        },
    };
    let kids: String = (0..PAGES).map(|i| format!("{} 0 R ", 10 + 3 * i)).collect();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            format!("<< /Type /Pages /Kids [{kids}] /Count {PAGES} {in_tree} >>").into_bytes(),
        ),
        (3, 0, direct.into_bytes()),
        (4, 0, format!("<< {fonts} >>").into_bytes()),
        (5, 0, b"<< /X 7 0 R >>".to_vec()),
        (6, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec()),
        (
            7,
            0,
            stream_body("/Type /XObject /Subtype /Form /BBox [0 0 9 9]", b"0 0 9 9 re f"),
        ),
    ];
    for page in 0..PAGES {
        let id = 10 + 3 * page;
        let text = format!("BT /F0 12 Tf 50 700 Td (Body {page}) Tj ET /X Do");
        objects.extend([
            (
                id,
                0,
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {in_page} \
                     /Contents {} 0 R /Annots [<< {annotation} /AP << /N {} 0 R >> >>] >>",
                    id + 1,
                    id + 2
                )
                .into_bytes(),
            ),
            (id + 1, 0, stream_body("", text.as_bytes())),
            (
                id + 2,
                0,
                stream_body(
                    "/Type /XObject /Subtype /Form /BBox [0 0 90 20] \
                     /Resources << /Font << /H 6 0 R >> >>",
                    format!("BT /H 12 Tf 2 2 Td (Note {page}) Tj ET").as_bytes(),
                ),
            ),
        ]);
    }
    build_pdf_from_objects(&objects)
}

const NOTE: &str = "/Type /Annot /Subtype /FreeText /Rect [50 600 140 620] /F 4";

fn saved(editor: &mut DocumentEditor) -> Vec<u8> {
    editor
        .save_to_bytes_with_options(SaveOptions::full_rewrite())
        .expect("save")
}

fn names_of(document: &PdfDocument, page: usize, category: &str) -> HashMap<String, ObjectRef> {
    let resolved = |object: &Object| match object.as_reference() {
        Some(r) => document.load_object(r).expect("object"),
        None => object.clone(),
    };
    let page = document.get_page(page).expect("page");
    let resources = resolved(&page.as_dict().expect("dictionary")["Resources"]);
    let named = resolved(&resources.as_dict().expect("resources")[category]);
    let named = named.as_dict().expect("category").iter();
    named
        .map(|(name, object)| (name.clone(), object.as_reference().expect("reference")))
        .collect()
}

fn text_to_add(page: u32) -> TextContent {
    TextContent::new(
        format!("Added {page}"),
        Rect::new(50.0, 500.0, 90.0, 12.0),
        FontSpec::new("Helvetica", 12.0),
        TextStyle::default(),
    )
}

const PLACES: [Place; 4] = [
    Place::Shared,
    Place::Inherited,
    Place::InheritedDirect,
    Place::Categories,
];

/// Each page is flattened with its own annotation, which it still shows.
#[test]
fn test_flattened_pages_share_their_resources() {
    for place in PLACES {
        let source = file(place, NOTE);
        let mut editor = DocumentEditor::from_bytes(source.clone()).expect("editor");
        editor.flatten_all_annotations().expect("flatten");
        let bytes = saved(&mut editor);
        assert!(bytes.len() < 2 * source.len(), "{place:?}: {} bytes", bytes.len());

        let document = PdfDocument::from_bytes(bytes).expect("document");
        for page in 0..PAGES as usize {
            let text = document.extract_text(page).expect("text");
            let words: Vec<&str> = text.split_whitespace().collect();
            let page = page.to_string();
            assert_eq!(words, ["Body", &page, "Note", &page], "{place:?}");
        }
    }
}

/// Text added to each page is in one font object, and the fonts of the pages stay.
#[test]
fn test_pages_with_added_text_share_their_resources() {
    for place in PLACES {
        let source = file(place, NOTE);
        let mut editor = DocumentEditor::from_bytes(source.clone()).expect("editor");
        for page in 0..PAGES {
            let mut edited = editor.get_page(page as usize).expect("page");
            edited.add_text(text_to_add(page));
            editor.save_page(edited).expect("save page");
        }
        let bytes = saved(&mut editor);
        assert!(bytes.len() < 2 * source.len(), "{place:?}: {} bytes", bytes.len());

        let document = PdfDocument::from_bytes(bytes).expect("document");
        let mut fonts = BTreeSet::new();
        for page in 0..PAGES as usize {
            let named = names_of(&document, page, "Font");
            assert_eq!(named.len(), FONTS + 1, "{place:?}");
            fonts.insert(named["Helvetica"].id);
            let text = document.extract_text(page).expect("text");
            let words: Vec<&str> = text.split_whitespace().collect();
            let page = page.to_string();
            assert_eq!(words, ["Body", &page, "Note", &page, "Added", &page], "{place:?}");
        }
        assert_eq!(fonts.len(), 1, "{place:?}");
    }
}

/// A font added to one page is not in the resources of a page that was given none.
#[test]
fn test_a_page_that_is_not_edited_keeps_its_resources() {
    let mut editor = DocumentEditor::from_bytes(file(Place::Shared, NOTE)).expect("editor");
    let mut edited = editor.get_page(1).expect("page");
    edited.add_text(text_to_add(1));
    editor.save_page(edited).expect("save page");
    let document = PdfDocument::from_bytes(saved(&mut editor)).expect("document");
    let fonts: Vec<usize> = (0..3)
        .map(|page| names_of(&document, page, "Font").len())
        .collect();
    assert_eq!(fonts, [FONTS, FONTS + 1, FONTS]);
}

/// A file that is only saved has what its page tree states once.
#[test]
fn test_resources_written_in_the_page_tree_are_saved_once() {
    let source = file(Place::InheritedDirect, NOTE);
    let mut editor = DocumentEditor::from_bytes(source.clone()).expect("editor");
    let bytes = saved(&mut editor);
    assert!(bytes.len() < 2 * source.len(), "{} bytes", bytes.len());
    let document = PdfDocument::from_bytes(bytes).expect("document");
    for page in 0..PAGES as usize {
        assert_eq!(names_of(&document, page, "Font").len(), FONTS);
    }
}

/// The numbers of the notes that the objects of a file draw.
fn notes_in(bytes: &[u8]) -> Vec<u32> {
    let document = PdfDocument::from_bytes(bytes.to_vec()).expect("document");
    let drawn: Vec<Vec<u8>> = (1..2000)
        .filter_map(|id| document.load_object(ObjectRef::new(id, 0)).ok())
        .filter(|object| matches!(object, Object::Stream { .. }))
        .filter_map(|stream| stream.decode_stream_data().ok())
        .collect();
    let is_drawn = |page: &u32| {
        let note = format!("(Note {page})");
        drawn
            .iter()
            .any(|data| data.windows(note.len()).any(|at| at == note.as_bytes()))
    };
    (0..PAGES).filter(is_drawn).collect()
}

const WIDGET: &str = "/Type /Annot /Subtype /Widget /FT /Tx /T (name) /Rect [50 600 140 620] /F 4";

/// What was flattened on a page goes with the page: another that was flattened does not
/// name it.
#[test]
fn test_a_page_taken_from_a_flattened_file_has_no_notes_of_others() {
    for (place, annotation) in PLACES
        .into_iter()
        .flat_map(|place| [(place, NOTE), (place, WIDGET)])
    {
        let source = file(place, annotation);
        let mut editor = DocumentEditor::from_bytes(source.clone()).expect("editor");
        editor.flatten_all_annotations().expect("flatten");
        editor.flatten_forms().expect("flatten");
        let flattened = saved(&mut editor);
        assert!(flattened.len() < 2 * source.len(), "{place:?}: {} bytes", flattened.len());
        assert_eq!(notes_in(&flattened), (0..PAGES).collect::<Vec<_>>(), "{place:?}");

        let mut editor = DocumentEditor::from_bytes(flattened.clone()).expect("editor");
        let page = editor.extract_pages_to_bytes(&[2]).expect("extract");
        assert_eq!(notes_in(&page), [2], "{place:?} {annotation}");

        let mut editor = DocumentEditor::from_bytes(flattened).expect("editor");
        editor.remove_page(3).expect("remove");
        let others: Vec<u32> = (0..PAGES).filter(|page| *page != 3).collect();
        assert_eq!(notes_in(&saved(&mut editor)), others, "{place:?} {annotation}");
    }
}

/// Pages with the same resources, each given something else by one save.
#[test]
fn test_pages_edited_in_different_ways_keep_their_own() {
    use pdf_oxide::redaction::RedactionOptions;
    for place in PLACES {
        let mut editor = DocumentEditor::from_bytes(file(place, NOTE)).expect("editor");
        for page in [0, 3] {
            let mut edited = editor.get_page(page as usize).expect("page");
            edited.add_text(text_to_add(page));
            editor.save_page(edited).expect("save page");
        }
        for page in [0, 1] {
            editor.flatten_page_annotations(page).expect("flatten");
        }
        editor
            .add_redaction(2, [45.0, 695.0, 200.0, 715.0], None)
            .expect("redaction");
        editor
            .apply_redactions_destructive(RedactionOptions::default())
            .expect("redact");
        let document = PdfDocument::from_bytes(saved(&mut editor)).expect("document");
        let words = |page: usize| {
            let text = document.extract_text(page).expect("text");
            let words: Vec<String> = text.split_whitespace().map(str::to_string).collect();
            words.join(" ")
        };
        let read: Vec<String> = (0..5).map(words).collect();
        assert_eq!(
            read,
            [
                "Body 0 Note 0 Added 0",
                "Body 1 Note 1",
                "Note 2",
                "Body 3 Note 3 Added 3",
                "Body 4 Note 4",
            ],
            "{place:?}"
        );
        let names = (0..5).map(|page| {
            (
                names_of(&document, page, "Font").len(),
                names_of(&document, page, "XObject").len(),
            )
        });
        let more = [(1, 1), (0, 1), (0, 0), (1, 0), (0, 0)];
        let expected = more.map(|(fonts, xobjects)| (FONTS + fonts, 1 + xobjects));
        assert_eq!(names.collect::<Vec<_>>(), expected, "{place:?}");
    }
}

/// A file that was flattened before, and numbered anew since, has the names that flattening
/// gives: what they name is still drawn.
#[test]
fn test_names_that_a_page_has_are_not_taken() {
    let names = |kind: &str| -> String { (0..60).map(|i| format!("/{kind}{i} 7 0 R ")).collect() };
    for (kind, annotation) in [("FlatAnnot", NOTE), ("FlatForm", WIDGET)] {
        let content = "/FlatAnnot1 Do /FlatForm1 Do";
        let bytes = build_pdf_from_objects(&[
            (
                1,
                0,
                b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R] >> >>".to_vec(),
            ),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (
                3,
                0,
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                     /Annots [6 0 R] /Resources << /XObject << {} {} >> >> >>",
                    names("FlatAnnot"),
                    names("FlatForm")
                )
                .into_bytes(),
            ),
            (4, 0, stream_body("", content.as_bytes())),
            (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec()),
            (6, 0, format!("<< {annotation} /AP << /N 8 0 R >> >>").into_bytes()),
            (
                7,
                0,
                stream_body("/Type /XObject /Subtype /Form /BBox [0 0 9 9]", b"0 0 9 9 re f"),
            ),
            (
                8,
                0,
                stream_body("/Type /XObject /Subtype /Form /BBox [0 0 90 20]", b"1 1 7 7 re f"),
            ),
        ]);
        let mut editor = DocumentEditor::from_bytes(bytes).expect("editor");
        if kind == "FlatForm" {
            editor.flatten_forms().expect("flatten");
        } else {
            editor.flatten_all_annotations().expect("flatten");
        }
        let document = PdfDocument::from_bytes(saved(&mut editor)).expect("document");
        let named = names_of(&document, 0, "XObject");
        assert_eq!(named.len(), 121, "{kind}");
        let mut of_old: BTreeSet<u32> = BTreeSet::new();
        for i in 0..60 {
            of_old.insert(named[&format!("FlatAnnot{i}")].id);
            of_old.insert(named[&format!("FlatForm{i}")].id);
        }
        assert_eq!(of_old.len(), 1, "{kind}");
        let new: Vec<&String> = named
            .iter()
            .filter(|(_, object)| !of_old.contains(&object.id))
            .map(|(name, _)| name)
            .collect();
        assert_eq!(new.len(), 1, "{kind}");
        assert!(new[0].starts_with(kind) && new[0].ends_with('_'), "{new:?}");
    }
}
