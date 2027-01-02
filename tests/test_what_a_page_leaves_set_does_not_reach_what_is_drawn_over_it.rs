//! A content stream should end in the graphics state it began in (ISO 32000-1:2008 §8.4.2).
//! Where one does not, a cover, added text and flattened annotations drawn after it have
//! their place on the page all the same.

#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::{ContentElement, FontSpec, StructureElement, TextContent};
use pdf_oxide::geometry::Rect;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// What a page can leave behind: a clip, a coordinate system, a text object, hidden text.
const LEFT: [&str; 8] = [
    "0 0 1 1 re W n",
    "1 0 0 -1 0 100 cm",
    "q 0 0 1 1 re W n q",
    "0 0 1 1 re",
    "BT 3 Tr 50 Tc 10 Tz",
    "/Span BMC BT",
    "2 0 0 2 9 9 cm Q",
    "1 w 1 0 0 RG 0 1 0 rg",
];

/// An operand without an end, which would take in what comes after the content.
const UNENDED: [&str; 3] = ["[1 (b]", "/Span << /Lang (b>>", "(b"];

const DRAWN: &str = "0 0 1 rg 10 10 80 80 re f 0 g";

fn page(left: &str) -> Vec<u8> {
    let annotations = [
        "<< /Type /Annot /Subtype /Square /Rect [60 60 80 80] /F 4 /AP << /N 7 0 R >> >>",
        "<< /Type /XObject /Subtype /Form /BBox [0 0 20 20] /Length 28 >>\nstream\n\
         1 0 0 rg 0 0 20 20 re f     \nendstream",
    ];
    common::sized_page(
        &format!("{DRAWN} {left}"),
        (100.0, 100.0),
        "/Annots [6 0 R]",
        "",
        &annotations.map(str::to_string),
    )
}

fn drawn(pdf: Vec<u8>) -> Vec<u8> {
    let document = PdfDocument::from_bytes(pdf).expect("document");
    let options = RenderOptions::with_dpi(72).as_raw();
    render_page(&document, 0, &options).expect("rendered").data
}

fn assert_drawn_alike(edit: impl Fn(&mut DocumentEditor)) {
    let edited = |left: &str| {
        let mut editor = DocumentEditor::from_bytes(page(left)).expect("editor");
        edit(&mut editor);
        drawn(editor.save_to_bytes().expect("saved"))
    };
    let expected = edited("");
    assert!(expected != drawn(page("")), "the edit shows");
    for left in LEFT.into_iter().chain(UNENDED) {
        assert!(edited(left) == expected, "drawn elsewhere or not at all after {left}");
    }
}

#[test]
fn test_an_erased_area_is_covered() {
    assert_drawn_alike(|editor| {
        editor
            .erase_region(0, [20.0, 20.0, 50.0, 50.0])
            .expect("erased")
    });
}

#[test]
fn test_added_text_is_where_it_was_put() {
    assert_drawn_alike(|editor| {
        let mut page = editor.get_page(0).expect("page");
        page.add_text(TextContent {
            text: "Added".to_string(),
            bbox: Rect::new(20.0, 40.0, 60.0, 12.0),
            font: FontSpec {
                name: "Helvetica".to_string(),
                size: 12.0,
            },
            ..TextContent::default()
        });
        editor.save_page(page).expect("staged");
    });
}

/// Flattened, an annotation is a part of the page, also beside an area that was redacted.
#[test]
fn test_a_flattened_annotation_stays_where_it_was() {
    assert!(drawn(page("")) != drawn(common::sized_page(DRAWN, (100.0, 100.0), "", "", &[])));
    for redacts in [false, true] {
        // What cannot be read to its end is not redacted.
        let unended = UNENDED.into_iter().filter(|_| !redacts);
        for left in LEFT.into_iter().chain([""]).chain(unended) {
            let mut editor = DocumentEditor::from_bytes(page(left)).expect("editor");
            editor.flatten_page_annotations(0).expect("flattened");
            if redacts {
                let options = pdf_oxide::redaction::RedactionOptions::default();
                editor
                    .add_redaction(0, [0.0, 0.0, 5.0, 5.0], None)
                    .expect("marked");
                editor
                    .apply_redactions_destructive(options)
                    .expect("redacted");
            }
            let saved = editor.save_to_bytes().expect("saved");
            let document = PdfDocument::from_bytes(saved.clone()).expect("document");
            assert_eq!(document.get_annotations(0).expect("annotations").len(), 0);
            let picture = drawn(saved);
            // The middle of the annotation, in rows from the top.
            let at = (30 * 100 + 70) * 4;
            assert_eq!(picture[at..at + 4], [255, 0, 0, 255], "{left}, redacted: {redacts}");
        }
    }
}

/// What is drawn over a page is drawn over the content that took the place of its own, too.
#[test]
fn test_what_is_drawn_over_a_page_stays_when_its_content_is_replaced() {
    let text = || {
        ContentElement::Text(TextContent {
            text: "New".to_string(),
            bbox: Rect::new(10.0, 12.0, 30.0, 12.0),
            font: FontSpec {
                name: "Helvetica".to_string(),
                size: 12.0,
            },
            ..TextContent::default()
        })
    };
    let replaced = |over: &dyn Fn(&mut DocumentEditor)| {
        let mut editor = DocumentEditor::from_bytes(page("")).expect("editor");
        let content = StructureElement {
            structure_type: "Document".to_string(),
            children: vec![text()],
            ..StructureElement::default()
        };
        editor.set_page_content(0, content).expect("replaced");
        over(&mut editor);
        drawn(editor.save_to_bytes().expect("saved"))
    };
    let at = |picture: &[u8], x: usize, y: usize| {
        let at = ((99 - y) * 100 + x) * 4;
        [picture[at], picture[at + 1], picture[at + 2]]
    };
    let flattened = replaced(&|editor| editor.flatten_page_annotations(0).expect("flattened"));
    assert_eq!(at(&flattened, 70, 70), [255, 0, 0]);
    // The page's own content is gone.
    assert_eq!(at(&flattened, 50, 50), [255, 255, 255]);
    let inked = |picture: &[u8]| {
        let places = (5..30).flat_map(|y| (5..50).map(move |x| (x, y)));
        places
            .filter(|&(x, y)| at(picture, x, y) != [255, 255, 255])
            .count()
    };
    assert!(inked(&flattened) > 20, "the new text");
    let covered = replaced(&|editor| {
        editor.flatten_page_annotations(0).expect("flattened");
        editor
            .erase_region(0, [5.0, 5.0, 50.0, 30.0])
            .expect("erased");
    });
    assert_eq!(inked(&covered), 0);
    assert_eq!(at(&covered, 70, 70), [255, 0, 0]);
}

/// A cover and a flattened annotation on a page whose text was replaced in its content.
#[test]
fn test_what_is_drawn_over_a_page_stays_when_a_part_of_it_is_replaced() {
    let content = "BT /F1 12 Tf 10 20 Td (Old) Tj ET 0 0 1 rg 10 40 40 40 re f";
    let annotations = [
        "<< /Type /Annot /Subtype /Square /Rect [60 60 80 80] /F 4 /AP << /N 7 0 R >> >>",
        "<< /Type /XObject /Subtype /Form /BBox [0 0 20 20] /Length 28 >>\nstream\n\
         1 0 0 rg 0 0 20 20 re f     \nendstream",
    ]
    .map(str::to_string);
    let pdf = common::sized_page(content, (100.0, 100.0), "/Annots [6 0 R]", "", &annotations);
    let mut editor = DocumentEditor::from_bytes(pdf).expect("editor");
    assert_eq!(editor.replace_page_text(0, "Old", "New").expect("replaced"), 1);
    editor.flatten_page_annotations(0).expect("flattened");
    editor
        .erase_region(0, [10.0, 40.0, 50.0, 80.0])
        .expect("erased");
    let saved = editor.save_to_bytes().expect("saved");
    let document = PdfDocument::from_bytes(saved.clone()).expect("document");
    assert_eq!(document.extract_text(0).expect("text"), "New");
    let picture = drawn(saved);
    let at = |x: usize, y: usize| picture[((99 - y) * 100 + x) * 4..][..3].to_vec();
    assert_eq!(at(70, 70), [255, 0, 0], "the annotation");
    assert_eq!(at(30, 60), [255, 255, 255], "the cover");
}
