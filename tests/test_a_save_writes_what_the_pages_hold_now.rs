//! A full save writes what the pages hold after the edits of the session, and nothing of
//! what they held before: each page with a content and attributes of its own, and, with
//! garbage collection, no object that only the source's pages named (ISO 32000-1:2008
//! §7.5.4, §7.7.3.4, §7.8.2).

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::elements::{FontSpec, TextContent, TextStyle};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

fn pdf(bodies: &[Vec<u8>]) -> Vec<u8> {
    let objects: Vec<(u32, u16, Vec<u8>)> = (1..)
        .zip(bodies)
        .map(|(id, b)| (id, 0, b.clone()))
        .collect();
    build_pdf_from_objects(&objects)
}

fn collected() -> SaveOptions {
    SaveOptions {
        garbage_collect: true,
        compress: false,
        ..SaveOptions::full_rewrite()
    }
}

fn saved(editor: &mut DocumentEditor) -> Vec<u8> {
    editor
        .save_to_bytes_with_options(collected())
        .expect("save")
}

/// How often `text` stands in the file, which has no compressed stream.
fn count(bytes: &[u8], text: &str) -> usize {
    bytes
        .windows(text.len())
        .filter(|w| *w == text.as_bytes())
        .count()
}

const CATALOG: &[u8] = b"<< /Type /Catalog /Pages 2 0 R >>";
const PAGES: &[u8] = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
const FONT: &[u8] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";

/// A page with a note whose appearance draws in a font of its own.
fn annotated() -> Vec<u8> {
    pdf(&[
        CATALOG.to_vec(),
        PAGES.to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources << >> \
          /Annots [5 0 R] >>"
            .to_vec(),
        stream_body("", b"0 0 10 10 re f"),
        b"<< /Type /Annot /Subtype /FreeText /Rect [20 20 120 40] /Contents (what the note says) \
          /DA (/F1 10 Tf) /AP << /N 6 0 R >> /RC 8 0 R >>"
            .to_vec(),
        stream_body(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 20] /Resources << /Font << /F1 7 0 R >> >>",
            b"BT /F1 10 Tf 2 5 Td (drawn) Tj ET",
        ),
        FONT.to_vec(),
        stream_body("", b"what the note says at length"),
    ])
}

#[test]
fn test_a_collected_save_has_nothing_of_a_flattened_annotation_but_what_it_draws() {
    let mut editor = DocumentEditor::from_bytes(annotated()).expect("open");
    let before = saved(&mut editor);
    assert_eq!(count(&before, "what the note says"), 2);
    editor.flatten_all_annotations().expect("flatten");
    let after = saved(&mut editor);
    assert_eq!(count(&after, "what the note says"), 0);
    let document = PdfDocument::from_bytes(after).expect("reopen");
    assert_eq!(document.extract_text(0).expect("text"), "drawn");
    let fonts: Vec<String> = document
        .extract_spans(0)
        .expect("spans")
        .iter()
        .map(|span| span.font_name.clone())
        .collect();
    assert_eq!(fonts, ["Helvetica"]);
}

#[test]
fn test_a_collected_save_has_no_value_of_a_form_that_was_flattened() {
    let bytes = pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_vec(),
        PAGES.to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources << >> \
          /Annots [6 0 R] >>"
            .to_vec(),
        stream_body("", b"0 0 10 10 re f"),
        b"<< /FT /Tx /T (name) /V (what was entered) /Kids [6 0 R] >>".to_vec(),
        b"<< /Type /Annot /Subtype /Widget /Parent 5 0 R /Rect [20 20 120 40] /AP << /N 7 0 R >> >>"
            .to_vec(),
        stream_body(
            "/Type /XObject /Subtype /Form /BBox [0 0 100 20] /Resources << /Font << /F1 8 0 R >> >>",
            b"BT /F1 10 Tf 2 5 Td (shown) Tj ET",
        ),
        FONT.to_vec(),
    ]);
    let mut editor = DocumentEditor::from_bytes(bytes).expect("open");
    assert_eq!(count(&saved(&mut editor), "(what was entered)"), 1);
    editor.flatten_forms().expect("flatten");
    let after = saved(&mut editor);
    assert_eq!(count(&after, "(what was entered)"), 0);
    let document = PdfDocument::from_bytes(after).expect("reopen");
    assert_eq!(document.extract_text(0).expect("text"), "shown");
}

/// The tree a page is put in may have attributes for the pages that were in it, which are
/// not the other page's (§7.7.3.4).
#[test]
fn test_a_merged_page_does_not_inherit_from_the_tree_it_is_put_in() {
    let target = pdf(&[
        CATALOG.to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 50 50] /CropBox [5 5 45 45] \
          /Rotate 90 /Resources << /Font << /F1 4 0 R >> >> >>"
            .to_vec(),
        b"<< /Type /Page /Parent 2 0 R >>".to_vec(),
        FONT.to_vec(),
    ]);
    let source = |page: &str| {
        pdf(&[
            CATALOG.to_vec(),
            PAGES.to_vec(),
            format!("<< /Type /Page /Parent 2 0 R {page} >>").into_bytes(),
        ])
    };
    let attributes = |bytes: Vec<u8>, page: usize| -> [Option<Object>; 4] {
        let document = PdfDocument::from_bytes(bytes).expect("open");
        let page = document.get_page(page).expect("page");
        let page = page.as_dict().expect("dictionary");
        ["MediaBox", "CropBox", "Rotate", "Resources"]
            .map(|key| Some(document.resolve_object(page.get(key)?).expect("value")))
    };
    let numbers = |all: [i64; 4]| Object::Array(all.map(Object::Integer).to_vec());
    let none = || Some(Object::Dictionary(Default::default()));
    for (page, expected) in [
        (
            "/MediaBox [0 0 300 300]",
            [
                Some(numbers([0, 0, 300, 300])),
                Some(numbers([0, 0, 300, 300])),
                Some(Object::Integer(0)),
                none(),
            ],
        ),
        (
            "/MediaBox [0 0 300 300] /CropBox [1 1 9 9] /Rotate 180",
            [
                Some(numbers([0, 0, 300, 300])),
                Some(numbers([1, 1, 9, 9])),
                Some(Object::Integer(180)),
                none(),
            ],
        ),
        (
            "",
            [
                Some(numbers([0, 0, 612, 792])),
                Some(numbers([0, 0, 612, 792])),
                Some(Object::Integer(0)),
                none(),
            ],
        ),
    ] {
        let mut editor = DocumentEditor::from_bytes(target.clone()).expect("open");
        editor.merge_from_bytes(&source(page)).expect("merge");
        let bytes = saved(&mut editor);
        assert_eq!(attributes(bytes.clone(), 1), expected, "{page}");
        assert_eq!(attributes(bytes, 0), attributes(target.clone(), 0), "{page}");
    }
}

/// Two pages draw one content stream; an image that is moved on one of them stays where it
/// was on the other.
#[test]
fn test_an_image_moved_on_one_page_stays_on_the_page_that_shares_its_content() {
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 5 0 R \
                /Resources << /XObject << /Im 6 0 R >> >> >>";
    let content = b"q 40 0 0 40 10 10 cm /Im Do Q";
    let bytes = pdf(&[
        CATALOG.to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec(),
        page.as_bytes().to_vec(),
        page.as_bytes().to_vec(),
        stream_body("", content),
        stream_body(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 \
             /ColorSpace /DeviceGray",
            b"x",
        ),
    ]);
    let moved = "q\n40.000000 0.000000 0.000000 40.000000 70.000000 80.000000 cm\n/Im Do\nQ\n";
    for changed in [0, 1] {
        let mut editor = DocumentEditor::from_bytes(bytes.clone()).expect("open");
        editor
            .reposition_image(changed, "Im", 70.0, 80.0)
            .expect("move");
        let document = PdfDocument::from_bytes(saved(&mut editor)).expect("reopen");
        let drawn = |page| {
            let content = document.get_page_content_data(page).expect("content");
            String::from_utf8(content).expect("text")
        };
        let mut expected = [
            "q 40 0 0 40 10 10 cm /Im Do Q",
            "q 40 0 0 40 10 10 cm /Im Do Q",
        ];
        expected[changed] = moved;
        assert_eq!([drawn(0).trim(), drawn(1).trim()], expected.map(str::trim), "{changed}");
    }
}

fn label(text: &str, y: f32) -> TextContent {
    TextContent::new(
        text,
        Rect::new(50.0, y, 80.0, 12.0),
        FontSpec::new("Helvetica", 12.0),
        TextStyle::default(),
    )
}

/// A page that is saved, changed and saved again is as it was saved last; what another
/// edit of the same page added stays.
#[test]
fn test_a_page_saved_again_is_saved_as_it_is_last() {
    let bytes = pdf(&[
        CATALOG.to_vec(),
        PAGES.to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << \
          /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_body("", b"BT /F1 12 Tf 50 700 Td (First) Tj 0 -50 Td (Second) Tj ET"),
        FONT.to_vec(),
    ]);
    let mut editor = DocumentEditor::from_bytes(bytes).expect("open");
    let mut other = editor.get_page(0).expect("page");
    other.add_text(label("Other", 500.0));
    editor.save_page(other).expect("save");

    let mut page = editor.get_page(0).expect("page");
    let first = page.find_text(|text| text.text() == "First")[0].id();
    page.set_text(first, "Changed").expect("set");
    let gone = page.add_text(label("Gone", 400.0));
    page.add_text(label("Kept", 300.0));
    editor.save_page(page.clone()).expect("save");
    assert!(page.remove_element(gone));
    page.set_text(first, "Again").expect("set");
    page.add_text(label("Late", 200.0));
    for _ in 0..2 {
        editor.save_page(page.clone()).expect("save again");
    }

    let document = PdfDocument::from_bytes(saved(&mut editor)).expect("reopen");
    let mut words: Vec<String> = document
        .extract_words(0)
        .expect("words")
        .into_iter()
        .map(|word| word.text)
        .collect();
    words.sort();
    assert_eq!(words, ["Again", "Kept", "Late", "Other", "Second"]);
}
