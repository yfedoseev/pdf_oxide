//! A save refuses a damaged page tree only when a page the reader can open
//! would be lost or written wrong; other damage is repaired and saved.
//!
//! The refusals in `test_save_refuses_a_page_tree_root_it_cannot_read.rs`
//! stop a save from silently dropping a page. Damage that loses nothing is
//! a different case: the writer already repaired it, and refusing it would
//! stop a document that saved before from saving at all. A `/Count` larger
//! than the leaves below it, a kid naming a missing object, and an empty
//! page tree root without `/Kids` are each saved here.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A document with a classic cross-reference table over `objects`, numbered
/// from 1; object 1 is the catalog.
fn document(objects: &[&[u8]]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn text_stream(text: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET");
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

const PAGE_RESOURCES: &str = "/MediaBox [0 0 612 792] /Resources << /Font << /F1 9 0 R >> >>";
const FONT: &[u8] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";

fn save(bytes: Vec<u8>) -> PdfDocument {
    let saved = DocumentEditor::from_bytes(bytes)
        .expect("edits")
        .save_to_bytes()
        .unwrap_or_else(|e| panic!("the save is refused: {e}"));
    PdfDocument::from_bytes(saved).expect("the saved file opens")
}

#[test]
fn test_a_stale_count_one_level_down_is_repaired_on_save() {
    // The root's kid claims three pages and holds two.
    let page = |text_obj: u32| {
        format!("<< /Type /Page /Parent 3 0 R {PAGE_RESOURCES} /Contents {text_obj} 0 R >>")
            .into_bytes()
    };
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 3 >>",
        b"<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 5 0 R] /Count 3 >>",
        &page(6),
        &page(7),
        &text_stream("First page"),
        &text_stream("Second page"),
        b"null",
        FONT,
    ]);
    let reread = save(bytes);
    assert_eq!(reread.page_count().expect("has a page count"), 2, "the empty slot is dropped");
    assert!(reread.extract_text(0).unwrap().contains("First page"));
    assert!(reread.extract_text(1).unwrap().contains("Second page"));
}

#[test]
fn test_a_kid_naming_a_missing_object_does_not_stop_the_save() {
    // Object 10 is not in the file; a reference to it is null (§7.3.10).
    let page = format!("<< /Type /Page /Parent 2 0 R {PAGE_RESOURCES} /Contents 4 0 R >>");
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 10 0 R] /Count 2 >>",
        page.as_bytes(),
        &text_stream("Kept page"),
        b"null",
        b"null",
        b"null",
        b"null",
        FONT,
    ]);
    let reread = save(bytes);
    assert!(reread.extract_text(0).unwrap().contains("Kept page"));
}

#[test]
fn test_an_empty_page_tree_root_without_kids_saves() {
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 0 >>",
    ]);
    let reread = save(bytes);
    assert_eq!(reread.page_count().expect("has a page count"), 0);
}

#[test]
fn test_a_kid_whose_type_is_an_indirect_catalog_name_is_refused() {
    // The kid's /Type is a reference to the name /Catalog: read through, it
    // is not a page, and the save does not write it as one.
    let page = format!("<< /Type 4 0 R /Parent 2 0 R {PAGE_RESOURCES} /Contents 5 0 R >>");
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        page.as_bytes(),
        b"/Catalog",
        &text_stream("Not a page"),
        b"null",
        b"null",
        b"null",
        FONT,
    ]);
    let err = DocumentEditor::from_bytes(bytes)
        .expect("edits")
        .save_to_bytes()
        .expect_err("a kid that is not a page is not written");
    assert!(err.to_string().contains("not a page"), "{err}");
}

#[test]
fn test_a_root_listing_itself_as_its_kid_saves_without_the_slot() {
    // The root's only kid is the root: a cycle, which the walk does not
    // follow, so `/Count 1` counts a slot no page fills.
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [2 0 R] /Count 1 >>",
    ]);
    let original = PdfDocument::from_bytes(bytes.clone()).expect("opens");
    assert!(original.extract_text(0).is_err(), "the counted page does not open");
    let reread = save(bytes);
    assert_eq!(reread.page_count().expect("has a page count"), 0);
}

#[test]
fn test_a_kid_that_is_not_the_page_the_reader_reads_is_refused() {
    // The root's /Type is not /Pages, so the reader's walk refuses the tree
    // and finds the page by scanning: object 4, the first /Type /Page in the
    // file. The tree's kid is object 3, a page-shaped dictionary with other
    // contents; written as the page, it would replace the text the reader read.
    let kid = format!("<< /Parent 2 0 R {PAGE_RESOURCES} /Contents 6 0 R >>");
    let page = format!("<< /Type /Page /Parent 2 0 R {PAGE_RESOURCES} /Contents 5 0 R >>");
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pagesx /Kids [3 0 R] /Count 1 >>",
        kid.as_bytes(),
        page.as_bytes(),
        &text_stream("Read text"),
        &text_stream("Other text"),
        b"null",
        b"null",
        FONT,
    ]);
    let original = PdfDocument::from_bytes(bytes.clone()).expect("opens");
    let text = original.extract_text(0).expect("the page reads");
    assert!(text.contains("Read text"), "{text:?}");

    match DocumentEditor::from_bytes(bytes)
        .expect("edits")
        .save_to_bytes()
    {
        Err(e) => assert!(e.to_string().contains("page tree"), "{e}"),
        Ok(saved) => {
            let reread = PdfDocument::from_bytes(saved).expect("the saved file opens");
            assert_eq!(
                reread.extract_text(0).ok().as_deref(),
                Some(text.as_str()),
                "the saved page reads as the page the reader read"
            );
        },
    }
}

#[test]
fn test_a_kid_that_is_not_a_dictionary_is_refused_when_the_reader_opens_a_page_there() {
    // The tree's kid is null, and the reader, which cannot walk a root whose
    // /Type is not /Pages, opens object 4 by scanning; written as found, the
    // null kid would lose that page.
    let page = format!("<< /Type /Page /Parent 2 0 R {PAGE_RESOURCES} /Contents 5 0 R >>");
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pagesx /Kids [3 0 R] /Count 1 >>",
        b"null",
        page.as_bytes(),
        &text_stream("Scanned page"),
        b"null",
        b"null",
        b"null",
        FONT,
    ]);
    let original = PdfDocument::from_bytes(bytes.clone()).expect("opens");
    assert!(original
        .extract_text(0)
        .expect("the page reads")
        .contains("Scanned page"));

    match DocumentEditor::from_bytes(bytes)
        .expect("edits")
        .save_to_bytes()
    {
        Err(e) => assert!(e.to_string().contains("page 0"), "the refusal names the page: {e}"),
        Ok(saved) => {
            let reread = PdfDocument::from_bytes(saved).expect("the saved file opens");
            let text = reread.extract_text(0);
            assert!(
                text.as_deref().is_ok_and(|t| t.contains("Scanned page")),
                "the page the reader opened is lost: {text:?}"
            );
        },
    }
}

fn page(parent: u32, contents: u32) -> Vec<u8> {
    format!("<< /Type /Page /Parent {parent} 0 R {PAGE_RESOURCES} /Contents {contents} 0 R >>")
        .into_bytes()
}

#[test]
fn test_a_stale_count_in_the_middle_of_the_tree_is_repaired_on_save() {
    // The first of two intermediate nodes claims two pages and holds one, so
    // the reader numbers its pages 0 and 2 and slot 1 is empty.
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 3 >>",
        b"<< /Type /Pages /Parent 2 0 R /Kids [5 0 R] /Count 2 >>",
        b"<< /Type /Pages /Parent 2 0 R /Kids [6 0 R] /Count 1 >>",
        &page(3, 7),
        &page(4, 8),
        &text_stream("First page"),
        &text_stream("Second page"),
        FONT,
    ]);
    let reread = save(bytes);
    assert_eq!(reread.page_count().expect("has a page count"), 2, "the empty slot is dropped");
    assert!(reread.extract_text(0).unwrap().contains("First page"));
    assert!(reread.extract_text(1).unwrap().contains("Second page"));
}

#[test]
fn test_many_stale_slots_are_dropped_with_one_warning() {
    // A node claims 50 pages and holds two. The reader believes a /Count no
    // larger than the file's object count, so the file has filler objects.
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 50 >>".to_vec(),
        b"<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 5 0 R] /Count 50 >>".to_vec(),
        page(3, 6),
        page(3, 7),
        text_stream("First page"),
        text_stream("Second page"),
        b"null".to_vec(),
        FONT.to_vec(),
    ];
    objects.resize(64, b"null".to_vec());
    let bodies: Vec<&[u8]> = objects.iter().map(Vec::as_slice).collect();
    let bytes = document(&bodies);
    let original = PdfDocument::from_bytes(bytes.clone()).expect("opens");
    assert_eq!(original.page_count().expect("has a page count"), 50, "the reader counts 50");

    let mut editor = DocumentEditor::from_bytes(bytes).expect("edits");
    let saved = editor.save_to_bytes().expect("saves");
    let about_slots = editor
        .flatten_warnings()
        .iter()
        .filter(|w| w.contains("page tree counts"))
        .count();
    assert_eq!(
        about_slots,
        1,
        "one warning for all the dropped slots: {:?}",
        editor.flatten_warnings()
    );
    let reread = PdfDocument::from_bytes(saved).expect("the saved file opens");
    assert_eq!(reread.page_count().expect("has a page count"), 2);
    assert!(reread.extract_text(1).unwrap().contains("Second page"));
}

#[test]
fn test_a_kid_without_contents_is_not_saved_in_place_of_a_different_scanned_page() {
    // Neither the kid nor the page the reader finds by scanning has
    // /Contents, but they are different pages: the scanned one is Letter
    // size, the kid a 100-point square.
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pagesx /Kids [3 0 R] /Count 1 >>",
        b"<< /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
    ]);
    let original = PdfDocument::from_bytes(bytes.clone()).expect("opens");
    let read = original.get_page_media_box(0).expect("the page opens");
    assert_eq!(read, (0.0, 0.0, 612.0, 792.0), "the reader opens the scanned page");

    match DocumentEditor::from_bytes(bytes)
        .expect("edits")
        .save_to_bytes()
    {
        Err(e) => assert!(e.to_string().contains("page 0"), "the refusal names the page: {e}"),
        Ok(saved) => {
            let reread = PdfDocument::from_bytes(saved).expect("the saved file opens");
            assert_eq!(
                reread.get_page_media_box(0).ok(),
                Some(read),
                "the saved page is the page the reader opened"
            );
        },
    }
}

#[test]
fn test_a_root_walked_as_a_leaf_with_no_page_to_open_saves_without_the_slot() {
    let bytes = document(&[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 >>",
    ]);
    let original = PdfDocument::from_bytes(bytes.clone()).expect("opens");
    assert!(original.get_page(0).is_err(), "no page opens");
    let reread = save(bytes);
    assert_eq!(reread.page_count().expect("has a page count"), 0);
}
