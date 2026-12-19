//! A multi-language text array gives the text in the document's language.
//!
//! ISO 32000-1 §14.9.2.4: a text entry such as `/Alt` may be an array of
//! language/text pairs, `[(en-US) (A chart) (fr) (Un graphique)]`. It was read
//! only as a string, so an array gave no alternate text at all. The text for
//! the document's `/Lang` is chosen — an exact match, then one of the same
//! primary language — and the first text when none matches.

mod common;

use pdf_oxide::PdfDocument;

fn tagged_pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    common::obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /Lang (fr-CA) /MarkInfo << /Marked true >> /StructTreeRoot 5 0 R >>",
    );
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(&mut buf, &mut off, 5, "<< /Type /StructTreeRoot /K [6 0 R 7 0 R] >>");
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /StructElem /S /Figure /P 5 0 R /Pg 3 0 R \
         /Alt [(en-US) (A chart) (fr) (Un graphique)] >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /StructElem /S /Figure /P 5 0 R /Pg 3 0 R \
         /Alt [(en) (A photo) (de) (Ein Foto)] >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

fn alt_texts() -> Vec<Option<String>> {
    let doc = PdfDocument::from_bytes(tagged_pdf()).unwrap();
    let tree = doc.structure_tree().unwrap().expect("tagged");
    tree.root_elements
        .iter()
        .map(|e| e.alt_text.clone())
        .collect()
}

#[test]
fn test_alternate_text_is_given_in_the_documents_language() {
    assert_eq!(alt_texts()[0].as_deref(), Some("Un graphique"));
}

/// **The control.** With no text in the document's language, the first one.
#[test]
fn test_alternate_text_without_the_documents_language_is_the_first() {
    assert_eq!(alt_texts()[1].as_deref(), Some("A photo"));
}
