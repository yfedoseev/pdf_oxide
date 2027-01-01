//! A page tree root of `/Type /Page`, or with neither `/Type` nor `/Kids`, is
//! opened as the document's page. A save wrote the page and the new root under
//! the root's one number, so that the tree named itself, and its `/Count` was
//! read as that of the page.

use std::collections::HashMap;

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::{PdfDocument, RedactionOptions};

/// A document whose catalog names object 2, with the entries `root`, as its page
/// tree. `more` are the objects from number 5 on.
fn document(root: &str, more: &[&str]) -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (The only page) Tj ET";
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /OpenAction [2 0 R /Fit] >>".to_string(),
        format!(
            "<< {root} /MediaBox [0 0 612 792] /Contents 3 0 R \
             /Resources << /Font << /F1 4 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    objects.extend(more.iter().map(|object| object.to_string()));
    let mut pdf = String::from("%PDF-1.7\n");
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.push_str(&format!("{} 0 obj\n{object}\nendobj\n", i + 1));
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.push_str(&format!("xref\n0 {size}\n0000000000 65535 f \n"));
    for offset in offsets {
        pdf.push_str(&format!("{offset:010} 00000 n \n"));
    }
    pdf.push_str(&format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"));
    pdf.into_bytes()
}

/// The text of the pages of a saved document, once its page tree is seen to be
/// one: a root without a page's entries, over the page that `/OpenAction` names.
fn read(pdf: Vec<u8>, password: Option<&[u8]>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    if let Some(password) = password {
        assert!(doc.authenticate(password).unwrap());
    }
    let catalog = doc.catalog().unwrap();
    let catalog = catalog.as_dict().unwrap();
    let action = catalog["OpenAction"].as_array().unwrap();
    let page = &action[0];
    let expected = Object::Dictionary(HashMap::from([
        ("Type".to_string(), Object::Name("Pages".to_string())),
        ("Kids".to_string(), Object::Array(vec![page.clone()])),
        ("Count".to_string(), Object::Integer(1)),
    ]));
    let root = &catalog["Pages"];
    assert_eq!(doc.load_object(root.as_reference().unwrap()).unwrap(), expected);

    let page = doc.load_object(page.as_reference().unwrap()).unwrap();
    let page = page.as_dict().unwrap();
    assert_eq!(page["Type"], Object::Name("Page".to_string()));
    assert_eq!(&page["Parent"], root);
    assert_eq!((page.get("Kids"), page.get("Count")), (None, None));

    let pages = 0..doc.page_count().unwrap();
    pages.map(|page| doc.extract_text(page).unwrap()).collect()
}

#[test]
fn test_a_root_that_is_the_page_is_saved_under_a_root_of_its_own() {
    let expected = ["The only page"];
    for root in [
        "",
        "/Count 5",
        "/Type /Page",
        "/Type /Page /Count 5",
        "/Type /Page /Kids null",
        "/Type /Page /Kids []",
        "/Type /Page /Kids [2 0 R 9 0 R]",
    ] {
        let pdf = document(root, &[]);
        let source = PdfDocument::from_bytes(pdf.clone()).unwrap();
        assert_eq!(source.extract_text(0).unwrap(), "The only page", "{root:?} before");

        let mut editor = DocumentEditor::from_bytes(pdf.clone()).unwrap();
        let saved = editor.save_to_bytes().unwrap();
        assert_eq!(read(saved.clone(), None), expected, "{root:?} saved");
        assert_eq!(read(editor.save_to_bytes().unwrap(), None), expected, "{root:?} saved twice");

        let mut again = DocumentEditor::from_bytes(saved).unwrap();
        assert_eq!(read(again.save_to_bytes().unwrap(), None), expected, "{root:?} opened again");

        let mut editor = DocumentEditor::from_bytes(pdf.clone()).unwrap();
        let extracted = editor.extract_pages_to_bytes(&[0]).unwrap();
        assert_eq!(read(extracted, None), expected, "{root:?} as an extracted page");

        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        let encryption =
            EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
        let encrypted = editor
            .save_to_bytes_with_options(SaveOptions::with_encryption(encryption))
            .unwrap();
        assert_eq!(read(encrypted, Some(b"user")), expected, "{root:?} encrypted");
    }
}

/// The reader goes by the wrong `/Type`, so the page below is not opened, and a
/// save would leave it out without a word.
#[test]
fn test_a_root_that_is_named_a_page_over_another_one_is_not_saved() {
    let root = "/Type /Page /Kids [5 0 R] /Count 1";
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R >>";
    let mut editor = DocumentEditor::from_bytes(document(root, &[page])).unwrap();
    assert_eq!(
        editor.save_to_bytes().unwrap_err().to_string(),
        "Invalid PDF: the page tree root 2 0 R is a /Page over other pages, which are not \
         read; the page tree cannot be written"
    );
}

/// Nothing stands above such a page, so all that it shows is known.
#[test]
fn test_a_root_that_is_the_page_is_redacted() {
    let mut editor = DocumentEditor::from_bytes(document("/Type /Page", &[])).unwrap();
    editor
        .add_redaction(0, [60.0, 690.0, 300.0, 720.0], None)
        .unwrap();
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!((doc.page_count().unwrap(), doc.extract_text(0).unwrap().as_str()), (1, ""));
    let objects = (1..20).filter_map(|number| doc.load_object(ObjectRef::new(number, 0)).ok());
    let streams = objects.filter_map(|object| object.decode_stream_data().ok());
    let streams: Vec<_> = streams.collect();
    assert!(!streams.is_empty());
    for stream in streams {
        let stream = String::from_utf8_lossy(&stream).into_owned();
        assert!(!stream.contains("The only page"), "{stream}");
    }
}
