//! The strings of an encrypted document are encrypted (ISO 32000-1 §7.6.2):
//! read before the document is opened with its password, an outline title,
//! an annotation's text, a form field's value, a page label's prefix and the
//! document information came back as encrypted bytes passed off as text.
//! Each of those reads now refuses a locked document with the encryption
//! error, and returns the plain values once it is authenticated.
#![cfg(not(feature = "fips"))]

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::extractors::{FieldValue, FormExtractor, PageLabelExtractor, XmpExtractor};
use pdf_oxide::{Error, PdfDocument};

const PASSWORD: &str = "user-secret";

const XMP: &str = "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
<rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\
<dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">Packet title</rdf:li></rdf:Alt></dc:title>\
</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>";

/// One page with an outline entry, a text annotation, a filled text field,
/// page labels with a prefix, an /Info title and an XMP packet, all plain.
fn plain_document() -> Vec<u8> {
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R /AcroForm << /Fields [8 0 R] >> \
         /PageLabels << /Nums [0 << /S /D /P (Part-) >>] >> /Metadata 10 0 R \
         /StructTreeRoot 11 0 R /MarkInfo << /Marked true >> >>"
            .into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [7 0 R 8 0 R 12 0 R] \
         /Contents 4 0 R >>"
            .into(),
        "<< /Length 0 >>\nstream\n\nendstream".into(),
        "<< /Type /Outlines /First 6 0 R /Last 6 0 R /Count 1 >>".into(),
        "<< /Title (Chapter heading) /Parent 5 0 R /Dest [3 0 R /Fit] >>".into(),
        "<< /Type /Annot /Subtype /Text /Rect [10 10 30 30] /Contents (Note text) >>".into(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (Field value) \
         /Rect [100 100 200 120] /P 3 0 R >>"
            .into(),
        "<< /Title (Info title) >>".into(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{XMP}\nendstream",
            XMP.len()
        ),
        "<< /Type /StructTreeRoot /K [] >>".into(),
        "<< /Type /Annot /Subtype /Redact /Rect [300 300 400 320] /IC [0 0 0] >>".into(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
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
            "trailer\n<< /Size {} /Root 1 0 R /Info 9 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn locked_document() -> Vec<u8> {
    encrypted_with(PASSWORD)
}

fn encrypted_with(user_password: &str) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(plain_document()).expect("open");
    let config = EncryptionConfig::new(user_password, "owner-secret")
        .with_algorithm(EncryptionAlgorithm::Aes256);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("encrypt")
}

fn refused<T: std::fmt::Debug>(read: pdf_oxide::Result<T>, what: &str) {
    match read {
        Err(Error::EncryptedPdf) => {},
        other => {
            panic!("{what} on a locked document: expected the encryption error, got {other:?}")
        },
    }
}

#[test]
fn test_a_locked_document_refuses_each_string_read() {
    let doc = PdfDocument::from_bytes(locked_document()).expect("parse");
    assert!(doc.is_encrypted());
    refused(doc.get_outline(), "the outline");
    refused(doc.get_annotations(0), "the annotations");
    refused(FormExtractor::extract_fields(&doc), "the form fields");
    refused(PageLabelExtractor::extract(&doc), "the page labels");
    refused(doc.document_info(), "the document information");
    refused(XmpExtractor::extract(&doc), "the XMP metadata");
}

#[test]
fn test_a_locked_document_still_answers_what_is_not_a_string() {
    // Whether it is tagged, and how many redactions are queued on a page,
    // are no encrypted strings.
    let bytes = locked_document();
    let doc = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    assert!(doc.has_structure_tree(), "a locked tagged document said it is untagged");
    let mut editor = DocumentEditor::from_bytes(bytes).expect("open");
    assert_eq!(editor.redaction_count(0).expect("the redaction count"), 1);
}

#[test]
fn test_an_authenticated_document_reads_its_strings_as_text() {
    let doc = PdfDocument::from_bytes(locked_document()).expect("parse");
    assert!(doc.authenticate(PASSWORD.as_bytes()).expect("authenticate"));
    let outline = doc.get_outline().expect("outline").expect("an outline");
    assert_eq!(outline[0].title, "Chapter heading");
    let annotations = doc.get_annotations(0).expect("annotations");
    assert!(annotations
        .iter()
        .any(|a| a.contents.as_deref() == Some("Note text")));
    let fields = FormExtractor::extract_fields(&doc).expect("fields");
    assert!(fields
        .iter()
        .any(|f| matches!(&f.value, FieldValue::Text(v) if v == "Field value")));
    let labels = PageLabelExtractor::extract(&doc).expect("labels");
    assert_eq!(labels[0].prefix.as_deref(), Some("Part-"));
    assert_eq!(doc.document_info().expect("info").title.as_deref(), Some("Info title"));
    let xmp = XmpExtractor::extract(&doc)
        .expect("xmp")
        .expect("an XMP packet");
    assert_eq!(xmp.dc_title.as_deref(), Some("Packet title"));
}

#[test]
fn test_a_document_with_an_empty_user_password_reads_its_strings_without_one() {
    // An empty user password opens the document by itself (§7.6.4.3.2).
    let doc = PdfDocument::from_bytes(encrypted_with("")).expect("parse");
    assert!(doc.is_encrypted());
    assert_eq!(doc.get_outline().unwrap().unwrap()[0].title, "Chapter heading");
    assert_eq!(doc.document_info().unwrap().title.as_deref(), Some("Info title"));
}

#[test]
fn test_unreadable_encryption_fails_with_its_own_error_not_a_password_prompt() {
    // An /Encrypt this crate cannot use can never be unlocked by a password:
    // its reads fail closed, with the encryption's own error.
    let plain = String::from_utf8(plain_document()).unwrap();
    for encrypt in [
        // A security handler this crate does not have.
        "<< /Filter /NoSuchHandler /V 9 >>",
        // The standard handler with a version and revision it does not know.
        "<< /Filter /Standard /V 9 /R 9 /O <00> /U <00> /P -4 >>",
    ] {
        let broken = plain.replace(
            "/Info 9 0 R >>",
            &format!("/Info 9 0 R /Encrypt {encrypt} /ID [<00> <00>] >>"),
        );
        let doc = PdfDocument::from_bytes(broken.into_bytes()).expect("parse");
        let error = doc
            .get_outline()
            .expect_err("the outline of a document with unreadable encryption");
        assert!(
            !matches!(error, Error::EncryptedPdf),
            "{encrypt}: reported as locked: {error:?}"
        );
        assert!(
            !error.to_string().contains("authenticate("),
            "{encrypt}: asks for a password: {error}"
        );
    }
}

#[test]
fn test_reading_a_locked_document_first_does_not_spoil_the_reads_after_authenticating() {
    // A read refused while locked must leave nothing cached that a later,
    // authenticated read would return.
    let doc = PdfDocument::from_bytes(locked_document()).expect("parse");
    let _ = doc.get_outline();
    let _ = doc.get_annotations(0);
    let _ = doc.document_info();
    assert!(doc.authenticate(PASSWORD.as_bytes()).expect("authenticate"));
    assert_eq!(doc.get_outline().unwrap().unwrap()[0].title, "Chapter heading");
    assert_eq!(doc.document_info().unwrap().title.as_deref(), Some("Info title"));
}

#[test]
fn test_the_c_interface_refuses_a_locked_documents_information_and_outline() {
    use pdf_oxide::ffi;
    let bytes = locked_document();
    let mut code = 0;
    let doc = ffi::pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut code);
    assert_eq!(code, 0);
    assert!(!doc.is_null());

    // Code 1 is the C interface's code for a document its key does not
    // open, as for a wrong password.
    let mut code = 0;
    let info = ffi::pdf_document_get_info_json(doc, &mut code);
    assert!(info.is_null(), "a locked document's information came back");
    assert_eq!(code, 1, "a locked document's information read");

    // Whether it is tagged needs no key.
    assert!(ffi::pdf_document_has_structure_tree(doc));

    let mut code = 0;
    let outline = ffi::pdf_document_get_outline(doc, &mut code);
    assert!(outline.is_null(), "a locked document's outline came back");
    assert_eq!(code, 1, "a locked document's outline read");

    ffi::pdf_document_free(doc);
}

#[test]
fn test_a_null_structure_root_is_no_structure_tree() {
    // A null value is an absent one (§7.3.9): such a document is untagged.
    // (The replacement keeps the length, so every offset stays right.)
    let plain = String::from_utf8(plain_document()).unwrap();
    let untagged = plain.replace("/StructTreeRoot 11 0 R", "/StructTreeRoot null  ");
    let doc = PdfDocument::from_bytes(untagged.into_bytes()).expect("parse");
    assert!(!doc.has_structure_tree());
}

#[test]
fn test_a_destructive_redaction_of_unreadable_encryption_fails_with_its_own_error() {
    // Redacting rewrites page content from the source, which a document
    // whose encryption cannot be set up cannot give: it is refused before any
    // page changes, with that encryption's error, not a password prompt.
    let plain = String::from_utf8(plain_document()).unwrap();
    let broken = plain.replace(
        "/Info 9 0 R >>",
        "/Info 9 0 R /Encrypt << /Filter /Standard /V 9 /R 9 /O <00> /U <00> /P -4 >> /ID [<00> <00>] >>",
    );
    let mut editor = DocumentEditor::from_bytes(broken.into_bytes()).expect("open");
    let error = editor
        .apply_redactions_destructive(Default::default())
        .expect_err("redacted a source whose encryption cannot be set up");
    assert!(!matches!(error, Error::EncryptedPdf), "reported as locked: {error:?}");
    assert!(!error.to_string().contains("authenticate("), "asks for a password: {error}");
}

#[test]
fn test_an_encrypt_entry_that_names_no_object_is_no_encryption() {
    // A reference to an object that does not exist is null, and a null
    // /Encrypt is an absent one (§7.3.9): the document is not encrypted, and
    // its strings read as they are.
    let plain = String::from_utf8(plain_document()).unwrap();
    let dangling = plain.replace("/Info 9 0 R >>", "/Info 9 0 R /Encrypt 99 0 R >>");
    let doc = PdfDocument::from_bytes(dangling.into_bytes()).expect("parse");
    assert!(!doc.is_encrypted());
    assert_eq!(doc.get_outline().unwrap().unwrap()[0].title, "Chapter heading");
    assert_eq!(doc.document_info().unwrap().title.as_deref(), Some("Info title"));

    let null = plain.replace("/Info 9 0 R >>", "/Info 9 0 R /Encrypt null >>");
    let doc = PdfDocument::from_bytes(null.into_bytes()).expect("parse");
    assert!(!doc.is_encrypted());
    assert_eq!(doc.get_outline().unwrap().unwrap()[0].title, "Chapter heading");
}

#[test]
fn test_an_encryption_dictionary_that_does_not_parse_is_refused_not_read_as_plain() {
    // The file has the object, but its body is broken (an unterminated
    // string, kept to the same length so every offset stays right): that is
    // no absence of encryption, so the reads fail with their own error.
    let plain = String::from_utf8(plain_document()).unwrap();
    let broken = plain
        .replace("<< /Title (Info title) >>", "<< /Filter /Standard /O <")
        .replace("/Info 9 0 R >>", "/Info 9 0 R /Encrypt 9 0 R >>");
    let doc = PdfDocument::from_bytes(broken.into_bytes()).expect("parse");
    let error = doc
        .get_outline()
        .expect_err("the outline of a document whose /Encrypt is broken");
    assert!(!matches!(error, Error::EncryptedPdf), "reported as locked: {error:?}");
}
