//! Operations whose output is a new document — a page extract, a merge, a
//! PDF/A conversion — are not saves of the signed source: they are written
//! in full, and the signature rule of a save (keep the signed bytes as an
//! incremental update, ISO 32000-1 §12.8.1 and §7.5.6) does not apply to
//! them.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::compliance::{convert_to_pdf_a, PdfALevel};
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::PdfDocument;

/// Two pages and a signed signature field (approval only).
fn signed() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 10];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R] /SigFlags 3 >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
         /Resources << /Font << /F1 8 0 R >> >> /Annots [6 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 9 0 R \
         /Resources << /Font << /F1 8 0 R >> >> >>",
    );
    stream(&mut buf, &mut off, 5, b"BT /F1 12 Tf 72 700 Td (First) Tj ET");
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Annot /Subtype /Widget /FT /Sig /T (sig) /P 3 0 R /Rect [0 0 0 0] \
         /V 7 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
         /ByteRange [0 100 200 100] /Contents <0000> >>",
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    stream(&mut buf, &mut off, 9, b"BT /F1 12 Tf 72 700 Td (Second) Tj ET");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_extracting_pages_of_a_signed_document_succeeds() {
    let mut editor = DocumentEditor::from_bytes(signed()).expect("open");
    let pages = editor
        .extract_pages_to_bytes(&[1])
        .expect("a page extract is a new document");
    let doc = PdfDocument::from_bytes(pages).expect("reopen");
    assert_eq!(doc.page_count().expect("pages"), 1);
}

#[test]
fn test_merging_a_signed_document_succeeds() {
    let dir = tempfile::tempdir().expect("tempdir");
    let a = dir.path().join("a.pdf");
    let b = dir.path().join("b.pdf");
    std::fs::write(&a, signed()).expect("write a");
    std::fs::write(&b, signed()).expect("write b");
    let merged = pdf_oxide::api::merge_pdfs(&[&a, &b]).expect("a merge is a new document");
    let doc = PdfDocument::from_bytes(merged).expect("reopen");
    assert_eq!(doc.page_count().expect("pages"), 4);
}

#[test]
fn test_pdf_a_conversion_of_an_encrypted_signed_file_removes_encryption() {
    let mut editor = DocumentEditor::from_bytes(signed()).expect("open");
    editor.allow_invalidating_signatures(true);
    let config = EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Aes256);
    let encrypted = editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .expect("encrypt");
    let mut doc = PdfDocument::from_bytes(encrypted).expect("parse");
    assert!(doc.is_encrypted());
    doc.authenticate(b"")
        .expect("the empty user password opens it");
    convert_to_pdf_a(&mut doc, PdfALevel::A2b).expect("convert");
    assert!(
        !doc.is_encrypted(),
        "the conversion reports the encryption removed, so the output must not be encrypted"
    );
}
