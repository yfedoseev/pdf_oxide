//! The developer extensions a document declares are read, and an AES-256
//! save declares the one it uses.
//!
//! §7.12, Tables 48–49: /Extensions names, by developer prefix, the
//! extensions to the base version a file uses. AES-256 (R6) is ISO 32000-2
//! encryption, which a 1.7 file declares as Adobe's extension level 8 (as
//! Acrobat and qpdf write). The library neither read nor wrote it.

use pdf_oxide::editor::{DocumentEditor, EncryptionConfig, SaveOptions};
use pdf_oxide::PdfDocument;

fn pdf(catalog_extra: &str) -> Vec<u8> {
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_declared_extensions_are_read() {
    let doc = PdfDocument::from_bytes(pdf(
        "/Extensions << /Type /Extensions /ADBE << /BaseVersion /1.7 /ExtensionLevel 3 >> \
         /GLGR [<< /BaseVersion /2.0 /ExtensionLevel 1002 /URL (https://example.com/ext) >>] >>",
    ))
    .unwrap();
    let ext = doc.pdf_extensions().unwrap();
    assert_eq!(ext.len(), 2);
    assert_eq!((ext[0].prefix.as_str(), ext[0].extension_level), ("ADBE", Some(3)));
    assert_eq!(ext[0].base_version.as_deref(), Some("1.7"));
    assert_eq!(ext[1].prefix, "GLGR");
    assert_eq!(ext[1].url.as_deref(), Some("https://example.com/ext"));
    assert!(PdfDocument::from_bytes(pdf(""))
        .unwrap()
        .pdf_extensions()
        .unwrap()
        .is_empty());
}

#[test]
fn test_an_aes256_save_declares_adobe_extension_level_8() {
    let mut editor = DocumentEditor::from_bytes(pdf("")).unwrap();
    let saved = editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(EncryptionConfig::new(
            "user", "owner",
        )))
        .unwrap();
    let doc = PdfDocument::from_bytes(saved).unwrap();
    assert!(doc.authenticate(b"user").unwrap());
    let ext = doc.pdf_extensions().unwrap();
    let adbe = ext
        .iter()
        .find(|e| e.prefix == "ADBE")
        .expect("an ADBE extension");
    assert_eq!(adbe.extension_level, Some(8));
    assert_eq!(adbe.base_version.as_deref(), Some("1.7"));
}
