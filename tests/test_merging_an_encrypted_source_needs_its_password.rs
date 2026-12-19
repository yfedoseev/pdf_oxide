//! Merging an encrypted source that has not been authenticated fails.
//!
//! A source opened without its password still opens — its structure is in the
//! clear — but its strings and streams stay ciphertext (ISO 32000-1:2008
//! §7.6.1: "encryption applies to all strings and streams in the document's
//! PDF file"). The merge copied those objects as they were into a document
//! with no `/Encrypt` of its own, so the merged pages held undecipherable
//! content streams, and the merge reported success. It now refuses the source
//! and says a password is needed.

use pdf_oxide::editor::{DocumentEditor, EncryptionConfig, SaveOptions};

fn one_page(text: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn encrypted(text: &str) -> Vec<u8> {
    DocumentEditor::from_bytes(one_page(text))
        .unwrap()
        .save_to_bytes_with_options(SaveOptions::with_encryption(EncryptionConfig::new(
            "user", "owner",
        )))
        .unwrap()
}

#[test]
fn test_an_unauthenticated_encrypted_source_is_refused() {
    let mut editor = DocumentEditor::from_bytes(one_page("first")).unwrap();
    let result = editor.merge_from_bytes(&encrypted("second"));
    assert!(result.is_err(), "the encrypted source was merged as ciphertext: {result:?}");
    assert_eq!(editor.current_page_count(), 1, "a refused merge added pages");
}

/// **The control.** An unencrypted source merges as before.
#[test]
fn test_an_unencrypted_source_merges() {
    let mut editor = DocumentEditor::from_bytes(one_page("first")).unwrap();
    assert_eq!(editor.merge_from_bytes(&one_page("second")).unwrap(), 1);
}
