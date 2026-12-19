//! An incremental save of a document whose cross-reference table had to be
//! rebuilt writes a file that reads back.
//!
//! §7.5.6: an update's trailer `/Prev` gives "the byte offset … of the
//! previous cross-reference section". A document opened by rebuilding its
//! table has no readable previous section: the update pointed `/Prev` at the
//! original's broken `startxref` offset, so the saved file's own table was as
//! broken as the original's and could only be read by rebuilding it again.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// A page showing `MARK`, with no trailer and `startxref` past the end.
fn broken_xref() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 720 Td (MARK) Tj ET";
    let objects = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>".to_string()),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string()),
        (
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 4 0 R >> >> >>"
                .to_string(),
        ),
        (4, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string()),
        (5, format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    for (id, body) in objects {
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    pdf.extend_from_slice(b"startxref\n999999\n%%EOF\n");
    pdf
}

#[test]
fn test_incremental_save_of_a_rebuilt_document_reads_back() {
    let original = PdfDocument::from_bytes(broken_xref()).expect("open");
    assert!(original.extract_text(0).expect("extract").contains("MARK"));

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("rebuilt.pdf");
    std::fs::write(&path, broken_xref()).expect("write");
    let mut editor = DocumentEditor::open(&path).expect("open");
    editor.set_title("Edited");
    editor
        .save_with_options(&path, SaveOptions::incremental())
        .expect("save");

    let reread = PdfDocument::open(&path).expect("re-open");
    assert!(
        reread.extract_text(0).expect("extract").contains("MARK"),
        "the page's text was lost"
    );
    let recovered: Vec<_> = reread
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::XrefRecovery)
        .collect();
    assert!(recovered.is_empty(), "the saved table had to be rebuilt: {recovered:?}");
}
