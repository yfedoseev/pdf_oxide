//! Editing a page that carries page-piece data dates the edit.
//!
//! ISO 32000-1 §14.5, Table 30 and Table 317: a page with `/PieceInfo`
//! carries `/LastModified`, the time its contents last changed, which the
//! application owning the private data compares with its own; and `/Info`
//! then requires `/ModDate`. Editing such a page left both as they were, so
//! the private data looked current for content that had changed.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// Two pages; the first has `/PieceInfo` and `/LastModified` from 2020.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 12 Tf 20 100 Td (Hello) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> \
         /PieceInfo << /SyntheticApp << /LastModified (D:20200101000000Z) /Private 1 >> >> \
         /LastModified (D:20200101000000Z) >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
         /PieceInfo << /SyntheticApp << /LastModified (D:20200101000000Z) /Private 2 >> >> \
         /LastModified (D:20200101000000Z) >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn page_last_modified(doc: &PdfDocument, i: usize) -> String {
    let catalog = doc.catalog().unwrap();
    let pages = doc
        .resolve_object(catalog.as_dict().unwrap().get("Pages").unwrap())
        .unwrap();
    let kids = doc
        .resolve_object(pages.as_dict().unwrap().get("Kids").unwrap())
        .unwrap();
    let page = doc.resolve_object(&kids.as_array().unwrap()[i]).unwrap();
    match page.as_dict().unwrap().get("LastModified") {
        Some(Object::String(s)) => String::from_utf8_lossy(s).into_owned(),
        other => panic!("no /LastModified: {other:?}"),
    }
}

#[test]
fn test_an_edited_page_with_piece_info_is_dated() {
    let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
    editor.erase_region(0, [10.0, 90.0, 80.0, 115.0]).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let edited = page_last_modified(&doc, 0);
    assert!(edited.as_str() > "D:20200102", "{edited}");
    // The untouched page keeps its date.
    assert_eq!(page_last_modified(&doc, 1), "D:20200101000000Z");
    // Table 317: /ModDate is required with /PieceInfo.
    let mod_date = doc.document_info().unwrap().mod_date.unwrap_or_default();
    assert_eq!(mod_date, edited);
}
