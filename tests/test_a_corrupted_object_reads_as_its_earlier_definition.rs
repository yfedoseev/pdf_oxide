//! An object whose definition in force cannot be parsed reads as its
//! earlier definition. A later definition of an object number replaces an
//! earlier one (ISO 32000-1 §7.5.6), but when the later body is damaged the
//! earlier one still says what the object was: a page whose only readable
//! definition is the first stays a page, and a saved copy has the same pages
//! as the original.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A one-page file whose page, object 3, is defined twice: first whole,
/// then again with a control byte inside its dictionary. The table points
/// at the second definition.
fn page_defined_twice_second_damaged() -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let at = |pdf: &mut Vec<u8>, body: &[u8]| {
        let offset = pdf.len();
        pdf.extend_from_slice(body);
        offset
    };
    let catalog = at(&mut pdf, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let pages = at(&mut pdf, b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    at(
        &mut pdf,
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n",
    );
    let damaged = at(
        &mut pdf,
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200]\x1d>>\nendobj\n",
    );
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in [catalog, pages, damaged] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_page_whose_later_definition_is_damaged_is_still_a_page() {
    let doc = PdfDocument::from_bytes(page_defined_twice_second_damaged()).expect("opens");
    assert_eq!(doc.page_count().expect("a page count"), 1);
    let media = doc.get_page_media_box(0).expect("page 0 reads");
    assert_eq!(media, (0.0, 0.0, 200.0, 200.0));
}

#[test]
fn test_saving_such_a_file_keeps_its_page_count() {
    let bytes = page_defined_twice_second_damaged();
    let pages = PdfDocument::from_bytes(bytes.clone())
        .expect("opens")
        .page_count()
        .expect("a page count");
    let mut editor = DocumentEditor::from_bytes(bytes).expect("the editor opens it");
    let saved = editor.save_to_bytes().expect("saves");
    let reread = PdfDocument::from_bytes(saved).expect("the copy opens");
    assert_eq!(reread.page_count().expect("a page count"), pages);
}
