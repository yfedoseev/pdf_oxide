//! A content stream the page tree lists among its kids is not a page.
//!
//! The reader took the stream's dictionary for a page dictionary and served
//! an empty page for the slot. The writer, which writes pages only, dropped
//! it, so a page that read before saving was gone after it. A page is a
//! dictionary object (ISO 32000-1 §7.7.3.3): the slot is kept, as for any kid
//! that is not a page, and reading it fails before and after a save alike.
//! A stream whose own dictionary says `/Type /Page` is still read as the page
//! it names, as other readers do.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        // The second kid is object 4, a content stream.
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n",
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        "4 0 obj\n<< /Length 37 >>\nstream\nBT /F1 24 Tf 20 150 Td (Packed) Tj ET\nendstream\nendobj\n",
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for o in objects {
        offsets.push(out.len());
        out.extend_from_slice(o.as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn readable_texts(doc: &PdfDocument) -> Vec<String> {
    (0..doc.page_count().unwrap())
        .filter_map(|p| doc.extract_text(p).ok())
        .collect()
}

#[test]
fn test_a_content_stream_in_the_page_tree_does_not_read_as_a_page() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Packed"));
    assert!(doc.extract_text(1).is_err(), "a content stream read as a page");
}

#[test]
fn test_the_pages_that_read_before_a_save_read_after_it() {
    let before = readable_texts(&PdfDocument::from_bytes(pdf()).unwrap());
    let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let after = readable_texts(&PdfDocument::from_bytes(saved).unwrap());
    assert_eq!(before, after);
    assert_eq!(after.len(), 1);
}

#[test]
fn test_a_stream_whose_dictionary_says_it_is_a_page_still_reads_as_one() {
    let objects = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        // The page's dictionary sits on a (empty) stream object.
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Length 0 >>\nstream\n\nendstream\nendobj\n",
        "4 0 obj\n<< /Length 37 >>\nstream\nBT /F1 24 Tf 20 150 Td (Packed) Tj ET\nendstream\nendobj\n",
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for o in objects {
        offsets.push(out.len());
        out.extend_from_slice(o.as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(out).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Packed"));
}
