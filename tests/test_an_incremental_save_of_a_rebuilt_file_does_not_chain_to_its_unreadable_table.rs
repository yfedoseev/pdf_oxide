//! An incremental update to a file whose cross-reference table had to be
//! rebuilt lists every object itself and does not chain to that table.
//!
//! The file's last table looks like one (`xref` and entries) but its trailer
//! keyword is damaged, so it was not read: the reader rebuilt the table by
//! scanning, and found the page. The update named that same table as its
//! `/Prev`, and the update's own trailer now ended the damaged one, so the
//! saved file was read through the damaged table instead: the page tree's
//! root, whose header is also damaged, was a listed object that could not be
//! read, and a page that read before saving was gone after it.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        // A damaged object header: the scan cannot find this object.
        "2 0=obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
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
    // The trailer keyword is damaged.
    out.extend_from_slice(
        format!("ter\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_a_page_read_before_an_incremental_save_of_a_rebuilt_file_reads_after_it() {
    let original = PdfDocument::from_bytes(pdf()).unwrap();
    assert_eq!(original.page_count().unwrap(), 1);
    let before = original.extract_text(0).expect("the original page reads");

    let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
    // Reading the document's warnings must not change what a save writes.
    editor.source().take_structured_warnings();
    let saved = editor
        .save_to_bytes_with_options(SaveOptions::incremental())
        .unwrap();

    let reread = PdfDocument::from_bytes(saved).unwrap();
    assert_eq!(reread.page_count().unwrap(), 1, "the saved file lost its page");
    assert_eq!(reread.extract_text(0).unwrap(), before);
}
