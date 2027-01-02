//! A page has the resources of the page tree node that lists it (ISO 32000-1:2008
//! §7.7.3.4). A `/Parent` that names another node leads to other fonts of the same names,
//! whose widths put the text in other places: a redaction measured with those left the
//! text that it was to remove.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// The node that lists the page has a font whose letters are 1,000 units wide; the node the
/// page names as its parent has one of 100 units.
fn two_parents() -> Vec<u8> {
    let font = |width: u32| {
        let widths = vec![width.to_string(); 95].join(" ");
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /Fixture /FirstChar 32 /LastChar 126 \
             /Widths [{widths}] /Encoding /WinAnsiEncoding >>"
        )
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources << /Font << /F1 6 0 R >> >> >>"
            .to_vec(),
        b"<< /Type /Page /Parent 5 0 R /MediaBox [0 0 400 200] /Contents 4 0 R >>".to_vec(),
        stream_body("", b"BT /F1 10 Tf 20 100 Td (keep SECRET keep) Tj ET"),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_vec(),
        font(1000).into_bytes(),
        font(100).into_bytes(),
    ];
    let objects: Vec<(u32, u16, Vec<u8>)> =
        (1..).zip(objects).map(|(id, body)| (id, 0, body)).collect();
    build_pdf_from_objects(&objects)
}

#[test]
fn test_a_page_whose_parent_is_another_node_is_redacted_where_it_is_drawn() {
    let text = |pdf: Vec<u8>| {
        let document = PdfDocument::from_bytes(pdf).expect("document");
        document.extract_text(0).expect("text")
    };
    assert_eq!(text(two_parents()), "keep SECRET keep");
    let mut editor = DocumentEditor::from_bytes(two_parents()).expect("editor");
    // The letters 5 to 10, each ten points wide.
    editor
        .add_redaction(0, [71.0, 95.0, 129.0, 112.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(Default::default())
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    assert_eq!(text(saved), "keep keep");
}
