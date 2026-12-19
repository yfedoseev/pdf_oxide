//! A saved document's streams state the length of the data they carry.
//!
//! ISO 32000-1 §7.3.8.2: a stream's `/Length` is the number of bytes between
//! `stream` and `endstream`. A file whose `/Length` understates its data is
//! still read, the reader keeping the data up to `endstream`; the editor then
//! writes that data, and must write the length of it, not the stale number
//! the source dictionary carried. A stale length makes the saved copy read
//! differently from the original.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A one-page document whose content stream declares `declared` bytes.
fn document(content: &str, declared: usize) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {declared} >>\nstream\n{content}\nendstream"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

/// Each `/Length N` of `pdf` with the number of bytes its stream carries.
fn stream_lengths(pdf: &[u8]) -> Vec<(usize, usize)> {
    let text = String::from_utf8_lossy(pdf);
    let mut found = Vec::new();
    let mut rest = text.as_ref();
    while let Some(at) = rest.find("stream\n") {
        let before = &rest[..at];
        let after = &rest[at + "stream\n".len()..];
        if before.ends_with("end") {
            rest = after;
            continue;
        }
        let declared = before
            .rfind("/Length ")
            .and_then(|i| {
                before[i + "/Length ".len()..]
                    .split(|c: char| !c.is_ascii_digit())
                    .next()
                    .and_then(|n| n.parse().ok())
            })
            .expect("a stream dictionary states a length");
        let carried = after.find("\nendstream").expect("a stream ends");
        found.push((declared, carried));
        rest = &after[carried..];
    }
    found
}

#[test]
fn test_a_saved_stream_states_the_length_of_the_data_it_carries() {
    let content = "BT /F1 12 Tf 20 200 Td (Lantern guild) Tj ET";
    let pdf = document(content, 12);
    let original = PdfDocument::from_bytes(pdf.clone()).expect("the document opens");
    let before = original.extract_text(0).expect("the page reads");

    let mut editor = DocumentEditor::from_bytes(pdf).expect("the editor opens it");
    let saved = editor.save_to_bytes().expect("it saves");

    let lengths = stream_lengths(&saved);
    assert!(!lengths.is_empty(), "the saved document has a stream");
    for (declared, carried) in &lengths {
        assert_eq!(declared, carried, "a stream states {declared} bytes and carries {carried}");
    }

    let after = PdfDocument::from_bytes(saved)
        .expect("the saved document opens")
        .extract_text(0)
        .expect("the saved page reads");
    assert_eq!(before, after, "the saved copy reads as the original does");
}

#[test]
fn test_a_stream_whose_length_was_right_keeps_it() {
    let content = "BT /F1 12 Tf 20 200 Td (Lantern guild) Tj ET";
    let pdf = document(content, content.len());
    let mut editor = DocumentEditor::from_bytes(pdf).expect("the editor opens it");
    let saved = editor.save_to_bytes().expect("it saves");
    for (declared, carried) in stream_lengths(&saved) {
        assert_eq!(declared, carried);
    }
}
