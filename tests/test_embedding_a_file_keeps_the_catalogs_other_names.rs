//! Embedding a file keeps the catalog's other name trees and embedded files.
//!
//! The catalog's `/Names` dictionary holds every name tree of the document
//! (ISO 32000-1:2008 §7.7.4, Table 31) — `/Dests`, `/JavaScript`,
//! `/EmbeddedFiles` and more — and it is usually an indirect object. A save
//! that added an embedded file read `/Names` only when it was inline: an
//! indirect one was discarded and replaced by a fresh dictionary holding the
//! new files alone, so the document lost its named destinations, its scripts
//! and the files it already carried.
//!
//! The fixture's `/Names` is indirect, with a named destination `chap1` and an
//! embedded file `a.txt`; the edit embeds `b.txt`.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn fixture() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Names 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        "<< /Dests << /Names [(chap1) [3 0 R /Fit]] >> \
         /EmbeddedFiles << /Names [(a.txt) 5 0 R] >> >>"
            .to_string(),
        "<< /Type /Filespec /F (a.txt) /UF (a.txt) /EF << /F 6 0 R >> >>".to_string(),
        "<< /Type /EmbeddedFile /Length 5 >>\nstream\nfirst\nendstream".to_string(),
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

fn saved_with_b() -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(fixture()).expect("fixture opens");
    editor
        .embed_file("b.txt", b"second".to_vec())
        .expect("embed");
    let bytes = editor.save_to_bytes().expect("save");
    PdfDocument::from_bytes(bytes).expect("saved file reopens")
}

#[test]
fn test_the_named_destinations_survive() {
    let doc = saved_with_b();
    assert_eq!(
        doc.resolve_named_destination("chap1").expect("lookup"),
        Some(0),
        "the /Dests name tree was dropped"
    );
}

#[test]
fn test_the_files_already_embedded_survive() {
    // Compared by content: how a file's name is decoded on the way out is a
    // separate question from whether the file is still there.
    let doc = saved_with_b();
    let mut contents: Vec<Vec<u8>> = doc
        .extract_embedded_files()
        .expect("files")
        .into_iter()
        .map(|(_, data)| data)
        .collect();
    contents.sort();
    assert_eq!(contents, [b"first".to_vec(), b"second".to_vec()]);
}
