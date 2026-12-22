//! A page tree whose root counts fewer pages than it holds, and one that
//! lists a stream after a node that is its own kid.
//!
//! ISO 32000-1:2008 §7.7.3.2, Table 29: `/Kids` lists a node's children and
//! `/Count` is the number of page objects below it. With a root `/Count` too
//! small, the pages past it were counted but had no place in the numbering, so
//! they were looked for by scanning the file, in another order: a page could
//! read twice and another never, and a save dropped one without an error.
//!
//! A page is a dictionary (§7.7.3.3); the scan took a content stream for one.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn stream(text: &str) -> String {
    let content = format!("BT /F1 24 Tf 20 150 Td ({text}) Tj ET");
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
}

fn page(kind: &str, contents: u32) -> String {
    format!(
        "<< {kind} /Parent 2 0 R /MediaBox [0 0 300 300] /Contents {contents} 0 R \
         /Resources << /Font << /F1 9 0 R >> >> >>"
    )
}

/// Objects 1 (the catalog), 2 (`root`), then `rest`, with a font as object 9.
fn pdf(root: &str, rest: &[String]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        root.to_string(),
    ];
    objects.extend_from_slice(rest);
    objects.resize(8, "null".to_string());
    objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string());
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 10\n0000000000 65535 f \n");
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 10 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn texts(doc: &PdfDocument) -> Vec<String> {
    (0..doc.page_count().unwrap())
        .filter_map(|p| doc.extract_text(p).ok())
        .map(|t| t.trim().to_string())
        .collect()
}

fn saved(pdf: Vec<u8>) -> PdfDocument {
    let bytes = DocumentEditor::from_bytes(pdf)
        .unwrap()
        .save_to_bytes()
        .unwrap();
    PdfDocument::from_bytes(bytes).unwrap()
}

/// Three pages, the first without its `/Type`, under a root that counts one.
fn undercounted() -> Vec<u8> {
    pdf(
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 1 >>",
        &[
            page("", 6),
            page("/Type /Page", 7),
            page("/Type /Page", 8),
            stream("First"),
            stream("Second"),
            stream("Third"),
        ],
    )
}

#[test]
fn test_pages_past_a_root_count_that_is_too_small_read_in_order() {
    let doc = PdfDocument::from_bytes(undercounted()).unwrap();
    assert_eq!(texts(&doc), ["First", "Second", "Third"]);
    // Asked for in any order, an index names the same page.
    let doc = PdfDocument::from_bytes(undercounted()).unwrap();
    assert_eq!(doc.extract_text(2).unwrap().trim(), "Third");
    assert_eq!(doc.extract_text(1).unwrap().trim(), "Second");
}

#[test]
fn test_saving_keeps_the_pages_past_a_root_count_that_is_too_small() {
    assert_eq!(texts(&saved(undercounted())), ["First", "Second", "Third"]);
}

#[test]
fn test_a_page_taken_out_does_not_come_back_through_the_undercounted_tree() {
    let mut editor = DocumentEditor::from_bytes(undercounted()).unwrap();
    editor.remove_page(1).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(texts(&doc), ["First", "Third"]);
}

#[test]
fn test_a_content_stream_found_by_scanning_is_not_a_page() {
    // Object 3 lists itself, so it holds no page; object 4 is a stream.
    let file = pdf(
        "<< /Type /Pages /Kids [3 0 R 4 0 R] >>",
        &[
            "<< /Type /Pages /Parent 2 0 R /Kids [3 0 R] /Count 1 >>".to_string(),
            stream("Loose"),
        ],
    );
    let before = texts(&PdfDocument::from_bytes(file.clone()).unwrap());
    assert_eq!(before, [""; 0], "a content stream read as a page");
    assert_eq!(texts(&saved(file)), before);
}
