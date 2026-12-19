//! Footnotes across a whole document keep their own definitions, collected
//! at the end.
//!
//! Footnotes are found page by page, and many journals restart the
//! numbering on each page. Concatenated, page 1's `[^1]` and page 2's
//! `[^1]` were the same label — a renderer links both to the first
//! definition — and each page's definitions sat in the middle of the
//! document, before the next page's separator.

use pdf_oxide::PdfDocument;

/// One page: a body line with a raised `1`, and at its foot the note.
fn page_content(body: &str, note: &str) -> String {
    let mut c = String::new();
    c.push_str(&format!("BT /F1 10 Tf 72 700 Td ({body}) Tj ET\n"));
    c.push_str("BT /F1 7 Tf 140 704 Td (1) Tj ET\n");
    for i in 0..3 {
        c.push_str(&format!(
            "BT /F1 10 Tf 72 {} Td (Ordinary body text fills the page at the body size, line {i}.) Tj ET\n",
            680 - 14 * i
        ));
    }
    c.push_str("BT /F1 7 Tf 72 60 Td (1) Tj ET\n");
    c.push_str(&format!("BT /F1 8 Tf 78 60 Td ({note}) Tj ET\n"));
    c
}

fn document() -> Vec<u8> {
    let pages = [
        page_content("First claim", "Source for the first page."),
        page_content("Second claim", "Source for the second page."),
    ];
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [4 0 R 6 0 R] /Count 2 >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    for (i, content) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
             /Resources << /Font << /F1 3 0 R >> >> >>",
            5 + 2 * i
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}endstream", content.len()));
    }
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

#[test]
fn test_footnotes_of_two_pages_keep_their_own_definitions() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let md = doc.to_markdown_all(&Default::default()).expect("markdown");
    let defs: Vec<&str> = md.lines().filter(|l| l.starts_with("[^")).collect();
    assert_eq!(defs.len(), 2, "two definitions expected:\n{md}");
    let label = |l: &str| l[..l.find("]:").expect("a definition")].to_string();
    assert_ne!(label(defs[0]), label(defs[1]), "the two pages' notes share a label:\n{md}");
    // Each reference points at its own page's note.
    let first_ref = md.find(&label(defs[0])).unwrap();
    assert!(
        md[..first_ref].contains("First claim") && !md[..first_ref].contains("Second claim"),
        "{md}"
    );
    // The definitions come after the last page.
    let last_rule = md.rfind("\n---\n").expect("a page separator");
    assert!(md.find(defs[0]).unwrap() > last_rule, "a definition sits mid-document:\n{md}");
}
