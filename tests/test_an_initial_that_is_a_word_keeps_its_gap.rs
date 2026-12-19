//! A one-letter word set large at the start of a paragraph, half an em of
//! the text's type or more off the lines beside it: it opens the first line
//! but is a word of its own, so the gap it was set with stays a space.
//! Invented text.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let runs = [
        (8.6, 72.0, 698.0, "A"),
        (4.0, 80.6, 702.0, "quiet river bends past the old mill and"),
        (4.0, 80.6, 706.5, "where the light falls on the old stones"),
        (4.0, 72.0, 692.0, "the keeper walks along the lock at dusk"),
    ];
    let content: String = runs
        .iter()
        .map(|(s, x, y, t)| format!("BT /F1 {s} Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"))
        .collect();
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        off.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in off {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    buf
}

#[test]
fn test_an_initial_that_is_a_word_keeps_its_gap() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("A quiet"), "the one-letter word keeps its space: {text}");
    assert!(!text.contains("Aquiet"), "and is not glued to the next word: {text}");
}
