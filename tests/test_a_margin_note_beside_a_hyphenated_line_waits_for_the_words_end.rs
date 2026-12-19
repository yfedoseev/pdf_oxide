//! A body line ending in a hyphenated word with a short note set small in the
//! margin on its baseline. The note is read after its line, but not between
//! the two halves of the word: it waits until the line that ends the word,
//! so the word reads whole. Invented text.

use pdf_oxide::PdfDocument;

const LINES: [&str; 5] = [
    "the keeper walks along the lock at dusk and the river",
    "bends past the old mill where the light falls on the",
    "stones of the weir and the cost of a convex func-",
    "tion has just one minimum where the search for the",
    "lowest point of the curve ends at the lower gate",
];

fn page() -> Vec<u8> {
    let mut content = String::new();
    for (i, line) in LINES.iter().enumerate() {
        content.push_str(&format!("BT /F1 10 Tf 160 {} Td ({line}) Tj ET\n", 700 - 12 * i as i32));
    }
    content.push_str("BT /F2 7.2 Tf 118 676 Td (convex) Tj ET\n");
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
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
fn test_a_margin_note_beside_a_hyphenated_line_waits_for_the_words_end() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("convex function"), "the word reads whole: {text}");
}
