//! The dominant-rotation vote weighs characters, not spans, so a rotated
//! label typeset one glyph per `Tj` cannot outvote the page's upright text.
//!
//! A page is assembled in a rotated reading frame when at least half of its
//! text is rotated (`utils::dominant_rotation`). Counting *spans* measured
//! typesetting rather than text: a drawing frame's vertical margin labels,
//! set one glyph per `Tj` with a matrix each, made 69 rotated spans against
//! 38 upright ones on a page whose upright text is half again as long, and
//! every upright word came out on its own line.
//!
//! The fixture is built in code: three upright words of eight letters and a
//! twelve-letter rotated label drawn as twelve one-glyph shows.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut content = String::new();
    // Upright text: three words in alternating fonts so they stay three
    // spans, 24 characters.
    for (i, w) in ["Schedule", "Overview", "Approval"].iter().enumerate() {
        let font = if i % 2 == 0 { "/F1" } else { "/F2" };
        content.push_str(&format!("BT {font} 10 Tf 1 0 0 1 {} 300 Tm ({w}) Tj ET\n", 60 + i * 70));
    }
    content.push_str("BT /F1 10 Tf\n");
    // A rotated margin label, one glyph per show and spaced too far apart to
    // merge: 12 spans, 12 characters.
    for (i, c) in "Confidential".chars().enumerate() {
        content.push_str(&format!("0 1 -1 0 20 {} Tm ({c}) Tj\n", 100 + i * 20));
    }
    content.push_str("ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 400] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_upright_words_stay_on_one_line_beside_a_glyph_by_glyph_rotated_label() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("extract");
    let line = text
        .lines()
        .find(|l| l.contains("Schedule"))
        .unwrap_or_default();
    assert!(
        line.contains("Schedule") && line.contains("Overview") && line.contains("Approval"),
        "the upright words share a line in the upright frame: {text:?}"
    );
}
