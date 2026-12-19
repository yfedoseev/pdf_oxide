//! A base carrying a superscript and a subscript stacked at one place (the
//! two scripts start at the base's advance, one raised and one lowered)
//! reads on the base's line: the base, its superscript, then its subscript,
//! the two scripts read apart (two pieces, not one word: `a−1 j,i`, not
//! `a−1j,i`), and the line runs on after them. Invented text.

use pdf_oxide::PdfDocument;

/// A line `where p`, then the stacked scripts `upper` (raised, in the
/// base's font) and `lower` (lowered, in another), both starting where the
/// base ends, then `(y|x) is the rest`.
fn page(upper: &str, lower: &str) -> Vec<u8> {
    let content = format!(
        "BT /F1 10.91 Tf 1 0 0 1 72 331.62 Tm (where) Tj ET\n\
         BT /F2 10.91 Tf 1 0 0 1 104.47 331.62 Tm (p) Tj ET\n\
         BT /F2 7.97 Tf 1 0 0 1 109.93 335.58 Tm ({upper}) Tj ET\n\
         BT /F1 7.97 Tf 1 0 0 1 109.93 328.93 Tm ({lower}) Tj ET\n\
         BT /F1 10.91 Tf 1 0 0 1 113.77 331.62 Tm (\\(y|x\\) is the rest of the line) Tj ET\n\
         BT /F1 10.91 Tf 1 0 0 1 72 318.0 Tm (and the next line of the paragraph runs on) Tj ET\n"
    );
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn first_line(upper: &str, lower: &str) -> String {
    let doc = PdfDocument::from_bytes(page(upper, lower)).expect("open");
    let text = doc.extract_text(0).expect("text");
    text.lines()
        .find(|l| l.contains("where"))
        .unwrap_or_else(|| panic!("the line reads: {text:?}"))
        .to_string()
}

#[test]
fn test_stacked_scripts_read_after_their_base_as_two_pieces_on_its_line() {
    let line = first_line("s", "t");
    assert!(
        line.contains("ps t(y|x) is the rest"),
        "base, superscript, then subscript apart, on one line: {line:?}"
    );
}

#[test]
fn test_a_stacked_pair_of_longer_scripts_stays_on_its_line() {
    let line = first_line("ab", "kl");
    assert!(line.contains("(y|x) is the rest"), "the line holds together: {line:?}");
}
