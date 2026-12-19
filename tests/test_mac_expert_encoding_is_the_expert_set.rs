//! A font that names `MacExpertEncoding` reads its codes as the expert set.
//!
//! ISO 32000-1 Annex D.1: "Conforming readers shall have a predefined
//! encoding named MacExpertEncoding", and Annex D.4 gives its codes: octal
//! 043 is `centoldstyle`, 061 is `oneoldstyle`, 141 is `Asmall`. The encoding
//! had no table, so its codes were read as ASCII — `#` for the oldstyle cent.

use pdf_oxide::PdfDocument;

fn page(encoding: &str) -> Vec<u8> {
    // centoldstyle, oneoldstyle, twooldstyle, Asmall, Bsmall
    let content = "BT /F1 12 Tf 72 700 Td <2331326162> Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /MinionPro-Expert /Encoding /{encoding} >>"
        ),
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

#[test]
fn test_expert_codes_read_as_their_characters() {
    let doc = PdfDocument::from_bytes(page("MacExpertEncoding")).expect("open");
    // Oldstyle figures are the figures; small capitals are their letters.
    assert_eq!(doc.extract_text(0).expect("text").trim(), "¢12ab");
}

#[test]
fn test_win_ansi_is_unchanged() {
    // **The control.**
    let doc = PdfDocument::from_bytes(page("WinAnsiEncoding")).expect("open");
    assert_eq!(doc.extract_text(0).expect("text").trim(), "#12ab");
}
