//! A line of text that begins with `WhitePoint`, `BlackPoint`, `Gamma`,
//! `Matrix`, `CalRGB` or `CalGray` is text the page draws, and `extract_text`
//! keeps it.
//!
//! `filter_leaked_metadata` (added for #90) ran on every `extract_text` result
//! and deleted every line whose trimmed text began with one of those keys and
//! was followed by nothing, `[`, `/` or `<`. It was written against
//! pdf.js's `calrgb.pdf`, whose four top lines per page —
//! `WhitePoint [ 1.00000 1.00000 1.00000 ]` and the rest — were taken for
//! colour-space dictionary content leaking into the text. They are not: the
//! content stream shows them with `Tj` (`/F4 12 Tf … (WhitePoint [ … ]) Tj`),
//! every reference engine reports them, and so did this crate's own
//! `to_markdown`, `to_html` and `extract_spans`. A heading that is exactly
//! `Gamma` or `Matrix` vanished the same way. §9.4.3 makes every text-showing
//! operand text the page shows; nothing licenses deleting it by its first word.

use pdf_oxide::PdfDocument;

fn page(lines: &[&str]) -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf 40 700 Td 14 TL\n");
    for (i, l) in lines.iter().enumerate() {
        if i > 0 {
            content.push_str("T*\n");
        }
        content.push_str(&format!("({l}) Tj\n"));
    }
    content.push_str("ET\n");
    let content = content.into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_lines_beginning_with_a_colour_space_key_survive_extraction() {
    let lines = [
        "WhitePoint [ 0.9505 1.0000 1.0890 ]",
        "BlackPoint [ 0 0 0 ]",
        "Gamma",
        "Matrix [ 1 0 0 1 0 0 ]",
        "CalRGB / CalGray comparison",
        "The body text after the labels.",
    ];
    let doc = PdfDocument::from_bytes(page(&lines)).expect("parses");
    let text = doc.extract_text(0).expect("extract");
    for l in lines {
        assert!(
            text.contains(l),
            "the page draws {l:?} with Tj and extract_text must keep it.\nGot: {text:?}"
        );
    }
}
