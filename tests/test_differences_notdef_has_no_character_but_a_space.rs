//! A `/Differences` entry naming `.notdef` takes the code's character
//! away, except a space's.
//!
//! ISO 32000-1:2008 §9.6.6.2: a code mapped to `.notdef` shows `.notdef`,
//! which has no Unicode value (§9.10.2). The base encoding's character was
//! left in place, so a dingbat code renamed `.notdef` read as the letter
//! WinAnsi has there (`●A`). Producers also write `/Differences [32 /.notdef]`
//! and still draw their word spaces with code 32, and readers (pdf.js among
//! them) keep the space: taking it away fuses every word of the document.

use pdf_oxide::PdfDocument;

/// A page showing `content` in Helvetica with `/BaseEncoding
/// /WinAnsiEncoding` and `differences`.
fn page(content: &str, differences: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 100 700 Td ({content}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding \
             /Differences {differences} >> >>"
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_space_renamed_notdef_still_separates_words() {
    let t = text(page("words that should have spaces", "[32 /.notdef]"));
    assert!(t.contains("words that should have spaces"), "{t:?}");
}

#[test]
fn test_letter_renamed_notdef_extracts_nothing() {
    assert_eq!(text(page("AB", "[65 /.notdef]")).trim(), "B");
}

#[test]
fn test_code_renamed_to_a_glyph_extracts_that_glyph() {
    assert_eq!(text(page("AB", "[65 /Z]")).trim(), "ZB");
}
