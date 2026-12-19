//! Glyph runs that look like a marker or a contents leader but are content:
//! a rating row of bullets, and a sentence trailing off in three dots.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn one_page(lines: &[&str]) -> Vec<u8> {
    let mut c = String::new();
    for (k, l) in lines.iter().enumerate() {
        let y = 720 - 14 * k;
        c.push_str(&format!("BT /F1 10 Tf 72 {y} Td ({l}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

#[test]
fn test_a_run_of_three_bullets_is_not_collapsed_to_one_marker() {
    let doc = PdfDocument::from_bytes(one_page(&["\\225\\225\\225 Rust"])).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    // The three glyphs are the content of the line: none is taken for a
    // list marker, and the line is not a list item.
    assert!(
        md.lines()
            .any(|l| l.trim() == "\u{2022}\u{2022}\u{2022} Rust"),
        "all three glyphs stay: {md:?}"
    );
    assert!(!md.lines().any(|l| l.starts_with("- ")), "not a list item: {md:?}");
}

#[test]
fn test_a_sentence_trailing_off_in_three_dots_stays_one_paragraph() {
    let doc = PdfDocument::from_bytes(one_page(&[
        "The long list of suppliers, buyers, carriers and so on...",
        "continues with the agents that the firm hires each year.",
    ]))
    .expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(
        md.contains("and so on... continues") || md.contains("and so on...\ncontinues"),
        "no paragraph break after the ellipsis: {md}"
    );
    assert!(!md.contains("and so on...\n\ncontinues"), "no paragraph break: {md}");
}
