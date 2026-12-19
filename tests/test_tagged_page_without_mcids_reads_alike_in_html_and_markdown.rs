//! A tagged page whose tree names none of its content reads the same in
//! `.html` and `.md`.
//!
//! `to_markdown` hands the pipeline its geometric column decision — a
//! two-column body cut column-major — as `preserve_input_order`, which the
//! pipeline honours whenever the page has no marked-content order to follow.
//! `to_html` passed that flag only on its untagged branch; for a document
//! with a trustworthy structure tree it built the context from the tree and
//! dropped the flag. On a tagged page whose tree names no MCIDs there is no
//! tree order to follow (ISO 32000-1:2008 §14.8.2.3.1 orders the content the
//! tree contains), so HTML re-derived a row-major order and read across the
//! columns while markdown read down them.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const BODY: &str = "an ordinary sentence of running body text here";
const COL_W: f32 = 210.11;
const GUTTER: f32 = 8.0;
const LEFT_X: f32 = 72.0;
const RIGHT_X: f32 = LEFT_X + COL_W + GUTTER;
const TOP_Y: f32 = 700.0;
const LEADING: f32 = 14.0;
const ROWS: usize = 10;

fn tagged_two_column_page() -> Vec<u8> {
    let mut content = String::new();
    for row in 0..ROWS {
        let y = TOP_Y - LEADING * row as f32;
        content.push_str(&format!("BT /F1 9 Tf {LEFT_X} {y} Td (LR{:02} {BODY}) Tj ET\n", row + 1));
        content
            .push_str(&format!("BT /F1 9 Tf {RIGHT_X} {y} Td (RL{:02} {BODY}) Tj ET\n", row + 1));
    }
    let content = content.into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_vec(),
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
        b"<< /Type /StructTreeRoot /K [] >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// The row tags in the order a surface emits them.
fn tag_order(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    for i in 0..bytes.len().saturating_sub(4) {
        if (bytes[i] == b'L' && bytes[i + 1] == b'R' || bytes[i] == b'R' && bytes[i + 1] == b'L')
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
        {
            out.push(s[i..i + 4].to_string());
        }
    }
    out
}

#[test]
fn test_html_reads_a_tagged_mcid_less_page_as_markdown_does() {
    let doc = PdfDocument::from_bytes(tagged_two_column_page()).expect("open");
    let opts = ConversionOptions::default();
    let md = tag_order(&doc.to_markdown(0, &opts).expect("md"));
    let html = tag_order(&doc.to_html(0, &opts).expect("html"));
    assert_eq!(md.len(), 2 * ROWS, "{md:?}");
    assert_eq!(html, md);
}
