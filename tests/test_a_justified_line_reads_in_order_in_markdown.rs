//! A justified line whose words are spread by wide TJ adjustments reads in
//! order in markdown and HTML, before the line below it.
//!
//! A word-justified line written as one TJ array, each word carrying a
//! 6 pt adjustment (half an em at 12 pt), was cut into runs at the large
//! gaps; markdown then placed the tail of the line after the next line, so
//! the text read "… to the customer / invoice for … / by Friday, …" while
//! `extract_text` kept it in order.

use pdf_oxide::PdfDocument;

const LINE1: &str =
    "Please send the signed contract to the customer by Friday, and keep a copy of the";
const LINE2: &str = "invoice for the procurement records of the department.";

/// The two lines, the first as one TJ with `kern` thousandths of an em
/// between words.
fn page(kern: i32) -> Vec<u8> {
    let words: Vec<String> = LINE1
        .split(' ')
        .enumerate()
        .map(|(i, w)| {
            if i == 0 {
                format!("({w})")
            } else {
                format!("( {w})")
            }
        })
        .collect();
    let content = format!(
        "BT /F1 12 Tf 31.18 793.97 Td [{}] TJ ET\nBT /F1 12 Tf 31.18 774.13 Td ({LINE2}) Tj ET",
        words.join(&format!(" {} ", -kern))
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] \
         /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// Whitespace-collapsed text, tags removed.
fn flat(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            },
            _ if !in_tag => out.push(ch),
            _ => {},
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn in_order(kern: i32) -> [bool; 3] {
    let doc = PdfDocument::from_bytes(page(kern)).unwrap();
    let want = format!("{LINE1} {LINE2}");
    let opts = Default::default();
    [
        flat(&doc.extract_text(0).unwrap()).contains(&want),
        flat(&doc.to_markdown(0, &opts).unwrap()).contains(&want),
        flat(&doc.to_html(0, &opts).unwrap()).contains(&want),
    ]
}

#[test]
fn test_a_widely_justified_line_reads_in_order_on_every_surface() {
    assert_eq!(in_order(500), [true; 3]);
}

#[test]
fn test_a_narrowly_justified_line_reads_in_order_on_every_surface() {
    assert_eq!(in_order(450), [true; 3]);
}
