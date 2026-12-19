//! A ruled box holding lines of a table keeps each line across the boxes.
//!
//! A table draws rules around groups of its columns only — a box for the
//! first group, one for each later group — and inside each box the lines of
//! its rows stand side by side with no rules of their own. Read from the
//! rules, each box is one cell of many lines, and the text surface wrote a
//! row a cell at a time: every later box's lines went down the page under
//! one another, and a row of figures across the boxes came apart into
//! columns of lines.
//! The page: two boxes side by side on the same rules under a header row;
//! the first holds five lines (labels and figures, two of them group
//! headings), the second three, each on the baseline of a line of the
//! first.
//! Expected: each line of the text holds a label and its figures from both
//! boxes, as the page sets them.

use pdf_oxide::PdfDocument;

/// The lines inside the two boxes: a label in the first, figures in both;
/// a group heading has no figures, so the two boxes hold different numbers
/// of lines and the rules make them one cell each.
const LINES: [(&str, &str, &str); 5] = [
    ("North", "", ""),
    ("Hires", "290 70", "860"),
    ("Visitors", "0 20", "1210"),
    ("South", "", ""),
    ("Total", "380 90", "1220"),
];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    // Two boxes on the same top and bottom rules, under a header row.
    c.push_str("72 590 m 472 590 l S\n72 650 m 472 650 l S\n72 666 m 472 666 l S\n");
    for x in [72, 340, 472] {
        c.push_str(&format!("{x} 590 m {x} 666 l S\n"));
    }
    c.push_str("BT /F1 9 Tf 76 654 Td (First group) Tj ET\n");
    c.push_str("BT /F1 9 Tf 344 654 Td (Later) Tj ET\n");
    for (k, (label, first, later)) in LINES.iter().enumerate() {
        let y = 640 - 11 * k as i32;
        c.push_str(&format!("BT /F1 9 Tf 76 {y} Td ({label}) Tj ET\n"));
        for (x, t) in [(200, first), (360, later)] {
            if !t.is_empty() {
                c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({t}) Tj ET\n"));
            }
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_ruled_box_of_several_lines_keeps_its_rows_in_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    for (label, first, later) in LINES.iter().filter(|(_, f, _)| !f.is_empty()) {
        let want = format!("{label} {first} {later}");
        assert!(lines.iter().any(|l| l == &want), "`{want}` is one line: {text}");
    }
}
