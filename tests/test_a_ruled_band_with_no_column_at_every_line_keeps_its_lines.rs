//! A ruled band of form lines where no column has text at every line keeps
//! its lines apart.
//!
//! A form's frame holds numbered instructions on the left and the line
//! numbers of their answer boxes on the right. Some instructions wrap to a
//! second line, and a number stands only beside an instruction's last line,
//! so neither column has text at every line. Rows were split where every
//! column held text at most lines, which took this band for rows with an
//! empty cell: its lines were cut into rows that did not match its
//! instructions — a wrapped instruction's second line a row of its own —
//! and on a real form the instructions then ran together into one cell. Rows with
//! an empty cell still have their key at every line; this band has none.
//!
//! The page: a frame 28..567 × 645..757 with a rule at x = 470, eight lines
//! 14 pt apart, instructions in the left column on all lines but 3 (lines
//! 2 and 5 are the second lines of wrapped ones) and numbers in the right
//! on all lines but 1, 4 and 6.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // A top rule, then for each line band only vertical segments — left,
    // centre and right — as a report generator draws a frame.
    let mut content = String::from("0.57 w 28.4 756.8 m 566.9 756.8 l S\n");
    for k in 0..8 {
        let (lo, hi) = (742.8 - 14.0 * k as f32, 756.8 - 14.0 * k as f32);
        for x in [28.4f32, 470.0, 566.9] {
            content.push_str(&format!("{x} {lo} m {x} {hi} l S\n"));
        }
    }
    content.push_str("28.4 644.8 m 566.9 644.8 l S\n");
    let lines = [
        "Enter the total of the amounts in part three",
        "Enter the amount from the summary form and if you are filing",
        "the other schedule see the guide for the amount instead",
        "Subtract line three from line two and stop if zero or less",
        "Enter the limit that applies to your filing status here",
        "and keep a copy of this page with your records",
        "Divide line four by line five and round to three places",
        "Multiply line one by line six and enter the result",
    ];
    for (k, text) in lines.iter().enumerate() {
        let y = 742.0 - 14.0 * k as f32;
        if k != 3 {
            content.push_str(&format!("BT /F1 9 Tf 1 0 0 1 32 {y} Tm ({text}) Tj ET\n"));
        }
        if ![1, 4, 6].contains(&k) {
            content.push_str(&format!("BT /F1 9 Tf 1 0 0 1 480 {y} Tm ({}) Tj ET\n", k + 1));
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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
fn test_a_ruled_band_with_no_column_at_every_line_keeps_its_lines() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    // A wrapped instruction's second line is not cut off into a row of its
    // own, and no line holds two instructions run together.
    assert!(!md.contains("| the other schedule"), "{md}");
    assert!(!md.contains("| and keep a copy"), "{md}");
    for line in md.lines() {
        let held = [
            "Enter the total",
            "Enter the limit",
            "Divide line four",
            "Multiply line one",
        ]
        .iter()
        .filter(|s| line.contains(*s))
        .count();
        assert!(held <= 1, "instructions run together: {line}\n{md}");
    }
}
