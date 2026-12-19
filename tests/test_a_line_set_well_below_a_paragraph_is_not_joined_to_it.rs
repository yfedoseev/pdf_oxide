//! A line set well below a paragraph is not joined onto it in markdown.
//!
//! A paragraph's last line ends without a full stop, and a date stands
//! nearly twice the paragraph's line pitch below it. The converter set the
//! date apart, but its key/value pass — which joins a value that reading
//! order split from its label (`Grand Total` / `$750.00`) — read the line
//! above as a label, as it ends without a full stop, and the date as its
//! value, and joined them across the paragraph break. A line set below the
//! one before by more than one and a half times the text's line pitch was
//! never on its label's line; it stays apart.
//!
//! The page: three 7.5 pt lines 13.4 pt apart that fill one measure, the
//! last ending without a full stop, and `2020.01 - 2020.05` 26 pt below at
//! the same left edge.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 7.5 Tf 1 0 0 1 72 700 Tm (alpha bravo charlie delta echo foxtrot golf hotel india) Tj ET\n\
                   BT /F1 7.5 Tf 1 0 0 1 72 686.6 Tm (juliet kilo lima mike november oscar papa quebec romeo) Tj ET\n\
                   BT /F1 7.5 Tf 1 0 0 1 72 673.2 Tm (sierra tango uniform victor whiskey xray yankee zulu) Tj ET\n\
                   BT /F1 7.5 Tf 1 0 0 1 72 647.2 Tm (2020.01 - 2020.05) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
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
fn test_a_line_set_well_below_a_paragraph_is_not_joined_to_it() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(md.contains("juliet kilo"), "{md}");
    assert!(!md.contains("zulu 2020.01"), "the date is a line of its own: {md}");
    assert!(md.lines().any(|l| l.trim() == "2020.01 - 2020.05"), "{md}");
}
