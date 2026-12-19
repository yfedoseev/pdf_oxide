//! A ruled table cell whose first line's em box touches the top rule is
//! owned by its cell, and the line is not emitted a second time.
//!
//! A word processor strokes a table's borders cell by cell and sets a
//! two-line cell with its first baseline 11 pt under the top rule at
//! 11 pt: the em box the extractor gives the line — baseline to baseline
//! plus one em — stands a third of a point above the rule. The plain-text
//! assembler drops a flow span only where a cell's box contains it, and
//! its tolerance above the cell was a tenth of a point, so the first line
//! of every such cell stayed in the flow and was printed again beneath
//! the table: `Specimen must be received IN LAB no later than` three
//! times over, once per row, after the table that already held them.
//!
//! An em box overshoots the glyphs' real ascent by about a quarter of an
//! em; the ownership test allows a span that much above its cell.

use pdf_oxide::PdfDocument;

const SIZE: f32 = 11.04;
const XS: [f32; 3] = [57.6, 197.2, 430.9];
const YS: [f32; 5] = [651.5, 637.5, 610.2, 582.8, 555.4];

const ROWS: [(&str, &str, &str); 3] = [
    ("Week one", "Specimen received in the lab no later than", "noon on Tuesday"),
    ("Week two", "Sample delivered to the lab no later than", "noon on Wednesday"),
    ("Week three", "Swab dropped at the lab no later than", "noon on Thursday"),
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    // The rules: horizontal rules across the table, vertical rules one
    // segment per cell, all drawn as thin filled rectangles.
    for &y in &YS {
        c.push_str(&format!("{} {} {} 0.5 re f\n", XS[0], y - 0.25, XS[2] - XS[0]));
    }
    for &x in &XS {
        for pair in YS.windows(2) {
            c.push_str(&format!("{} {} 0.5 {} re f\n", x - 0.25, pair[1], pair[0] - pair[1]));
        }
    }
    // Header row, then three rows whose second cell holds two lines, the
    // first baseline 10.7 pt under the top rule.
    let text = |c: &mut String, x: f32, y: f32, t: &str| {
        c.push_str(&format!("BT /F1 {SIZE} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({t}) Tj ET\n"));
    };
    text(&mut c, 63.0, 640.8, "Modified Schedule");
    text(&mut c, 202.6, 640.8, "Reception of Specimen");
    for (i, (week, first, second)) in ROWS.iter().enumerate() {
        let top = YS[i + 1];
        text(&mut c, 63.0, top - 10.7, week);
        text(&mut c, 202.6, top - 10.7, first);
        text(&mut c, 202.6, top - 24.1, second);
    }
    text(&mut c, 63.0, 530.0, "Patients must be booked before the visit.");
    build_page(&c)
}

fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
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
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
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

#[test]
fn test_every_cell_line_is_printed_once() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    for (week, first, second) in ROWS {
        for line in [week, first, second] {
            assert_eq!(text.matches(line).count(), 1, "{line:?} is printed once; got:\n{text}");
        }
    }
}
