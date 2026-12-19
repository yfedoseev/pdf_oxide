//! A marked-content sequence that wraps the whole page does not give the whole
//! page to the one table on it.
//!
//! Markdown and HTML leave out of the flow every run a detected table claims,
//! because the table renders it. One way a table claims a run is by marked
//! content: the run's `/MCID` is one of the table's cells' identifiers. ISO
//! 32000-1:2008 §14.7.4.2 makes a marked-content sequence the unit a structure
//! element owns, but nothing makes a sequence as small as a cell. A producer
//! that wraps an entire page in one `/P <</MCID 0>> BDC … EMC` gives every
//! run on it the identifier the table's cells carry, so the table claimed the
//! paragraphs above and below it too: short runs set apart from their line —
//! a variable `v` between two runs of its sentence — came out in neither, and
//! the section headings after the table were flattened into one paragraph.
//!
//! An identifier shared with the table claims only a run inside the table.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut c = String::from("/P <</MCID 0>> BDC\n");
    // A paragraph above the table.
    c.push_str("BT /F1 10 Tf 72 720 Td (The damping of the suspension is high.) Tj ET\n");
    // A ruled 3 x 3 table.
    for y in [640.0, 620.0, 600.0, 580.0] {
        c.push_str(&format!("0.5 w 72 {y} m 372 {y} l S\n"));
    }
    for x in [72.0, 172.0, 272.0, 372.0] {
        c.push_str(&format!("0.5 w {x} 580 m {x} 640 l S\n"));
    }
    let cells = [
        ["Parameter", "Symbol", "Value"],
        ["Mass", "m1", "77.2 g"],
        ["Damping", "c1", "1.9 kg/s"],
    ];
    for (r, row) in cells.iter().enumerate() {
        let y = 626.0 - 20.0 * r as f32;
        for (k, text) in row.iter().enumerate() {
            let x = 76.0 + 100.0 * k as f32;
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({text}) Tj ET\n"));
        }
    }
    // A paragraph below it, with a variable drawn as its own small run.
    c.push_str("BT /F1 10 Tf 72 540 Td (The table moves at a speed ) Tj ET\n");
    c.push_str("BT /F1 10 Tf 207.6 540 Td (v) Tj ET\n");
    c.push_str("BT /F1 10 Tf 212.6 540 Td (, and the coil follows.) Tj ET\n");
    c.push_str("EMC\n");

    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_a_page_wide_marked_content_sequence_does_not_give_the_page_to_its_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        let flat: String = out.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(flat.contains("77.2 g"), "{surface}: the table is lost: {out}");
        assert!(
            flat.contains("The damping of the suspension is high."),
            "{surface}: the paragraph above the table is lost: {out}"
        );
        assert!(
            flat.contains("speed v, and the coil follows."),
            "{surface}: the variable's own run was dropped: {out}"
        );
    }
}
