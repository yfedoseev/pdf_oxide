//! A fully ruled table's bold first row is its header.
//!
//! The invoice layout — every cell ruled — is found by the rulings'
//! intersections, and that path built every row as a data row, so the HTML
//! had no `<th>` and Markdown fell back to taking row 0 blindly. A first row
//! set bold over plain rows is the header, as the other table paths read it.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // A 3 × 4 grid: columns at x = 72, 192, 312, 432; rows 20 pt tall.
    let xs = [72.0, 192.0, 312.0, 432.0];
    let ys = [700.0, 680.0, 660.0, 640.0, 620.0];
    let mut content = String::from("0.5 w\n");
    for y in ys {
        content.push_str(&format!("{} {y} m {} {y} l S\n", xs[0], xs[3]));
    }
    for x in xs {
        content.push_str(&format!("{x} {} m {x} {} l S\n", ys[0], ys[4]));
    }
    let rows = [
        ("F2", ["Item", "Quantity", "Amount"]),
        ("F1", ["Widget", "4", "120.00"]),
        ("F1", ["Gadget", "2", "80.00"]),
        ("F1", ["Sprocket", "10", "35.00"]),
    ];
    for (r, (font, cells)) in rows.iter().enumerate() {
        let y = ys[r] - 14.0;
        for (c, text) in cells.iter().enumerate() {
            content.push_str(&format!("BT /{font} 10 Tf {} {y} Td ({text}) Tj ET\n", xs[c] + 4.0));
        }
    }
    let font = |base: &str| {
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>")
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        font("Helvetica"),
        font("Helvetica-Bold"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
fn test_a_ruled_tables_bold_first_row_is_its_header() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &Default::default()).expect("html");
    assert!(html.contains("<table"), "no table:\n{html}");
    assert!(html.contains("<th"), "the header row is not a header:\n{html}");
    let th = html.find("<th").unwrap();
    assert!(html[th..].starts_with("<th") && html[th..].contains("Item"), "{html}");
}
