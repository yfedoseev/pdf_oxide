//! A cover's top band: two large words stacked on the left and, on the same
//! two baselines, two bold codes set flush right, with an edition line and a
//! date under the codes. No rules. It is a title block beside a code block,
//! not a table: no column holds text in most of its rows beside another.
//! Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let h = 842.0;
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x} {:.2} Tm ({text}) Tj ET\n", h - y)
    };
    let mut c = String::new();
    c.push_str(&run("F1", 22.0, 239.7, 52.6, "WORLDWIDE"));
    c.push_str(&run("F2", 22.5, 460.15, 52.6, "ABC/XYZ"));
    c.push_str(&run("F1", 22.0, 239.7, 77.6, "CHARTER"));
    c.push_str(&run("F2", 22.5, 476.35, 77.6, "41200-7"));
    c.push_str(&run("F1", 9.0, 499.37, 128.5, "Second edition"));
    c.push_str(&run("F1", 9.0, 512.87, 139.0, "2019-05-01"));
    for (k, s) in [
        "Harbour records - Shared shelf",
        "layout and keeping of measured ledgers -",
        "Open Ledger Formats -",
    ]
    .iter()
    .enumerate()
    {
        c.push_str(&run("F2", 16.0, 239.7, 276.4 + 17.5 * k as f32, s));
    }
    c.push_str(&run("F1", 16.0, 239.7, 336.9, "Part 2:"));
    c.push_str(&run("F2", 16.0, 239.7, 354.4, "Moving Older Ledgers"));
    c.push_str(&run("F1", 9.0, 484.37, 763.7, "Reference number"));
    c.push_str(&run("F1", 9.0, 450.35, 774.2, "ABC/XYZ 41200-7:2019(E)"));
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.22 842] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_a_cover_title_block_beside_its_codes_is_no_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(!md.lines().any(|l| l.trim_start().starts_with('|')), "no table: {md}");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(!html.contains("<table"), "no table: {html}");
    assert!(md.contains("WORLDWIDE") && md.contains("41200-7"), "{md}");
}
