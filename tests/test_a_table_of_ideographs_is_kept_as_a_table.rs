//! A table whose cells hold words of ideographs is kept as a table.
//!
//! A table of many columns whose cells hold one word each is likelier a
//! list of labels than a table, and the table detector weighed cells by
//! their words. Counted by spaces, every cell of Chinese text is one word,
//! whatever it holds, so a five-column table of two-ideograph terms was
//! rejected as labels while the same table in English was kept. The page
//! has six rows of five such cells, aligned in columns with no rules.
//! Expected: Markdown writes it as a table of five columns.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Bytes `A`..`J` map to ten ideographs.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
10 beginbfchar\n\
<41> <5E74> <42> <4EFD> <43> <6536> <44> <5165> <45> <652F> <46> <51FA> <47> <5229> <48> <6DA6> <49> <5730> <4A> <533A>\n\
endbfchar\nendcmap CMapName currentdict /CMap defineresource pop end end";

fn page() -> Vec<u8> {
    let cells = ["AB", "CD", "EF", "GH", "IJ"];
    let mut content = String::new();
    for row in 0..6 {
        let y = 700 - row * 20;
        for (col, cell) in cells.iter().enumerate() {
            // Each row shifts the terms so no two rows are alike.
            let text: String = cell
                .chars()
                .map(|c| (b'A' + (c as u8 - b'A' + row as u8) % 10) as char)
                .collect();
            content.push_str(&format!("BT /F1 12 Tf {} {y} Td ({text}) Tj ET\n", 72 + col * 100));
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
         /ToUnicode 6 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{TO_UNICODE}\nendstream", TO_UNICODE.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_five_column_table_of_ideographs_is_a_table() {
    let md = PdfDocument::from_bytes(page())
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let rows: Vec<&str> = md
        .lines()
        .filter(|l| l.starts_with('|') && !l.contains("---"))
        .collect();
    assert!(rows.len() >= 6, "no table: {md}");
    assert!(rows.iter().all(|r| r.matches('|').count() == 6), "not five columns: {md}");
}
