//! HTML gives a right-to-left block its direction.
//!
//! A Hebrew or Arabic paragraph was written as a bare `<p>`, so a browser
//! laid it out left-to-right: the text collapsed to the left margin and a
//! line-final full stop landed at the wrong end. A block whose first strong
//! character is right-to-left (UAX #9, rule P2) now carries `dir="rtl"`; a
//! left-to-right block is written as before.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A Hebrew line (codes A..F → א..ו via /ToUnicode) and, well below it, an
/// English line in the same font.
fn document() -> Vec<u8> {
    let tounicode = "/CIDInit /ProcSet findresource begin\n\
        12 dict begin begincmap\n\
        1 begincodespacerange <00> <FF> endcodespacerange\n\
        6 beginbfchar\n\
        <41> <05D0>\n<42> <05D1>\n<43> <05D2>\n<44> <05D3>\n<45> <05D4>\n<46> <05D5>\n\
        endbfchar\n\
        endcmap CMapName currentdict /CMap defineresource pop end end";
    let content = "BT /F1 14 Tf 1 0 0 1 300 700 Tm (ABC DEF) Tj ET\n\
                   BT /F2 14 Tf 1 0 0 1 72 600 Tm (An English paragraph follows it.) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
         /ToUnicode 6 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{tounicode}\nendstream", tounicode.len() + 1),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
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
fn test_a_right_to_left_block_carries_its_direction() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let hebrew_block = html
        .lines()
        .find(|l| l.contains('\u{05D0}'))
        .unwrap_or_else(|| panic!("no Hebrew block:\n{html}"));
    assert!(
        hebrew_block.contains("dir=\"rtl\""),
        "the Hebrew block has no direction:\n{html}"
    );
    let english_block = html
        .lines()
        .find(|l| l.contains("English paragraph"))
        .unwrap_or_else(|| panic!("no English block:\n{html}"));
    assert!(!english_block.contains("dir="), "the English block was given one:\n{html}");
}
