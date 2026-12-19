//! An operator takes the operands just before it; one short of operands, or
//! given one of the wrong type, is skipped and reported.
//!
//! ISO 32000-1:2008 §7.8.2: an operator's operands precede it. Each operator
//! read its operands from the start of the list, so a stray number left in
//! front (`9 50 60 m`) shifted every coordinate, and a missing or non-numeric
//! operand was replaced by a default (`0.5 rg` set red 0.5, `2 0 0 2 cm`
//! scaled by two) with nothing said. The operands an operator needs
//! shall immediately precede it and none shall be left over, so the last ones
//! are the operator's, and an operator that cannot be satisfied is skipped.

use pdf_oxide::document::PdfDocument;

fn page(content: &[u8]) -> PdfDocument {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut off = Vec::new();
    let objects: [Vec<u8>; 5] = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    for (i, o) in objects.iter().enumerate() {
        off.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

fn content_warnings(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.spec_section == Some("7.8.2"))
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_a_stray_leading_operand_does_not_shift_a_path() {
    let doc = page(b"9 50 60 m 150 60 l S");
    let paths = doc.extract_paths(0).unwrap();
    assert_eq!(paths.len(), 1);
    let b = paths[0].bbox;
    assert!((b.x - 50.0).abs() < 0.01, "the path starts at x {}, expected 50", b.x);
    assert!(!content_warnings(&doc).is_empty(), "the stray operand is not reported");
}

#[test]
fn test_a_stray_leading_operand_does_not_shift_a_colour() {
    let doc = page(b"1 1 0 0 rg 50 50 100 75 re f");
    let fill = doc.extract_paths(0).unwrap()[0].fill_color.expect("fill");
    assert_eq!((fill.r, fill.g, fill.b), (1.0, 0.0, 0.0));
}

#[test]
fn test_a_colour_short_of_operands_is_skipped() {
    let doc = page(b"0 0 1 rg 0.5 rg 50 50 100 75 re f");
    let fill = doc.extract_paths(0).unwrap()[0].fill_color.expect("fill");
    assert_eq!((fill.r, fill.g, fill.b), (0.0, 0.0, 1.0), "`0.5 rg` set a colour");
    assert!(!content_warnings(&doc).is_empty(), "the skipped `rg` is not reported");
}

#[test]
fn test_a_colour_with_a_non_numeric_operand_is_skipped() {
    let doc = page(b"0 0 1 rg 1 (x) 0 rg 50 50 100 75 re f");
    let fill = doc.extract_paths(0).unwrap()[0].fill_color.expect("fill");
    assert_eq!((fill.r, fill.g, fill.b), (0.0, 0.0, 1.0));
}

#[test]
fn test_a_matrix_short_of_operands_is_skipped() {
    let doc = page(b"2 0 0 2 cm 50 50 100 75 re f");
    let b = doc.extract_paths(0).unwrap()[0].bbox;
    assert!(
        (b.width - 100.0).abs() < 0.01,
        "`2 0 0 2 cm` scaled the page: width {}",
        b.width
    );
}

#[test]
fn test_a_stray_leading_operand_does_not_move_text() {
    let doc = page(b"BT /F1 12 Tf 5 72 700 Td (Sample) Tj ET");
    let chars = doc.extract_chars(0).unwrap();
    let first = chars.first().expect("a glyph");
    assert!((first.bbox.x - 72.0).abs() < 0.5, "the text starts at x {}", first.bbox.x);
}
