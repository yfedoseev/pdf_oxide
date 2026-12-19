//! A tagged list item whose body text already begins with a list marker gets
//! one marker in Markdown, not two.
//!
//! ISO 32000-1:2008 §14.8.4.3.3: an `LI` holds an optional `Lbl` and an
//! `LBody`. A producer that writes no `Lbl` and starts the body with the
//! marker it typed (`- Up to 120MHz`) leaves the marker in the text; adding
//! the converter's own `- ` in front of it gave `- - Up to 120MHz`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A tagged page: a list whose first item's body is `Clock Frequency`, with
/// a nested list of two items whose bodies are `- Up to 120MHz` and
/// `- Up to 100MHz`, indented further right.
fn page() -> Vec<u8> {
    let content = "/LBody << /MCID 0 >> BDC BT /F1 10 Tf 72 700 Td (Clock Frequency) Tj ET EMC\n\
                   /LBody << /MCID 1 >> BDC BT /F1 10 Tf 90 686 Td (- Up to 120MHz) Tj ET EMC\n\
                   /LBody << /MCID 2 >> BDC BT /F1 10 Tf 90 672 Td (- Up to 100MHz) Tj ET EMC\n\
                   /P << /MCID 3 >> BDC BT /F1 10 Tf 72 640 Td (Closing paragraph.) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        // 6: root; 7: Document; 8: L; 9: LI; 10: LBody (MCID 0); 11: nested L;
        // 12, 13: LI; 14, 15: LBody (MCIDs 1, 2); 16: P (MCID 3); 17: ParentTree.
        "<< /Type /StructTreeRoot /K 7 0 R /ParentTree 17 0 R /ParentTreeNextKey 1 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R 16 0 R] >>".to_string(),
        "<< /Type /StructElem /S /L /P 7 0 R /K [9 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LI /P 8 0 R /K [10 0 R 11 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LBody /P 9 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /L /P 9 0 R /K [12 0 R 13 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LI /P 11 0 R /K [14 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LI /P 11 0 R /K [15 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LBody /P 12 0 R /Pg 3 0 R /K 1 >>".to_string(),
        "<< /Type /StructElem /S /LBody /P 13 0 R /Pg 3 0 R /K 2 >>".to_string(),
        "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 3 >>".to_string(),
        "<< /Nums [0 [10 0 R 14 0 R 15 0 R 16 0 R]] >>".to_string(),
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

fn markdown() -> String {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    doc.to_markdown(0, &ConversionOptions::default()).unwrap()
}

#[test]
fn test_a_body_starting_with_a_marker_gets_one_marker() {
    let md = markdown();
    assert!(!md.contains("- - "), "{md}");
    for item in ["Up to 120MHz", "Up to 100MHz"] {
        let line = md
            .lines()
            .find(|l| l.contains(item))
            .unwrap_or_else(|| panic!("{md}"));
        assert_eq!(line.trim_start(), format!("- {item}"), "one marker: {md}");
    }
}

#[test]
fn test_the_other_items_and_text_are_unchanged() {
    let md = markdown();
    assert!(md.lines().any(|l| l.trim() == "- Clock Frequency"), "{md}");
    assert!(md.contains("Closing paragraph."), "{md}");
}
