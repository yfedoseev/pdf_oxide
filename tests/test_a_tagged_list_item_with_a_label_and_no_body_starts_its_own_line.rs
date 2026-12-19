//! A tagged list item that has a label and no body — an empty numbered entry
//! between two others — is an item of its own: markdown writes its label on a
//! line of its own, not at the end of the item before it.
//!
//! ISO 32000-1:2008 §14.8.4.3.3: an `LI` holds an optional `Lbl` and an
//! optional `LBody`; an item may have only its label.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A tagged page: a list of three items labelled `1.`, `2.` and `3.`; the
/// second has no body.
fn page() -> Vec<u8> {
    let content = "/Lbl << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (1.) Tj ET EMC\n\
                   /LBody << /MCID 1 >> BDC BT /F1 12 Tf 90 700 Td (first entry text) Tj ET EMC\n\
                   /Lbl << /MCID 2 >> BDC BT /F1 12 Tf 72 684 Td (2.) Tj ET EMC\n\
                   /Lbl << /MCID 3 >> BDC BT /F1 12 Tf 72 668 Td (3.) Tj ET EMC\n\
                   /LBody << /MCID 4 >> BDC BT /F1 12 Tf 90 668 Td (third entry text) Tj ET EMC";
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
        // 6: root; 7: Document; 8: L; 9-11: LI; 12: Lbl (0); 13: LBody (1);
        // 14: Lbl (2); 15: Lbl (3); 16: LBody (4); 17: ParentTree.
        "<< /Type /StructTreeRoot /K 7 0 R /ParentTree 17 0 R /ParentTreeNextKey 1 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R] >>".to_string(),
        "<< /Type /StructElem /S /L /P 7 0 R /K [9 0 R 10 0 R 11 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LI /P 8 0 R /K [12 0 R 13 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LI /P 8 0 R /K [14 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LI /P 8 0 R /K [15 0 R 16 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Lbl /P 9 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /LBody /P 9 0 R /Pg 3 0 R /K 1 >>".to_string(),
        "<< /Type /StructElem /S /Lbl /P 10 0 R /Pg 3 0 R /K 2 >>".to_string(),
        "<< /Type /StructElem /S /Lbl /P 11 0 R /Pg 3 0 R /K 3 >>".to_string(),
        "<< /Type /StructElem /S /LBody /P 11 0 R /Pg 3 0 R /K 4 >>".to_string(),
        "<< /Nums [0 [12 0 R 13 0 R 14 0 R 15 0 R 16 0 R]] >>".to_string(),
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
fn test_an_item_with_a_label_and_no_body_is_on_its_own_line_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let lines: Vec<&str> = md
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert!(lines.contains(&"1. first entry text"), "{md}");
    assert!(lines.contains(&"2."), "the empty item is not on its own line: {md}");
    assert!(lines.contains(&"3. third entry text"), "{md}");
}

#[test]
fn test_an_item_with_a_label_and_no_body_is_not_joined_to_the_item_before_in_html() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("first entry text 2."), "{html}");
    for text in ["first entry text", "third entry text"] {
        assert_eq!(html.matches(text).count(), 1, "{html}");
    }
}
