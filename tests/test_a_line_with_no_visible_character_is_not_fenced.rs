//! A line with no visible character is not code. A tagged list item whose
//! body opens with a paragraph holding a lone space gets its marker, and the
//! marker is not fenced as a code block: nothing in that line is set in a
//! code font. A line in a code font with text is still fenced.
//!
//! ISO 32000-1:2008 §14.8.4.3.3: an `LI` holds an `LBody`; the body here holds
//! two paragraphs, the first of them a single space.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Assemble a PDF from its objects, numbered from 1 in order.
fn assemble(objects: &[String]) -> Vec<u8> {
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

/// A tagged page: a heading paragraph, then a list item whose body is a
/// paragraph of one space and a paragraph of text, then a closing paragraph.
fn tagged_page() -> Vec<u8> {
    let content = "/P << /MCID 0 >> BDC BT /F2 12 Tf 72 700 Td (2. Section heading of the minutes) Tj ET EMC\n\
                   /P << /MCID 1 >> BDC BT /F1 12 Tf 90 686 Td ( ) Tj ET EMC\n\
                   /P << /MCID 2 >> BDC BT /F1 12 Tf 90 672 Td (The speaker gave an update on recent work.) Tj ET EMC\n\
                   /P << /MCID 3 >> BDC BT /F1 12 Tf 72 640 Td (Closing paragraph.) Tj ET EMC";
    assemble(&[
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 7 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        // 7: root; 8: Document; 9: P (MCID 0); 10: L; 11: LI; 12: LBody;
        // 13, 14: P (MCIDs 1, 2); 15: P (MCID 3); 16: ParentTree.
        "<< /Type /StructTreeRoot /K 8 0 R /ParentTree 16 0 R /ParentTreeNextKey 1 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 15 0 R] >>".to_string(),
        "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Type /StructElem /S /L /P 8 0 R /K [11 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LI /P 10 0 R /K [12 0 R] >>".to_string(),
        "<< /Type /StructElem /S /LBody /P 11 0 R /K [13 0 R 14 0 R] >>".to_string(),
        "<< /Type /StructElem /S /P /P 12 0 R /Pg 3 0 R /K 1 >>".to_string(),
        "<< /Type /StructElem /S /P /P 12 0 R /Pg 3 0 R /K 2 >>".to_string(),
        "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 3 >>".to_string(),
        "<< /Nums [0 [9 0 R 13 0 R 14 0 R 15 0 R]] >>".to_string(),
    ])
}

/// An untagged page: prose, one line in Courier, prose.
fn code_page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (An opening sentence of plain prose here) Tj ET\n\
                   BT /F2 12 Tf 72 660 Td ($ run --flag input.txt) Tj ET\n\
                   BT /F1 12 Tf 72 620 Td (A closing sentence of plain prose follows) Tj ET";
    assemble(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ])
}

fn markdown(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    doc.to_markdown(0, &ConversionOptions::default()).unwrap()
}

#[test]
fn test_a_list_item_opening_with_a_blank_paragraph_is_not_fenced() {
    let md = markdown(tagged_page());
    assert!(!md.contains("```"), "a line with no visible character was fenced: {md:?}");
    assert!(md.contains("The speaker gave an update on recent work."), "{md:?}");
    assert!(md.contains("Closing paragraph."), "{md:?}");
}

#[test]
fn test_a_code_font_line_with_letters_is_still_fenced() {
    let md = markdown(code_page());
    assert!(md.contains("```\n$ run --flag input.txt\n```"), "{md:?}");
}
