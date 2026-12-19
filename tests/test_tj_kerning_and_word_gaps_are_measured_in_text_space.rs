//! A TJ adjustment is a word gap only when it moves the text a word space's
//! width.
//!
//! ISO 32000-1:2008 §9.4.4: a number in a TJ array moves the text by
//! `-n/1000 × Tfs × Th`. A kern of -30 at 12 pt moves it 0.36 pt, inside a
//! word; -250 moves it 3 pt, about a word space. A threshold computed in
//! points and compared with the raw number made every negative adjustment
//! a break. The page shows `[(Ke) -30 (rn) -250 (gap) -30 (ped)] TJ` in
//! Helvetica, and the same numbers between ideographs. Expected: `Kern
//! gapped`, and the ideographs split only at the -250.

use pdf_oxide::PdfDocument;

const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
4 beginbfchar\n<41> <6F22> <42> <5B57> <43> <6587> <44> <5316>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td [(Ke) -30 (rn) -250 (gap) -30 (ped)] TJ ET\n\
                   BT /F2 12 Tf 72 670 Td [(A) -30 (B) -600 (C) -30 (D)] TJ ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 65 /LastChar 68 \
         /Widths [1000 1000 1000 1000] /ToUnicode 7 0 R >>"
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
    pdf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_kern_is_inside_a_word_and_a_word_space_is_a_break() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(text.contains("Kern gapped"), "latin: {text:?}");
    assert!(
        text.contains("\u{6F22}\u{5B57} \u{6587}\u{5316}")
            || text.contains("\u{6F22}\u{5B57}\u{6587}\u{5316}"),
        "ideographs split inside a kerned pair: {text:?}"
    );
    assert!(!text.contains("\u{6F22} \u{5B57}"), "a -30 kern split ideographs: {text:?}");
}
