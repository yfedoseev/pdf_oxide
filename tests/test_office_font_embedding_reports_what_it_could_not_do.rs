//! Office export reports a font it could not prepare for embedding.
//!
//! Exporting to DOCX embeds the PDF's font programs after patching in a
//! Unicode cmap and widths. When a program could not be patched, it was
//! passed on as it was, without a word: the office document then drew that
//! font's text with a substitute, and nothing told the caller why.

#![cfg(feature = "office")]

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// A page whose Type0 font carries a /ToUnicode map but a /FontFile2 that is
/// not a TrueType program.
fn document() -> Vec<u8> {
    let tounicode = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
        1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
        2 beginbfchar\n<0041> <0041>\n<0042> <0042>\nendbfchar\n\
        endcmap CMapName currentdict /CMap defineresource pop end end";
    let program = "this is not a font program at all";
    let content = "BT /F1 12 Tf 72 700 Td <00410042> Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Broken /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Broken \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /CIDToGIDMap /Identity /DW 600 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{tounicode}\nendstream", tounicode.len() + 1),
        "<< /Type /FontDescriptor /FontName /ABCDEF+Broken /Flags 4 \
         /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
         /CapHeight 700 /StemV 80 /FontFile2 9 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{program}\nendstream", program.len() + 1),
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
fn test_a_font_that_could_not_be_prepared_is_reported() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    doc.to_docx_bytes_flow().expect("docx");
    let warnings = doc.structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.category == WarningCategory::Font && w.message.contains("Broken")),
        "no font warning: {warnings:?}"
    );
}
