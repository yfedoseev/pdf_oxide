//! Half-width Latin and digits in an Adobe-Japan1 font read as ASCII.
//!
//! A composite font whose descendant declares the Adobe-Japan1 character
//! collection, drawn with `Identity-H` and no `/ToUnicode`, is decoded through
//! the collection's CID-to-Unicode table (ISO 32000-1:2008 §9.10.2). Adobe-Japan1
//! sets half-width Latin and digits at CIDs 231–325 (and 8719 for the
//! backslash), apart from the proportional set at 1–95; without them in the
//! table, CID 250 fell back to being read as a code point and came out as
//! Latin-1 `ú` where the page shows `3`.

use pdf_oxide::PdfDocument;

fn page(cids: &[u16]) -> Vec<u8> {
    let hex: String = cids.iter().map(|c| format!("{c:04X}")).collect();
    let content = format!("BT /F0 12 Tf 72 700 Td <{hex}> Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /Ryumin-Light /Encoding /Identity-H \
         /DescendantFonts [6 0 R] >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Ryumin-Light \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 2 >> \
         /FontDescriptor 7 0 R /DW 500 >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /Ryumin-Light /Flags 6 \
         /FontBBox [-170 -331 1024 903] /ItalicAngle 0 /Ascent 723 /Descent -241 \
         /CapHeight 709 /StemV 69 >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
fn test_japan1_half_width_digits_and_letters_read_as_ascii() {
    // `3A}` at the half-width CIDs 250, 264 and 324.
    let doc = PdfDocument::from_bytes(page(&[250, 264, 324])).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("3A}"), "{text:?}");
}
