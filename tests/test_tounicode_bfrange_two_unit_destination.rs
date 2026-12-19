//! A ToUnicode `bfrange` whose destination is two UTF-16 units maps each
//! code in the range.
//!
//! ISO 32000-1:2008 §9.10.3: in `srcCode1 srcCode2 dstString`, `dstString` is
//! UTF-16BE and the codes after the first map to it with its last byte
//! incremented. An eight-hex-digit destination is two UTF-16 units — two BMP
//! characters, or one surrogate pair. It was read as one 32-bit scalar: a
//! value past U+10FFFF mapped nothing, so the range's codes fell back to the
//! CID-as-Unicode guess.

use pdf_oxide::PdfDocument;

/// A page showing `codes` (hex) at 10 pt in an Identity-H CIDFont with no
/// embedded program whose ToUnicode holds `ranges` (`n beginbfrange …`).
fn page(codes: &str, ranges: &str) -> Vec<u8> {
    let content = format!("BT /F1 10 Tf 72 700 Td <{codes}> Tj ET");
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
         /CMapName /Adobe-Identity-UCS def /CMapType 2 def \
         1 begincodespacerange <0000> <FFFF> endcodespacerange \
         {ranges} endcmap CMapName currentdict /CMap defineresource pop end end"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SynthCID /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthCID \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 500 >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SynthCID /Flags 4 /FontBBox [0 -200 1000 800] \
         /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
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

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_two_bmp_unit_destination_increments_its_last_unit() {
    let t = text(page("004100420043", "1 beginbfrange <0041> <0043> <00660066> endbfrange"));
    assert!(t.contains("fffgfh"), "{t:?}");
}

#[test]
fn test_two_unit_destination_whose_value_is_a_scalar_is_still_two_units() {
    // As one integer 0x00010041 is the scalar U+10041; as UTF-16BE it is
    // U+0001 then `A`, and the next code maps to U+0001 then `B`.
    let t = text(page("00410042", "1 beginbfrange <0041> <0042> <00010041> endbfrange"));
    assert!(!t.contains('\u{10041}') && !t.contains('\u{10042}'), "{t:?}");
    assert!(t.contains('A') && t.contains('B'), "{t:?}");
}

#[test]
fn test_surrogate_pair_destination_still_maps_one_character() {
    let t = text(page("00500051", "1 beginbfrange <0050> <0051> <D835DC00> endbfrange"));
    assert!(t.contains("\u{1D400}\u{1D401}"), "{t:?}");
}
