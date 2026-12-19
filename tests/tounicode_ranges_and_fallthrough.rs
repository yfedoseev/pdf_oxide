//! A ToUnicode `bfrange` maps every code of its range, and a code the
//! ToUnicode CMap does not map falls through to the next method.
//!
//! ISO 32000-1:2008 §9.10.3: each code of a `bfrange` from srcCode1 to
//! srcCode2 maps to the destination incremented by its distance from
//! srcCode1. The parser stopped after 10 001 codes, and a range whose end
//! was below its start mapped its start code. §9.10.2 lists the methods of
//! mapping a code to Unicode "in the priority given": a code the ToUnicode
//! CMap leaves out goes on to the next method — for a font of a registered
//! Adobe collection, the collection's `Adobe-<Ordering>-UCS2` CMap — rather
//! than becoming U+FFFD.

use pdf_oxide::PdfDocument;

/// A page showing the two-byte codes `codes` in a Type0 font with
/// `Identity-H`, the descendant's `ordering`, and the ToUnicode CMap body
/// `tounicode`.
fn page(ordering: &str, tounicode: &str, codes: &[u16]) -> Vec<u8> {
    let hex: String = codes.iter().map(|c| format!("{c:04X}")).collect();
    let content = format!("BT /F0 12 Tf 72 700 Td <{hex}> Tj ET");
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CMapName /Test-UCS def\n1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
         {tounicode}\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SerifCJK-Regular /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
            .to_string(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SerifCJK-Regular \
             /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 0 >> \
             /FontDescriptor 7 0 R /DW 1000 >>"
        ),
        "<< /Type /FontDescriptor /FontName /SerifCJK-Regular /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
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

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_bfrange_longer_than_ten_thousand_codes_maps_its_tail() {
    // <0100>..<4FFF> → U+4E00…; code 0x4000 is 0x3F00 past the start.
    let t = text(page(
        "Identity",
        "1 beginbfrange\n<0100> <4FFF> <4E00>\nendbfrange",
        &[0x0100, 0x4000],
    ));
    assert!(t.contains('\u{4E00}'), "{t:?}");
    assert!(t.contains('\u{8D00}'), "a code past the first 10 001 of the range: {t:?}");
}

#[test]
fn test_reversed_bfrange_maps_nothing() {
    // A range whose end is below its start covers no code; 0x0050 and the
    // codes "between" are not mapped to the destination.
    let t = text(page(
        "Identity",
        "2 beginbfrange\n<0050> <0040> <0058>\n<0041> <0041> <0041>\nendbfrange",
        &[0x0041, 0x0050],
    ));
    assert!(t.contains('A'), "{t:?}");
    assert!(!t.contains('X'), "the reversed range mapped its start code: {t:?}");
}

#[test]
fn test_code_missing_from_tounicode_falls_through_to_the_collection() {
    // The ToUnicode maps CID 843 only; CID 844 is ぃ (U+3043) in Adobe-Japan1.
    let t = text(page("Japan1", "1 beginbfchar\n<034B> <3042>\nendbfchar", &[843, 844]));
    assert!(t.contains("\u{3042}\u{3043}"), "{t:?}");
    assert!(!t.contains('\u{FFFD}'), "{t:?}");
}
