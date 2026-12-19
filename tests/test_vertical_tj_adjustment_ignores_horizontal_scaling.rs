//! A TJ adjustment in vertical writing is not scaled by horizontal scaling.
//!
//! ISO 32000-1:2008 §9.4.4: a TJ number moves the next glyph by
//! `−n / 1000 × Tfs`, times `Th` only in horizontal writing; §9.3.4: `Tz`
//! scales horizontal displacement only. Character extraction multiplied
//! every adjustment by `Th`, so at `200 Tz` a vertical adjustment moved the
//! next glyph twice as far.

use pdf_oxide::PdfDocument;

/// A page showing CID 0, a TJ adjustment of −1000, then CID 1 at 10 pt and
/// `tz` % horizontal scaling, in an Identity CIDFont under `/Encoding encoding`.
fn page(encoding: &str, tz: u32) -> Vec<u8> {
    let content = format!("BT /F1 10 Tf {tz} Tz 300 700 Td [<0000> -1000 <0001>] TJ ET");
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
                /CMapName /Adobe-Identity-UCS def /CMapType 2 def \
                1 begincodespacerange <0000> <FFFF> endcodespacerange \
                2 beginbfchar <0000> <0041> <0001> <0042> endbfchar endcmap \
                CMapName currentdict /CMap defineresource pop end end";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /SynthCID /Encoding {encoding} \
             /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
        ),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthCID \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R >>"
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

/// The step from the first character's origin to the second's.
fn step(pdf: Vec<u8>) -> (f32, f32) {
    // The adjustment is wide enough to be a word gap; the space it implies
    // is not one of the two glyphs.
    let chars: Vec<_> = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .filter(|c| !c.char.is_whitespace())
        .collect();
    assert_eq!(chars.len(), 2, "{chars:?}");
    (chars[1].origin_x - chars[0].origin_x, chars[1].origin_y - chars[0].origin_y)
}

#[test]
fn test_vertical_tj_adjustment_ignores_horizontal_scaling() {
    let normal = step(page("/Identity-V", 100));
    let scaled = step(page("/Identity-V", 200));
    assert!((normal.1 - scaled.1).abs() < 0.01, "100 Tz {normal:?} vs 200 Tz {scaled:?}");
}

#[test]
fn test_horizontal_tj_adjustment_keeps_horizontal_scaling() {
    let normal = step(page("/Identity-H", 100));
    let scaled = step(page("/Identity-H", 200));
    assert!(
        (scaled.0 - 2.0 * normal.0).abs() < 0.01,
        "100 Tz {normal:?} vs 200 Tz {scaled:?}"
    );
}
