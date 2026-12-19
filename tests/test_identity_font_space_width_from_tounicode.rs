//! An Identity-encoded font's word gap is measured against its own space.
//!
//! ISO 32000-1 §9.10.3: ToUnicode says which code is U+0020; under
//! Identity-H that code is the CID, whose advance §9.7.4.3 gives in /W (or
//! /DW). Every Identity-encoded Type0 font took a fixed 0.25 em space instead,
//! so a font with a narrow space glued words whose gaps were under an eighth
//! of an em. The default stays the ceiling for a wider space.

use pdf_oxide::PdfDocument;

/// One line showing `Ab` twice, each in its own text object, the second
/// `gap` thousandths of an em after the first, in an Identity-H font whose ToUnicode maps CID 3 to a space
/// `space` units wide (`None`: no CID maps to a space).
fn pdf(space: Option<u32>, gap: u32) -> Vec<u8> {
    // 10 pt: each glyph is 500 units = 5 pt, a word 10 pt; each word is
    // its own text object.
    let x2 = 100.0 + 10.0 + gap as f32 / 100.0;
    let content = format!(
        "BT /F1 10 Tf 100 700 Td <00010002> Tj ET BT /F1 10 Tf {x2} 700 Td <00010002> Tj ET"
    );
    let (space_map, space_w) = match space {
        Some(w) => ("<0003> <0020>\n", format!(" 3 [{w}]")),
        None => ("", String::new()),
    };
    let entries = if space.is_some() { 3 } else { 2 };
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         /CMapName /Test def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {entries} beginbfchar\n<0001> <0041>\n<0002> <0062>\n{space_map}endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /Sub /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Sub \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 8 0 R /DW 1000 /W [1 [500 500]{space_w}] >>"
        ),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        "<< /Type /FontDescriptor /FontName /Sub /Flags 32 /FontBBox [0 0 1000 1000] \
         /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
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

fn text(space: Option<u32>, gap: u32) -> String {
    PdfDocument::from_bytes(pdf(space, gap))
        .unwrap()
        .extract_text(0)
        .unwrap()
        .trim()
        .to_string()
}

#[test]
fn test_narrow_space_splits_a_small_word_gap() {
    assert_eq!(text(Some(180), 110), "Ab Ab");
}

/// A space wider than the default does not raise the bar: the default is the
/// ceiling, so a 0.15 em gap is still a word gap.
#[test]
fn test_wide_space_keeps_the_default_bar() {
    assert_eq!(text(Some(400), 150), "Ab Ab");
}

/// **The control.** With no CID mapped to a space, the 0.25 em default
/// decides as before: a 0.11 em gap is no word gap, a 0.2 em gap is.
#[test]
fn test_no_space_glyph_keeps_the_default() {
    assert_eq!(text(None, 110), "AbAb");
    assert_eq!(text(None, 200), "Ab Ab");
}
