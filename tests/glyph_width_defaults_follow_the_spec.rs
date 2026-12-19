//! Glyph widths a font does not list take the spec's defaults.
//!
//! ISO 32000-1:2008:
//! - Table 117: a CIDFont's `/DW` is "the default width for glyphs in the
//!   CIDFont", default 1000. Without `/DW` the width was guessed (500, 550 or
//!   600) unless the glyph decoded as East-Asian wide.
//! - Table 111 and Table 122: a simple font's code outside FirstChar ..
//!   LastChar takes the descriptor's `/MissingWidth`, default 0. The fallback
//!   was a guessed 500–600.

use pdf_oxide::PdfDocument;

fn file(font: &str, descriptor: &str, content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        font.to_string(),
        descriptor.to_string(),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SerifCJK-Regular \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
         /FontDescriptor 6 0 R >>"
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

const DESCRIPTOR: &str = "<< /Type /FontDescriptor /FontName /SerifCJK-Regular /Flags 4 \
    /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 \
    /StemV 80 >>";

fn origins(pdf: Vec<u8>) -> Vec<f32> {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_chars(0)
        .unwrap()
        .iter()
        .map(|c| c.origin_x)
        .collect()
}

#[test]
fn test_cidfont_without_dw_advances_one_em() {
    // CIDs 34 and 35 (`A`, `B`) at 12 pt; no /W, no /DW: 1000 each.
    let x = origins(file(
        "<< /Type /Font /Subtype /Type0 /BaseFont /SerifCJK-Regular /Encoding /Identity-H \
         /DescendantFonts [7 0 R] >>",
        DESCRIPTOR,
        "BT /F0 12 Tf 72 700 Td <002200230022> Tj ET",
    ));
    assert_eq!(x.len(), 3, "{x:?}");
    assert!((x[1] - x[0] - 12.0).abs() < 0.2, "{x:?}");
    assert!((x[2] - x[1] - 12.0).abs() < 0.2, "{x:?}");
}

/// A simple non-embedded font with a width for `A` (65) only.
fn simple(missing_width: &str) -> Vec<u8> {
    file(
        "<< /Type /Font /Subtype /TrueType /BaseFont /PlainSans /FirstChar 65 /LastChar 65 \
         /Widths [500] /FontDescriptor 6 0 R >>",
        &format!(
            "<< /Type /FontDescriptor /FontName /PlainSans /Flags 32 \
             /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
             /CapHeight 700 /StemV 80 {missing_width} >>"
        ),
        "BT /F0 12 Tf 72 700 Td (ABA) Tj ET",
    )
}

#[test]
fn test_code_past_last_char_takes_missing_width() {
    let x = origins(simple("/MissingWidth 250"));
    assert_eq!(x.len(), 3, "{x:?}");
    assert!((x[1] - x[0] - 6.0).abs() < 0.2, "A is 500: {x:?}");
    assert!((x[2] - x[1] - 3.0).abs() < 0.2, "B takes MissingWidth 250: {x:?}");
}

#[test]
fn test_code_past_last_char_without_missing_width_advances_nothing() {
    let x = origins(simple(""));
    assert_eq!(x.len(), 3, "{x:?}");
    assert!((x[2] - x[1]).abs() < 0.2, "B takes the default MissingWidth 0: {x:?}");
}

/// Two documents whose fonts differ only in their descriptors' /MissingWidth
/// are two fonts: the cross-document font cache must not hand the second
/// document the first one's missing width.
#[test]
fn test_missing_width_distinguishes_otherwise_identical_fonts() {
    let with = origins(simple("/MissingWidth 250"));
    let without = origins(simple(""));
    assert!((with[2] - with[1] - 3.0).abs() < 0.2, "{with:?}");
    assert!((without[2] - without[1]).abs() < 0.2, "{without:?}");
}
