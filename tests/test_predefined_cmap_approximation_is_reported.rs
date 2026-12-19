//! A CMap name outside Table 118 is reported when a font uses it.
//!
//! §9.7.5.2, Table 118: a Type 0 font may name a predefined CMap instead of
//! embedding one, and that CMap decides which CID each code selects. The
//! Table 118 CMaps are bundled. For any other name there is no table, so
//! codes are taken as CIDs (or matched through Unicode for widths): glyphs
//! and widths can be wrong with no sign, and the approximation is reported.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

fn pdf(cmap: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td <8260> Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /MS-Mincho /Encoding /{cmap} \
             /DescendantFonts [6 0 R] >>"
        ),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /MS-Mincho \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 2 >> \
         /FontDescriptor 7 0 R >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /MS-Mincho /Flags 4 /FontBBox [0 0 1000 1000] \
         /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn cmap_warnings(cmap: &str) -> usize {
    let doc = PdfDocument::from_bytes(pdf(cmap)).unwrap();
    let _ = doc.extract_text(0).unwrap();
    doc.take_structured_warnings()
        .iter()
        .filter(|w| w.category == WarningCategory::Font && w.message.contains("predefined CMap"))
        .count()
}

#[test]
fn test_a_cmap_outside_table_118_is_reported_as_approximated() {
    assert_eq!(cmap_warnings("UniJIS2004-UTF16-H"), 1);
}

#[test]
fn test_a_table_118_cmap_is_not_reported() {
    assert_eq!(cmap_warnings("90ms-RKSJ-H"), 0);
}

#[test]
fn test_identity_is_not_reported() {
    assert_eq!(cmap_warnings("Identity-H"), 0);
}
