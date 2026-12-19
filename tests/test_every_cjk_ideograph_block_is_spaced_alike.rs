//! Ideographs of every block are treated alike next to a number.
//!
//! Chinese and Japanese set a number among ideographs without a space
//! (`公元前1000年`); a space glyph a producer leaves at that seam is not a
//! word break and is dropped. The pass that drops it knew the main
//! ideograph block and not the compatibility ideographs (U+F900 block), so
//! the same seam kept its space or lost it by which block the ideograph came
//! from. The page shows an ideograph from each block, a space and `1000`, in
//! a simple font whose ToUnicode maps single bytes to them. Expected: both
//! read `<ideograph>1000`.
//!
//! The scripts that take no spaces between words are the same set wherever
//! the question is asked; Unicode's block names give that set (CJK Unified
//! Ideographs, its extensions, and the compatibility ideographs).

use pdf_oxide::PdfDocument;

const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
2 beginbfchar\n<41> <4E2D>\n<42> <F900>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding /ToUnicode 6 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{TO_UNICODE}\nendstream", TO_UNICODE.len()),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

#[test]
fn test_a_number_after_an_ideograph_of_any_block_takes_no_space() {
    for (byte, ideograph) in [("A", '\u{4E2D}'), ("B", '\u{F900}')] {
        let bytes = pdf(&format!("BT /F1 12 Tf 72 700 Td ({byte} 1000) Tj ET"));
        let text = PdfDocument::from_bytes(bytes)
            .expect("parse")
            .extract_text(0)
            .expect("text");
        assert!(
            text.contains(&format!("{ideograph}1000")),
            "{ideograph:?}: the space at the number is kept: {text:?}"
        );
    }
}
