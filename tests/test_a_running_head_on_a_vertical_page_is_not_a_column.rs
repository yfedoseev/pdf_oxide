//! A horizontal running head on a page of vertical writing is read as a
//! line, not as one of the page's columns.
//!
//! A page of vertical writing (WMode 1, ISO 32000-1:2008 §9.7.4.3) may carry
//! a running head set horizontally across its top, in a font of horizontal
//! writing mode. Its runs are not a column: ordering them among the page's
//! columns put the head between two columns, or cut it into pieces read as
//! columns of their own.
//! The page: four vertical columns of eight glyphs each (CIDs mapped to
//! `A`–`P`... through a ToUnicode CMap), and a running head `Chapter Three`
//! in Helvetica across the top.
//! Expected: in the text, the running head is whole and no column's glyphs
//! are split by it; the columns read right to left.

use pdf_oxide::PdfDocument;

/// Column `k` (from the right) holds CIDs `8k+1 ..= 8k+8`.
fn column_text(k: usize) -> String {
    (0..8)
        .map(|i| char::from(b'A' + (8 * k + i) as u8))
        .collect()
}

fn page() -> Vec<u8> {
    let mut bf = String::new();
    for cid in 1..=32u32 {
        bf.push_str(&format!("<{cid:04X}> <{:04X}>\n", 0x40 + cid));
    }
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
         32 beginbfchar\n{bf}endbfchar\nendcmap\n\
         CMapName currentdict /CMap defineresource pop\nend\nend"
    );
    let mut content = String::from("BT /F2 10 Tf 1 0 0 1 300 760 Tm (Chapter Three) Tj ET\n");
    content.push_str("BT /F1 12 Tf\n");
    for k in 0..4 {
        let x = 520.0 - 24.0 * k as f32;
        for i in 0..8 {
            let y = 720.0 - 12.0 * i as f32;
            content.push_str(&format!("1 0 0 1 {x} {y} Tm <{:04X}> Tj\n", 8 * k + i + 1));
        }
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 8 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /TestFont /Encoding /Identity-V \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestFont \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /DW 1000 /DW2 [880 -1000] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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

#[test]
fn test_a_running_head_on_a_vertical_page_is_not_a_column() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let squeezed: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(squeezed.contains("ChapterThree"), "the running head is whole: {text:?}");
    let mut last = None;
    for k in 0..4 {
        let col = column_text(k);
        let at = squeezed
            .find(&col)
            .unwrap_or_else(|| panic!("column {k} `{col}` is not whole: {text:?}"));
        if let Some(prev) = last {
            assert!(at > prev, "the columns read right to left: {text:?}");
        }
        last = Some(at);
    }
}
