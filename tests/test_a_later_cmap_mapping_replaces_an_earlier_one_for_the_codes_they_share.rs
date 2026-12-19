//! In an embedded Encoding CMap, a mapping defined later replaces an earlier
//! one for the codes both cover, whichever range starts lower.
//!
//! Input: a Type0 font in the Adobe-Japan1 collection, not embedded, with no
//! `/ToUnicode`, whose `/Encoding` is an embedded CMap with a two-byte
//! codespace. Three CMaps:
//! 1. `<0010> <001F> 50` then `<0000> <00FF> 20` (two `cidrange` blocks);
//! 2. the same two ranges in the other order (the control);
//! 3. `cidchar <0015> 50` then `cidrange <0000> <00FF> 20`.
//!
//! Each page shows code `<0015>`.
//!
//! Expected: 1 → CID 41 (`H`), 2 → CID 55 (`V`), 3 → CID 41 (`H`). ISO
//! 32000-1:2008 §9.7.5: a CMap is a PostScript program whose mapping
//! operators take effect in the order the program runs them, so a later
//! `cidrange`/`cidchar` that covers a code replaces what an earlier one set;
//! the reference readers apply CMaps the same way. Adobe-Japan1 CIDs 1-95
//! are U+0020-U+007E, so CID 41 is `H`, CID 50 `Q` and CID 55 `V`.
//! Letting the range with the higher start win reads `V` in case 1, and
//! letting `cidchar` always win reads `Q` in case 3.

use pdf_oxide::PdfDocument;

fn page(cmap_body: &str) -> Vec<u8> {
    let content = "BT /F0 12 Tf 72 700 Td <0015> Tj ET";
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> def\n\
         /CMapName /Test-Order def\n/CMapType 1 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n{cmap_body}\nendcmap\n\
         CMapName currentdict /CMap defineresource pop\nend\nend"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SerifCJK-Regular /Encoding 8 0 R \
         /DescendantFonts [6 0 R] >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SerifCJK-Regular \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 1000 >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SerifCJK-Regular /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!(
            "<< /Type /CMap /CMapName /Test-Order \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
             /Length {} >>\nstream\n{cmap}\nendstream",
            cmap.len()
        ),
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

fn text(cmap_body: &str) -> String {
    PdfDocument::from_bytes(page(cmap_body))
        .unwrap()
        .extract_text(0)
        .unwrap()
        .trim()
        .to_string()
}

#[test]
fn test_a_later_wide_range_replaces_an_earlier_narrow_one() {
    let t = text(
        "1 begincidrange\n<0010> <001F> 50\nendcidrange\n\
         1 begincidrange\n<0000> <00FF> 20\nendcidrange",
    );
    assert_eq!(
        t, "H",
        "the later range maps 0x15 to CID 20 + 0x15 = 41 (`H`); CID 55 (`V`) is the \
         earlier range, kept because it starts higher. Got {t:?}"
    );
}

/// **The control.** The narrow range comes later, so it wins.
#[test]
fn test_a_later_narrow_range_replaces_an_earlier_wide_one() {
    let t = text(
        "1 begincidrange\n<0000> <00FF> 20\nendcidrange\n\
         1 begincidrange\n<0010> <001F> 50\nendcidrange",
    );
    assert_eq!(t, "V", "the later range maps 0x15 to CID 50 + 5 = 55 (`V`). Got {t:?}");
}

#[test]
fn test_a_later_range_replaces_an_earlier_cidchar() {
    let t = text(
        "1 begincidchar\n<0015> 50\nendcidchar\n\
         1 begincidrange\n<0000> <00FF> 20\nendcidrange",
    );
    assert_eq!(
        t, "H",
        "the range defined after the cidchar maps 0x15 to CID 41 (`H`); CID 50 \
         (`Q`) is the earlier cidchar. Got {t:?}"
    );
}
