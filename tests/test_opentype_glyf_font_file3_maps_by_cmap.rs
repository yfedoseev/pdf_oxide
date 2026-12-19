//! A glyf-flavoured OpenType program under `/FontFile3` keeps the TrueType
//! cmap fallback.
//!
//! §9.9, Table 126: `/FontFile3` with `/Subtype /OpenType` may hold the program
//! of a TrueType or CIDFontType2 font, and such a program carries a `glyf`
//! table. Every `/FontFile3` payload was taken for CFF, so a CIDFontType2 with
//! no `/ToUnicode` lost the font's own cmap as its route to Unicode (§9.10.2),
//! which the same program under `/FontFile2` has.

use pdf_oxide::PdfDocument;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// DejaVu Sans with its `post` table set to format 3, which names no glyph,
/// so the program's cmap is its only route from a glyph to Unicode.
fn nameless_font() -> Vec<u8> {
    let mut font = DEJAVU.to_vec();
    let tables = u16::from_be_bytes([font[4], font[5]]) as usize;
    let post = (0..tables)
        .map(|i| 12 + 16 * i)
        .find(|&rec| &font[rec..rec + 4] == b"post")
        .map(|rec| u32::from_be_bytes(font[rec + 8..rec + 12].try_into().unwrap()) as usize)
        .expect("post table");
    font[post..post + 4].copy_from_slice(&[0, 3, 0, 0]);
    font
}

/// `Hi` with no `/ToUnicode`. Composite: DejaVu Sans glyph ids through
/// Identity-H and an identity CIDToGIDMap. Simple: a symbolic TrueType font
/// with no `/Encoding`, whose codes select glyphs through the program's own
/// cmap (§9.6.6.4).
fn page(composite: bool, font_file_key: &str, font_file_subtype: &str) -> Vec<u8> {
    let content = if composite {
        "BT /F1 12 Tf 72 700 Td <002B004C> Tj ET"
    } else {
        "BT /F1 12 Tf 72 700 Td (Hi) Tj ET"
    };
    let font = if composite {
        b"<< /Type /Font /Subtype /Type0 /BaseFont /DejaVuSans /Encoding /Identity-H \
          /DescendantFonts [6 0 R] >>"
            .to_vec()
    } else {
        b"<< /Type /Font /Subtype /TrueType /BaseFont /DejaVuSans \
          /FirstChar 72 /LastChar 105 /MissingWidth 600 /FontDescriptor 7 0 R >>"
            .to_vec()
    };
    let flags = if composite { 32 } else { 4 };
    let font_program = nameless_font();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        font,
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /DejaVuSans \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
          /CIDToGIDMap /Identity /FontDescriptor 7 0 R /DW 600 >>"
            .to_vec(),
        format!(
            "<< /Type /FontDescriptor /FontName /DejaVuSans /Flags {flags} \
             /FontBBox [0 -236 1000 928] /ItalicAngle 0 /Ascent 928 /Descent -236 \
             /CapHeight 729 /StemV 80 /{font_file_key} 8 0 R >>"
        )
        .into_bytes(),
        [
            format!("<< /Length {}{font_file_subtype} >>\nstream\n", font_program.len())
                .into_bytes(),
            font_program,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.extract_text(0).expect("extract").trim().to_string()
}

#[test]
fn test_font_file3_opentype_with_glyf_maps_through_its_cmap() {
    for composite in [true, false] {
        assert_eq!(
            text(page(composite, "FontFile3", " /Subtype /OpenType")),
            "Hi",
            "composite: {composite}"
        );
    }
}

#[test]
fn test_font_file2_control_maps_through_its_cmap() {
    for composite in [true, false] {
        assert_eq!(text(page(composite, "FontFile2", "")), "Hi", "composite: {composite}");
    }
}
