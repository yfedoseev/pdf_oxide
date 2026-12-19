//! A `/ToUnicode` CMap whose `bfrange` block is written on one line maps
//! every glyph, not only the first.
//!
//! ISO 32000-1:2008 §9.10.3 / §9.7.5.4: a CMap is a PostScript program and
//! its whitespace is not significant. One Chinese typesetter's export writes
//! `100 beginbfrange<0bb9> <0bb9> <788d><0bba> <0bba> <7231>…` — every
//! entry of a block on one line, the first glued to the operator. The
//! parser read one entry per LINE, kept the first and lost the other
//! ninety-nine. The fonts are Type0 / Identity-H with a vendor-private
//! `CIDSystemInfo` (Registry Founder, Ordering PKU2), so no predefined CMap
//! could fill the gap: every glyph but one decoded to U+FFFD and the page's
//! text came out empty, where pdfminer, poppler and MuPDF all read the
//! embedded CMap and returned the text.

use pdf_oxide::PdfDocument;

/// One line of Identity-H text — CIDs 0x0bb9 0x0bba 0x0bbe — with a
/// ToUnicode CMap mapping them to 碍 爱 安, written the way the producer
/// writes it.
fn founder_page(one_line_cmap: bool) -> Vec<u8> {
    let cmap: String = if one_line_cmap {
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CIDSystemInfo \
         <</Registry (SSJ+0) /Ordering (Founder) /Supplement 0 >> def/CMapName /SSJ+0 def\
         /CMapVersion 1.000 def/CMapType 2 def1 begincodespacerange <0000> <ffff> \
         endcodespacerange3 beginbfrange<0bb9> <0bb9> <788d><0bba> <0bba> <7231><0bbe> \
         <0bbe> <5b89>endbfrange endcmap CMapName currentdict /CMap defineresource pop end end"
            .to_string()
    } else {
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         1 begincodespacerange\n<0000> <ffff>\nendcodespacerange\n\
         3 beginbfrange\n<0bb9> <0bb9> <788d>\n<0bba> <0bba> <7231>\n<0bbe> <0bbe> <5b89>\n\
         endbfrange\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend"
            .to_string()
    };
    let content = b"BT /F1 12 Tf 40 100 Td <0bb90bba0bbe> Tj ET\n";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let last = 8usize;
    let mut off = vec![0usize; last + 1];
    let mut obj = |pdf: &mut Vec<u8>, id: usize, dict: &str, data: Option<&[u8]>| {
        off[id] = pdf.len();
        match data {
            None => pdf.extend_from_slice(format!("{id} 0 obj\n{dict}\nendobj\n").as_bytes()),
            Some(d) => {
                pdf.extend_from_slice(
                    format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", d.len()).as_bytes(),
                );
                pdf.extend_from_slice(d);
                pdf.extend_from_slice(b"\nendstream\nendobj\n");
            },
        }
    };
    obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>", None);
    obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", None);
    obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content));
    obj(
        &mut pdf,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /SSJ-PK7482 /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>",
        None,
    );
    obj(
        &mut pdf,
        6,
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SSJ-PK7482 \
         /CIDSystemInfo << /Registry (Founder) /Ordering (PKU2) /Supplement 0 >> \
         /DW 1000 /FontDescriptor 7 0 R >>",
        None,
    );
    obj(
        &mut pdf,
        7,
        "<< /Type /FontDescriptor /FontName /SSJ-PK7482 /Flags 4 /FontBBox [0 -200 1000 900] \
         /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>",
        None,
    );
    obj(&mut pdf, 8, "", Some(cmap.as_bytes()));
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

#[test]
fn test_every_glyph_maps_when_the_bfrange_block_is_one_line() {
    let doc = PdfDocument::from_bytes(founder_page(true)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(
        text.contains("碍爱安"),
        "all three CIDs map through the one-line ToUnicode; got {text:?}"
    );
    assert!(!text.contains('\u{FFFD}'), "no replacement characters: {text:?}");
}

#[test]
fn test_premise_the_same_cmap_one_entry_per_line_maps_every_glyph() {
    let doc = PdfDocument::from_bytes(founder_page(false)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("碍爱安"), "control: {text:?}");
}

#[test]
fn test_chars_carry_the_mapped_code_points_not_private_use_or_replacement() {
    let doc = PdfDocument::from_bytes(founder_page(true)).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let s: String = chars.iter().map(|c| c.char).collect();
    assert_eq!(s, "碍爱安");
    assert!(chars
        .iter()
        .all(|c| !(0xE000..=0xF8FF).contains(&(c.char as u32)) && c.char != '\u{FFFD}'));
}
