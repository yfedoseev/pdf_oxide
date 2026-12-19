//! A composite font's space is the glyph its CMap selects for the space
//! code, and a code that is cut short is no code at all.
//!
//! Input, case 1: a Type0 font in the Adobe-Japan1 collection, not embedded,
//! no `/ToUnicode`, whose `/Encoding` is an embedded one-byte CMap
//! (`/Sample-H`) mapping codes 0x20..=0x7E to CIDs 1..=95, so code 0x20 is
//! CID 1, the space. `/W [1 [250] 32 [2000]]`: the space is 0.25 em, and
//! CID 32 (code 0x3F) is a 2-em glyph. The page shows `[<61> -500 <62>] TJ`:
//! `a`, a 0.5 em gap, `b`.
//!
//! Expected, case 1: `a b`. ISO 32000-1:2008 §9.7.6.2 / §9.7.4.3: a code
//! selects its CID through the CMap, and `/W` is keyed by CID, so the space
//! glyph is CID 1 at 250 units. A word gap of 0.5 em is twice that space.
//! Taking `/W` at CID 0x20 (the code read as a CID) makes the space 2 em
//! wide, and the gap no longer reads as one between words.
//!
//! Input, case 2: a Type0 Identity-H font whose `/ToUnicode` maps `<0041>`
//! to `A` and `<FFFF>` to `Z`. The page shows the three bytes `<004100>`.
//!
//! Expected, case 2: `A` and no `Z`. §9.7.6.2: a final byte that only
//! partially matches the two-byte codespace is an invalid code, mapped to
//! nothing (a substitute glyph); it is not code 0xFFFF, which the
//! `/ToUnicode` defines.

mod common;

use pdf_oxide::PdfDocument;

/// A one-page file: objects 1-3 are the catalog, pages and page (font
/// `/F1` = object 5), object 4 the content stream, then `rest` from 5.
fn file(content: &str, rest: &[String]) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 5 + rest.len()];
    buf.extend_from_slice(b"%PDF-1.4\n");
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, content.as_bytes());
    for (i, body) in rest.iter().enumerate() {
        common::obj(&mut buf, &mut off, 5 + i, body);
    }
    common::write_xref(&mut buf, &off);
    buf
}

fn cmap_stream(dict: &str, program: &str) -> String {
    format!("<< {dict} /Length {} >>\nstream\n{program}\nendstream", program.len())
}

/// The text of `[<61> -500 <62>] TJ` (`a`, a 0.5 em gap, `b`) in a Japan1
/// font whose embedded one-byte CMap maps 0x20..=0x7E to CIDs 1..=95, with
/// the CIDFont's `/W` set to `widths`.
fn gap_text(widths: &str) -> String {
    let program = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                   /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> def\n\
                   /CMapName /Sample-H def\n/CMapType 1 def\n\
                   1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                   1 begincidrange\n<20> <7E> 1\nendcidrange\nendcmap\n\
                   CMapName currentdict /CMap defineresource pop\nend\nend";
    let rest = [
        "<< /Type /Font /Subtype /Type0 /BaseFont /SampleMincho /Encoding 8 0 R \
         /DescendantFonts [6 0 R] >>"
            .to_string(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SampleMincho \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
             /FontDescriptor 7 0 R /DW 500 /W {widths} >>"
        ),
        "<< /Type /FontDescriptor /FontName /SampleMincho /Flags 32 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        cmap_stream(
            "/Type /CMap /CMapName /Sample-H \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >>",
            program,
        ),
    ];
    let pdf = file("BT /F1 12 Tf 72 700 Td [<61> -500 <62>] TJ ET", &rest);
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

/// **The control.** With no `/W` entry at CID 32 the space width is 250
/// either way, so the gap reads as a word gap; if this fails, the fixture
/// does not reach the space-width threshold.
#[test]
fn test_a_half_em_gap_is_a_word_gap_beside_a_quarter_em_space() {
    let text = gap_text("[1 [250]]");
    assert_eq!(text.trim(), "a b", "{text:?}");
}

#[test]
fn test_the_space_width_is_read_at_the_cid_of_the_space_code() {
    let text = gap_text("[1 [250] 32 [2000]]");
    assert_eq!(
        text.trim(),
        "a b",
        "code 0x20 selects CID 1, whose /W width is 250; a 500-unit gap is two \
         spaces wide. Reading /W at CID 0x20 (2000) hides the word gap. Got {text:?}"
    );
}

#[test]
fn test_a_dangling_byte_is_not_read_as_code_ffff() {
    let tounicode = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                     1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                     2 beginbfchar\n<0041> <0041>\n<FFFF> <005A>\nendbfchar\n\
                     endcmap CMapName currentdict /CMap defineresource pop end end";
    let rest = [
        "<< /Type /Font /Subtype /Type0 /BaseFont /SampleSans /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SampleSans \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 600 >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SampleSans /Flags 32 \
         /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        cmap_stream("", tounicode),
    ];
    let pdf = file("BT /F1 24 Tf 72 700 Td <004100> Tj ET", &rest);
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains('A'), "{text:?}");
    assert!(
        !text.contains('Z'),
        "the trailing single byte is an invalid code, not code 0xFFFF; the \
         ToUnicode entry for <FFFF> must not apply to it. Got {text:?}"
    );
}

/// Under a mixed-width codespace (`<00>`-`<7F>` beside `<8140>`-`<9FFC>`), a
/// lead byte the string ends after is an invalid code too, not the one-byte
/// code 0x81 a `/ToUnicode` entry may map.
#[test]
fn test_a_lead_byte_cut_short_under_a_mixed_codespace_is_no_one_byte_code() {
    let encoding = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                    /CMapName /Sample-Mixed def\n/CMapType 1 def\n\
                    2 begincodespacerange <00> <7F> <8140> <9FFC> endcodespacerange\n\
                    1 begincidrange <00> <7F> 0 endcidrange\n\
                    endcmap CMapName currentdict /CMap defineresource pop end end";
    let tounicode = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                     2 begincodespacerange <00> <7F> <8140> <9FFC> endcodespacerange\n\
                     2 beginbfchar\n<41> <0041>\n<81> <005A>\nendbfchar\n\
                     endcmap CMapName currentdict /CMap defineresource pop end end";
    let rest = [
        "<< /Type /Font /Subtype /Type0 /BaseFont /SampleSans /Encoding 9 0 R \
         /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SampleSans \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 600 >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SampleSans /Flags 32 \
         /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        cmap_stream("", tounicode),
        cmap_stream("/Type /CMap /CMapName /Sample-Mixed", encoding),
    ];
    let pdf = file("BT /F1 24 Tf 72 700 Td <4181> Tj ET", &rest);
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains('A'), "{text:?}");
    assert!(
        !text.contains('Z'),
        "the trailing lead byte is an invalid code, not code 0x81. Got {text:?}"
    );
}
