//! A Type0 font with an embedded `/Encoding` CMap and no `/CIDToGIDMap`
//! paints the glyphs its CIDs name, and so does its Identity-H twin when a
//! stale cross-reference offset hides the descendant font's object.
//!
//! ISO 32000-1:2008 §9.7.4.2 and §9.7.5: a code becomes a CID through the
//! font's CMap, and for a CIDFontType2 without `/CIDToGIDMap` the CID is the
//! glyph index (the default is `/Identity`). The fixture's CMap maps the
//! one-byte codes `A`..`F` to CIDs 1..6, so `(ABCDEF)` paints glyphs 1..6 of
//! a seven-glyph subset; read as CIDs 65..70 the codes would name no glyph.
//!
//! The Identity-H twin is written as a hand-edited file often is: its
//! cross-reference table still lists the offsets of an earlier revision, so
//! the entry for the descendant CIDFont lands inside the tail of the stream
//! before it. §7.5.4 makes the table the index of where objects start, and
//! when it is wrong the reader has to find the object by its own `N 0 obj`
//! header, as it already does for an object the table leaves out. The reader
//! looked only a few bytes either side of the listed offset, then gave up on
//! the object: the font lost its `/W` widths and its embedded program, and
//! the text was set one em per glyph in a substitute face.

#![cfg(feature = "rendering")]

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use truetype::{Glyph, Subtable};

/// `/W` advance of each of CIDs 1..6, in 1000ths of an em.
const ADVANCE: f32 = 600.0;

/// Seven glyphs: `.notdef` and six filled boxes 500 units wide, whose cmap
/// maps `A`..`F` to glyphs 1..6 as a subsetter writes it.
fn subset_font() -> Vec<u8> {
    let names = [".notdef", "A", "B", "C", "D", "E", "F"];
    let glyphs: Vec<Glyph> = names
        .iter()
        .enumerate()
        .map(|(i, &name)| Glyph {
            name,
            ink: if i == 0 { 0 } else { 500 },
        })
        .collect();
    let map: Vec<(u16, u16)> = (1..=6).map(|g| (0x40 + g, g)).collect();
    truetype::font(
        &glyphs,
        &[Subtable {
            platform: 3,
            encoding: 1,
            map,
        }],
    )
}

const ENCODING_CMAP: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
/CIDSystemInfo << /Registry (Sample) /Ordering (Sample) /Supplement 0 >> def\n\
/CMapName /Sample-Encoding def\n/CMapType 1 def\n\
1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
1 begincidrange\n<41> <46> 1\nendcidrange\n\
endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n";

const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Sample-UCS def\n/CMapType 2 def\n\
1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
12 beginbfchar\n<0001> <0041>\n<0002> <0042>\n<0003> <0043>\n<0004> <0044>\n\
<0005> <0045>\n<0006> <0046>\n<0041> <0041>\n<0042> <0042>\n<0043> <0043>\n\
<0044> <0044>\n<0045> <0045>\n<0046> <0046>\nendbfchar\n\
endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n";

/// The page, at 48 pt from (72, 700). `embedded_encoding` picks the CMap
/// stream and `(ABCDEF)`, or `/Identity-H` and `<0001>`..`<0006>`. With
/// `stale_offset`, the cross-reference entry of the CIDFont (object 7)
/// points 40 bytes before its header, inside the stream before it.
fn page(embedded_encoding: bool, stale_offset: bool) -> Vec<u8> {
    let program = subset_font();
    let (encoding, shown) = if embedded_encoding {
        ("6 0 R", "(ABCDEF)")
    } else {
        ("/Identity-H", "<000100020003000400050006>")
    };
    let content = format!("BT /F1 48 Tf 72 700 Td {shown} Tj ET");
    let stream = |dict: &str, data: &[u8]| -> Vec<u8> {
        let mut s = format!("<< {dict}/Length {} >>\nstream\n", data.len()).into_bytes();
        s.extend_from_slice(data);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let widths = (0..6).map(|_| format!("{ADVANCE} ")).collect::<String>();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
          /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
            .to_vec(),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /SampleSubset /Encoding {encoding} \
             /DescendantFonts [7 0 R] /ToUnicode 8 0 R >>"
        )
        .into_bytes(),
        stream("", content.as_bytes()),
        stream("/Type /CMap /CMapName /Sample-Encoding ", ENCODING_CMAP.as_bytes()),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SampleSubset \
             /CIDSystemInfo << /Registry (Sample) /Ordering (Sample) /Supplement 0 >> \
             /DW 1000 /W [1 [{widths}]] /FontDescriptor 9 0 R >>"
        )
        .into_bytes(),
        stream("", TO_UNICODE.as_bytes()),
        b"<< /Type /FontDescriptor /FontName /SampleSubset /Flags 4 \
          /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile2 10 0 R >>"
            .to_vec(),
        stream("", &program),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    if stale_offset {
        // Object 6, the encoding CMap, ends with `...end\nend\n` and its
        // `endstream`; 40 bytes before object 7's header is inside it.
        offsets[6] -= 40;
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

/// Each glyph's advance in 1000ths of an em, and the text.
fn advances(pdf: Vec<u8>) -> (Vec<f32>, String) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let adv = chars
        .iter()
        .map(|c| (c.advance_width / c.font_size * 1000.0).round())
        .collect();
    (adv, chars.iter().map(|c| c.char).collect())
}

/// For each of the six glyphs, whether its box is painted: whether the
/// centre of the box, 16 points above the baseline, is dark at 72 dpi.
fn boxes_painted(pdf: Vec<u8>) -> Vec<bool> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("render");
    let w = img.width as usize;
    // Box: from 50 to 550 units of each 600-unit cell; at 48 pt that is
    // 2.4..26.4 points into the cell. Its centre is 14.4 points in.
    let y = 792 - 700 - 16;
    (0..6)
        .map(|i| {
            let x = (72.0 + i as f32 * ADVANCE * 0.048 + 14.4) as usize;
            let p = (y * w + x) * 4;
            img.data[p] < 128 && img.data[p + 1] < 128 && img.data[p + 2] < 128
        })
        .collect()
}

#[test]
fn test_codes_through_an_embedded_encoding_cmap_paint_the_glyphs_of_their_cids() {
    assert_eq!(boxes_painted(page(true, false)), vec![true; 6]);
    let (adv, text) = advances(page(true, false));
    assert_eq!(adv, vec![ADVANCE; 6]);
    assert_eq!(text, "ABCDEF");
}

#[test]
fn test_identity_h_twin_paints_the_same_glyphs() {
    assert_eq!(boxes_painted(page(false, false)), vec![true; 6]);
}

#[test]
fn test_a_stale_cross_reference_offset_still_reads_the_descendant_font() {
    let (adv, text) = advances(page(false, true));
    assert_eq!(text, "ABCDEF");
    assert_eq!(adv, vec![ADVANCE; 6], "the descendant's /W was not read");
    assert_eq!(boxes_painted(page(false, true)), vec![true; 6], "embedded glyphs not painted");
}
