//! Whether an Identity CIDFontType2's codes are glyph ids is decided by the
//! font's structure, not by which scripts its codes fall in when read as
//! code points.
//!
//! Input, case 1: a Type0 Identity-H font, CIDFontType2, no `/ToUnicode`, no
//! `/CIDToGIDMap` (Identity, so CID = glyph id), embedding a TrueType subset
//! of 81 glyphs with no `cmap` and opaque glyph names. Its `/W` lists CIDs
//! 1..=80, every glyph of the subset, densely from 1. The page shows CIDs
//! 0x41, 0x42, 0x43.
//!
//! Input, case 2: the same kind of font with a `/CIDToGIDMap` stream sending
//! CIDs U+3042, U+3044, U+03B1, U+03B2, U+0041, U+0042 to glyphs 1-6, and a
//! `/W` listing those CIDs. The page shows those six CIDs.
//!
//! Expected: case 1 extracts none of `A`, `B`, `C` (the codes are glyph ids
//! of a renumbered subset; the characters are U+FFFD and the font is
//! reported). Case 2 extracts `あいαβAB` (the codes are CIDs numbered by
//! Unicode). ISO 32000-1:2008 §9.7.4.2: with no `/CIDToGIDMap` a
//! CIDFontType2's CIDs are glyph indices, while a `/CIDToGIDMap` stream makes
//! them CIDs distinct from glyph ids; §9.10.2 gives no Unicode for either,
//! so reading a CID as a code point is a last resort that is only plausible
//! for the second. Deciding by script membership reads case 1's glyph ids as
//! Latin letters (all of 1..=80 is one script) and turns case 2's
//! multilingual text into U+FFFD (three scripts).

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;
use truetype::Glyph;

/// A TrueType program of `count` boxed glyphs after `.notdef`, with opaque
/// names and no `cmap`.
fn program(count: u16) -> Vec<u8> {
    let mut glyphs = vec![Glyph {
        name: ".notdef",
        ink: 0,
    }];
    for gid in 1..=count {
        let name: &'static str = Box::leak(format!("cust{gid}").into_boxed_str());
        glyphs.push(Glyph { name, ink: 400 });
    }
    truetype::font(&glyphs, &[])
}

/// A page showing `hex` in a Type0 Identity-H font with no `/ToUnicode`,
/// whose CIDFont embeds `font_program`, declares `cids` in `/W`, and carries
/// a `/CIDToGIDMap` stream sending `cids[i]` to glyph i+1 when `mapped`.
fn page(hex: &str, cids: &[u16], font_program: &[u8], mapped: bool) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 10 100 Td <{hex}> Tj ET");
    let widths: String = cids.iter().map(|c| format!("{c} [500] ")).collect();
    let stream = |data: &[u8]| {
        let mut s = format!("<< /Length {} >>\nstream\n", data.len()).into_bytes();
        s.extend_from_slice(data);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let map_entry = if mapped { "/CIDToGIDMap 9 0 R" } else { "" };
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream(content.as_bytes()),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Sample /Encoding /Identity-H \
          /DescendantFonts [6 0 R] >>"
            .to_vec(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Sample \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 7 0 R /DW 1000 /W [{widths}] {map_entry} >>"
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /ABCDEF+Sample /Flags 4 \
          /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>"
            .to_vec(),
        stream(font_program),
    ];
    if mapped {
        let top = usize::from(*cids.iter().max().unwrap());
        let mut map = vec![0u8; 2 * (top + 1)];
        for (i, cid) in cids.iter().enumerate() {
            let at = 2 * usize::from(*cid);
            map[at..at + 2].copy_from_slice(&(i as u16 + 1).to_be_bytes());
        }
        objects.push(stream(&map));
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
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

#[test]
fn test_a_dense_renumbered_subset_in_one_script_is_read_as_glyph_ids() {
    let cids: Vec<u16> = (1..=80).collect();
    let doc =
        PdfDocument::from_bytes(page("004100420043", &cids, &program(80), false)).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        !text.contains(['A', 'B', 'C']),
        "with no CIDToGIDMap the CIDs are glyph ids of an 80-glyph subset whose /W \
         covers glyphs 1..=80; glyphs 65-67 are not `A`-`C`. Got {text:?}"
    );
    let cats: Vec<WarningCategory> = doc
        .structured_warnings()
        .iter()
        .map(|w| w.category)
        .collect();
    assert!(cats.contains(&WarningCategory::ToUnicodeMissing), "{cats:?}");
}

#[test]
fn test_unicode_cids_behind_a_cidtogidmap_read_as_code_points_in_any_scripts() {
    let cids: [u16; 6] = [0x3042, 0x3044, 0x03B1, 0x03B2, 0x0041, 0x0042];
    let pdf = page("3042304403B103B200410042", &cids, &program(6), true);
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert_eq!(
        text.trim(),
        "\u{3042}\u{3044}\u{03B1}\u{03B2}AB",
        "a CIDToGIDMap stream separates CIDs from glyph ids, and these CIDs are \
         Japanese, Greek and Latin text numbered by Unicode. Got {text:?}"
    );
}
