//! An Identity-ordered CIDFont with nothing that maps its codes to Unicode
//! reads them as code points with a warning unless its structure makes them
//! glyph ids.
//!
//! ISO 32000-1:2008 §9.10.2: with no /ToUnicode, no predefined collection and
//! no font cmap or glyph names, "there is no way to determine what the
//! character code represents". The fallback reads an Identity CID as the
//! code point, which is right for producers that number CIDs by Unicode.
//! Whether the codes are glyph ids is decided by the font's structure
//! (§9.7.4.2), never by the scripts its codes fall in: the fonts here carry
//! a /CIDToGIDMap stream, which separates CIDs from glyph ids, so their
//! codes keep the code-point reading, reported as a guess. A renumbered
//! subset with no /CIDToGIDMap stream, whose codes are glyph ids and extract
//! as U+FFFD, is covered by
//! `test_glyph_ids_are_told_from_unicode_cids_by_the_font_structure_not_by_script`.
#![cfg(feature = "rendering")]

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;
use truetype::Glyph;

/// A page showing `hex` in a Type0 Identity-H font with no /ToUnicode. With
/// `embed`, the CIDFont carries a TrueType subset with no cmap and no
/// standard glyph names, and a /CIDToGIDMap sending `cids[i]` to glyph i+1.
/// Its /W declares `cids`.
fn page(hex: &str, cids: &[u16], embed: bool) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 10 100 Td <{hex}> Tj ET");
    let widths: String = cids.iter().map(|c| format!("{c} [500] ")).collect();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Sample /Encoding /Identity-H \
          /DescendantFonts [6 0 R] >>"
            .to_vec(),
    ];
    let (file, map) = if embed {
        ("/FontFile2 8 0 R", "/CIDToGIDMap 9 0 R")
    } else {
        ("", "")
    };
    objects.push(
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Sample \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 7 0 R /DW 1000 /W [{widths}] {map} >>"
        )
        .into_bytes(),
    );
    objects.push(
        format!(
            "<< /Type /FontDescriptor /FontName /ABCDEF+Sample /Flags 4 \
             /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
             /CapHeight 700 /StemV 80 {file} >>"
        )
        .into_bytes(),
    );
    if embed {
        const NAMES: [&str; 5] = [".notdef", "g1", "g2", "g3", "g4"];
        let glyphs: Vec<Glyph> = NAMES
            .iter()
            .take(cids.len() + 1)
            .map(|name| Glyph { name, ink: 500 })
            .collect();
        let program = truetype::font(&glyphs, &[]);
        let mut stream = format!("<< /Length {} >>\nstream\n", program.len()).into_bytes();
        stream.extend_from_slice(&program);
        stream.extend_from_slice(b"\nendstream");
        objects.push(stream);
        let top = usize::from(*cids.iter().max().unwrap());
        let mut map = vec![0u8; 2 * (top + 1)];
        for (i, cid) in cids.iter().enumerate() {
            let at = 2 * usize::from(*cid);
            map[at..at + 2].copy_from_slice(&(i as u16 + 1).to_be_bytes());
        }
        let mut stream = format!("<< /Length {} >>\nstream\n", map.len()).into_bytes();
        stream.extend_from_slice(&map);
        stream.extend_from_slice(b"\nendstream");
        objects.push(stream);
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

fn text_and_categories(pdf: Vec<u8>) -> (String, Vec<WarningCategory>) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(0).unwrap();
    let cats = doc
        .structured_warnings()
        .iter()
        .map(|w| w.category)
        .collect();
    (text, cats)
}

/// A Greek, a Cyrillic, an Armenian and a Latin letter.
const SCATTERED: [u16; 4] = [0x03B1, 0x0431, 0x0561, 0x0061];

#[test]
fn test_embedded_cids_behind_a_cidtogidmap_read_as_code_points_in_scattered_scripts() {
    // The /CIDToGIDMap stream sends the CIDs to glyphs 1-4: the CIDs are not
    // glyph ids, and that they fall in four scripts says nothing about it.
    let (text, cats) = text_and_categories(page("03B1043105610061", &SCATTERED, true));
    assert_eq!(text.trim(), "αбաa", "got {text:?}");
    assert!(cats.contains(&WarningCategory::ToUnicodeMissing), "{cats:?}");
}

#[test]
fn test_embedded_codes_in_one_script_still_read_as_code_points() {
    // A subset numbered by Unicode, as some producers write it.
    let (text, _) = text_and_categories(page("00480069", &[0x0048, 0x0069], true));
    assert_eq!(text.trim(), "Hi");
}

#[test]
fn test_embedded_latin_and_cjk_codes_still_read_as_code_points() {
    // Latin beside Han is ordinary text.
    let (text, _) = text_and_categories(page("00544E2D6587", &[0x0054, 0x4E2D, 0x6587], true));
    assert_eq!(text.trim(), "T中文");
}

#[test]
fn test_without_a_font_program_the_codes_stay_a_reported_guess() {
    // A non-embedded font's /W may list a whole character set, whose scripts
    // say nothing about the codes shown; the reading stays a guess.
    let (text, cats) = text_and_categories(page("03B1043105610061", &SCATTERED, false));
    assert_eq!(text.trim(), "αбաa");
    assert!(cats.contains(&WarningCategory::ToUnicodeMissing), "{cats:?}");
}
