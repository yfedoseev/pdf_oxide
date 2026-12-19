//! Shaped text advances each glyph by the width of its own character code,
//! also after a code that decodes to several characters.
//!
//! Page: 300 x 160 pt. A simple TrueType font embedded as `/FontFile2` with a
//! (3,1) Unicode cmap (so the text is decoded to Unicode and shaped) holds
//! glyphs for `f`, `i`, `fi` and `a`, each a box of its own width. Under
//! `/MacRomanEncoding` code 0xDE is the `fi` ligature, decoded as the two
//! characters `f` and `i`; `/Widths` gives it 900 and code 0x61 (`a`) 500.
//! The string `<DE 61>` is shown at 100 pt from x = 20.
//!
//! The `fi` code advances 90 pt, shared by its two characters' glyphs, so the
//! `a` glyph (a box from 5 to 45 pt past its origin) is painted from x 115 to
//! 155, clear of the `i`. Looking the widths up by character position gave
//! the `i` the width of code 0x61 and moved the `a` to x 165..205; giving the
//! code's whole width to the `f` painted the `i` on top of the `a`. A code
//! that decodes to no character still moves the text position.
//!
//! ISO 32000-1:2008 §9.4.4: each glyph is displaced by
//! `tx = (w0 * Tfs + Tc + Tw) * Th`, w0 being the width of its character
//! code (§9.2.4, `/Widths`).
//!
//! The same holds for a composite font (§9.7.4.3, `/W`), whose two-byte code
//! decodes through its `/ToUnicode` to `f` and `i`, and in vertical writing
//! (`/Identity-V`), where each code moves the text position down by its own
//! `w1y` from `/W2`.
#![cfg(feature = "rendering")]

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use truetype::{font, Glyph, Subtable};

fn font_program() -> Vec<u8> {
    let glyphs = [
        Glyph {
            name: ".notdef",
            ink: 0,
        },
        Glyph {
            name: "f",
            ink: 300,
        },
        Glyph {
            name: "i",
            ink: 100,
        },
        Glyph {
            name: "fi",
            ink: 600,
        },
        Glyph {
            name: "a",
            ink: 400,
        },
    ];
    let unicode = Subtable {
        platform: 3,
        encoding: 1,
        map: vec![(0x66, 1), (0x69, 2), (0xFB01, 3), (0x61, 4)],
    };
    font(&glyphs, &[unicode])
}

/// A page showing the hex string `shown` at 100 pt from x = 20.
fn ligature_page(shown: &str) -> Vec<u8> {
    let program = font_program();
    let content = format!("BT /F1 100 Tf 20 40 Td <{shown}> Tj ET");
    // Every code 1000 wide except the two shown.
    let widths: String = (0..256)
        .map(|code| match code {
            0xDE => "900 ",
            0x61 => "500 ",
            _ => "1000 ",
        })
        .collect();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 160] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /BoxFont /Encoding /MacRomanEncoding \
             /FirstChar 0 /LastChar 255 /Widths [{widths}] /FontDescriptor 6 0 R >>"
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /BoxFont /Flags 32 \
          /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile2 7 0 R >>"
            .to_vec(),
    ];
    let mut file = format!("<< /Length {} >>\nstream\n", program.len()).into_bytes();
    file.extend_from_slice(&program);
    file.extend_from_slice(b"\nendstream");
    objects.push(file);

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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

/// Whether the page point (x, y) is inked (dark).
fn inked(img: &pdf_oxide::rendering::RenderedImage, x: usize, y: usize) -> bool {
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    u32::from(img.data[i]) + u32::from(img.data[i + 1]) + u32::from(img.data[i + 2]) < 3 * 128
}

#[test]
fn test_the_glyph_after_a_ligature_code_starts_at_that_codes_width() {
    let doc = PdfDocument::from_bytes(ligature_page("DE61")).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    // The 0xDE code is 90 pt wide and decodes to `f` and `i`, whose shaped
    // advances are equal, so each takes 45 pt of it: the `f` box at 25..55,
    // the `i` box at 70..80, the `a` after the whole code, its box 115..155.
    assert!(inked(&img, 40, 75), "the `f` is painted where the string starts");
    assert!(!inked(&img, 62, 75), "the `f` and the `i` are side by side, not overlapping");
    assert!(inked(&img, 75, 75), "the `i` is painted within the ligature code's width");
    assert!(!inked(&img, 100, 75), "nothing between the `i` and the `a`");
    assert!(inked(&img, 140, 75), "the `a` starts after the 900-unit code");
    assert!(!inked(&img, 185, 75), "the `a` was not moved past its code's width");
}

#[test]
fn test_a_code_that_decodes_to_nothing_still_advances() {
    // 0x7F has no character under MacRomanEncoding and no glyph of its own
    // in this five-glyph font, so it decodes to nothing; it is 1000 units
    // wide, so the `a` moves 100 pt further: its box at 215..255. (A code
    // below the glyph count, such as 0x01, falls back to that glyph and
    // decodes to its character.)
    let doc = PdfDocument::from_bytes(ligature_page("DE7F61")).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert!(!inked(&img, 140, 75), "the `a` did not take the unmapped code's place");
    assert!(inked(&img, 235, 75), "the `a` follows the unmapped code's width");
}

/// A page showing `<00030004>` at 100 pt from (`x`, `y`) in a Type0 font
/// over the same program, CIDs being glyph ids: CID 3 (`fi`, decoded through
/// the `/ToUnicode` as `f` and `i`) and CID 4 (`a`). `cmap` is `/Identity-H`
/// or `/Identity-V`; `metrics` is the CIDFont's `/W` or `/W2` entry.
fn type0_page(cmap: &str, x: u32, y: u32, metrics: &str) -> Vec<u8> {
    let program = font_program();
    let content = format!("BT /F1 100 Tf {x} {y} Td <00030004> Tj ET");
    let tounicode = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                     /CMapName /Sample-UCS def\n/CMapType 2 def\n\
                     1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                     2 beginbfchar\n<0003> <00660069>\n<0004> <0061>\nendbfchar\n\
                     endcmap CMapName currentdict /CMap defineresource pop end end";
    let stream = |data: &[u8]| {
        let mut s = format!("<< /Length {} >>\nstream\n", data.len()).into_bytes();
        s.extend_from_slice(data);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 400] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream(content.as_bytes()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /BoxFont /Encoding /{cmap} \
             /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
        )
        .into_bytes(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /BoxFont \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 7 0 R /DW 1000 {metrics} /CIDToGIDMap /Identity >>"
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /BoxFont /Flags 4 \
          /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile2 9 0 R >>"
            .to_vec(),
        stream(tounicode.as_bytes()),
        stream(&program),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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
fn test_a_composite_code_decoding_to_two_characters_advances_by_its_own_width() {
    // CID 3 is 900 units wide, CID 4 500: as with the simple font, the `a`
    // box lies at 115..155 on the line y = 40.
    let doc =
        PdfDocument::from_bytes(type0_page("Identity-H", 20, 40, "/W [3 [900] 4 [500]]")).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert!(inked(&img, 40, 75), "the `f` is painted where the string starts");
    assert!(!inked(&img, 100, 75), "nothing between the `i` and the `a`");
    assert!(inked(&img, 140, 75), "the `a` starts after the 900-unit code");
    assert!(!inked(&img, 185, 75), "the `a` was not moved past its code's width");
}

#[test]
fn test_a_vertical_code_decoding_to_two_characters_moves_down_by_its_own_w1y() {
    // /W2 gives CID 3 a w1y of -900 and the default origin (500, 880); CID 4
    // takes /DW2's -1000. From (150, 350) the `a` origin is 90 pt lower, at
    // y = 260; painted from its origin less (50, 88) pt, its box spans
    // x 105..145, y 172..242. Giving the `i` the next code's width puts it
    // 100 pt lower again, its box at y 72..142.
    let doc = PdfDocument::from_bytes(type0_page("Identity-V", 150, 350, "/W2 [3 3 -900 500 880]"))
        .unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert!(inked(&img, 125, 230), "the `a` is painted 90 pt below the start");
    assert!(!inked(&img, 125, 120), "the `a` was not moved past its code's w1y");
}
