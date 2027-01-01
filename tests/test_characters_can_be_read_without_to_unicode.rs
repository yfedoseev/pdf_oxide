//! `CharReadOptions::use_to_unicode`: a page read as if its fonts had no
//! `/ToUnicode`, by the other methods of ISO 32000-1:2008 §9.10.2 and the
//! `cmap` of the embedded font. Every map here is one letter off.

use pdf_oxide::document::PdfDocument;
use pdf_oxide::page_read_options::CharReadOptions;
use std::collections::HashSet;

mod common;
#[path = "common/truetype.rs"]
mod truetype;
use common::raw_pdf::{one_page, stream_body};
use truetype::{font, Glyph, Subtable};

/// `/ToUnicode` of codes `first` to `last`, of `bytes` bytes each: the letters
/// from `b` on, where the codes stand for the letters from `a` on.
fn one_letter_off(first: u16, bytes: usize) -> Vec<u8> {
    let hex = |code: u16| format!("{code:0width$X}", width = 2 * bytes);
    let (low, high) = ("0".repeat(2 * bytes), "F".repeat(2 * bytes));
    let map = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def \
         1 begincodespacerange <{low}> <{high}> endcodespacerange \
         1 beginbfrange <{}> <{}> <0062> endbfrange \
         endcmap CMapName currentdict /CMap defineresource pop end end",
        hex(first),
        hex(first + 24)
    );
    stream_body("", map.as_bytes())
}

const COMPOSITE: &str = "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Box \
     /Encoding /Identity-H /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>";

/// Objects 6 to 9: the CIDFont whose glyphs 1 to 26 are `a` to `z` in its own
/// `cmap`, its descriptor and program, and the map.
fn composite_parts() -> Vec<Vec<u8>> {
    let glyphs = [Glyph {
        name: ".notdef",
        ink: 0,
    }; 27];
    let letters = Subtable {
        platform: 3,
        encoding: 1,
        map: (1..27).map(|gid| (0x60 + gid, gid)).collect(),
    };
    let program = font(&glyphs, &[letters]);
    vec![
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Box /CIDToGIDMap /Identity \
          /DW 600 /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
          /FontDescriptor 7 0 R >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /ABCDEF+Box /Flags 32 /FontBBox [0 0 500 700] \
          /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>"
            .to_vec(),
        stream_body(&format!("/Length1 {}", program.len()), &program),
        one_letter_off(1, 2),
    ]
}

/// `sat` in the composite font.
const SAT: &str = "<001300010014> Tj";

fn by_the_font() -> CharReadOptions {
    CharReadOptions::default().with_use_to_unicode(false)
}

fn read(doc: &PdfDocument, options: CharReadOptions) -> String {
    let chars = doc
        .extract_chars_with_options(0, options)
        .expect("characters");
    chars.iter().map(|c| c.char).collect()
}

/// Each reading of `pdf` gives its own text, whichever was asked for first
/// and however often, and leaves the page's text as it is.
#[track_caller]
fn assert_readings(pdf: &[u8], mapped: &str, by_font: &str) {
    for first_by_the_font in [true, false] {
        let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open");
        for turn in 0..4 {
            if (turn % 2 == 0) == first_by_the_font {
                assert_eq!(read(&doc, by_the_font()), by_font, "turn {turn}");
            } else {
                assert_eq!(read(&doc, CharReadOptions::default()), mapped, "turn {turn}");
            }
        }
        assert_eq!(doc.extract_text(0).expect("text").trim_end(), mapped);
    }
}

#[test]
fn test_a_composite_font_is_read_by_its_own_cmap() {
    let content = format!("BT /F1 24 Tf 72 700 Td {SAT} ET");
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    let pdf = one_page(fonts, &content, COMPOSITE, composite_parts());
    assert_readings(&pdf, "tbu", "sat");
}

#[test]
fn test_a_simple_font_is_read_by_its_encoding() {
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
                /ToUnicode 6 0 R >>";
    let content = "BT /F1 24 Tf 72 700 Td (sat) Tj ET";
    let map = vec![one_letter_off(0x61, 1)];
    // The font as an object of its own, and written into the resources.
    for resources in ["5 0 R", font] {
        let fonts = format!("/Resources << /Font << /F1 {resources} >> >>");
        let pdf = one_page(&fonts, content, font, map.clone());
        assert_readings(&pdf, "tbu", "sat");
    }
}

#[test]
fn test_the_fonts_of_a_form_and_of_a_graphics_state_are_read_so_too() {
    let mut parts = composite_parts();
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                /Resources << /Font << /F9 5 0 R >> >>";
    let shown = format!("BT /F9 24 Tf 72 600 Td {SAT} ET");
    parts.push(stream_body(form, shown.as_bytes()));
    let resources = "/Resources << /XObject << /X 10 0 R >> \
                     /ExtGState << /G << /Font [5 0 R 24] >> >> >>";
    let content = format!("q /X Do Q /G gs BT 72 700 Td {SAT} ET q 1 0 0 1 0 -50 cm /X Do Q");
    let pdf = one_page(resources, &content, COMPOSITE, parts);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let in_order = |options| -> String {
        let mut chars = doc
            .extract_chars_with_options(0, options)
            .expect("characters");
        chars.sort_by_key(|c| c.sequence);
        chars.iter().map(|c| c.char).collect()
    };
    assert_eq!(in_order(by_the_font()), "satsatsat");
    assert_eq!(in_order(CharReadOptions::default()), "tbutbutbu");
    assert_eq!(in_order(by_the_font()), "satsatsat");
}

#[test]
fn test_what_is_left_out_is_left_out_of_that_reading_too() {
    let layer = "<< /Type /OCG /Name (Notes) >>";
    let resources =
        "/Resources << /Font << /F1 5 0 R >> /Properties << /L 10 0 R >> /ColorSpace << /Spot \
         [/Separation /Gold /DeviceGray << /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>] \
         >> >>";
    let content = format!(
        "BT /F1 24 Tf 72 700 Td {SAT} ET /OC /L BDC BT /F1 24 Tf 72 650 Td <0001> Tj ET EMC \
         /Spot cs 1 scn BT /F1 24 Tf 72 600 Td {SAT} ET"
    );
    let mut parts = composite_parts();
    parts.push(layer.as_bytes().to_vec());
    let doc =
        PdfDocument::from_bytes(one_page(resources, &content, COMPOSITE, parts)).expect("open");
    let without_gold = HashSet::from(["Gold".to_string()]);
    let without_notes = HashSet::from(["Notes".to_string()]);
    assert_eq!(read(&doc, by_the_font()), "satasat");
    assert_eq!(read(&doc, by_the_font().with_excluded_inks(without_gold)), "sata");
    assert_eq!(read(&doc, by_the_font().with_excluded_layers(without_notes)), "satsat");
}

/// The width of a composite font's space is found through its `/ToUnicode`,
/// and under tightened character spacing it decides what is a word gap: each
/// reading decides by its own.
#[test]
fn test_each_reading_has_its_own_width_of_a_space() {
    let mut parts = composite_parts();
    let cid_font = String::from_utf8(parts[0].clone()).expect("text");
    parts[0] = cid_font
        .replace("/DW 600", "/DW 600 /W [26 [180]]")
        .into_bytes();
    let map = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def \
               1 begincodespacerange <0000> <FFFF> endcodespacerange \
               1 beginbfrange <0001> <0019> <0062> endbfrange \
               1 beginbfchar <001A> <0020> endbfchar \
               endcmap CMapName currentdict /CMap defineresource pop end end";
    parts[3] = stream_body("", map.as_bytes());
    let content = "BT /F1 12 Tf -0.48 Tc 72 700 Td [<0013> -135 <0014>] TJ ET";
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    let pdf = one_page(fonts, content, COMPOSITE, parts);
    assert_readings(&pdf, "t u", "st");
}

#[test]
fn test_a_type_3_font_is_read_by_its_glyph_names() {
    let font = "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 500 700] \
                /FontMatrix [.001 0 0 .001 0 0] /FirstChar 1 /LastChar 3 /Widths [500 500 500] \
                /CharProcs << /s 6 0 R /a 6 0 R /t 6 0 R >> \
                /Encoding << /Type /Encoding /Differences [1 /s /a /t] >> /ToUnicode 7 0 R >>";
    let glyph = stream_body("", b"500 0 d0 0 0 400 700 re f");
    let content = "BT /F1 24 Tf 72 700 Td <010203> Tj ET";
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    let pdf = one_page(fonts, content, font, vec![glyph, one_letter_off(1, 1)]);
    assert_readings(&pdf, "bcd", "sat");
}
