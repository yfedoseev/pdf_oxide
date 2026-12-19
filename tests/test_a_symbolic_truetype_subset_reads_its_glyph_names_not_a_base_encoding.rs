//! A simple TrueType subset with no `/ToUnicode`, flagged symbolic, whose
//! codes are glyph indices in the font's own glyph order, reads its text from
//! the font's glyph names — not from a standard base encoding applied to the
//! codes, which shifts every letter by the glyph order's offset.
//!
//! ISO 32000-1:2008 §9.6.6.4: for a symbolic TrueType font the code selects a
//! glyph through the font's (1,0) or (3,0) `cmap` subtable; §9.10.2: with no
//! `/ToUnicode`, the Unicode value comes from the glyph's name. The glyphs here
//! are in the standard Macintosh glyph order, where `A` is glyph 36, so reading
//! the codes through a base encoding gives text shifted by 29 (`7$.9,0` for
//! `TAKVIM`). Letters past that order (`ş`, `ğ`, `ı`) are named glyphs of the
//! subset and read through their names too.

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use truetype::{Glyph, Subtable};

/// The standard Macintosh glyph order, indices 0–93 (`.notdef` … `z`).
const MAC_ORDER: [&str; 94] = [
    ".notdef",
    ".null",
    "nonmarkingreturn",
    "space",
    "exclam",
    "quotedbl",
    "numbersign",
    "dollar",
    "percent",
    "ampersand",
    "quotesingle",
    "parenleft",
    "parenright",
    "asterisk",
    "plus",
    "comma",
    "hyphen",
    "period",
    "slash",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "colon",
    "semicolon",
    "less",
    "equal",
    "greater",
    "question",
    "at",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "bracketleft",
    "backslash",
    "bracketright",
    "asciicircum",
    "underscore",
    "grave",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
];

/// Named glyphs of the subset after the standard order: the letters Turkish
/// text needs and the Macintosh order does not hold at these indices.
const EXTRA: [(&str, char); 6] = [
    ("udieresis", 'ü'),
    ("odieresis", 'ö'),
    ("scedilla", 'ş'),
    ("gbreve", 'ğ'),
    ("dotlessi", 'ı'),
    ("Idotaccent", 'İ'),
];

/// Every glyph name of the subset, in glyph-index order.
fn names() -> Vec<&'static str> {
    MAC_ORDER
        .iter()
        .copied()
        .chain(EXTRA.iter().map(|(n, _)| *n))
        .collect()
}

/// The glyph index (= the code shown) for one character of the text.
fn gid_of(c: char) -> u8 {
    let name: String = match c {
        ' ' => "space".into(),
        '!' => "exclam".into(),
        c if c.is_ascii_alphabetic() => c.to_string(),
        c => EXTRA
            .iter()
            .find(|(_, ch)| *ch == c)
            .map(|(n, _)| n.to_string())
            .unwrap_or_else(|| panic!("no glyph for {c:?}")),
    };
    names()
        .iter()
        .position(|n| *n == name)
        .unwrap_or_else(|| panic!("no glyph named {name}")) as u8
}

/// The subset: each glyph a box (space and the control glyphs blank), with
/// the given cmap subtables.
fn program(subtables: &[Subtable]) -> Vec<u8> {
    let glyphs: Vec<Glyph> = names()
        .into_iter()
        .map(|name| Glyph {
            name,
            ink: if matches!(name, ".notdef" | ".null" | "nonmarkingreturn" | "space") {
                0
            } else {
                400
            },
        })
        .collect();
    truetype::font(&glyphs, subtables)
}

const TEXT: &str = "TAKVIM VE Gümüş değer şu ılık İz!";

/// Codes 0..N mapped to themselves by a (1,0) table.
fn mac_table() -> Subtable {
    Subtable {
        platform: 1,
        encoding: 0,
        map: (0..names().len() as u16).map(|g| (g, g)).collect(),
    }
}

/// Codes mapped through a (3,0) table at 0xF000 + code.
fn symbol_table() -> Subtable {
    Subtable {
        platform: 3,
        encoding: 0,
        map: (0..names().len() as u16).map(|g| (0xF000 + g, g)).collect(),
    }
}

fn surfaces(bytes: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let spans: String = doc
        .extract_spans(0)
        .expect("spans")
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let squeeze = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let mut plain = String::new();
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                plain.push(' ');
            },
            _ if !in_tag => plain.push(c),
            _ => {},
        }
    }
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    vec![
        ("spans", squeeze(&spans)),
        ("text", squeeze(&doc.extract_text(0).expect("text"))),
        ("markdown", squeeze(md.trim_start_matches(['#', ' ']))),
        ("html", squeeze(&plain)),
    ]
}

fn shown() -> Vec<u8> {
    TEXT.chars().map(gid_of).collect()
}

/// [`truetype::page`] at 12 pt on a letter-size page, so the whole line lies
/// on the page. Each edit keeps its byte length, so the file's offsets hold.
fn page(program: &[u8]) -> Vec<u8> {
    let pdf = truetype::page(program, 4, "", &shown());
    let swap = |bytes: Vec<u8>, from: &[u8], to: &[u8]| -> Vec<u8> {
        assert_eq!(from.len(), to.len());
        let at = bytes
            .windows(from.len())
            .position(|w| w == from)
            .expect("helper page layout");
        let mut out = bytes;
        out[at..at + to.len()].copy_from_slice(to);
        out
    };
    let pdf = swap(pdf, b"100 Tf 20 40 Td", b"12 Tf 20 700 Td");
    swap(pdf, b"[0 0 200 160]", b"[0 0 612 792]")
}

/// Symbolic flag (4), no `/Encoding`, codes through a (1,0) table.
#[test]
fn test_a_symbolic_subset_with_a_mac_table_reads_its_glyph_names() {
    let pdf = page(&program(&[mac_table()]));
    for (name, text) in surfaces(pdf) {
        assert_eq!(text, TEXT, "{name}");
    }
}

/// Symbolic flag (4), no `/Encoding`, codes through a (3,0) table.
#[test]
fn test_a_symbolic_subset_with_a_symbol_table_reads_its_glyph_names() {
    let pdf = page(&program(&[symbol_table()]));
    for (name, text) in surfaces(pdf) {
        assert_eq!(text, TEXT, "{name}");
    }
}
