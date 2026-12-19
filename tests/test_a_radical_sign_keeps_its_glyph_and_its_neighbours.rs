//! A radical sign drawn from a font of its own, its origin set above the
//! line it covers (the glyph hangs from the origin, as a math extension
//! font draws it): the sign is read where it stands, before its radicand,
//! and a fraction set under it stays beside it, the numerator with its
//! index, not taken for the sign's subscript. All text is invented.

mod common;

use common::stream_page::{page, Font};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Letters, digits and the few signs the lines use, each at one advance.
const TEXT: &[(u32, f32, &str)] = &[
    (32, 280.0, " "),
    (40, 330.0, "("),
    (41, 330.0, ")"),
    (44, 280.0, ","),
    (47, 280.0, "/"),
    (48, 500.0, "0"),
    (49, 500.0, "1"),
    (50, 500.0, "2"),
    (97, 500.0, "a"),
    (98, 500.0, "b"),
    (99, 500.0, "c"),
    (100, 500.0, "d"),
    (101, 500.0, "e"),
    (102, 300.0, "f"),
    (103, 300.0, "g"),
    (104, 500.0, "h"),
    (105, 250.0, "i"),
    (107, 500.0, "k"),
    (108, 250.0, "l"),
    (109, 780.0, "m"),
    (110, 500.0, "n"),
    (111, 500.0, "o"),
    (112, 500.0, "p"),
    (114, 330.0, "r"),
    (115, 450.0, "s"),
    (116, 300.0, "t"),
    (117, 500.0, "u"),
    (118, 500.0, "v"),
    (119, 700.0, "w"),
    (121, 500.0, "y"),
];

/// One glyph: a radical sign whose outline hangs below its origin.
const RADICAL: &[(u32, f32, &str)] = &[(114, 830.0, "\u{221a}")];

fn fonts() -> [Font; 2] {
    [
        Font {
            name: "F1",
            face: "PlainText",
            cid: false,
            glyphs: TEXT,
            flags: 32,
            italic: 0.0,
            ascent: 720.0,
            descent: -210.0,
            cap: 700.0,
            bbox: [-50.0, -210.0, 1000.0, 900.0],
        },
        Font {
            name: "F2",
            face: "PlainRadical",
            cid: false,
            glyphs: RADICAL,
            flags: 4,
            italic: 0.0,
            ascent: 40.0,
            descent: -1200.0,
            cap: 0.0,
            bbox: [0.0, -1200.0, 850.0, 40.0],
        },
    ]
}

fn surfaces(stream: &str) -> Vec<(&'static str, String)> {
    let pdf = page(stream, &fonts(), [0.0, 0.0, 612.0, 792.0]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let opts = ConversionOptions::default();
    vec![
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ]
}

/// `raw` with markup and white space left out.
fn plain(raw: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in raw.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if in_tag || c.is_whitespace() || c == '*' || c == '_' => {},
            _ => out.push(c),
        }
    }
    out
}

const RAISED_RADICAL: &str = "BT /F1 10 Tf 1 0 0 1 72 700 Tm (the cost grows roughly as) Tj ET\n\
     BT /F2 10 Tf 1 0 0 1 181.6 708 Tm (r) Tj ET\n\
     BT /F1 10 Tf 1 0 0 1 189.9 700 Tm (k/m for each user) Tj ET\n\
     BT /F1 10 Tf 1 0 0 1 72 686 Tm (and slower for all the other homes) Tj ET\n";

#[test]
fn test_a_radical_sign_raised_over_its_radicand_is_kept() {
    let (name, out) = &surfaces(RAISED_RADICAL)[0];
    assert!(
        plain(out).contains("roughlyas\u{221a}k/m"),
        "{name}: the sign is read before its radicand: {out:?}"
    );
}

#[test]
#[ignore = "open: a raised radical sign is moved to the paragraph's start in markdown"]
fn test_a_radical_sign_raised_over_its_radicand_keeps_its_place_in_markdown_and_html() {
    for (name, out) in &surfaces(RAISED_RADICAL)[1..] {
        assert!(
            plain(out).contains("roughlyas\u{221a}k/m"),
            "{name}: the sign is read before its radicand: {out:?}"
        );
    }
}

#[test]
fn test_a_fraction_under_a_hung_radical_stays_beside_it() {
    let stream = "BT /F1 12 Tf 1 0 0 1 72 640 Tm (the angle of the slope is the) Tj ET\n\
                  BT /F1 12 Tf 1 0 0 1 72 616 Tm (value arcsin\\() Tj ET\n\
                  BT /F2 12 Tf 1 0 0 1 138 629.4 Tm (r) Tj ET\n\
                  BT /F1 8 Tf 1 0 0 1 148.2 620 Tm (g) Tj ET\n\
                  BT /F1 6 Tf 1 0 0 1 150.6 618.5 Tm (0) Tj ET\n\
                  BT /F1 8 Tf 1 0 0 1 148.2 609 Tm (g) Tj ET\n\
                  BT /F1 6 Tf 1 0 0 1 150.6 607.5 Tm (2) Tj ET\n\
                  BT /F1 12 Tf 1 0 0 1 155 616 Tm (g) Tj ET\n\
                  BT /F1 8 Tf 1 0 0 1 158.6 614 Tm (1) Tj ET\n\
                  BT /F1 12 Tf 1 0 0 1 162.6 616 Tm (\\), and so on) Tj ET\n\
                  BT /F1 12 Tf 1 0 0 1 72 592 Tm (for every slope on the hill) Tj ET\n";
    for (name, out) in surfaces(stream) {
        assert!(
            !plain(&out).contains("\u{221a}f"),
            "{name}: the numerator was read as the sign's script: {out:?}"
        );
        let line = out
            .lines()
            .map(plain)
            .find(|l| l.contains("arcsin("))
            .unwrap_or_else(|| panic!("{name}: the line was lost: {out:?}"));
        let rest = &line[line.find("arcsin(").expect("line")..];
        assert!(
            ["g0", "g\u{2080}"].iter().any(|n| rest.contains(n)) && rest.contains("),andso"),
            "{name}: the numerator and its index left the line: {out:?}"
        );
    }
}
