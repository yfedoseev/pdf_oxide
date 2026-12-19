//! A value drawn twice at the same spot in a ruled table cell (the double
//! draw some producers use for bold) is read the same number of times on
//! the text, markdown and HTML surfaces: each surface decides by one rule
//! which runs the table owns.
//!
//! Page: a closed 3x4 ruled grid; the cell of the second row's last column
//! holds a value drawn by two identical `Tj` at the same position. Expected:
//! `extract_text`, `to_markdown` and `to_html` each contain that value the
//! same number of times, and each contains every other cell's value once.
//!
//! ISO 32000-1:2008 §9.4.2 (each `Tj` paints its glyphs; the second paints
//! over the first) and §14.8.4.3.4 (a table cell holds its content). The
//! surfaces read one page and one table; they do not differ in what the
//! table holds.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const XS: [f32; 4] = [72.0, 180.0, 280.0, 380.0];
const ROWS: [[&str; 3]; 4] = [
    ["Batch", "Weight", "Grade"],
    ["Early", "18", "Topaz"],
    ["Middle", "22", "Amber"],
    ["Late", "27", "Coral"],
];
const TWICE: &str = "Topaz";

fn page() -> Vec<u8> {
    let ys: Vec<f32> = (0..5).map(|k| 700.0 - 20.0 * k as f32).collect();
    let mut c = String::from("0.5 w\n");
    for y in &ys {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[0], XS[3]));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", ys[0], ys[4]));
    }
    for (k, row) in ROWS.iter().enumerate() {
        let y = ys[k] - 14.0;
        for (i, t) in row.iter().enumerate() {
            let x = XS[i] + 4.0;
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({t}) Tj ET\n"));
            if *t == TWICE {
                c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({t}) Tj ET\n"));
            }
        }
    }
    one_page(&c)
}

#[test]
fn test_the_twice_drawn_value_is_read_alike_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let text = doc.extract_text(0).unwrap();
    let md = doc.to_markdown(0, &opts).unwrap();
    let html = doc.to_html(0, &opts).unwrap();
    let counts = [
        text.matches(TWICE).count(),
        md.matches(TWICE).count(),
        html.matches(TWICE).count(),
    ];
    assert!(counts[0] >= 1, "the value is read: {text}");
    assert!(
        counts.iter().all(|&n| n == counts[0]),
        "text, markdown, html read {TWICE} {counts:?} times:\ntext: {text}\nmd: {md}\nhtml: {html}"
    );
}

#[test]
fn test_every_other_value_is_read_once_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        for w in ["Early", "Middle", "Late", "Amber", "Coral"] {
            assert_eq!(out.matches(w).count(), 1, "{surface}: {w}: {out}");
        }
    }
}
