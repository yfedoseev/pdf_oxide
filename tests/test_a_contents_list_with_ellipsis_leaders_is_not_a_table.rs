//! A contents list whose leaders are ellipses is not a table.
//!
//! The text-only table detector turns the entries of a contents list into rows
//! and their words and leader runs into columns. The prose filter answers that
//! with a count of cells made of nothing but leader dots, but it counted only
//! FULL STOP, so a list whose leaders are HORIZONTAL ELLIPSIS (U+2026), the
//! leader character of CJK typesetting, was emitted as a table with each title
//! split across its cells.
//!
//! The fixture is a contents page with no ruling: ten entries, each a title,
//! a leader, a page number and a dated line under it, once with full-stop
//! leaders and once with ellipsis leaders.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const TITLES: &[&str] = &[
    "Principles of the campaign",
    "On national defence",
    "Terms of the talks",
    "The war and its tasks",
    "On mountain operations",
    "Holding to the line",
    "Reading the field",
    "Keeping the initiative",
    "Opening the second front",
    "Notes for the winter",
];
const PAGES: &[u32] = &[1, 3, 6, 8, 11, 13, 15, 19, 21, 24];

/// A contents page whose leader runs are `leader`, one run every 22 pt.
fn contents_page(leader: &str) -> Vec<u8> {
    let mut ops: Vec<String> = Vec::new();
    let mut run = |x: f32, y: f32, size: f32, t: &str| {
        ops.push(format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET"));
    };
    run(190.0, 600.0, 16.0, "Contents");
    let mut y = 560.0;
    for (title, page) in TITLES.iter().zip(PAGES) {
        let mut x = 78.0;
        for word in title.split(' ') {
            run(x, y, 12.0, word);
            x += (word.len() + 1) as f32 * 7.2;
        }
        let mut lx = x + 6.0;
        while lx < 350.0 {
            run(lx, y, 12.0, leader);
            lx += 22.0;
        }
        run(if *page < 10 { 372.0 } else { 365.0 }, y, 12.0, &page.to_string());
        y -= 18.0;
        run(96.0, y, 10.0, &format!("\\(dated {page} August\\)"));
        y -= 22.0;
    }
    // WinAnsiEncoding: U+2026 HORIZONTAL ELLIPSIS is code 0x85.
    let content: Vec<u8> = ops
        .join("\n")
        .chars()
        .map(|c| if c == '\u{2026}' { 0x85 } else { c as u8 })
        .collect();
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 462 626] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, &content);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

fn table_rows(pdf: Vec<u8>) -> (usize, String) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    (md.lines().filter(|l| l.starts_with('|')).count(), md)
}

#[test]
fn test_a_contents_list_with_ellipsis_leaders_is_not_a_table() {
    let (rows, md) = table_rows(contents_page("\u{2026}"));
    assert_eq!(rows, 0, "a contents list is not a table:\n{md}");
    assert!(md.contains("Principles of the campaign"), "each title is read whole:\n{md}");
}

#[test]
fn test_a_contents_list_with_full_stop_leaders_is_not_a_table() {
    let (rows, md) = table_rows(contents_page("..."));
    assert_eq!(rows, 0, "a contents list is not a table:\n{md}");
}
