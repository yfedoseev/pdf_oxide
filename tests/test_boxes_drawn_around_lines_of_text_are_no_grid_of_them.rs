//! Boxes drawn around lines of text do not make those lines one cell.
//!
//! A page often draws a box around a region of lines that are not a table's
//! cells: an invoice's items framed one box per column, a highlight on a
//! few words of a line, the frames of a figure's plots. Every side of such
//! a box is drawn, so it passed as a cell of a ruled grid, and the lines
//! inside it came out run together in one Markdown cell, or a line of
//! prose came out as a table row.
//! Expected: no Markdown cell holds two of the lines — an invoice's items
//! are rows of their own, each item's figures on its line; a highlighted
//! line and a figure's plots are no table at all.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn markdown(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("markdown")
}

/// The cells of the Markdown tables in `md`, trimmed.
fn cells(md: &str) -> Vec<String> {
    md.lines()
        .filter(|l| l.trim_start().starts_with('|'))
        .flat_map(|l| l.split('|').map(|c| c.trim().to_string()))
        .filter(|c| !c.is_empty())
        .collect()
}

fn assert_no_cell_holds_two(md: &str, lines: &[&str]) {
    for cell in cells(md) {
        let held = lines.iter().filter(|l| cell.contains(*l)).count();
        assert!(held <= 1, "one cell holds {held} lines: `{cell}` in {md}");
    }
}

/// An invoice's items: a shaded header row, then the column rules running
/// through it down past all the items to a rule far below them, with no
/// rule between the items.
const ITEMS: [(&str, &str, &str); 4] = [
    ("Mar 02, 2024", "Cleaning and polish, full mouth", "120.00"),
    (
        "Mar 02, 2024",
        "Examination of the upper and lower arch in full detail",
        "85.00",
    ),
    (
        "Mar 02, 2024",
        "Examination of the left side and right side in full detail",
        "64.00",
    ),
    ("Mar 02, 2024", "Payment - card", "269.00"),
];

#[test]
fn test_an_invoice_framed_one_box_per_column_keeps_a_row_per_item() {
    let mut c = String::from("0.5 w\n");
    c.push_str("0.85 g 22.5 559.6 566.6 17.7 re f 0 g\n22.5 559.6 566.6 17.7 re S\n");
    for x in [22.5f32, 103.5, 490.1, 541.3, 589.5] {
        c.push_str(&format!("{x} 150.2 m {x} 577.3 l S\n"));
    }
    c.push_str("22.5 150.2 m 589.5 150.2 l S\n");
    for (x, h) in [
        (23.3, "Date"),
        (107.6, "Description"),
        (497.7, "Charges"),
        (551.3, "Credits"),
    ] {
        c.push_str(&format!("BT /F1 9 Tf {x} 566.1 Td ({h}) Tj ET\n"));
    }
    for (k, (date, desc, amount)) in ITEMS.iter().enumerate() {
        let y = 542.6 - 13.0 * k as f32;
        let ax = if k + 1 == ITEMS.len() { 547.7 } else { 503.7 };
        for (x, t) in [(42.2, date), (111.5, desc), (ax, amount)] {
            c.push_str(&format!("BT /F1 8 Tf {x} {y:.1} Td ({t}) Tj ET\n"));
        }
    }
    c.push_str("BT /F1 8 Tf 111.5 480.4 Td (With thanks.) Tj ET\n");
    let md = markdown(common::one_page(&c));
    let descriptions: Vec<&str> = ITEMS.iter().map(|(_, d, _)| *d).collect();
    let amounts: Vec<&str> = ITEMS.iter().map(|(_, _, a)| *a).collect();
    assert_no_cell_holds_two(&md, &descriptions);
    assert_no_cell_holds_two(&md, &amounts);
    assert!(
        !md.lines()
            .any(|l| l.contains("Payment - card") && l.contains("With thanks.")),
        "the closing note joined the last item: {md}"
    );
    for (_, desc, amount) in ITEMS {
        assert!(
            md.lines().any(|l| l.contains(desc) && l.contains(amount)),
            "`{desc}` and `{amount}` are not on one line: {md}"
        );
    }
}

#[test]
fn test_a_line_with_highlighted_words_is_no_table() {
    // Bullet lines on a band filled the width of the text, each placeholder
    // highlighted by a fill of its own: the line's parts are shown one after
    // another, so the words run on across the fills a word space apart.
    let mut c = String::new();
    let lines: [&[&str]; 3] = [
        &["[Company name]'s", "own designs."],
        &[
            "Disclosure of",
            "[Company name]",
            "or",
            "[Company name]'s",
            "client records.",
        ],
        &["Privacy of", "[Company name]'s", "staff and clients."],
    ];
    for (k, parts) in lines.iter().enumerate() {
        let y = 363.88 - 15.0 * k as f32;
        c.push_str(&format!("1 1 1 rg 70.5 {:.2} 489.2 15 re f\n", y - 3.0));
        // About 5.6 pt a character in 12 pt Helvetica: close enough for
        // each fill to sit on its placeholder.
        let mut x = 90.05f32;
        for t in parts.iter() {
            let w = 5.6 * t.len() as f32;
            if t.starts_with('[') {
                c.push_str(&format!("1 1 0 rg {x:.1} {:.2} {w:.1} 15 re f\n", y - 3.0));
            }
            x += w + 3.3;
        }
        // One text object per line, each part shown on its own after the
        // last, a space closing every part but the last.
        let shows: String = parts
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let sep = if i + 1 < parts.len() { " " } else { "" };
                format!("({t}{sep}) Tj ")
            })
            .collect();
        c.push_str(&format!(
            "0 0 0 rg BT /F1 12 Tf 72.03 {y:.2} Td (\\225 ) Tj 18.02 0 Td {shows}ET\n"
        ));
    }
    let md = markdown(common::one_page(&c));
    assert!(!md.contains('|'), "the lines were written as a table: {md}");
    assert!(md.contains("client records."), "a line was lost: {md}");
}

#[test]
fn test_a_grid_of_plot_frames_is_no_table() {
    // Rows of plots one under another: each a frame with grid lines inside
    // it, its x scale's values set in the gap under it between the grid
    // lines' ends, the next row's title in the same gap.
    let mut c = String::new();
    let titles = ["Stack", "Open", "Close", "Lift", "Reach", "Move"];
    for row in 0..3 {
        let bottom = 689.3 - 53.3 * row as f32;
        let top = bottom + 39.0;
        for col in 0..6 {
            let x0 = 73.0 + 70.9 * col as f32;
            c.push_str(&format!("1 w {x0:.1} {bottom:.1} 60.6 39 re S\n0.25 w\n"));
            for g in 1..5 {
                let gx = x0 + 14.4 * g as f32;
                c.push_str(&format!("{gx:.1} {bottom:.1} m {gx:.1} {top:.1} l S\n"));
                let gy = bottom + 9.2 * g as f32 - 9.2 + 0.4;
                c.push_str(&format!("{x0:.1} {gy:.1} m {:.1} {gy:.1} l S\n", x0 + 60.6));
            }
            if row == 0 {
                c.push_str(&format!(
                    "BT /F1 5 Tf {:.1} {:.1} Td ({}) Tj ET\n",
                    x0 + 24.4,
                    top + 1.9,
                    titles[col]
                ));
            }
            for (g, v) in ["0.5", "1.0", "1.5", "2.0"].iter().enumerate() {
                let gx = x0 + 14.4 * (g + 1) as f32 - 2.4;
                c.push_str(&format!("BT /F1 3.74 Tf {gx:.1} {:.1} Td ({v}) Tj ET\n", bottom - 4.8));
            }
            for (g, v) in ["0.0", "0.5", "1.0"].iter().enumerate() {
                let gy = bottom + 18.4 * g as f32 - 1.0;
                c.push_str(&format!("BT /F1 3.74 Tf {:.1} {gy:.1} Td ({v}) Tj ET\n", x0 - 7.0));
            }
        }
        c.push_str(&format!("BT /F1 5 Tf 30 {:.1} Td (Panel {row}) Tj ET\n", bottom + 15.0));
    }
    let md = markdown(common::one_page(&c));
    assert!(!md.contains('|'), "the plots were written as a table: {md}");
}
