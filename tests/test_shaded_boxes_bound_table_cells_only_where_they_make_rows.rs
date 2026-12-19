//! Filled boxes bound a table's cells where they stand in rows and columns
//! of cells, whatever their shade: a heat map's lightest shade, white rows
//! under a dark header (one bar or a box per column). A box alone in its
//! row, white or near-white, under each line of prose is no cell; a
//! chart's stroked grid under labels on white boxes is no table; and a note
//! between two shaded tables is printed once, as text.

mod common;

use common::run_page::{pdf, read};
use common::text_pages::width;
use pdf_oxide::PdfDocument;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{}\t{y}\t{text}\n", x.round())
}

fn fill(x: f32, y: f32, w: f32, h: f32, grey: f32) -> String {
    format!("fill\t{x}\t{y}\t{w}\t{h}\t{grey}\n")
}

fn tables(rows: &str) -> Vec<Vec<Vec<String>>> {
    PdfDocument::from_bytes(pdf(rows))
        .expect("open")
        .extract_tables(0)
        .expect("tables")
        .into_iter()
        .map(|t| {
            t.rows
                .into_iter()
                .map(|r| r.cells.into_iter().map(|c| c.text).collect())
                .collect()
        })
        .collect()
}

fn folded(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Two groups of plants under band labels, each cell its own fill, the
/// shade by value; the first row's shade is the lightest, 0.985 grey.
fn heat_map() -> String {
    let mut rows = run("B0", 12.0, 72.0, 740.0, "Results of the garden survey");
    let cols = [72.0, 200.0, 280.0, 360.0];
    for (x, h) in cols.iter().zip(["Plant", "Sun", "Rain", "Wind"]) {
        rows += &run("B0", 10.0, x + 4.0, 700.0, h);
    }
    let groups = [
        (
            "First Group",
            [
                ["Alder", "33.4", "12.1", "40.2"],
                ["Birch", "51.0", "22.7", "61.3"],
                ["Cedar", "70.8", "45.5", "80.9"],
            ],
        ),
        (
            "Second Group",
            [
                ["Daisy", "30.1", "15.2", "44.0"],
                ["Elm", "55.6", "28.3", "66.6"],
                ["Fern", "77.7", "48.8", "88.1"],
            ],
        ),
    ];
    let mut y = 682.0;
    for (name, items) in groups {
        rows += &run("B0", 10.0, 180.0, y, name);
        y -= 18.0;
        for (k, item) in items.iter().enumerate() {
            for (c, text) in item.iter().enumerate() {
                let grey = if c == 0 {
                    if k == 0 {
                        0.985
                    } else {
                        0.9
                    }
                } else {
                    let v: f32 = text.parse().expect("figure");
                    if v < 35.0 {
                        0.985
                    } else if v < 60.0 {
                        0.85
                    } else {
                        0.6
                    }
                };
                let w = if c == 0 { 128.0 } else { 80.0 };
                rows += &fill(cols[c], y - 5.0, w, 18.0, grey);
                rows += &run("R0", 10.0, cols[c] + 4.0, y, text);
            }
            y -= 18.0;
        }
    }
    rows
}

#[test]
fn test_a_heat_map_table_keeps_its_lightest_shaded_row() {
    let rows = heat_map();
    let md = read(&rows, "md");
    assert!(
        md.lines()
            .any(|l| l.starts_with('|') && l.contains("| Alder | 33.4 |")),
        "{md}"
    );
    assert!(
        !md.lines()
            .any(|l| l.starts_with('|') && l.contains("Second Group")),
        "{md}"
    );
    let html = read(&rows, "html");
    assert!(html.contains("<td>33.4</td>"), "{html}");
    let in_cell = html.split("<td").skip(1).any(|c| {
        c.split("</td>")
            .next()
            .unwrap_or("")
            .contains("Second Group")
    });
    assert!(!in_cell, "{html}");
    let t = tables(&rows);
    assert!(
        t.iter()
            .flatten()
            .any(|r| r.iter().any(|c| c.trim() == "Alder") && r.iter().any(|c| c.trim() == "33.4")),
        "{t:?}"
    );
}

const ITEMS: [[&str; 2]; 3] = [
    [
        "Three hours of rowing lessons on the lake - one hour is",
        "two laps of the harbour",
    ],
    [
        "Two days of sail mending at the dock - one day is eight",
        "hours of patient work",
    ],
    ["One lantern for the pier, painted to match the old", "mill"],
];

/// An invoice's line items: a dark header (one bar, or one box per column)
/// over rows of white boxes edge to edge, each description wrapping onto
/// a second line, and the totals under the table.
fn line_items(one_bar: bool) -> String {
    let mut rows = run("B0", 14.0, 72.0, 740.0, "Invoice for the boat club");
    let xs = [72.0, 372.0, 442.0, 512.0];
    let ws = [300.0, 70.0, 70.0, 70.0];
    if one_bar {
        rows += &fill(72.0, 694.0, 510.0, 20.0, 0.2);
    }
    for ((x, w), h) in xs
        .iter()
        .zip(ws)
        .zip(["Description", "Hours", "Rate", "Amount"])
    {
        if !one_bar {
            rows += &fill(*x, 694.0, w, 20.0, 0.2);
        }
        rows += &run("B0", 10.0, x + 4.0, 700.0, h);
    }
    let figures = [
        ["3", "20.00", "60.00"],
        ["16", "5.00", "80.00"],
        ["1", "40.00", "40.00"],
    ];
    let mut top = 694.0;
    for (desc, fig) in ITEMS.iter().zip(figures) {
        let bottom = top - 36.0;
        for (x, w) in xs.iter().zip(ws) {
            rows += &fill(*x, bottom, w, 36.0, 1.0);
        }
        rows += &run("R0", 10.0, 76.0, top - 14.0, desc[0]);
        rows += &run("R0", 10.0, 76.0, top - 28.0, desc[1]);
        for (x, v) in xs[1..].iter().zip(fig) {
            rows += &run("R0", 10.0, x + 66.0 - width(v, 10.0), top - 14.0, v);
        }
        top = bottom;
    }
    rows += &run("B0", 10.0, 442.0, top - 24.0, "Total");
    rows += &run("R0", 10.0, 578.0 - width("180.00", 10.0), top - 24.0, "180.00");
    rows += &run("B0", 10.0, 442.0, top - 40.0, "Amount Paid");
    rows += &run("R0", 10.0, 578.0 - width("180.00", 10.0), top - 40.0, "180.00");
    rows
}

fn assert_items_whole_and_totals_out(rows: &str) {
    let t = tables(rows);
    for item in ITEMS {
        let whole = item.join(" ");
        assert!(
            t.iter()
                .flatten()
                .any(|r| r.iter().any(|c| folded(c) == whole)),
            "{whole}: {t:?}"
        );
    }
    for cell in t.iter().flatten().flatten() {
        assert!(!cell.contains("Total") && !cell.contains("Amount Paid"), "{t:?}");
    }
}

#[test]
fn test_every_white_row_under_a_dark_header_keeps_its_wrapped_cell() {
    assert_items_whole_and_totals_out(&line_items(false));
}

#[test]
fn test_white_rows_under_one_header_bar_keep_their_wrapped_cells() {
    assert_items_whole_and_totals_out(&line_items(true));
}

#[test]
fn test_a_note_between_two_stacked_shaded_tables_is_printed_once() {
    let xs = [72.0, 222.0, 322.0, 422.0];
    let ws = [150.0, 100.0, 100.0, 100.0];
    let table = |y0: f32, body: &[[&str; 4]]| {
        let mut r = String::new();
        let head = ["Station", "Morning", "Noon", "Evening"];
        for (i, row) in std::iter::once(&head).chain(body).enumerate() {
            let y = y0 - 16.0 * i as f32;
            for ((x, w), t) in xs.iter().zip(ws).zip(row) {
                r += &fill(*x, y - 5.0, w, 16.0, if i == 0 { 0.8 } else { 0.93 });
                r += &run(if i == 0 { "B0" } else { "R0" }, 9.0, x + 4.0, y, t);
            }
        }
        r
    };
    let mut rows = table(
        700.0,
        &[
            ["North pier", "12", "18", "9"],
            ["South pier", "7", "11", "6"],
            ["Old mill", "4", "9", "3"],
        ],
    );
    rows += &fill(72.0, 638.0, 450.0, 0.8, 0.0);
    rows += &run(
        "R0",
        7.0,
        72.0,
        626.0,
        "Note: counts are boats seen in one hour from the harbour wall on a calm day; \
         the evening count ends at sunset each day.",
    );
    rows += &table(606.0, &[["East quay", "5", "8", "2"], ["West quay", "6", "10", "5"]]);
    let md = read(&rows, "md");
    assert_eq!(md.matches("sunset each day").count(), 1, "{md}");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('|') && l.contains("sunset")),
        "{md}"
    );
    assert!(md.contains("| North pier | 12 | 18 | 9 |"), "{md}");
    assert!(md.contains("| West quay | 6 | 10 | 5 |"), "{md}");
}

const LEFT: [&str; 7] = [
    "The garden path runs down past the old",
    "apple trees to the stream, where a small",
    "wooden bridge leads over to the meadow.",
    "In spring the grass is full of flowers",
    "and the bees work from dawn to dusk.",
    "By summer the hay is cut and stacked",
    "in the barn beside the farm house.",
];
const RIGHT: [&str; 7] = [
    "The train leaves the station at nine",
    "and follows the river for an hour before",
    "climbing into the hills, where the line",
    "turns through a tunnel and comes out",
    "above a lake. Most travellers get off",
    "at the next town to walk the shore",
    "path back down to the valley below.",
];

/// Two columns of prose, every line on a box of `grey` the column's width.
fn shaded_lines(grey: f32) -> String {
    let mut rows = String::new();
    for (i, (l, r)) in LEFT.iter().zip(RIGHT).enumerate() {
        let y = 700.0 - 13.0 * i as f32;
        rows += &fill(72.0, y - 3.0, 230.0, 13.0, grey);
        rows += &run("R0", 10.0, 72.0, y, l);
        rows += &fill(320.0, y - 3.0, 230.0, 13.0, grey);
        rows += &run("R0", 10.0, 320.0, y, r);
    }
    rows
}

#[test]
fn test_prose_lines_on_white_or_near_white_boxes_are_no_table() {
    for grey in [1.0, 0.99] {
        let rows = shaded_lines(grey);
        assert!(tables(&rows).is_empty(), "{grey}");
        let md = read(&rows, "md");
        assert!(!md.lines().any(|l| l.trim_start().starts_with('|')), "{grey}: {md}");
        assert!(folded(&md).contains(&LEFT.join(" ")), "{grey}: {md}");
        assert!(folded(&md).contains(&RIGHT.join(" ")), "{grey}: {md}");
    }
}

#[test]
fn test_a_chart_grid_under_label_boxes_makes_no_table() {
    let mut rows = String::new();
    for i in 0..12 {
        rows += &format!("re\t{}\t300\t0\t360\n", 100 + i * 40);
    }
    for j in 0..10 {
        rows += &format!("re\t100\t{}\t440\t0\n", 300 + j * 40);
    }
    let labels = [
        (150.0, 620.0, "North Garden"),
        (310.0, 540.0, "River Meadow Path"),
        (200.0, 420.0, "Old Orchard Wall"),
        (390.0, 350.0, "Pond"),
    ];
    for (x, y, t) in labels {
        rows += &fill(x - 2.0, y - 3.0, (width(t, 9.0) + 4.0).round(), 12.0, 1.0);
        rows += &run("R0", 9.0, x, y, t);
    }
    let md = read(&rows, "md");
    assert!(!md.lines().any(|l| l.trim_start().starts_with('|')), "{md}");
    for (_, _, t) in labels {
        assert!(md.contains(t), "{t}: {md}");
    }
}
