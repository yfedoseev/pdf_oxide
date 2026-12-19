//! A printed grid is read row by row, a page in columns column by column:
//! a grid row whose numeric columns fall in two groups with a wide empty
//! corridor between them keeps its label and its last value on one line,
//! while a real two-column body (with or without a table on the page)
//! still reads one column after the other; prose under a table that fills
//! the top of the right column reads column by column; and labels of a
//! figure standing over two columns do not cut the left column. All text is
//! invented.

mod common;

use common::run_page::{self, before, reads};
use common::text_pages::width;
use pdf_oxide::PdfDocument;

fn show(c: &mut String, x: f32, y: f32, t: &str) {
    c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({t}) Tj ET\n"));
}

fn rule(c: &mut String, x0: f32, y0: f32, x1: f32, y1: f32) {
    c.push_str(&format!("{x0} {y0} m {x1} {y1} l 0.6 w S\n"));
}

/// A one-page PDF of `content` in Helvetica.
fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// A small table ruled all round, the only one a rule-based detector sees.
fn ruled_table(c: &mut String, top: f32) {
    for (i, (k, v)) in [
        ("Seed depth", "two"),
        ("Row gap", "ten"),
        ("Water", "daily"),
        ("Shade", "none"),
    ]
    .iter()
    .enumerate()
    {
        let y = top - 16.0 * i as f32;
        show(c, 96.0, y, k);
        show(c, 210.0, y, v);
        rule(c, 90.0, y + 12.0, 260.0, y + 12.0);
    }
    rule(c, 90.0, top - 52.0, 260.0, top - 52.0);
    for x in [90.0, 200.0, 260.0] {
        rule(c, x, top + 12.0, x, top - 52.0);
    }
}

const LEFT: f32 = 72.0;
/// Three numeric columns 40 pt apart, a wider step, then five more.
const COLS: [f32; 8] = [230.0, 270.0, 310.0, 370.0, 410.0, 450.0, 490.0, 530.0];
const HEADS: [&str; 8] = ["Rain", "Sun", "Wind", "Frost", "Hail", "Fog", "Dew", "Mist"];
const ROWS: usize = 12;
const TOP: f32 = 690.0;
/// Rows far enough apart that no two rows' runs are vertical neighbours.
const LEAD: f32 = 24.0;

fn label(r: usize) -> String {
    format!("Garden plot number {:02}", r + 1)
}

fn value(r: usize, c: usize) -> String {
    format!("{}.{}{}", r + 10, c, (r + c) % 10)
}

fn grid_page() -> Vec<u8> {
    let mut c = String::new();
    for (i, line) in [
        "The grid below gives the season's readings for every plot in the",
        "garden, with the second group of columns kept apart from the first",
        "so that the two kinds of reading can be told apart at a glance.",
    ]
    .iter()
    .enumerate()
    {
        show(&mut c, LEFT, 760.0 - 14.0 * i as f32, line);
    }
    show(&mut c, LEFT, TOP + 16.0, "Plot");
    for (x, h) in COLS.iter().zip(HEADS) {
        show(&mut c, *x, TOP + 16.0, h);
    }
    for r in 0..ROWS {
        let y = TOP - LEAD * r as f32;
        show(&mut c, LEFT, y, &label(r));
        for (i, x) in COLS.iter().enumerate() {
            show(&mut c, *x, y, &value(r, i));
        }
    }
    ruled_table(&mut c, TOP - LEAD * ROWS as f32 - 30.0);
    pdf(&c)
}

#[test]
fn test_every_grid_row_keeps_its_label_and_its_last_value_on_one_line() {
    let out = PdfDocument::from_bytes(grid_page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    for r in 0..ROWS {
        let (l, v) = (label(r), value(r, 7));
        let line = out
            .lines()
            .find(|line| line.contains(&l))
            .unwrap_or_else(|| panic!("{l} is read:\n{out}"));
        assert!(line.contains(&v), "{l} keeps {v} on its line, read {line:?}:\n{out}");
    }
}

/// The page holds what it claims to: a detected table, and an empty
/// corridor between the two column groups wider than any gap inside them.
#[test]
fn test_the_grid_page_has_a_detected_table_and_an_empty_corridor() {
    let doc = PdfDocument::from_bytes(grid_page()).expect("open");
    assert!(!doc.extract_tables(0).expect("tables").is_empty());
    let spans = doc.extract_spans(0).expect("spans");
    let bottom = TOP - LEAD * (ROWS as f32 - 1.0);
    let grid: Vec<_> = spans
        .iter()
        .filter(|s| s.bbox.y >= bottom - 1.0 && s.bbox.y <= TOP + 20.0)
        .collect();
    let hi = COLS[3];
    let lo = grid
        .iter()
        .map(|s| s.bbox.x + s.bbox.width)
        .filter(|r| *r <= hi + 0.5)
        .fold(f32::MIN, f32::max);
    assert!(hi - lo > 20.0, "the corridor is {} pt", hi - lo);
    for s in &grid {
        let (x0, x1) = (s.bbox.x, s.bbox.x + s.bbox.width);
        assert!(x1 <= lo + 0.5 || x0 >= hi - 0.5, "{:?} crosses the corridor", s.text);
    }
}

const PROSE_ROWS: usize = 14;

fn two_columns(with_table: bool) -> Vec<u8> {
    let mut c = String::new();
    for r in 0..PROSE_ROWS {
        let y = 700.0 - 14.0 * r as f32;
        show(&mut c, LEFT, y, &format!("LA{:02} a plain line of words in its column", r + 1));
        show(&mut c, 300.0, y, &format!("RB{:02} a plain line of words in its column", r + 1));
    }
    if with_table {
        ruled_table(&mut c, 700.0 - 14.0 * PROSE_ROWS as f32 - 40.0);
    }
    pdf(&c)
}

fn assert_column_by_column(pdf: Vec<u8>) {
    let out = PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .expect("text");
    let at = |t: &str| out.find(t).unwrap_or_else(|| panic!("{t} is read:\n{out}"));
    assert!(at(&format!("LA{PROSE_ROWS:02}")) < at("RB01"), "the left column first:\n{out}");
}

#[test]
fn test_a_two_column_body_reads_column_by_column() {
    assert_column_by_column(two_columns(false));
}

#[test]
fn test_a_two_column_body_beside_a_table_reads_column_by_column() {
    assert_column_by_column(two_columns(true));
}

/// Rows that set `text` one run per word from `x` on baseline `y`.
fn word_runs(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    let mut rows = String::new();
    let mut at = x;
    for w in text.split(' ') {
        rows.push_str(&format!("{face}\t{size}\t100\t{at}\t{y}\t{w}\n"));
        at += width(&format!("{w} "), size);
    }
    rows
}

const LEFT_PROSE: [&str; 8] = [
    "The path runs down to the",
    "old mill where the stream",
    "turns slowly past the reeds",
    "and the stones are green",
    "with moss in every season",
    "of the long and quiet year",
    "while the miller sleeps on",
    "until the bell rings noon.",
];
const RIGHT_PROSE: [&str; 4] = [
    "Ducks gather by the bank",
    "and wait for the bread that",
    "the children bring them on",
    "every fine summer morning.",
];

/// A left column of prose from y 400 down; the right column holds a table
/// of figures at its top and then prose level with the left column's foot.
fn prose_beside_a_table_column() -> String {
    let mut rows = String::new();
    for (i, line) in LEFT_PROSE.iter().enumerate() {
        rows.push_str(&word_runs("R0", 10.0, 60.0, 400.0 - 12.0 * i as f32, line));
    }
    for (i, y) in [460.0, 446.0, 432.0, 418.0, 404.0, 390.0]
        .iter()
        .enumerate()
    {
        rows.push_str(&format!("R1\t8\t100\t320\t{y}\t{}\n", 30 + i));
        for (k, x) in [480.0, 515.0, 550.0].iter().enumerate() {
            rows.push_str(&format!("R1\t8\t100\t{x}\t{y}\t{}\n", (i + 2) * (k + 3)));
        }
    }
    for (i, line) in RIGHT_PROSE.iter().enumerate() {
        rows.push_str(&word_runs("R0", 10.0, 320.0, 340.0 - 12.0 * i as f32 - 24.0, line));
    }
    rows
}

#[test]
fn test_prose_under_a_table_in_the_right_column_reads_column_by_column_in_markdown() {
    let out = run_page::read(&prose_beside_a_table_column(), "md");
    assert!(reads(&out, &LEFT_PROSE.join(" ")), "the left column reads whole:\n{out}");
    assert!(reads(&out, &RIGHT_PROSE.join(" ")), "the right column reads whole:\n{out}");
}

#[test]
#[ignore = "open: the text surface reads a table in the right column across the gutter into the left column"]
fn test_prose_under_a_table_in_the_right_column_reads_column_by_column_in_text() {
    let out = run_page::read(&prose_beside_a_table_column(), "text");
    assert!(reads(&out, &LEFT_PROSE.join(" ")), "the left column reads whole:\n{out}");
    assert!(reads(&out, &RIGHT_PROSE.join(" ")), "the right column reads whole:\n{out}");
}

/// Two columns of body text in a type that reports a 0.12 pt size (its
/// width restored by horizontal scaling); in each column a word is broken
/// at a line's end, the left column's rest set as separate runs.
fn two_degenerate_columns(labels: bool) -> String {
    let run = |x: f32, y: f32, t: &str| format!("R0\t0.12\t8333\t{x}\t{y}\t{t}\n");
    let mut rows = String::new();
    if labels {
        for (x, y, t) in [
            (170.0, 570.0, "Water level"),
            (205.0, 556.0, "Spring 1"),
            (290.0, 540.0, "Summer 2"),
            (337.0, 526.0, "Autumn"),
            (290.0, 518.0, "Winter 1"),
            (286.0, 502.0, "Height of the bank"),
        ] {
            rows.push_str(&format!("R0\t7.5\t100\t{x}\t{y}\t{t}\n"));
        }
    }
    let left = [
        "the river rose after the rain in",
        "the hills and the fields beside",
        "it filled with brown water that",
        "lay there for many days in the",
        "low meadow, a sight the gar-",
    ];
    for (i, l) in left.iter().enumerate() {
        rows.push_str(&run(72.0, 447.0 - 11.3 * i as f32, l));
    }
    let y = 447.0 - 11.3 * 5.0;
    let mut x = 72.0;
    for w in ["deners", "had", "not", "seen"] {
        rows.push_str(&run(x, y, w));
        x += width(&format!("{w} "), 10.0);
    }
    rows.push_str(&run(72.0, y - 11.3, "for years."));
    let right = [
        "a is for the boats that rest by",
        "the quay when the tide is out and",
        "the gulls cry over the empty sand",
        "while the fishers mend the nets",
        "and wait for the evening water-",
        "fall of rain that cools the town.",
    ];
    for (i, l) in right.iter().enumerate() {
        rows.push_str(&run(315.0, 447.0 - 11.3 * i as f32, l));
    }
    rows
}

fn assert_degenerate_columns_read_column_by_column(rows: &str) {
    let text = run_page::read(rows, "text");
    assert!(reads(&text, "a sight the gardeners had not seen"), "{text}");
    assert!(!reads(&text, "waterdeners"), "no word joins across the columns:\n{text}");
    assert!(before(&text, "for years", "a is for the boats"), "left first:\n{text}");
}

#[test]
fn test_two_columns_in_a_degenerate_size_read_column_by_column() {
    assert_degenerate_columns_read_column_by_column(&two_degenerate_columns(false));
}

#[test]
fn test_figure_labels_over_two_columns_leave_the_left_column_whole() {
    assert_degenerate_columns_read_column_by_column(&two_degenerate_columns(true));
}
