//! Common page shapes keep their headings, order and words: a huge title
//! and its deck on one baseline are one heading; the first line beside a
//! drop cap is body text; bold labels inside a paragraph stay in it; a
//! contents list in two columns with dot leaders keeps each entry with its
//! page number; numbered verses in two columns keep their numbers; a small
//! table reads row by row; a dated reference line and a formula with
//! bracketed indices read whole; abbreviations keep their spaces.
//!
//! Every page is built by hand: plain words at round places.

mod common;

use common::run_page::{folded, read, reads, words};
use common::text_pages::width;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

fn body(top: f32, x: f32, lines: &[&str]) -> String {
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| run("R0", 10.0, x, top - 13.0 * i as f32, l))
        .collect()
}

const PROSE: [&str; 4] = [
    "The village fair is held on the green each August, with stalls",
    "of cakes and jam, a tug of war, and a show of the best vegetables",
    "grown in the gardens and allotments around the parish church.",
    "Everyone comes, and the brass band plays until the sun goes down.",
];

#[test]
fn test_a_huge_title_and_its_deck_on_one_baseline_are_one_heading() {
    let mut page = run("R0", 10.0, 72.0, 740.0, "Summer issue page 19");
    page += &run("B0", 80.0, 72.0, 620.0, "FAIR");
    page += &run("R0", 26.0, 72.0 + width("FAIR", 80.0) * 1.05 + 10.0, 620.0, "day on the green");
    page += &body(580.0, 72.0, &PROSE);
    let md = read(&page, "md");
    let line = md.lines().find(|l| l.contains("FAIR")).unwrap_or_default();
    assert!(line.starts_with('#') && line.contains("day on the green"), "one heading:\n{md}");
    let html = read(&page, "html");
    let line = html
        .lines()
        .find(|l| l.contains("FAIR"))
        .unwrap_or_default();
    assert!(line.contains("<h") && line.contains("day on the green"), "one heading:\n{html}");
}

#[test]
fn test_the_first_line_beside_a_drop_cap_is_body_text() {
    let mut page = run("R1", 60.0, 72.0, 650.0, "T");
    let lines = [
        "he fair began with a parade",
        "of tractors and a band, and",
        "then the judging of the cakes,",
        "the jams and the largest marrow.",
    ];
    for (i, l) in lines.iter().enumerate() {
        page += &run("R1", 9.2, 115.0, 690.0 - 11.0 * i as f32, l);
    }
    page += &run("R1", 9.2, 72.0, 646.0, "Prizes were given out by the mayor at four.");
    let html = read(&page, "html");
    let line = html
        .lines()
        .find(|l| l.contains("parade"))
        .unwrap_or_default();
    assert!(!line.contains("<h"), "the first line is no heading:\n{html}");
    let md = read(&page, "md");
    let line = md
        .lines()
        .find(|l| l.contains("parade"))
        .unwrap_or_default();
    assert!(!line.trim_start().starts_with('#'), "the first line is no heading:\n{md}");
}

#[test]
fn test_bold_labels_inside_a_paragraph_stay_in_the_paragraph() {
    let parts = [
        ("B0", "Opening times: "),
        ("R0", "the fair opens at ten, and the "),
        ("B0", "Cake tent"),
        ("R0", " opens at noon."),
    ];
    let mut page = String::new();
    let mut pen = 72.0;
    for (face, t) in parts {
        page += &run(face, 10.0, pen, 700.0, t);
        pen += width(t, 10.0);
    }
    page += &run("R0", 10.0, 72.0, 687.0, "Tickets can be bought at the gate on the day.");
    let html = read(&page, "html");
    assert!(!html.contains("<h"), "no heading on the page:\n{html}");
    assert!(
        reads(&html, "Opening times the fair opens at ten and the Cake tent opens at noon"),
        "{html}"
    );
    let md = read(&page, "md");
    assert!(!md.lines().any(|l| l.starts_with('#')), "no heading on the page:\n{md}");
}

/// `entry` followed by a dot leader that runs from `x` up to about `to`.
fn leadered(entry: &str, x: f32, to: f32) -> String {
    let mut line = format!("{entry} ");
    while x + width(&format!("{line}."), 10.0) < to {
        line.push('.');
    }
    line
}

#[test]
fn test_a_two_column_contents_list_with_dot_leaders_keeps_each_entry_with_its_number() {
    let left = [
        ("1 Gardens", "1"),
        ("2 Orchards", "3"),
        ("3 Ponds", "5"),
        ("3.1 Fish", "6"),
    ];
    let right = [
        ("4 Barns", "8"),
        ("4.1 Hay", "9"),
        ("5 Lanes", "11"),
        ("6 Woods", "12"),
    ];
    let mut page = run("B0", 16.0, 72.0, 740.0, "Contents");
    for (i, ((la, ln), (ra, rn))) in left.iter().zip(right.iter()).enumerate() {
        let y = 700.0 - 16.0 * i as f32;
        page += &run("R0", 10.0, 72.0, y, &leadered(la, 72.0, 276.0));
        page += &run("R0", 10.0, 280.0, y, ln);
        page += &run("R0", 10.0, 320.0, y, &leadered(ra, 320.0, 524.0));
        page += &run("R0", 10.0, 528.0, y, rn);
    }
    for surface in ["text", "md"] {
        let out = read(&page, surface);
        for (a, n) in left.iter().chain(right.iter()) {
            let line = out
                .lines()
                .find(|l| l.contains(a))
                .unwrap_or_else(|| panic!("{surface}: {a}:\n{out}"));
            let after = &line[line.find(a).unwrap() + a.len()..];
            assert_eq!(
                words(after).first().map(String::as_str),
                Some(*n),
                "{surface}: {a} reads with its page number:\n{out}"
            );
        }
    }
}

#[test]
fn test_numbered_verses_in_two_columns_keep_their_numbers() {
    let left = [
        ("3:1", "The rain came over the hill"),
        ("3:2", "and filled the wells again"),
        ("3:3", "so the farmers sang aloud"),
    ];
    let right = [
        ("4:6", "The swallows came back home"),
        ("4:7", "and built under the eaves"),
        ("4:8", "where they had nested before"),
    ];
    let mut page = String::new();
    for (i, ((ln, lt), (rn, rt))) in left.iter().zip(right.iter()).enumerate() {
        let y = 700.0 - 13.0 * i as f32;
        page += &run("B0", 8.0, 72.0, y, ln);
        page += &run("R0", 10.0, 92.0, y, lt);
        page += &run("B0", 8.0, 320.0, y, rn);
        page += &run("R0", 10.0, 342.0, y, rt);
    }
    let text = read(&page, "text");
    for (n, t) in left.iter().chain(right.iter()) {
        assert!(reads(&text, &format!("{n} {t}")), "{n} reads with its verse:\n{text}");
    }
}

#[test]
fn test_a_small_table_reads_row_by_row() {
    let rows = [
        ("Garden", "2", "14", "2021"),
        ("Orchard", "4", "9", "2022"),
        ("Meadow", "1.5", "30", "2020"),
    ];
    let mut page = String::new();
    for (i, h) in ["Place", "Grade", "Boats", "Year"].iter().enumerate() {
        page += &run("B0", 10.0, 72.0 + 120.0 * i as f32, 720.0, h);
    }
    for (r, (a, b, c, d)) in rows.iter().enumerate() {
        let y = 704.0 - 14.0 * r as f32;
        for (i, cell) in [a, b, c, d].iter().enumerate() {
            page += &run("R0", 10.0, 72.0 + 120.0 * i as f32, y, cell);
        }
    }
    let text = read(&page, "text");
    for (a, b, c, d) in rows {
        let row = format!("{a} {b} {c} {d}");
        assert!(
            text.lines().any(|l| folded(l).contains(&row)),
            "the row reads on one line: {row}\n{text}"
        );
    }
}

#[test]
fn test_a_dated_reference_line_and_a_formula_with_bracketed_indices_read_whole() {
    let mut page = run("R0", 10.0, 72.0, 720.0, "TK4 2024-06-02 Garden diary, early frost");
    page += &body(700.0, 72.0, &PROSE[..2]);
    page += &run("R0", 10.0, 120.0, 660.0, "p[n] = q[n] r[m] + u[v] w[u],");
    page += &run("R0", 10.0, 500.0, 660.0, "[1]");
    page += &body(640.0, 72.0, &PROSE[2..]);
    let text = read(&page, "text");
    assert!(
        folded(&text).contains("TK4 2024-06-02 Garden diary"),
        "the reference line reads whole:\n{text}"
    );
    assert!(
        folded(&text).contains("p[n] = q[n] r[m] + u[v] w[u],"),
        "the formula reads whole:\n{text}"
    );
}

#[test]
fn test_abbreviations_with_full_stops_keep_their_spaces() {
    let mut page =
        run("R0", 10.0, 72.0, 700.0, "See the notes by the Mt. St. Rd. office for the rules");
    page += &run(
        "R0",
        10.0,
        72.0,
        687.0,
        "on mooring in the outer basin during the winter months.",
    );
    let text = read(&page, "text");
    assert!(
        folded(&text).contains("Mt. St. Rd. office"),
        "the abbreviations keep their spaces:\n{text}"
    );
}
