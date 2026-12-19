//! Contents pages are lines of entries, not tables and not headings: an
//! entry is its number, its title and its page number, read whole. Rules
//! under each entry (as a link is underlined), page numbers set just after
//! the titles at no common edge, leaders drawn one dot to a run, and two
//! columns of entries side by side make no table, no heading, and do not
//! join an entry to its neighbour.

mod common;

use common::run_page::{read, words};
use common::text_pages::width;

const TITLES: [&str; 8] = [
    "The harbour at dawn",
    "Boats and their moorings",
    "Mending the sails",
    "Winter on the quay",
    "Charts of the bay",
    "Lighthouses along the coast",
    "Tides and currents",
    "Ferries to the islands",
];
const PAGES: [u32; 8] = [1, 9, 17, 24, 33, 41, 50, 58];

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{}\t{y}\t{text}\n", x.round())
}

/// Whether `out` (any surface) reads `entry` word for word.
fn reads_whole(out: &str, entry: &str) -> bool {
    let have = words(out);
    let want = words(entry);
    have.windows(want.len()).any(|w| w == want.as_slice())
}

fn assert_no_table_and_entries_whole(rows: &str, entry: impl Fn(usize) -> String) {
    let md = read(rows, "md");
    assert!(!md.lines().any(|l| l.trim_start().starts_with('|')), "{md}");
    let html = read(rows, "html");
    assert!(!html.contains("<table"), "{html}");
    let text = read(rows, "text");
    for i in 0..TITLES.len() {
        let e = entry(i);
        assert!(text.lines().any(|l| reads_whole(l, &e)), "text: {e}: {text}");
        assert!(reads_whole(&md, &e), "md: {e}: {md}");
    }
    let doc = pdf_oxide::PdfDocument::from_bytes(common::run_page::pdf(rows)).expect("open");
    assert!(doc.extract_tables(0).expect("tables").is_empty());
}

/// Each entry on one line, a thin rule under it about as long as its text.
fn underlined(ends_agree: bool) -> String {
    let mut rows = run("R0", 16.0, 72.0, 740.0, "Contents");
    for (i, (t, p)) in TITLES.iter().zip(PAGES).enumerate() {
        let y = 700.0 - 20.0 * i as f32;
        let s = format!("{} {t} {p}", i + 1);
        rows += &run("R0", 11.0, 72.0, y, &s);
        let extra = if ends_agree && (i == 0 || i == 7) {
            0.0
        } else if i % 2 == 0 {
            8.0
        } else {
            -4.0
        };
        rows += &format!("fill\t72\t{}\t{}\t0.6\t0\n", y - 2.5, (width(&s, 11.0) + extra).round());
    }
    rows
}

#[test]
fn test_a_contents_page_with_each_entry_underlined_is_no_table() {
    for ends_agree in [false, true] {
        assert_no_table_and_entries_whole(&underlined(ends_agree), |i| {
            format!("{} {} {}", i + 1, TITLES[i], PAGES[i])
        });
    }
}

#[test]
fn test_a_contents_page_with_page_numbers_just_after_its_titles_is_no_table() {
    let mut rows = run("R0", 16.0, 72.0, 740.0, "Contents");
    for (i, (t, p)) in TITLES.iter().zip(PAGES).enumerate() {
        let y = 700.0 - 18.0 * i as f32;
        rows += &run("R0", 11.0, 72.0, y, &(i + 1).to_string());
        rows += &run("R0", 11.0, 90.0, y, t);
        rows += &run("R0", 11.0, 90.0 + width(t, 11.0) + 8.0, y, &p.to_string());
    }
    assert_no_table_and_entries_whole(&rows, |i| format!("{} {} {}", i + 1, TITLES[i], PAGES[i]));
}

#[test]
fn test_contents_entries_with_their_page_numbers_just_after_are_no_headings() {
    let mut rows = run("B0", 12.0, 72.0, 720.0, "3 Life on the water");
    for (i, (t, p)) in TITLES.iter().zip(PAGES).enumerate() {
        let y = 700.0 - 14.0 * i as f32;
        let s = format!("3.{} {t}", i + 1);
        rows += &run("R0", 10.0, 100.0, y, &s);
        rows += &run("R0", 10.0, 110.0 + width(&s, 10.0), y, &(p + 100).to_string());
    }
    let md = read(&rows, "md");
    let html = read(&rows, "html");
    for t in TITLES {
        assert!(
            !md.lines()
                .any(|l| l.trim_start().starts_with('#') && l.contains(t)),
            "{t}: {md}"
        );
        let at = html.find(t).unwrap_or_else(|| panic!("{t}: {html}"));
        let open = html[..at].rfind('<').expect("in an element");
        assert!(!html[open..].starts_with("<h"), "{t}: {html}");
    }
}

/// Leaders drawn one dot to a run, ten points apart, and the page number at
/// the right edge in a larger size.
fn dotted_contents() -> String {
    let mut rows = run("B0", 16.0, 72.0, 740.0, "Contents");
    for (i, (t, p)) in TITLES.iter().zip(PAGES).enumerate() {
        let y = 700.0 - 20.0 * i as f32;
        let s = format!("{} {t}", i + 1);
        rows += &run("R0", 11.0, 72.0, y, &s);
        let mut x = ((72.0 + width(&s, 11.0) + 10.0) / 10.0).floor() * 10.0 + 10.0;
        while x < 500.0 {
            rows += &run("R0", 11.0, x, y, ".");
            x += 10.0;
        }
        let p = p.to_string();
        rows += &run("R0", 12.0, 530.0 - width(&p, 12.0), y, &p);
    }
    rows
}

#[test]
fn test_contents_entries_with_one_leader_dot_per_run_each_open_a_markdown_line() {
    let md = read(&dotted_contents(), "md");
    for line in md.lines() {
        let n = TITLES.iter().filter(|t| line.contains(*t)).count();
        assert!(n <= 1, "{line:?}\n{md}");
    }
    for t in TITLES {
        let line = md
            .lines()
            .find(|l| l.contains(t))
            .unwrap_or_else(|| panic!("{t}: {md}"));
        assert!(!line.trim_start().starts_with('#'), "{line:?}\n{md}");
    }
}

#[test]
fn test_contents_entries_with_one_leader_dot_per_run_each_open_an_html_block() {
    let html = read(&dotted_contents(), "html");
    for block in html.split("</p>") {
        let n = TITLES.iter().filter(|t| block.contains(*t)).count();
        assert!(n <= 1, "{block:?}\n{html}");
    }
    for t in TITLES {
        let at = html.find(t).unwrap_or_else(|| panic!("{t}: {html}"));
        let open = html[..at].rfind('<').expect("in an element");
        assert!(!html[open..].starts_with("<h"), "{t}: {html}");
    }
}

#[test]
fn test_two_columns_of_contents_entries_read_one_after_the_other_in_markdown() {
    let mut rows = String::new();
    for i in 0..8 {
        let y = 700.0 - 14.0 * i as f32;
        for col in 0..2 {
            let x0 = if col == 0 { 72.0 } else { 320.0 };
            let s = format!("{} {}", i + 1 + 8 * col, TITLES[(i + 3 * col) % 8]);
            rows += &run("R0", 9.0, x0, y, &s);
            let x = x0 + width(&s, 9.0) + 4.0;
            let n = ((x0 + 200.0 - x) / width(" .", 9.0)) as usize;
            rows += &run("R0", 9.0, x, y, &" .".repeat(n));
            let p = (PAGES[i] + 100 * col as u32).to_string();
            rows += &run("R0", 9.0, x0 + 215.0 - width(&p, 9.0), y, &p);
        }
    }
    let md = read(&rows, "md");
    // Each entry of the right column opens its own line.
    for i in 0..8 {
        let e = format!("{} {}", i + 9, TITLES[(i + 3) % 8]);
        let line = md
            .lines()
            .find(|l| l.contains(&e))
            .unwrap_or_else(|| panic!("{e}: {md}"));
        assert!(line.trim_start().starts_with(&e), "{line:?}\n{md}");
    }
}
