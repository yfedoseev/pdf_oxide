//! A run drawn over a line's words at another size, its baseline a little
//! under the line's (a link printed across the text, a stamp over a
//! contents entry), is not one of that line's words: the line reads its own
//! words one after another and the run before or after them, not between
//! them. The same run set past the line's end, over none of its words, is
//! read at the end of the line, where it stands.

#[allow(dead_code)]
#[path = "common/run_page.rs"]
mod run_page;

use run_page::{read, reads};

/// Rows setting `words` one run each in 11 pt Courier (0.6 em a glyph) from
/// x 40 on baseline `y`, each run followed by its space.
fn word_rows(words: &str, y: f32) -> String {
    let mut rows = String::new();
    let mut x = 40.0_f32;
    for w in words.split(' ') {
        rows.push_str(&format!("R2\t11\t100\t{x}\t{y}\t{w} \n"));
        x += 6.6 * (w.len() as f32 + 1.0);
    }
    rows
}

const LINES: [&str; 3] = [
    "boats rest in the bay while gulls circle over the pier",
    "the garden path runs down past the old stone wall today",
    "trains leave the valley station every hour after noon",
];

/// A slightly larger run, its baseline 2.4 pt under the line's, standing
/// over the line's fifth and sixth words.
const LINK: &str = "R2\t11.4\t100\t172\t{y}\twww.example.org\n";

fn link_at(y: f32) -> String {
    LINK.replace("{y}", &(y - 2.4).to_string())
}

#[test]
fn test_a_link_drawn_before_each_line_is_read_after_that_lines_words() {
    let mut rows = String::new();
    for (k, line) in LINES.iter().enumerate() {
        let y = 700.0 - 40.0 * k as f32;
        rows.push_str(&link_at(y));
        rows.push_str(&word_rows(line, y));
    }
    let out = read(&rows, "text");
    for line in LINES {
        assert!(reads(&out, line), "the line reads whole:\n{out}");
    }
}

/// One body line with the link drawn after its fourth word, then a second
/// body line under it.
fn link_drawn_amid_a_line(link_x: f32) -> String {
    let y = 500.0;
    let mut rows = String::new();
    let mut x = 40.0_f32;
    for (i, w) in LINES[0].split(' ').enumerate() {
        rows.push_str(&format!("R2\t11\t100\t{x}\t{y}\t{w} \n"));
        if i == 3 {
            rows.push_str(&format!("R2\t11.4\t100\t{link_x}\t{}\twww.example.org\n", y - 2.4));
        }
        x += 6.6 * (w.len() as f32 + 1.0);
    }
    rows.push_str(&word_rows(LINES[1], y - 12.0));
    rows
}

#[test]
#[ignore = "open: a link printed amid a sentence's shows lands between its words"]
fn test_a_run_drawn_amid_a_lines_words_is_read_apart_from_them_in_text() {
    let out = read(&link_drawn_amid_a_line(172.0), "text");
    assert!(reads(&out, LINES[0]), "the line reads whole:\n{out}");
    assert!(reads(&out, "the pier the garden path"), "the next line follows it:\n{out}");
}

#[test]
fn test_a_run_drawn_amid_a_lines_words_is_read_apart_from_them_in_markdown() {
    let out = read(&link_drawn_amid_a_line(172.0), "md");
    assert!(reads(&out, LINES[0]), "the line reads whole:\n{out}");
}

#[test]
fn test_a_lower_run_past_a_lines_end_is_read_at_the_end_of_the_line() {
    let rows = link_drawn_amid_a_line(420.0);
    for surface in ["text", "md"] {
        let out = read(&rows, surface);
        assert!(
            reads(&out, &format!("{} www example org the garden", LINES[0])),
            "{surface}: the run is read where it stands, after the line:\n{out}"
        );
    }
}

/// A contents page: each entry a number, a title, a leader of smaller dots
/// and a page number; a larger bold stamp is drawn 2.5 pt under the second
/// entry's baseline, over the end of its title and the start of its leader.
fn contents_with_a_stamp() -> String {
    let dots = ".".repeat(90);
    let mut rows = String::new();
    for (k, (num, title, page)) in [
        ("1.1", "Boats", "3"),
        ("1.2", "Rowing on the river", "7"),
        ("1.3", "Sails", "12"),
    ]
    .iter()
    .enumerate()
    {
        let y = 500.0 - 12.0 * k as f32;
        rows.push_str(&format!("R1\t11\t100\t100\t{y}\t{num}\n"));
        rows.push_str(&format!("R1\t11\t100\t140\t{y}\t{title}\n"));
        rows.push_str(&format!("R1\t9\t100\t240\t{y}\t{dots}\n"));
        rows.push_str(&format!("R1\t11\t100\t540\t{y}\t{page}\n"));
    }
    rows.push_str("B1\t11.4\t100\t200\t485.5\tDRAFT COPY\n");
    rows
}

#[test]
fn test_a_stamp_over_a_contents_entry_is_read_after_the_entry() {
    let out = read(&contents_with_a_stamp(), "text");
    let line = out
        .lines()
        .find(|l| l.contains("Rowing on the river"))
        .unwrap_or_else(|| panic!("the entry's title reads whole:\n{out}"));
    assert!(line.contains("...."), "the leader is on the entry's line:\n{out}");
    assert!(line.trim_end().ends_with('7'), "the page number ends the entry:\n{out}");
    assert!(!line.contains("DRAFT"), "the stamp is not inside the entry:\n{out}");
    assert!(out.contains("DRAFT COPY"), "the stamp is read:\n{out}");
}
