//! Words at the edge of a column: the last word of a left-column line is not
//! glued to the right column's word beside it, a word space at a run seam
//! survives, and a word broken with a hyphen at a line's end is completed by
//! its own column's next line, never by a word of the column beside it.
//!
//! Every page is built by hand: plain sentences at round places.

mod common;

use common::run_page::{folded, read, reads, words};
use common::text_pages::width;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

/// A line set one word to a run, each word where the line's pen puts it.
fn word_runs(x: f32, y: f32, size: f32, text: &str) -> String {
    let mut out = String::new();
    let mut pen = x;
    for w in text.split(' ') {
        out += &run("R0", size, pen, y, w);
        pen += width(w, size) + width(" ", size);
    }
    out
}

/// Both columns' rows, the left at `lx`, the right at `rx`, `pitch` apart.
fn two_columns(lx: f32, rx: f32, left: &[&str], right: &[&str], per_word: bool) -> String {
    let mut out = String::new();
    for (i, l) in left.iter().enumerate() {
        let y = 700.0 - 13.0 * i as f32;
        out += &if per_word {
            word_runs(lx, y, 10.0, l)
        } else {
            run("R0", 10.0, lx, y, l)
        };
    }
    for (i, r) in right.iter().enumerate() {
        let y = 700.0 - 13.0 * i as f32;
        out += &if per_word {
            word_runs(rx, y, 10.0, r)
        } else {
            run("R0", 10.0, rx, y, r)
        };
    }
    out
}

#[test]
fn test_two_columns_close_together_keep_their_words_apart() {
    let left = [
        "Rain fell on the hills all through the",
        "night and the streams ran full by dawn",
        "so the farmers waited before the hay",
    ];
    let right = [
        "Boats left the harbour as the tide",
        "turned and the wind came round to the",
        "west, filling every sail on the bay",
    ];
    // The left lines end near 262; the right column begins at 274.
    let page = two_columns(72.0, 274.0, &left, &right, false);
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        let got = words(&out);
        for glued in ["theBoats", "dawnturned", "haywest"] {
            assert!(!got.iter().any(|w| w == glued), "{surface}: {glued} is glued:\n{out}");
        }
        assert!(reads(&out, left[0]), "{surface}: a left line reads whole:\n{out}");
        assert!(reads(&out, right[0]), "{surface}: a right line reads whole:\n{out}");
    }
}

#[test]
fn test_a_right_column_line_near_the_page_middle_keeps_its_word_spaces() {
    // A running head and a page number reach the right edge, so the middle
    // of the page's ink lies a few points right of the right column's start.
    let mut page = run("R0", 9.0, 72.0, 750.0, "Field notes on the weather");
    page += &run("R0", 9.0, 560.0, 750.0, "12");
    let left = [
        "Cold air settled in the valley",
        "overnight and the frost stayed",
    ];
    page += &two_columns(72.0, 300.0, &left, &["Warm air rose over the ridge"], false);
    // The right column's second line ends in a symbol and its subscript,
    // each set in another face.
    page += &run("R0", 10.0, 300.0, 687.0, "at a steady rate");
    page += &run("R4", 10.0, 300.0 + width("at a steady rate ", 10.0), 687.0, "w");
    page += &run("R4", 7.0, 300.0 + width("at a steady rate ", 10.0) + 7.0, 685.0, "h");
    let out = read(&page, "text");
    assert!(
        !words(&out).iter().any(|w| w == "ratew" || w == "ratewh"),
        "the word before the symbol keeps its space:\n{out}"
    );
    assert!(reads(&out, "at a steady rate"), "the line reads whole:\n{out}");
}

#[test]
fn test_words_broken_at_both_columns_line_ends_join_their_own_columns() {
    let left = [
        "The lighthouse keeper climbs the sta-",
        "irs each evening to light the lamp",
    ];
    let right = [
        "Ships passing the point watch for the bea-",
        "con and steer wide of the rocks below",
    ];
    let page = two_columns(72.0, 300.0, &left, &right, false);
    for surface in ["text", "md"] {
        let flat = folded(&read(&page, surface));
        assert!(
            flat.contains("stairs") || flat.contains("sta- irs"),
            "{surface}: the left word joins its own column:\n{flat}"
        );
        assert!(
            flat.contains("beacon") || flat.contains("bea- con"),
            "{surface}: the right word joins its own column:\n{flat}"
        );
        assert!(!flat.contains("stacon") && !flat.contains("beairs"), "{surface}:\n{flat}");
    }
}

#[test]
fn test_a_word_broken_near_the_gutter_is_completed_by_its_paragraphs_short_last_line() {
    // Set a run per word. The left line ends on `re-` a little short of the
    // gutter; its paragraph's last line, `turned home.`, is short, and the
    // right column's line beside it starts under two ems from the hyphen.
    let left = [
        "After the long storm the fishing boats all re-",
        "turned home.",
        "The nets were hung out to dry in the sun.",
    ];
    let right = [
        "Gulls followed them into the bay",
        "crying over the decks and the quay",
        "until dark.",
    ];
    let page = two_columns(72.0, 302.0, &left, &right, true);
    for surface in ["text", "md"] {
        let flat = folded(&read(&page, surface));
        assert!(
            flat.contains("returned home") || flat.contains("re- turned home"),
            "{surface}: the broken word goes on in its own column:\n{flat}"
        );
        assert!(!flat.contains("reGulls") && !flat.contains("recrying"), "{surface}:\n{flat}");
    }
}

#[test]
fn test_a_hyphenated_line_end_in_a_wide_right_column_is_completed_by_that_column() {
    // A narrow left column (x 72 to about 200) and a wide right column
    // from 230; the right line ending in a word part sits a few points
    // above the left column's next line.
    let left = [
        "Wind blows hard on the",
        "ridge in every month",
        "and the walkers lean",
        "into it as they climb.",
    ];
    let mut page = String::new();
    for (i, l) in left.iter().enumerate() {
        page += &run("R0", 9.0, 72.0, 700.0 - 13.0 * i as f32 - 3.0, l);
    }
    let right = [
        "Each season brings its own weather to the high moun-",
        "tains, and walkers carry warm coats all through the year.",
        "Clouds gather over the peaks by the middle of the afternoon.",
        "Snow lies on the highest paths until the end of the spring.",
    ];
    for (i, r) in right.iter().enumerate() {
        page += &run("R0", 10.0, 230.0, 700.0 - 13.0 * i as f32, r);
    }
    for surface in ["text", "md", "html"] {
        let flat = folded(&read(&page, surface));
        assert!(
            flat.contains("mountains") || flat.contains("moun- tains"),
            "{surface}: the word part is completed by its own column:\n{flat}"
        );
        for other in ["mounridge", "moun-ridge", "mounand"] {
            assert!(!flat.contains(other), "{surface}:\n{flat}");
        }
    }
}

#[test]
fn test_a_wrapped_table_heading_is_continued_under_itself_not_by_the_first_columns_heading() {
    // A table's third heading wraps at a hyphen; the first column's heading
    // stands on the wrapped heading's second line, far to the left.
    let mut page = run("B0", 10.0, 300.0, 700.0, "Lake-");
    page += &run("B0", 10.0, 72.0, 688.0, "Account");
    page += &run("B0", 10.0, 200.0, 688.0, "Boats");
    page += &run("B0", 10.0, 300.0, 688.0, "shore");
    page += &run("B0", 10.0, 420.0, 688.0, "Crew");
    for (i, (a, b, c, d)) in [
        ("North", "12", "4", "30"),
        ("South", "8", "2", "21"),
        ("East", "15", "6", "44"),
    ]
    .iter()
    .enumerate()
    {
        let y = 672.0 - 14.0 * i as f32;
        page += &run("R0", 10.0, 72.0, y, a);
        page += &run("R0", 10.0, 200.0, y, b);
        page += &run("R0", 10.0, 300.0, y, c);
        page += &run("R0", 10.0, 420.0, y, d);
    }
    let md = read(&page, "md");
    let flat = folded(&md);
    assert!(
        !flat.contains("Lake-Account") && !flat.contains("LakeAccount"),
        "the wrap returns to its own column:\n{md}"
    );
}

#[test]
fn test_paragraph_lines_broken_at_the_gutter_a_word_space_apart_read_whole() {
    // A paragraph across the measure over two side-by-side charts; two of
    // its lines are drawn in two runs that break where the right chart's
    // labels begin, a word space apart.
    let size = 10.0;
    let mut page = String::new();
    let lines = [
        "The two charts below show the rainfall in the hills and in the valley.",
        "In the hills the rain comes early in the year and stays well into May.",
        "In the valley it comes later and is gone by the end of the summer.",
    ];
    let cut = |line: &str, at: usize| {
        let (a, b) = line.split_at(at);
        (a.trim_end().to_string(), b.to_string())
    };
    for (i, l) in lines.iter().enumerate() {
        let y = 700.0 - 13.0 * i as f32;
        if i == 0 {
            page += &run("R0", size, 72.0, y, l);
            continue;
        }
        let at = l
            .find(" in")
            .or_else(|| l.find(" and"))
            .unwrap_or(l.len() / 2);
        let (a, b) = cut(l, at);
        page += &run("R0", size, 72.0, y, &a);
        page += &run("R0", size, 72.0 + width(&a, size) + width(" ", size), y, &b);
    }
    // Two charts and their labels.
    page += "re\t72\t500\t200\t140\n";
    page += "re\t320\t500\t200\t140\n";
    for (i, label) in ["Jan", "Apr", "Jul", "Oct"].iter().enumerate() {
        page += &run("R0", 8.0, 80.0 + 50.0 * i as f32, 488.0, label);
        page += &run("R0", 8.0, 328.0 + 50.0 * i as f32, 488.0, label);
    }
    let out = read(&page, "text");
    for l in lines {
        assert!(reads(&out, l), "the line reads whole: {l}\n{out}");
    }
}

#[test]
fn test_a_word_space_exactly_a_quarter_em_at_a_run_seam_survives() {
    // Two runs of one line meet with a gap of exactly a quarter of an em,
    // the width a word space has in many book faces.
    let size = 10.0;
    let first = "the seeds of these";
    let second = "plants were dried in the shade";
    let gap = 0.25 * size;
    let start = 72.0 + width(first, size) + gap;
    assert!(
        (start - (72.0 + width(first, size)) - 2.5).abs() < 1e-3,
        "the seam is a quarter em"
    );
    let mut page = run("R0", size, 72.0, 700.0, first);
    page += &run("R0", size, start, 700.0, second);
    page += &run("R0", size, 72.0, 687.0, "and stored in paper bags for the winter.");
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert!(
            reads(&out, "the seeds of these plants were dried"),
            "{surface}: the space at the seam is kept:\n{out}"
        );
        assert!(!words(&out).iter().any(|w| w == "theseplants"), "{surface}:\n{out}");
    }
}
