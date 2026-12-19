//! Two columns of prose read column by column: whatever stands near the
//! gutter (a footer, a page number, a figure caption, a long line, a pair of
//! headings on one line, a pull quote, a large panel label) neither joins the
//! two columns into one band nor cuts a column in two.
//!
//! Every page is built by hand: plain sentences at round places.

mod common;

use common::run_page::{before, folded, read, reads};

/// The left column's lines, top to bottom.
const GARDEN: [&str; 8] = [
    "The garden wakes early in the spring",
    "when the first green shoots push up",
    "through the dark soil near the wall.",
    "Tulips open in rows along the path",
    "and the old pear tree starts to bloom.",
    "Bees visit every flower before noon",
    "and the pond fills with fresh rain.",
    "By summer the beans climb their poles.",
];

/// The right column's lines, top to bottom.
const TRAIN: [&str; 8] = [
    "The morning train leaves the station",
    "at seven and runs along the river to",
    "the coast, stopping at four villages.",
    "Its carriages are painted deep blue",
    "and the seats face the wide windows.",
    "Passengers read their papers or watch",
    "the fields roll past in the low sun.",
    "The return journey starts at six.",
];

/// One run row: Helvetica (or the bold face) at `size`, natural width.
fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

/// The lines of a column at `x`, the first on `top`, `pitch` apart.
fn column(x: f32, top: f32, pitch: f32, lines: &[&str]) -> String {
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| run("R0", 10.0, x, top - pitch * i as f32, l))
        .collect()
}

fn joined(lines: &[&str]) -> String {
    lines.join(" ")
}

/// Both columns read whole, the left one first.
fn assert_column_by_column(out: &str, surface: &str) {
    assert!(reads(out, &joined(&GARDEN)), "{surface}: the left column reads whole:\n{out}");
    assert!(reads(out, &joined(&TRAIN)), "{surface}: the right column reads whole:\n{out}");
    assert!(
        before(out, GARDEN[7], TRAIN[0]),
        "{surface}: the left column comes first:\n{out}"
    );
}

#[test]
fn test_a_footer_running_past_the_middle_of_a_wide_gutter_is_read_after_both_columns() {
    let mut page = column(72.0, 700.0, 14.0, &GARDEN);
    page += &column(360.0, 700.0, 14.0, &TRAIN);
    // Flush left under the left column, ending past the gutter's middle
    // (about 305) but well short of the right column at 360.
    page += &run(
        "R0",
        10.0,
        72.0,
        560.0,
        "Printed on paper made from the stalks of old sunflowers",
    );
    let out = read(&page, "text");
    assert_column_by_column(&out, "text");
    assert!(
        before(&out, TRAIN[7], "Printed on paper made from the stalks"),
        "the footer is read after both columns:\n{out}"
    );
}

#[test]
fn test_a_page_number_touching_a_columns_last_word_leaves_the_columns_order() {
    let mut page = column(72.0, 700.0, 14.0, &GARDEN);
    page += &column(318.0, 700.0, 14.0, &TRAIN);
    // The left column's last line ends near 255; the page number, a little
    // larger, meets that word's lower corner, and a running line wider than
    // the gutter is centred under it.
    page += &run("R0", 11.0, 254.0, 594.0, "17");
    page += &run("R0", 9.0, 180.0, 580.0, "Notes from the valley railway and garden society");
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert_column_by_column(&out, surface);
        assert!(
            before(&out, TRAIN[7], "Notes from the valley railway"),
            "{surface}: the footer comes after the columns:\n{out}"
        );
    }
}

#[test]
fn test_a_caption_at_the_foot_of_the_left_column_is_read_before_the_right_column() {
    let mut page = column(72.0, 700.0, 14.0, &GARDEN);
    page += &column(318.0, 700.0, 14.0, &TRAIN);
    // Each column ends above a figure, its caption under it.
    page += "re\t72\t470\t200\t110\n";
    page += "re\t318\t470\t200\t110\n";
    page += &run("R0", 9.0, 72.0, 455.0, "Figure 1. The pear tree in full bloom.");
    page += &run("R0", 9.0, 318.0, 455.0, "Figure 2. The blue train at the coast.");
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert_column_by_column(&out, surface);
        assert!(
            before(&out, "The pear tree in full bloom", TRAIN[0]),
            "{surface}: the left caption is read with the left column:\n{out}"
        );
    }
}

#[test]
fn test_a_left_columns_long_line_short_of_the_right_column_stays_in_its_column() {
    // The left column's fourth line runs past the gutter's middle (near
    // 310) but stops some twenty points short of the right column at 330;
    // the right column's baselines sit three points off the left's.
    let mut left = GARDEN;
    left[3] = "Tulips open in long rows along the path by the gate";
    let mut page = column(72.0, 700.0, 14.0, &left);
    page += &column(330.0, 697.0, 14.0, &TRAIN);
    let out = read(&page, "text");
    assert!(reads(&out, &joined(&left)), "the left column reads whole:\n{out}");
    assert!(reads(&out, &joined(&TRAIN)), "the right column reads whole:\n{out}");
    assert!(before(&out, left[7], TRAIN[0]), "the left column comes first:\n{out}");
}

#[test]
fn test_two_headings_on_one_line_each_open_their_own_column() {
    let mut page = run("B0", 12.0, 140.0, 730.0, "1. Gardens");
    page += &run("B0", 12.0, 390.0, 730.0, "2. Railways");
    page += &column(72.0, 700.0, 14.0, &GARDEN);
    page += &column(318.0, 700.0, 14.0, &TRAIN);
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert_column_by_column(&out, surface);
        assert!(
            before(&out, "Gardens", GARDEN[0]) && before(&out, GARDEN[7], "Railways"),
            "{surface}: the first heading opens the left column:\n{out}"
        );
        assert!(
            before(&out, "Railways", TRAIN[0]),
            "{surface}: the second heading opens the right column:\n{out}"
        );
    }
}

#[test]
fn test_a_pull_quote_set_into_both_columns_leaves_the_right_column_whole() {
    // Rows 3 to 8 of each column are set short around a large quote of
    // three lines, at its own leading, that stands over the gutter.
    let left = [
        GARDEN[0],
        GARDEN[1],
        "Tulips open",
        "in rows along",
        "the path and",
        "the old pear",
        "tree starts to",
        "bloom again.",
        GARDEN[5],
        GARDEN[6],
    ];
    let right = [
        TRAIN[0],
        TRAIN[1],
        "the coast, stopping",
        "at four villages.",
        "Its carriages are",
        "painted deep blue",
        "and the seats face",
        "the wide windows.",
        TRAIN[5],
        TRAIN[6],
    ];
    let mut page = String::new();
    for (i, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        let y = 700.0 - 11.4 * i as f32;
        let rx = if (2..8).contains(&i) { 372.0 } else { 318.0 };
        page += &run("R0", 9.5, 72.0, y, l);
        page += &run("R0", 9.5, rx, y, r);
    }
    page += &run("B0", 14.0, 190.0, 664.0, "A quiet garden is");
    page += &run("B0", 14.0, 190.0, 647.0, "worth the long wait");
    page += &run("B0", 14.0, 190.0, 630.0, "every single spring");
    for surface in ["text", "md"] {
        let out = read(&page, surface);
        assert!(
            reads(&out, &joined(&right)),
            "{surface}: the right column reads line after line:\n{out}"
        );
    }
}

#[test]
fn test_a_pull_quote_beside_a_narrow_column_is_read_apart_from_it() {
    // A narrow right column of body lines; a large bold quote of two lines
    // to its left, level with two of its lines; the left column further down.
    let mut page = column(340.0, 700.0, 16.0, &TRAIN);
    page += &run("B0", 16.0, 72.0, 668.0, "The train is the best");
    page += &run("B0", 16.0, 72.0, 652.0, "way to see the coast");
    page += &column(72.0, 600.0, 14.0, &GARDEN[..4]);
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert!(
            reads(&out, &joined(&TRAIN)),
            "{surface}: the column's lines are read one after another:\n{out}"
        );
        assert!(
            reads(&out, "The train is the best way to see the coast"),
            "{surface}: the quote reads whole:\n{out}"
        );
    }
}

#[test]
fn test_a_large_panel_label_just_past_the_gutter_stays_out_of_a_column_line() {
    let left = [
        GARDEN[0],
        GARDEN[1],
        "through the soil near the old gar-",
        "den wall. Tulips open along the path",
        GARDEN[4],
        GARDEN[5],
    ];
    let mut page = column(72.0, 700.0, 14.0, &left);
    page += &column(330.0, 700.0, 14.0, &TRAIN[..6]);
    // A figure's panel label, large, just past the gutter, its baseline
    // between the third and fourth left lines.
    page += &run("B0", 20.0, 288.0, 666.0, "b");
    let out = read(&page, "text");
    let flat = folded(&out);
    assert!(
        !flat.contains("gar- b") && !flat.contains("gar-b"),
        "the label cuts no word:\n{out}"
    );
    assert!(
        reads(&out, "near the old garden wall") || reads(&out, "near the old gar den wall"),
        "the broken word joins its own line's rest:\n{out}"
    );
}
