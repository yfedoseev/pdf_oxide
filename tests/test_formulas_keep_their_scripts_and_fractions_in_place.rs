//! Formulas set among prose keep their pieces in place: a display formula
//! is read where it stands, after the line that introduces it; an inline
//! fraction's numerator and denominator each read whole; scripts stay with
//! their bases and with each other; a limit under a line stays out of the
//! word the line breaks; and two lines with subscripts stay two lines.
//!
//! Every page is built by hand: plain words and letters at round places.

mod common;

use common::run_page::{before, folded, read, reads};
use common::text_pages::width;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

/// Pieces set one after another from `x` on their own baselines:
/// (size, rise, text). Returns the rows and the pen's end.
fn pieces(x: f32, y: f32, parts: &[(f32, f32, &str)]) -> (String, f32) {
    let mut out = String::new();
    let mut pen = x;
    for (size, rise, text) in parts {
        out += &run("R0", *size, pen, y + rise, text);
        pen += width(text, *size);
    }
    (out, pen)
}

/// Words of `out` with no space between them, to find runs in order.
fn squeezed(out: &str) -> String {
    out.split_whitespace().collect()
}

#[test]
fn test_a_display_formula_of_stacked_scripts_is_read_between_its_paragraphs() {
    let mut page = String::new();
    let before_lines = [
        "The total rain over the year is the sum",
        "of the rain in each of the months, so",
    ];
    for (i, l) in before_lines.iter().enumerate() {
        page += &run("R0", 10.0, 72.0, 700.0 - 13.0 * i as f32, l);
    }
    // R = sum of r_m with m from 1 to 12, over a fraction, in small runs.
    page += &run("R0", 10.0, 110.0, 660.0, "R");
    page += &run("R0", 10.0, 120.0, 660.0, "=");
    page += &run("R0", 14.0, 132.0, 658.0, "S");
    page += &run("R0", 7.0, 133.0, 672.0, "12");
    page += &run("R0", 7.0, 131.0, 648.0, "m=1");
    page += &run("R0", 10.0, 146.0, 660.0, "r");
    page += &run("R0", 7.0, 150.0, 657.0, "m");
    page += &run("R0", 10.0, 160.0, 666.0, "a");
    page += &run("R0", 10.0, 160.0, 654.0, "b");
    let after_lines = [
        "where each month is counted from the first",
        "day to the last day of that month.",
    ];
    for (i, l) in after_lines.iter().enumerate() {
        page += &run("R0", 10.0, 72.0, 630.0 - 13.0 * i as f32, l);
    }
    for (i, l) in [
        "The right column tells of the dry",
        "summer when the wells ran low",
        "and the river was a thin stream.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 10.0, 320.0, 700.0 - 13.0 * i as f32, l);
    }
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        assert!(
            reads(&out, &before_lines.join(" ")),
            "{surface}: the paragraph before reads whole:\n{out}"
        );
        assert!(
            before(&out, "R", "where each month") && before(&out, "months so", "where each month"),
            "{surface}: the formula comes before the paragraph after it:\n{out}"
        );
        assert!(
            reads(&out, &after_lines.join(" ")),
            "{surface}: the paragraph after reads whole:\n{out}"
        );
    }
}

#[test]
fn test_a_display_equation_follows_the_line_that_introduces_it() {
    let mut page = String::new();
    page += &run("R0", 10.0, 72.0, 700.0, "The speed of the boat is given by");
    page += &run("R0", 10.0, 120.0, 680.0, "v = d / t");
    page += &run("R0", 10.0, 72.0, 660.0, "where d is the distance it travels.");
    for (i, l) in [
        "Sails catch the wind on the bay",
        "and push the boat along the coast.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 10.0, 320.0, 700.0 - 13.0 * i as f32, l);
    }
    let text = read(&page, "text");
    assert!(
        before(&text, "given by", "v d t") && before(&text, "v d t", "where d is"),
        "the equation follows its line:\n{text}"
    );
    assert!(before(&text, "where d is", "Sails catch"), "before the other column:\n{text}");
}

#[test]
fn test_an_inline_fraction_reads_its_numerator_then_its_denominator() {
    // The numerator raised over the line, the denominator lowered under it,
    // wider and starting left of the numerator.
    let (mut page, end) = pieces(72.0, 700.0, &[(10.0, 0.0, "A share of ")]);
    page += &run("R0", 7.0, end + 4.0, 705.0, "u+1");
    page += &run("R0", 10.0, end + 18.0, 700.0, "of the crop goes to the mill.");
    page += &run("R0", 7.0, end, 695.0, "m-1");
    page += &run("R0", 10.0, 72.0, 687.0, "The rest is kept for the winter.");
    let flat = squeezed(&read(&page, "text"));
    assert!(flat.contains("u+1"), "the numerator reads whole: {flat}");
    assert!(flat.contains("m-1"), "the denominator reads whole: {flat}");
    assert!(
        flat.contains("u+1m-1ofthecrop") || flat.contains("m-1u+1ofthecrop"),
        "the two pieces are read one after the other, before the rest of the line: {flat}"
    );
}

#[test]
fn test_a_centred_denominator_under_a_raised_numerator_in_pieces_follows_the_numerator() {
    // An exponent fraction: the raised numerator drawn as three pieces, the
    // denominator lowered and centred under them.
    let (mut page, end) = pieces(72.0, 700.0, &[(10.0, 0.0, "so the yield is at most 2")]);
    let (num, num_end) = pieces(
        end,
        700.0,
        &[
            (7.0, 5.0, "["),
            (7.0, 5.0, "n"),
            (7.0, 5.0, "-"),
            (7.0, 5.0, "4]"),
        ],
    );
    page += &num;
    let mid = (end + num_end) / 2.0 - 2.0;
    page += &run("R0", 7.0, mid, 696.0, "5");
    page += &run("R0", 10.0, num_end + 2.0, 700.0, ", which is enough.");
    page += &run("R0", 10.0, 72.0, 686.0, "The farm can then feed its animals.");
    let flat = squeezed(&read(&page, "text"));
    assert!(flat.contains("[n-4]"), "the numerator reads whole: {flat}");
}

#[test]
fn test_a_denominator_drawn_glyph_by_glyph_under_its_line_reads_whole() {
    let mut page =
        run("R0", 10.0, 72.0, 720.0, "The ratio of the two crops over the years is written");
    // A narrow numerator over a wider denominator drawn a glyph at a time.
    page += &run("R0", 7.0, 84.0, 709.0, "p[x]");
    let mut pen = 76.0;
    for g in ["0", ".", "5", "q", "[", "x", "]"] {
        page += &run("R0", 7.0, pen, 700.0, g);
        pen += width(g, 7.0);
    }
    page += &run("R0", 10.0, 110.0, 704.0, "and it stays near one for every year.");
    page += &run("R0", 10.0, 72.0, 690.0, "The farmers keep a careful note of it.");
    let flat = squeezed(&read(&page, "text"));
    assert!(flat.contains("0.5q[x]"), "the denominator's glyphs stay together: {flat}");
}

#[test]
fn test_two_lines_with_subscripts_near_their_starts_stay_two_lines() {
    let (mut page, _) = pieces(
        72.0,
        700.0,
        &[
            (10.0, 0.0, "a "),
            (10.0, 0.0, "f"),
            (7.0, -3.5, "k"),
            (10.0, 0.0, " is the flow of the first stream"),
        ],
    );
    let (lower, _) = pieces(
        72.0,
        688.0,
        &[
            (10.0, 0.0, "and "),
            (10.0, 0.0, "g"),
            (7.0, -3.0, "k"),
            (10.0, 0.0, " is the flow of the second one"),
        ],
    );
    page += &lower;
    let text = read(&page, "text");
    let at = |w: &str| {
        text.find(w)
            .unwrap_or_else(|| panic!("{w} is read:\n{text}"))
    };
    assert!(at("first stream") < at("and"), "the upper line first:\n{text}");
    assert!(reads(&text, "is the flow of the first stream"), "{text}");
    assert!(reads(&text, "is the flow of the second one"), "{text}");
}

#[test]
fn test_a_symbols_stacked_scripts_stay_after_their_own_base() {
    // L with (1) over i+1, twice in a row, each pair begun at its base's end.
    let mut page = run("R0", 10.0, 72.0, 700.0, "The two terms");
    let mut pen = 72.0 + width("The two terms ", 10.0);
    for _ in 0..2 {
        page += &run("R4", 10.0, pen, 700.0, "L");
        pen += width("L", 10.0);
        page += &run("R0", 7.0, pen, 705.0, "(1)");
        page += &run("R0", 7.0, pen, 696.0, "i");
        page += &run("R0", 7.0, pen + width("i", 7.0), 696.0, "+1");
        pen += width("(1)", 7.0) + 4.0;
    }
    page += &run("R0", 10.0, pen, 700.0, "are added together.");
    let flat = squeezed(&read(&page, "text"));
    assert_eq!(flat.matches("L(1)i+1").count() + flat.matches("Li+1(1)").count(), 2, "{flat}");
}

#[test]
fn test_an_exponents_letters_signs_and_indices_read_together_in_drawn_order() {
    // An exponent over its base, one glyph a run.
    let mut page = run("R0", 10.0, 72.0, 700.0, "The growth is e");
    let mut pen = 72.0 + width("The growth is e", 10.0);
    for g in ["-", "k", "t", "+", "2"] {
        page += &run("R0", 7.0, pen, 705.0, g);
        pen += width(g, 7.0);
    }
    page += &run("R0", 10.0, pen + 2.0, 700.0, "for each day.");
    let flat = squeezed(&read(&page, "text"));
    assert!(flat.contains("-kt+2"), "the exponent reads together: {flat}");
}

#[test]
fn test_a_condition_set_under_a_bracket_reads_together_in_drawn_order() {
    let mut page = run("R0", 10.0, 72.0, 700.0, "The best day is");
    page += &run("R0", 16.0, 150.0, 698.0, "max");
    let mut pen = 150.0;
    for g in ["d", "<", "3", "0"] {
        page += &run("R0", 7.0, pen, 690.0, g);
        pen += width(g, 7.0);
    }
    page += &run("R0", 10.0, 182.0, 700.0, "of the rain on day d.");
    let flat = squeezed(&read(&page, "text"));
    assert!(flat.contains("d<30"), "the condition reads together: {flat}");
}

#[test]
fn test_a_limit_under_a_line_stays_out_of_the_word_the_line_breaks() {
    // A sum's lower limit hangs under the line, left of its end; the line
    // ends by breaking a word whose rest opens the next line.
    let mut page = run("R0", 10.0, 72.0, 700.0, "Add the rain of all days S");
    page += &run("R0", 7.0, 72.0 + width("Add the rain of all days ", 10.0), 692.0, "d=1");
    page += &run(
        "R0",
        10.0,
        72.0 + width("Add the rain of all days S ", 10.0) + 6.0,
        700.0,
        "to find the to-",
    );
    page += &run("R0", 10.0, 72.0, 680.0, "tal for the month.");
    let flat = folded(&read(&page, "text"));
    assert!(
        flat.contains("total for") || flat.contains("to- tal for"),
        "the broken word joins its rest:\n{flat}"
    );
    assert!(!flat.contains("to-d=1") && !flat.contains("tod=1"), "{flat}");
}

#[test]
fn test_a_raised_row_label_leaves_the_rows_subscripts_beside_their_terms() {
    // Rows of terms across the page, each with a subscript run of its own,
    // and a row label set a little over its row.
    let mut page = String::new();
    for (r, top) in [700.0, 670.0].iter().enumerate() {
        page += &run("B0", 9.0, 72.0, top + 4.0, if r == 0 { "Upper" } else { "Lower" });
        for (i, t) in ["x", "y", "z", "w"].iter().enumerate() {
            let x = 160.0 + 100.0 * i as f32;
            page += &run("R0", 10.0, x, *top, t);
            page += &run("R0", 7.0, x + 6.0, top - 3.0, &(r * 4 + i + 1).to_string());
        }
    }
    let text = read(&page, "text");
    // Each subscript is read right after its term, as a digit or a
    // subscript digit.
    let sub = |n: usize| {
        [
            '\u{2080}', '\u{2081}', '\u{2082}', '\u{2083}', '\u{2084}', '\u{2085}', '\u{2086}',
            '\u{2087}', '\u{2088}', '\u{2089}',
        ][n]
    };
    for (r, row) in ["x y z w", "x y z w"].iter().enumerate() {
        let want: Vec<String> = row
            .split(' ')
            .enumerate()
            .map(|(i, t)| format!("{t}{}", sub(r * 4 + i + 1)))
            .collect();
        let plain: Vec<String> = row
            .split(' ')
            .enumerate()
            .map(|(i, t)| format!("{t}{}", r * 4 + i + 1))
            .collect();
        let flat = folded(&text);
        assert!(
            flat.contains(&want.join(" ")) || flat.contains(&plain.join(" ")),
            "row {r}: each subscript is read beside its term:\n{text}"
        );
    }
}

#[test]
fn test_runs_of_a_rows_own_size_just_under_it_are_a_line_of_their_own() {
    let mut page = String::new();
    for (i, t) in ["oak", "ash", "elm"].iter().enumerate() {
        page += &run("R0", 10.0, 100.0 + 120.0 * i as f32, 700.0, t);
        page += &run("R0", 10.0, 100.0 + 120.0 * i as f32 + 30.0, 688.6, "tall");
    }
    let text = read(&page, "text");
    let first = text.lines().find(|l| l.contains("oak")).unwrap_or_default();
    assert!(!first.contains("tall"), "the lower runs are no scripts of the row:\n{text}");
    assert!(reads(&text, "oak ash elm"), "the row reads whole:\n{text}");
}

#[test]
fn test_a_numerator_drawn_over_its_line_reads_before_its_denominator() {
    let mut page = run("R0", 10.0, 72.0, 700.0, "About");
    let x = 72.0 + width("About ", 10.0);
    page += &run("R0", 7.0, x, 704.0, "2-5k");
    page += &run("R0", 7.0, x + 4.0, 696.5, "2");
    page += &run("R0", 10.0, x + 18.0, 700.0, "of the seeds grow.");
    let flat = squeezed(&read(&page, "text"));
    assert!(flat.contains("2-5k"), "the numerator reads whole: {flat}");
    let at = flat.find("2-5k").unwrap();
    assert!(!flat[at + 4..].starts_with('k'), "{flat}");
}
