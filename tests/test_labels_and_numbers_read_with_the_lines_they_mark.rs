//! Short labels and numbers set in a strip of their own beside the lines
//! they mark are read with those lines, not as a block before them: class
//! labels beside a table's entries, right-aligned list numerals, raised
//! affiliation numbers, reference keys; equation numbers are read with their
//! equations; while a stack of title lines at its own leading beside a
//! table, labels inside a diagram and a two-line margin note keep to
//! themselves.
//!
//! Every page is built by hand: plain words at round places.

mod common;

use common::run_page::{before, folded, read, reads, words};
use common::text_pages::width;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

/// Whether `label` is directly followed by the words of `entry`.
fn label_then(out: &str, label: &str, entry: &str) -> bool {
    reads(out, &format!("{label} {entry}"))
}

#[test]
fn test_a_strip_of_class_labels_reads_each_label_with_its_entry() {
    // The left column holds a two-column table: short labels, each on the
    // baseline of its first entry line; a right column of prose beside it.
    let mut page = String::new();
    let rows = [
        ("Birds", ["Robin and wren", "Thrush and lark"]),
        ("Trees", ["Oak and ash", "Beech and elm"]),
        ("Fish", ["Trout and pike", "Carp and perch"]),
    ];
    let mut y = 700.0;
    for (label, entries) in rows {
        page += &run("B0", 9.0, 90.0, y, label);
        for e in entries {
            page += &run("R0", 9.0, 160.0, y, e);
            y -= 12.0;
        }
        y -= 6.0;
    }
    for (i, l) in [
        "The table lists the kinds of birds,",
        "trees and fish found along the river",
        "in each season of the year, as noted",
        "by the members of the walking club.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 10.0, 330.0, 700.0 - 13.0 * i as f32, l);
    }
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        for (label, entries) in rows {
            assert!(
                label_then(&out, label, entries[0]),
                "{surface}: {label} is read with its entry:\n{out}"
            );
        }
    }
}

#[test]
fn test_right_aligned_list_numerals_read_on_their_entries_lines() {
    let mut page = run("B0", 12.0, 72.0, 740.0, "Contents of the garden book");
    let entries = [
        ("I", "Soil and compost"),
        ("II", "Seeds and seedlings"),
        ("III", "Pruning the roses"),
        ("IV", "Winter care"),
    ];
    for (i, (n, name)) in entries.iter().enumerate() {
        let y = 710.0 - 16.0 * i as f32;
        // Right-aligned at 100, a few points before the name at 106.
        page += &run("R0", 10.0, 100.0 - width(n, 10.0), y, n);
        page += &run("R0", 10.0, 106.0, y, name);
    }
    let text = read(&page, "text");
    for (n, name) in entries {
        let line = text
            .lines()
            .find(|l| l.contains(name))
            .expect("the entry is read");
        assert!(
            line.trim_start().starts_with(&format!("{n} ")),
            "{n} on its line: {line:?}\n{text}"
        );
    }
    assert!(
        before(&text, "Contents of the garden book", "I Soil"),
        "the heading first:\n{text}"
    );
}

#[test]
fn test_raised_affiliation_numbers_in_a_narrow_strip_read_with_their_lines() {
    // A sidebar column at the left; affiliation lines at 160, each number
    // small and raised in a strip a few points to their left.
    let mut page = String::new();
    for (i, l) in ["Received in May", "Accepted in June", "Printed in July"]
        .iter()
        .enumerate()
    {
        page += &run("R0", 8.0, 40.0, 700.0 - 11.0 * i as f32, l);
    }
    let lines = [
        ("1", "Department of Botany, Hill College"),
        ("2", "School of Farming, River University"),
        ("3", "Garden Research Station, Green Vale"),
    ];
    for (i, (n, l)) in lines.iter().enumerate() {
        let y = 700.0 - 14.0 * i as f32;
        page += &run("R0", 6.0, 152.0, y + 3.0, n);
        page += &run("R0", 9.0, 160.0, y, l);
    }
    let text = read(&page, "text");
    for (n, l) in lines {
        assert!(label_then(&text, n, l), "{n} reads just before its line:\n{text}");
    }
}

#[test]
fn test_reference_keys_in_a_margin_column_read_with_their_entries() {
    // Keys drawn first as a column at the margin, then the entries' lines a
    // wide gutter to the right; a note set in the key column among them.
    let mut page = String::new();
    let entries: [(&str, &[&str]); 3] = [
        (
            "[1]",
            &[
                "Field guide to garden birds, second edition,",
                "Hill Press, spring issue.",
            ],
        ),
        ("[2]", &["Notes on pruning fruit trees, Orchard Society."]),
        (
            "[3]",
            &[
                "A history of the canal boats, River Books,",
                "with maps of the locks.",
            ],
        ),
    ];
    let mut y = 700.0;
    let mut keys = String::new();
    let mut lines = String::new();
    for (key, body) in entries {
        keys += &run("R0", 10.0, 72.0, y, key);
        for l in body {
            lines += &run("R0", 10.0, 150.0, y, l);
            y -= 13.0;
        }
        y -= 5.0;
    }
    keys += &run("R0", 8.0, 72.0, y - 10.0, "Note");
    page += &keys;
    page += &lines;
    let text = read(&page, "text");
    for (key, body) in entries {
        assert!(
            label_then(&text, key.trim_matches(|c| c == '[' || c == ']'), body[0]),
            "{key} reads with its entry:\n{text}"
        );
    }
}

#[test]
fn test_a_reference_list_with_hanging_entries_beside_wide_keys_reads_entry_by_entry() {
    // Keys of several letters at the margin, the entries indented past the
    // widest key, an entry cut into runs where its title's face changes.
    let mut page = String::new();
    let entries: [(&str, &[&[(&str, &str)]]); 3] = [
        (
            "[Ash90]",
            &[
                &[
                    ("R0", "A. Ash. "),
                    ("R4", "Growing beans in clay soil."),
                    ("R0", " Garden"),
                ],
                &[("R0", "Monthly, 1990.")],
            ],
        ),
        (
            "[Bay+92]",
            &[&[
                ("R0", "B. Bay and others. "),
                ("R4", "Small ponds."),
                ("R0", " Water Life, 1992."),
            ]],
        ),
        (
            "[Cole85]",
            &[
                &[
                    ("R0", "C. Cole. "),
                    ("R4", "Hedges and their birds."),
                    ("R0", " Country"),
                ],
                &[("R0", "Notes, 1985.")],
            ],
        ),
    ];
    let mut y = 700.0;
    let mut plain = Vec::new();
    for (key, lines) in entries {
        page += &run("R0", 10.0, 72.0, y, key);
        let mut whole = String::new();
        for parts in lines {
            let mut pen = 130.0;
            for (face, t) in parts.iter() {
                page += &run(face, 10.0, pen, y, t);
                pen += width(t, 10.0);
                whole.push_str(t);
            }
            whole.push(' ');
            y -= 13.0;
        }
        plain.push(format!("{key} {whole}"));
        y -= 6.0;
    }
    page += &run("B0", 12.0, 72.0, y - 10.0, "Appendix A. Seed lists");
    for surface in ["text", "md", "html"] {
        let out = read(&page, surface);
        for entry in &plain {
            assert!(reads(&out, entry), "{surface}: the entry reads whole: {entry}\n{out}");
        }
        assert!(
            before(&out, "Country Notes 1985", "Appendix A"),
            "{surface}: section last:\n{out}"
        );
    }
}

/// A line stretched to `w` points wide, as a justified column sets it.
fn justified(x: f32, y: f32, w: f32, text: &str) -> String {
    let scale = 100.0 * w / width(text, 10.0);
    format!("R0\t10\t{scale:.2}\t{x}\t{y}\t{text}\n")
}

/// A justified prose column of `lines` from `top`, 13 pt apart.
fn prose(x: f32, top: f32, w: f32, lines: &[&str]) -> String {
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| justified(x, top - 13.0 * i as f32, w, l))
        .collect()
}

const TIDE: [&str; 8] = [
    "The left column talks of the tide and",
    "of the moon that pulls the sea up the",
    "beach twice in every day, and of the",
    "fishermen who learn the tide tables",
    "when they are young and keep them in",
    "their heads for the rest of their lives,",
    "sailing out on the ebb in the dark and",
    "coming home on the flood after noon.",
];

#[test]
fn test_equation_numbers_at_a_columns_right_edge_read_with_their_equations() {
    // A two-column page whose right column sets display equations, each
    // numbered flush with the column's right edge, the first number centred
    // between its equation's two lines.
    let mut page = prose(72.0, 700.0, 216.0, &TIDE);
    page += &prose(
        320.0,
        700.0,
        220.0,
        &[
            "The height of the tide at the harbour",
            "wall is given by the sum of four pulls",
        ],
    );
    page += &run("R0", 10.0, 380.0, 662.0, "h = a + b");
    page += &run("R0", 10.0, 390.0, 648.0, "+ c + d");
    page += &run("R0", 10.0, 540.0 - width("(1)", 10.0), 655.0, "(1)");
    page += &prose(
        320.0,
        628.0,
        220.0,
        &[
            "where each term is one pull of the sea",
            "and the sum is taken over the terms",
        ],
    );
    page += &run("R0", 10.0, 380.0, 592.0, "s = sum of all terms");
    page += &run("R0", 7.0, 395.0, 582.0, "k = 1");
    page += &run("R0", 10.0, 540.0 - width("(2)", 10.0), 592.0, "(2)");
    page += &prose(
        320.0,
        566.0,
        220.0,
        &[
            "so the tide is highest when all the",
            "pulls of the sea come together at once.",
        ],
    );
    let text = read(&page, "text");
    assert!(
        before(&text, "(1)", "where each term"),
        "number 1 is read with its equation:\n{text}"
    );
    assert!(before(&text, "h = a", "(1)"), "after its equation's first line:\n{text}");
    assert!(
        before(&text, "(2)", "so the tide is highest"),
        "number 2 is read with its equation:\n{text}"
    );
    assert!(
        before(&text, "home on the flood", "The height of"),
        "the left column first:\n{text}"
    );
}

#[test]
fn test_an_equation_number_inside_the_left_column_is_read_at_its_height() {
    // The number stands at the left column's right edge, centred between
    // the equation's two lines.
    let mut page = prose(
        72.0,
        700.0,
        216.0,
        &[
            "Water flows down the hill and into the",
            "pond at a steady rate through the year,",
        ],
    );
    page += &run("R0", 10.0, 110.0, 668.0, "q = v times a");
    page += &run("R0", 10.0, 120.0, 654.0, "+ r times t");
    page += &run("R0", 10.0, 288.0 - width("(3)", 10.0), 661.0, "(3)");
    page += &prose(
        72.0,
        634.0,
        216.0,
        &[
            "so the pond fills in a single night after",
            "a storm in the hills above the village,",
            "and the mill can run for a whole week.",
        ],
    );
    page += &prose(320.0, 700.0, 220.0, &TIDE);
    let text = read(&page, "text");
    assert!(
        before(&text, "(3)", "so the pond fills"),
        "the number is read at its height:\n{text}"
    );
    assert!(
        before(&text, "q = v times a", "(3)"),
        "after the equation's first line:\n{text}"
    );
    assert!(
        before(&text, "for a whole week", "The left column talks"),
        "the left column first:\n{text}"
    );
}

#[test]
fn test_diagram_labels_inside_a_column_stay_in_pairs_on_their_rows() {
    // A two-column page; inside the left column, away from both its edges,
    // a diagram's node labels: a letter and a small digit beside it, in
    // pairs on each row.
    let mut page = String::new();
    let left_top = [
        "The diagram shows how the water",
        "moves between the four ponds.",
    ];
    for (i, l) in left_top.iter().enumerate() {
        page += &run("R0", 10.0, 72.0, 700.0 - 13.0 * i as f32, l);
    }
    for (i, (a, b)) in [("p", "q"), ("r", "s"), ("t", "u")].iter().enumerate() {
        let y = 650.0 - 24.0 * i as f32;
        page += &run("R4", 10.0, 120.0, y, a);
        page += &run("R0", 7.0, 120.0 + width(a, 10.0) + 0.3, y - 2.0, &(i + 1).to_string());
        page += &run("R4", 10.0, 200.0, y, b);
        page += &run("R0", 7.0, 200.0 + width(b, 10.0) + 0.3, y - 2.0, &(i + 4).to_string());
    }
    page += &run("R0", 10.0, 72.0, 570.0, "Each pond fills the one below it.");
    for (i, l) in [
        "The right column goes on with",
        "the story of the mill and the",
        "miller who kept the ponds clean.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 10.0, 320.0, 700.0 - 13.0 * i as f32, l);
    }
    let text = read(&page, "text");
    let sub = |n: u32| char::from_u32(0x2080 + n).unwrap();
    for (a, n, b, m) in [("p", 1, "q", 4), ("r", 2, "s", 5), ("t", 3, "u", 6)] {
        let pair = [
            format!("{a}{} {b}{}", sub(n), sub(m)),
            format!("{a}{n} {b}{m}"),
        ];
        assert!(
            text.lines().any(|l| pair.contains(&folded(l))),
            "the labels {a} and {b} stay a pair on their own row:\n{text}"
        );
    }
}

#[test]
fn test_a_two_line_margin_note_keeps_its_words_apart() {
    // A note of two short lines set small in the left margin, both right
    // aligned against the column, the lower line reaching further left.
    let mut page = String::new();
    for (i, l) in [
        "The ferry bell is rung twice to call the",
        "boatman over from the far bank when the",
        "water is too high to wade across safely.",
    ]
    .iter()
    .enumerate()
    {
        page += &run("R0", 10.0, 120.0, 700.0 - 13.0 * i as f32, l);
    }
    page += &run("R0", 7.0, 114.0 - width("bell", 7.0), 702.0, "bell");
    page += &run("R0", 7.0, 114.0 - width("ropes", 7.0), 695.0, "ropes");
    let text = read(&page, "text");
    let got = words(&text);
    assert!(
        !got.iter().any(|w| w == "bellropes" || w == "ropesbell"),
        "the note's lines run together:\n{text}"
    );
    assert!(got.iter().any(|w| w == "bell") && got.iter().any(|w| w == "ropes"), "{text}");
    assert!(before(&text, "bell", "ropes"), "the upper line first:\n{text}");
    assert!(
        reads(&text, "The ferry bell is rung twice to call the"),
        "the body line reads on:\n{text}"
    );
}
