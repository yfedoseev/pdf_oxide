//! A hyphen at a line end joins its word only to the next line of the same
//! text: in a table, two cells breaking words on one baseline join no word
//! across cells, framed or ruled across only; a row label set between two
//! lines of a cell is no part of the cell's broken word. In a column of
//! prose beside a figure whose labels stand level with the lines, a word
//! broken at a line end is rejoined.

mod common;

use common::run_page::read;

fn run(face: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("{face}\t{size}\t100\t{x}\t{y}\t{text}\n")
}

/// Four columns of wrapped cells; the second and third cells break a word
/// with a hyphen on one baseline. `framed`: rules around every column,
/// otherwise rules across only.
fn wrapped_cells(framed: bool) -> String {
    let xs = [72.0, 192.0, 312.0, 432.0];
    let mut rows = String::new();
    if framed {
        for x in [68, 188, 308, 428, 548] {
            rows += &format!("re\t{x}\t600\t0\t120\n");
        }
    }
    for y in [720, 704, 600] {
        rows += &format!("re\t68\t{y}\t480\t0\n");
    }
    for (x, h) in xs.iter().zip(["Boat", "Hull", "Sails", "Notes"]) {
        rows += &run("B0", 9.0, *x, 708.0, h);
    }
    let cells: [&[&str]; 4] = [
        &["Small dinghy for", "two people"],
        &["Painted wooden", "planks with a", "water-", "proof coat"],
        &["One main sail", "with a short", "cotton-", "rope sheet"],
        &["Kept in the", "shed over the", "winter"],
    ];
    for (x, lines) in xs.iter().zip(cells) {
        for (k, l) in lines.iter().enumerate() {
            rows += &run("R0", 9.0, *x, 692.0 - 11.0 * k as f32, l);
        }
    }
    rows
}

#[test]
fn test_a_hyphen_at_a_cells_line_end_joins_no_other_cells_line() {
    for framed in [true, false] {
        let text = read(&wrapped_cells(framed), "text");
        let flat: String = text.split_whitespace().collect();
        for crossed in ["waterrope", "cottonproof", "water-rope", "cotton-proof"] {
            assert!(!flat.contains(crossed), "framed {framed}: {crossed}: {text}");
        }
        for own in ["water", "cotton"] {
            assert!(text.contains(own), "framed {framed}: {own} lost: {text}");
        }
    }
}

#[test]
fn test_a_row_label_between_a_cells_lines_joins_no_broken_word() {
    let mut rows = String::new();
    for (x, h) in [
        (72.0, "Path"),
        (200.0, "Length"),
        (330.0, "What you will see"),
    ] {
        rows += &run("B0", 9.0, x, 720.0, h);
    }
    rows += &run("R0", 9.0, 72.0, 690.0, "Hill walk");
    rows += &run("R0", 9.0, 200.0, 690.0, "5 km");
    for (k, l) in [
        "views over the bay and the",
        "old fort on the head-",
        "land above the harbour",
    ]
    .iter()
    .enumerate()
    {
        rows += &run("R0", 9.0, 330.0, 702.0 - 11.0 * k as f32, l);
    }
    rows += &run("R0", 9.0, 72.0, 658.0, "Shore walk");
    rows += &run("R0", 9.0, 200.0, 658.0, "3 km");
    rows += &run("R0", 9.0, 330.0, 664.0, "rock pools, birds and the");
    rows += &run("R0", 9.0, 330.0, 653.0, "boat sheds");
    let text = read(&rows, "text");
    let flat: String = text.split_whitespace().collect();
    assert!(!flat.contains("headShore") && !flat.contains("head-Shore"), "{text}");
    assert!(flat.contains("headland"), "{text}");
}

#[test]
fn test_a_word_broken_beside_a_figure_rejoins() {
    let prose = [
        "The rain gauge on the roof of the school",
        "is read each morning by the children, who",
        "write the figure in a book kept by the",
        "window. Over the year the book shows how",
        "the rain-",
        "fall changes from the dry summer to the",
        "wet weeks of the late autumn and winter.",
    ];
    let mut rows = String::new();
    for (i, l) in prose.iter().enumerate() {
        rows += &run("R0", 10.0, 72.0, 700.0 - 12.0 * i as f32, l);
    }
    rows += "re\t330\t610\t200\t100\n";
    for (i, lab) in ["100 mm", "75 mm", "50 mm", "25 mm", "0 mm"]
        .iter()
        .enumerate()
    {
        rows += &run("R0", 7.0, 300.0, 700.0 - 12.0 * i as f32, lab);
    }
    rows += &run("R0", 8.0, 400.0, 600.0, "Figure 1. Rain by month");
    let text = read(&rows, "text");
    assert!(text.contains("rainfall") && !text.contains("rain-"), "{text}");
}
