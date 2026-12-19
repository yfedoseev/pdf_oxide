//! A small block inside a column's width is read with the column only where
//! it stands on one of the column's rows or in a short gap between two of its
//! lines. Elsewhere it keeps its own place:
//!
//! * a page number under the column's last line, with no line of the column
//!   under it, is read after the columns, not inside the left one;
//! * labels set in a figure's hole in a column, a gap of many line pitches,
//!   are read as a block of their own, not between the column's lines.

mod common;

use common::one_page;

fn put(content: &mut String, x: f32, y: f32, size: f32, text: &str) {
    content.push_str(&format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n"));
}

fn two_columns(content: &mut String, top: f32, lines: usize) {
    for k in 0..lines {
        let y = top - 12.0 * k as f32;
        put(content, 48.96, y, 10.0, &format!("left line {k} of the column with words"));
        put(content, 312.0, y, 10.0, &format!("right line {k} of the column with words"));
    }
}

fn text_of(content: &str) -> String {
    pdf_oxide::PdfDocument::from_bytes(one_page(content))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

#[test]
fn test_a_page_number_under_a_column_is_not_read_inside_it() {
    let mut content = String::new();
    two_columns(&mut content, 720.0, 30);
    // Under the left column's last line, a line pitch and a half down.
    put(&mut content, 150.0, 720.0 - 12.0 * 29.0 - 18.0, 10.0, "17");
    let text = text_of(&content);
    let pos = |s: &str| {
        text.find(s)
            .unwrap_or_else(|| panic!("{s:?} lost: {text:?}"))
    };
    let folio = text
        .lines()
        .position(|l| l.trim() == "17")
        .unwrap_or_else(|| panic!("the page number is a line of its own: {text:?}"));
    let last_left = text
        .lines()
        .position(|l| l.contains("left line 29"))
        .expect("last left line");
    assert!(folio > last_left, "the number is not read before the column's end: {text:?}");
    assert!(pos("left line 29") < pos("right line 0"), "{text:?}");
}

#[test]
fn test_labels_in_a_figure_hole_in_a_column_keep_their_block() {
    let mut content = String::new();
    // A column with a hole twelve line pitches tall, and two labels in it.
    for k in 0..10 {
        let y = 720.0 - 12.0 * k as f32;
        put(&mut content, 48.96, y, 10.0, &format!("left line {k} of the column with words"));
    }
    put(&mut content, 90.0, 720.0 - 12.0 * 14.0, 8.0, "Axis label one");
    put(&mut content, 160.0, 720.0 - 12.0 * 17.0, 8.0, "Axis label two");
    for k in 10..20 {
        let y = 720.0 - 12.0 * (k + 12) as f32;
        put(&mut content, 48.96, y, 10.0, &format!("left line {k} of the column with words"));
    }
    for k in 0..34 {
        let y = 720.0 - 12.0 * k as f32;
        put(
            &mut content,
            312.0,
            y,
            10.0,
            &format!("right line {k} of the column with words"),
        );
    }
    let text = text_of(&content);
    let pos = |s: &str| {
        text.find(s)
            .unwrap_or_else(|| panic!("{s:?} lost: {text:?}"))
    };
    // The labels are not read between the column's lines on either side of
    // the hole as part of a line.
    for line in text.lines() {
        if line.contains("Axis label") {
            assert!(!line.contains("left line"), "a label joined a column line: {line:?}");
        }
    }
    assert!(pos("left line 9") < pos("left line 10"), "{text:?}");
}

#[test]
fn test_a_margin_note_past_the_column_is_not_read_into_its_line() {
    let mut content = String::new();
    two_columns(&mut content, 720.0, 30);
    // Past the right column's right edge, in the margin, on the baseline of
    // its line 5.
    put(&mut content, 545.0, 720.0 - 12.0 * 5.0, 10.0, "Note");
    let text = text_of(&content);
    assert!(text.contains("Note"), "{text:?}");
    for line in text.lines() {
        if line.contains("Note") {
            assert!(!line.contains("line 5 "), "the note joined a column line: {line:?}");
        }
    }
}

#[test]
fn test_a_one_line_heading_takes_no_block_beside_it() {
    let mut content = String::new();
    // Over the left column of a two-column page.
    put(&mut content, 48.96, 740.0, 10.0, "Section heading");
    // A short block of its own lines beside the heading, its first on the
    // heading's baseline.
    for k in 0..3 {
        put(&mut content, 160.0, 740.0 - 12.0 * k as f32, 10.0, &format!("address {k}"));
    }
    two_columns(&mut content, 690.0, 30);
    let text = text_of(&content);
    let pos = |s: &str| {
        text.find(s)
            .unwrap_or_else(|| panic!("{s:?} lost: {text:?}"))
    };
    // The block's lines stay together, in order.
    assert!(pos("address 0") < pos("address 1"), "{text:?}");
    assert!(pos("address 1") < pos("address 2"), "{text:?}");
    let a0 = text
        .lines()
        .position(|l| l.contains("address 0"))
        .expect("address 0");
    let a1 = text
        .lines()
        .position(|l| l.contains("address 1"))
        .expect("address 1");
    assert_eq!(a1, a0 + 1, "the block's lines are read one after another: {text:?}");
}

#[test]
fn test_an_equation_number_in_the_middle_of_three_columns_ends_its_own_line() {
    let mut content = String::new();
    for k in 0..30 {
        let y = 720.0 - 12.0 * k as f32;
        put(&mut content, 40.0, y, 9.0, &format!("west {k} words in a column"));
        if k == 10 {
            put(&mut content, 220.0, y, 9.0, "x = y + z");
            // Flush with the column's right edge, where its lines end.
            put(&mut content, 311.0, y, 9.0, "(3)");
        } else {
            put(&mut content, 220.0, y, 9.0, &format!("mid {k} words in a column"));
        }
        put(&mut content, 400.0, y, 9.0, &format!("east {k} words in a column"));
    }
    let text = text_of(&content);
    let line = text
        .lines()
        .find(|l| l.contains("(3)"))
        .unwrap_or_else(|| panic!("the number is lost: {text:?}"));
    assert!(line.contains("x = y + z"), "the number ends its equation's line: {line:?}");
    assert!(!line.contains("west") && !line.contains("east"), "{line:?}");
    let pos = |s: &str| {
        text.find(s)
            .unwrap_or_else(|| panic!("{s:?} lost: {text:?}"))
    };
    assert!(pos("mid 9 ") < pos("(3)") && pos("(3)") < pos("mid 11 "), "{text:?}");
}

#[test]
fn test_a_display_row_cut_off_by_its_operator_stack_is_read_as_one_line() {
    let mut content = String::new();
    // A left column of full lines.
    for k in 0..40 {
        let y = 727.56 - 11.955 * k as f32;
        put(
            &mut content,
            48.96,
            y,
            9.96,
            "words of the left column that run on to the edge of it",
        );
    }
    // The right column: prose, a displayed row with a sum's stack standing
    // over and under it between its halves, its number at the column's right
    // edge, then prose again. Positions and sizes are a two-column page's.
    let right: &[(f32, f32, f32, &str)] = &[
        (311.98, 727.56, 9.96, "B. A heading of the right column"),
        (311.98, 712.17, 9.96, "Let a vector and a signal stand for the parts of"),
        (311.98, 700.21, 9.96, "the thing at the step of the user at the place,"),
        (311.98, 688.26, 9.96, "in turn. The signal after the step can be written"),
        (311.98, 676.30, 9.96, "out as"),
        (432.89, 661.28, 6.97, "K"),
        (429.28, 658.29, 9.96, "X"),
        (399.07, 648.83, 9.96, "x"),
        (405.12, 647.33, 6.97, "k,c"),
        (418.72, 648.83, 9.96, "="),
        (445.38, 648.83, 9.96, "pc"),
        (451.75, 646.36, 6.97, "k"),
        (456.65, 648.83, 9.96, "x"),
        (462.34, 647.33, 6.97, "k,c"),
        (473.17, 648.83, 9.96, "."),
        (551.42, 648.83, 9.96, "(1)"),
        (429.23, 636.84, 6.97, "k"),
        (433.64, 636.84, 6.97, "=1"),
        (311.98, 621.82, 9.96, "The vector from the base to the user at the place"),
    ];
    for &(x, y, size, text) in right {
        put(&mut content, x, y, size, text);
    }
    for k in 9..40 {
        let y = 727.56 - 11.955 * k as f32;
        put(
            &mut content,
            311.98,
            y,
            9.96,
            &format!("right line {k} of the column runs on with its words to the edge"),
        );
    }
    let text = text_of(&content);
    let line = text
        .lines()
        .find(|l| l.contains("(1)"))
        .unwrap_or_else(|| panic!("the number is lost: {text:?}"));
    assert!(line.contains('=') && line.contains("pc"), "one line: {line:?} in {text:?}");
}

#[test]
fn test_numbers_beside_a_stack_of_displayed_rows_end_their_rows() {
    let mut content = String::new();
    // The left column: full lines, a stack of five displayed rows set in from
    // the margin, each numbered at the column's right edge, then full lines.
    for k in 0..10 {
        let y = 720.0 - 11.955 * k as f32;
        put(
            &mut content,
            48.96,
            y,
            9.96,
            "words of the left column that run on to the right edge of it",
        );
    }
    let rows: &[(f32, &str, &str)] = &[
        (580.0, "f ( a , b ) + g ( c ) = 0 ,", "(7a)"),
        (558.0, "h ( a , b , c ) <= 0 ,", "(7b)"),
        (536.0, "k ( a ) - m ( b ) = 0 ,", "(7c)"),
        (514.0, "n ( a , c ) + p = 0 ,", "(7d)"),
        (492.0, "q ( b ) <= 0 .", "(7e)"),
    ];
    for &(y, row, number) in rows {
        put(&mut content, 70.44, y, 9.96, row);
        put(&mut content, 278.4, y, 9.96, number);
    }
    for k in 0..20 {
        let y = 452.0 - 11.955 * k as f32;
        put(
            &mut content,
            48.96,
            y,
            9.96,
            "after the rows the left column runs on to the right edge of it",
        );
    }
    for k in 0..40 {
        let y = 720.0 - 11.955 * k as f32;
        put(
            &mut content,
            312.0,
            y,
            9.96,
            &format!("right line {k} of the column runs on with its words to the edge"),
        );
    }
    let text = text_of(&content);
    for &(_, row, number) in rows {
        let line = text
            .lines()
            .find(|l| l.contains(number))
            .unwrap_or_else(|| panic!("{number} lost: {text:?}"));
        assert!(line.contains(row), "{number} ends its row: {line:?} in {text:?}");
    }
}

#[test]
fn test_an_equation_in_the_right_column_under_a_full_width_abstract_stays_in_its_column() {
    let mut content = String::new();
    // A full-width abstract over two columns.
    for k in 0..4 {
        put(
            &mut content,
            48.96,
            740.0 - 12.0 * k as f32,
            10.0,
            "an abstract set across the page from margin to margin, line after line, over both columns",
        );
    }
    for k in 0..30 {
        let y = 680.0 - 12.0 * k as f32;
        put(
            &mut content,
            48.96,
            y,
            10.0,
            &format!("left line {k} of the column runs on to its edge"),
        );
        // The right column leaves a row each side of a centred displayed row.
        if !(9..=11).contains(&k) {
            put(
                &mut content,
                312.0,
                y,
                10.0,
                &format!("right line {k} of the column runs on with its words"),
            );
        }
    }
    put(&mut content, 410.0, 680.0 - 12.0 * 10.0, 10.0, "y = x + z");
    let text = text_of(&content);
    let line = text
        .lines()
        .find(|l| l.contains("y = x + z"))
        .unwrap_or_else(|| panic!("the equation is lost: {text:?}"));
    assert!(!line.contains("left line"), "read into the left column: {line:?}");
}
