//! A word broken by a hyphen at a line end is completed by the next line of
//! its own column. Nothing else standing nearby (a line of another column a
//! few points lower, a label to the right of the line, a margin term between
//! the lines, a code word in the next row of another column) is read inside
//! the word or glued to its first part.

#[allow(dead_code)]
#[path = "common/run_page.rs"]
mod run_page;

use run_page::{read, reads};

/// Two columns whose baselines are offset by three points: a right-column
/// line ends in `harb-` a little above the left column's next line, and the
/// right column's next line starts with `our`.
const OFFSET_COLUMNS: &str = "\
R1\t10\t100\t72\t700\tthe morning ferry left on time
R1\t10\t100\t72\t686\trowing clubs met by the boathouse
R1\t10\t100\t72\t672\tand the coach called out the pace
R1\t10\t100\t320\t703\tcold wind came over the water and the
R1\t10\t100\t320\t689\tlittle boats stayed inside the harb-
R1\t10\t100\t320\t675\tour until the weather turned in the
R1\t10\t100\t320\t661\tafternoon and the sky was clear again
";

#[test]
fn test_a_hyphenated_line_end_is_completed_by_its_own_column() {
    for surface in ["text", "md"] {
        let out = read(OFFSET_COLUMNS, surface);
        assert!(!reads(&out, "harbrowing"), "{surface}: no join across columns:\n{out}");
        assert!(reads(&out, "inside the harbour until"), "{surface}: the word joins:\n{out}");
        assert!(reads(&out, "rowing clubs met"), "{surface}: the left line reads whole:\n{out}");
    }
}

/// A body line ends `gar-`, the next starts `den`; a small bold figure
/// label sits right of the first line at its height.
const HYPHEN_BESIDE_A_LABEL: &str = "\
R1\t10\t100\t72\t600\tthe path ran down to the gar-
R1\t10\t100\t72\t588\tden wall where the roses grew
R1\t10\t100\t72\t576\tall summer long beside the gate
B0\t8\t100\t420\t600\tFigure Two
";

#[test]
fn test_a_hyphenated_line_end_joins_its_next_line_past_a_label_beside_it() {
    let out = read(HYPHEN_BESIDE_A_LABEL, "text");
    assert!(out.contains("garden"), "the word joins across the line end:\n{out}");
    assert!(!out.contains("gar-\n"), "the hyphen is not left at a line end:\n{out}");
    assert!(
        out.lines().any(|l| l.trim() == "Figure Two"),
        "the label keeps a line of its own:\n{out}"
    );
}

/// A margin term of two short lines in a smaller bold, right-aligned against
/// the body: its upper line half way between two body lines, its lower line
/// a little under the second; the first body line ends in `use-`.
const MARGIN_TERM_BETWEEN_TWO_LINES: &str = "\
R1\t10\t100\t160\t580\tthe keeper kept the lamp ready for use-
R1\t10\t100\t160\t568\tful work through every stormy night
R1\t10\t100\t160\t556\tand slept a little in the afternoon
B1\t7\t100\t128\t574\tlamp
B1\t7\t100\t129\t566\troom
";

#[test]
fn test_a_margin_term_is_read_apart_from_a_hyphenated_word() {
    let out = read(MARGIN_TERM_BETWEEN_TWO_LINES, "text");
    assert!(
        reads(&out, "ready for useful work") || reads(&out, "ready for use ful work"),
        "the word reads whole across the wrap:\n{out}"
    );
    assert!(reads(&out, "lamp room"), "the term's lines read together:\n{out}");
}

/// A two-column table: the right cell's line ends `gar-` and its next line
/// is further down in the same cell; the left column's next row starts with
/// a code word a few points under the hyphenated line, far to the left.
const TABLE_WITH_A_CODE_ROW: &str = "\
R1\t10\t100\t72\t520\tSetting
R1\t10\t100\t320\t520\tDescription
R2\t9\t100\t72\t500\tlevel()
R1\t10\t100\t320\t507\tthe water level of the gar-
R2\t9\t100\t72\t493\tpump_flow()
R1\t10\t100\t320\t480\tden pond measured each day
";

#[test]
#[ignore = "open: the first part of a split word is glued to a code word in the neighbouring column"]
fn test_a_line_end_hyphen_is_not_joined_to_another_columns_code_word() {
    let out = read(TABLE_WITH_A_CODE_ROW, "text");
    assert!(!out.contains("garpump_flow()"), "no join across columns:\n{out}");
}

#[test]
fn test_the_code_word_of_the_other_column_is_read() {
    let out = read(TABLE_WITH_A_CODE_ROW, "text");
    assert!(out.contains("pump_flow()"), "the code word is read:\n{out}");
}
