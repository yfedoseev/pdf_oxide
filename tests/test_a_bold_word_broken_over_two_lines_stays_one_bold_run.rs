//! A bold word broken by a hyphen at a line's end and carried on at the
//! next line's start: joined, it is one bold run. The carried-on half stands
//! far left of the half before it, which is no cell's gap. All text is
//! invented.

mod common;

use common::run_page;

const PAGE: &str = "\
F1\t10\t100\t72\t700\tThe most important difference is that one method is a
F2\t10\t100\t330\t700\tdiscrimina-
F2\t10\t100\t72\t688\ttive
F1\t10\t100\t92\t688\tclassifier while the other one is a plain model of the data.
F1\t10\t100\t72\t676\tA second line of ordinary words follows here to close it.
";

#[test]
fn test_a_bold_word_broken_over_two_lines_stays_one_bold_run_in_markdown() {
    let out = run_page::read(PAGE, "md");
    assert!(
        out.contains("**discriminative**"),
        "the bold word was split at its line break: {out}"
    );
}
