//! A bold title set on two lines at a column's left edge, the second ending
//! in a bold-italic word and a raised mark, is one heading, and the body
//! paragraph above it is not. All text is invented.

mod common;

use common::run_page;

fn heading_with(md: &str, words: &[&str]) -> bool {
    md.lines()
        .any(|l| l.starts_with('#') && words.iter().all(|w| l.contains(w)))
}

const TWO_LINE_TITLE: &str = "\
R0\t10\t100\t300\t260\tthe weather turned cold in the night and
R0\t10\t100\t300\t247\tfrost settled on the low fields by morning.
B0\t18\t100\t300\t216\tPlanting early in a
B0\t18\t100\t300\t194.4\tcold spring:
B3\t18\t100\t409\t194.4\tNotes
R0\t10.5\t100\t460\t201.4\t1
B0\t10\t100\t60\t87\tCan seeds be sown in frost?
";

#[test]
fn test_a_two_line_bold_title_is_one_heading() {
    let md = run_page::read(TWO_LINE_TITLE, "md");
    assert!(heading_with(&md, &["Planting early", "cold spring"]), "{md}");
    assert!(!md.contains("**Planting"), "the title is not bold body text: {md}");
}

#[test]
fn test_the_paragraph_above_a_two_line_title_is_no_heading() {
    let md = run_page::read(TWO_LINE_TITLE, "md");
    assert!(md.lines().any(|l| l.starts_with("the weather turned")), "{md}");
}
