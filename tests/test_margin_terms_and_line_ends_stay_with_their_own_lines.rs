//! What stands at a line's edge is read with its own line: a term set in
//! two short bold lines in the margin, straddling a body line, reads top to
//! bottom and is not glued into one word; a wrap hyphen is closed by the
//! first word of its own column's next line, not by a code run further
//! along it, with a margin term beside the hyphenated line. All text is
//! invented.

mod common;

use common::run_page::{folded, read, reads, words};

const MARGIN_TERM: &str = "\
R1\t10\t100\t160\t421\tthe dam holds back
R1\t10\t100\t160\t409\ta deep lake that feeds the town
B1\t7.2\t100\t126\t413\tlower
B1\t7.2\t100\t118\t406.5\treservoir
";

#[test]
#[ignore = "open: the two lines of a margin term are each read with the body line beside them"]
fn test_a_two_line_margin_term_reads_top_to_bottom() {
    let out = read(MARGIN_TERM, "text");
    assert!(reads(&out, "lower reservoir"), "{out}");
    assert!(
        !words(&out)
            .iter()
            .any(|w| w == "reservoirlower" || w == "lowerreservoir"),
        "{out}"
    );
}

const WRAP_HYPHEN: &str = "\
B1\t7.2\t100\t109\t216.1\tharbour lights
R1\t10\t100\t160\t216\tOn the quay the lamps burn every-
R1\t10\t100\t160\t204\twhere the
R2\t10\t100\t205\t204\tlamp_on(dock);
R1\t10\t100\t295\t204\tis called at dusk.
R1\t10\t100\t160\t192\tEach one glows until the morning.
";

#[test]
fn test_a_wrap_hyphen_is_closed_by_its_next_lines_first_word_in_text() {
    let out = read(WRAP_HYPHEN, "text");
    assert!(reads(&out, "lamps burn everywhere the"), "{out}");
}

#[test]
fn test_a_wrap_hyphen_is_closed_by_its_next_lines_first_word_in_markdown() {
    let out = read(WRAP_HYPHEN, "md");
    assert!(reads(&out, "lamps burn everywhere the"), "{out}");
    assert!(!folded(&out).contains("everylamp"), "{out}");
}
