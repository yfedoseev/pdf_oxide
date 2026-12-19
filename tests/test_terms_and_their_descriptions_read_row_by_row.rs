//! A list of terms, each followed on its line by a dash and its description,
//! the description starting the same gap after its term on every line (so on
//! no common edge): each term reads with its own description, row by row, on
//! every surface, with a heading above and a second list below and without
//! them. All text is invented.

mod common;

use common::run_page::{before, read, reads};

/// A heading, six terms with descriptions, a second heading and list.
const WITH_HEADINGS: &str = "\
B0\t16\t100\t72\t705\tWords of the Harbour
F1\t11\t100\t90\t665\tAnchor
F1\t11\t100\t128.85\t665\t\\227 the iron hook that holds a boat
F1\t11\t100\t90\t643\tBollard
F1\t11\t100\t128.23\t643\t\\227 a short post on the quay
F1\t11\t100\t90\t621\tCapstan
F1\t11\t100\t134.96\t621\t\\227 a drum that winds the rope
F1\t11\t100\t90\t599\tDinghy
F1\t11\t100\t128.23\t599\t\\227 a small open boat
F1\t11\t100\t90\t577\tFender
F1\t11\t100\t128.85\t577\t\\227 a pad hung over the side
F1\t11\t100\t90\t555\tMooring
F1\t11\t100\t133.73\t555\t\\227 a place to tie up a boat
B0\t14\t100\t72\t513\tMore Words
F1\t11\t100\t100\t483\tQuay and wharf
F1\t11\t100\t100\t463\tSlipway and dock
F1\t11\t100\t100\t443\tBuoy and beacon
";

/// Four terms with descriptions and nothing else.
const TERMS_ONLY: &str = "\
F1\t11\t100\t90\t665\tAnchor
F1\t11\t100\t128.85\t665\t\\227 the iron hook that holds a boat
F1\t11\t100\t90\t643\tBollard
F1\t11\t100\t128.23\t643\t\\227 a short post on the quay
F1\t11\t100\t90\t621\tCapstan
F1\t11\t100\t134.96\t621\t\\227 a drum that winds the rope
F1\t11\t100\t90\t599\tDinghy
F1\t11\t100\t128.23\t599\t\\227 a small open boat
";

const ROWS: [(&str, &str); 4] = [
    ("Anchor", "the iron hook that holds a boat"),
    ("Bollard", "a short post on the quay"),
    ("Capstan", "a drum that winds the rope"),
    ("Dinghy", "a small open boat"),
];

fn assert_row_by_row(page: &str) {
    for surface in ["text", "md", "html"] {
        let out = read(page, surface);
        for (i, (term, description)) in ROWS.iter().enumerate() {
            assert!(
                reads(&out, &format!("{term} {description}")),
                "{surface}: {term} reads with its description: {out}"
            );
            if let Some((next, _)) = ROWS.get(i + 1) {
                assert!(before(&out, description, next), "{surface}: row by row: {out}");
            }
        }
    }
}

#[test]
fn test_terms_with_descriptions_one_gap_on_read_row_by_row() {
    assert_row_by_row(WITH_HEADINGS);
}

#[test]
fn test_terms_with_descriptions_alone_on_a_page_read_row_by_row() {
    assert_row_by_row(TERMS_ONLY);
}
