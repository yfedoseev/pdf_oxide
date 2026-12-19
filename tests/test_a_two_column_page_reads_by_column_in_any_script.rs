//! Pages of columns, sidebars and sections read in the order their layout
//! gives, whatever script they are set in.
//!
//! Each layout is set in nine scripts with their own word lengths, spacing,
//! digits, direction and advance widths (`common::scripts`), and every
//! surface must read it the same way: a column whole and in order, a part of
//! the page that stands apart from the columns (a title, a grid of captions,
//! a section under a rule) where it stands. Which column comes first on a
//! right-to-left page is asked only where the layout says so.

mod common;

use common::scripts::{
    captions_over_columns, columns_read_whole, columns_with_equations, groups_read_in_order,
    newspaper_captions, sections_divided_by_a_rule, sidebar_and_body,
    title_over_body_beside_a_sidebar, two_column_prose, vertical_japanese, Script, ALL_SCRIPTS,
};
use pdf_oxide::PdfDocument;

/// Every surface of page 0 of `pdf`.
fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    vec![
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// Run `check` over every script and surface, collecting the failures.
fn each_script(
    build: impl Fn(Script) -> (Vec<u8>, Vec<Vec<String>>),
    check: impl Fn(&str, &[Vec<String>]) -> Result<(), String>,
) -> Vec<String> {
    let mut failures = Vec::new();
    for script in ALL_SCRIPTS {
        let (pdf, groups) = build(script);
        for (surface, out) in surfaces(pdf) {
            if let Err(e) = check(&out, &groups) {
                failures.push(format!("{script:?} {surface}: {e}"));
            }
        }
    }
    failures
}

#[test]
fn test_two_columns_of_running_text_read_whole_in_every_script() {
    let f = each_script(
        |s| {
            let (p, c) = two_column_prose(s);
            (p, c.to_vec())
        },
        columns_read_whole,
    );
    assert!(f.is_empty(), "{}", f.join("\n"));
}

#[test]
fn test_a_sidebar_and_its_body_read_whole_in_every_script() {
    let f = each_script(
        |s| {
            let (p, c) = sidebar_and_body(s);
            (p, c.to_vec())
        },
        columns_read_whole,
    );
    assert!(f.is_empty(), "{}", f.join("\n"));
}

/// A title over the body reads first, though the sidebar beside the body
/// is read before the body: the title stands over the body alone.
#[test]
fn test_a_title_over_the_body_reads_before_the_sidebar_in_every_script() {
    let f = each_script(title_over_body_beside_a_sidebar, groups_read_in_order);
    assert!(f.is_empty(), "{}", f.join("\n"));
}

/// Captions under a grid of figures read across the grid's rows, as they
/// are numbered, before the columns under the grid read one after the
/// other.
#[test]
fn test_captions_over_columns_read_by_rows_then_columns_in_every_script() {
    let f = each_script(captions_over_columns, groups_read_in_order);
    assert!(f.is_empty(), "{}", f.join("\n"));
}

/// A rule drawn across the page between two sections ends the columns
/// above it: the upper section is read whole before the heading and the
/// columns under the rule, though the heading stands in the gap beside the
/// upper section's shorter column.
#[test]
fn test_sections_divided_by_a_rule_read_one_after_the_other_in_every_script() {
    let f = each_script(sections_divided_by_a_rule, groups_read_in_order);
    assert!(f.is_empty(), "{}", f.join("\n"));
}

#[test]
fn test_columns_with_displayed_equations_read_whole_in_every_script() {
    let f = each_script(
        |s| {
            let (p, c) = columns_with_equations(s);
            (p, c.to_vec())
        },
        columns_read_whole,
    );
    assert!(f.is_empty(), "{}", f.join("\n"));
}

#[test]
fn test_newspaper_captions_read_by_column_in_every_script() {
    let f = each_script(newspaper_captions, columns_read_whole);
    assert!(f.is_empty(), "{}", f.join("\n"));
}

/// Columns of vertical writing read right to left on every surface, the
/// first column the rightmost.
#[test]
fn test_vertical_columns_read_right_to_left() {
    let (pdf, columns) = vertical_japanese();
    let mut failures = Vec::new();
    for (surface, out) in surfaces(pdf) {
        // A vertical column comes out a glyph or a few to a line.
        let out: String = out.split_whitespace().collect();
        let at: Vec<Option<usize>> = columns
            .iter()
            .map(|c| out.find(c[0].split_whitespace().collect::<String>().as_str()))
            .collect();
        if at.iter().any(Option::is_none) || !at.windows(2).all(|w| w[0] < w[1]) {
            failures.push(format!("{surface}: {at:?} in {out:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
