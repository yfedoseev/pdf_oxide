//! Prose whose words happen to line up in columns is not a table, in any
//! script: its cells open in lowercase and end on commas as a sentence's
//! clauses do, whether the script writes `,` or `、` and whatever its
//! letters.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::PdfDocument;

/// Twelve rows of four cells each, every cell a run at one of four left
/// edges: the clauses of running text set as a grid.
fn grid(cells: &[&str]) -> Vec<u8> {
    let runs: Vec<Placed> = (0..48)
        .map(|k| Placed {
            x: 72.0 + 120.0 * (k % 4) as f32,
            y: 700.0 - 16.0 * (k / 4) as f32,
            size: 10.0,
            text: cells[k % cells.len()].to_string(),
        })
        .collect();
    type0_page(&runs, false)
}

#[test]
fn test_prose_aligned_in_columns_is_not_a_table_in_any_script() {
    let mut failures = Vec::new();
    for cells in [
        &[
            "the river and",
            "the field in",
            "the morning light,",
            "a quiet path",
        ][..],
        &[
            "река и сад",
            "поле в утреннем",
            "свете на камне,",
            "тихая тропа",
        ][..],
        &["ο κήπος και", "το ποτάμι στο", "πρωινό φως,", "ένα ήσυχο"][..],
        &[
            "园中河水清晨",
            "光线石路安静、",
            "小窗桌上纸张，",
            "绿田风后沿着",
        ][..],
    ] {
        let doc = PdfDocument::from_bytes(grid(cells)).unwrap();
        let md = doc.to_markdown(0, &Default::default()).unwrap();
        if md.contains("|---") {
            failures.push(format!("{:?} read as a table", cells[0]));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
