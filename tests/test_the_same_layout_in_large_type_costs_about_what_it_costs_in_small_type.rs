//! The same layout read in large type costs about what it costs in small
//! type.
//!
//! Row snapping measures each run against the runs of the rows near it, and
//! "near" grows with the type: the window a run searches is its own height
//! plus the tallest run's, so on a page of 36 pt type the same grid of runs
//! put many rows inside each window and the member scans grew with them. The
//! same geometry cost six times as much at 36 pt as at 9 pt.
//!
//! 4,000 one-word runs at the same positions, 40 per row on a 9 pt pitch, at
//! 9 pt and at 36 pt: the larger type may cost a little more, not a multiple.
//! The work is counted, not timed: the row members runs are measured against.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const PER_ROW: usize = 40;
const RUNS: usize = 4_000;

/// `RUNS` one-word runs, `PER_ROW` to a row on a 9 pt pitch, in `size` pt
/// type squeezed horizontally so each word keeps its 12 pt cell.
fn grid(size: f64) -> Vec<u8> {
    let rows = RUNS.div_ceil(PER_ROW);
    let height = 40.0 + 9.0 * rows as f64 + size;
    // `x` is 0.5 em; a three-letter word is 1.5 em; squeeze it to 10 pt.
    let squeeze = 100.0 * 10.0 / (1.5 * size);
    let mut content = format!("BT /F1 {size} Tf {squeeze:.3} Tz\n");
    for i in 0..RUNS {
        let (row, col) = (i / PER_ROW, i % PER_ROW);
        content.push_str(&format!(
            "1 0 0 1 {} {} Tm (xxx) Tj\n",
            20.0 + 12.0 * col as f64,
            height - 20.0 - size - 9.0 * row as f64
        ));
    }
    content.push_str("ET\n");
    common::sized_page(&content, (40.0 + 12.0 * PER_ROW as f64, height), "", "", &[])
}

fn cost(size: f64) -> usize {
    let doc = PdfDocument::from_bytes(grid(size)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let spent = pdf_oxide::work::count(pdf_oxide::work::Work::SnapMembers);
    assert_eq!(text.matches("xxx").count(), RUNS, "every run is read at {size} pt");
    spent
}

#[test]
fn test_a_grid_of_runs_in_36_pt_type_costs_about_the_work_it_costs_in_9_pt() {
    let (small, large) = (cost(9.0), cost(36.0));
    assert!(
        large <= 2 * small.max(1),
        "9 pt measured {small} row members, 36 pt measured {large}"
    );
}

/// The ticket's table: on the same geometry, 1, 2 and 4 pt cost four to six
/// times 9 pt, and 12 and 18 pt about four times. Each may cost at most twice.
#[test]
fn test_every_type_size_costs_about_the_work_it_costs_in_9_pt() {
    let base = cost(9.0).max(1);
    for size in [1.0, 2.0, 4.0, 12.0, 18.0] {
        let spent = cost(size);
        assert!(
            spent <= 2 * base,
            "9 pt measured {base} row members, {size} pt measured {spent}"
        );
    }
}
