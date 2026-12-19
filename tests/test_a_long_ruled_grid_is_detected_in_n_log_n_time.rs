//! A long ruled table is detected in time close to proportional to its cells.
//!
//! Ruled-table detection (§8.5 paths read as cell borders) tested every cell
//! side, and every merge across unruled rows, against every rule on the page,
//! so a table of R rows and C columns cost O(R² × C).
//!
//! The work is counted, not timed: the rules the per-cell and per-rule tests
//! examine, and, for cells spanning rows, the text, inner rules and
//! neighbouring cells their tests read. Eight times the rows is about eight times the work for a sorted
//! index of the rules (a little more for its searches) and sixty-four times
//! for the scans.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const COLUMNS: usize = 5;

/// `rows` × 5 cells, each stroked as its own box with one word inside. With
/// `spanning`, the first column's cells are two rows tall (one box over each
/// pair of rows, its word in the upper row): the rules of the cells beside
/// them make each a cell that spans rows, which the detection tests for text
/// inside, for rules framed inside and for the row lines its neighbours draw.
fn grid(rows: usize, spanning: bool) -> Vec<u8> {
    let height = 40.0 + 14.0 * rows as f64;
    let mut content = String::from("0.5 w\n");
    for r in 0..rows {
        let y = height - 20.0 - 14.0 * (r + 1) as f64;
        for c in 0..COLUMNS {
            let x = 20.0 + 80.0 * c as f64;
            if spanning && c == 0 {
                if r % 2 == 1 {
                    continue;
                }
                content.push_str(&format!("{x} {} 80 28 re S\n", y - 14.0));
            } else {
                content.push_str(&format!("{x} {y} 80 14 re S\n"));
            }
            content.push_str(&format!("BT /F1 8 Tf {} {} Td (r{r}c{c}) Tj ET\n", x + 4.0, y + 4.0));
        }
    }
    common::sized_page(&content, (440.0, height), "", "", &[])
}

fn cost(rows: usize, spanning: bool) -> usize {
    let doc = PdfDocument::from_bytes(grid(rows, spanning)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let spent = pdf_oxide::work::count(pdf_oxide::work::Work::RuleEdges);
    assert!(
        text.contains("r0c0") && text.contains(&format!("r{}c4", rows - 1)),
        "{text:.200}"
    );
    spent
}

#[test]
fn test_a_ruled_grid_of_eight_times_the_rows_examines_about_eight_times_the_rules() {
    for spanning in [false, true] {
        let tables = PdfDocument::from_bytes(grid(40, spanning))
            .expect("open")
            .extract_tables(0)
            .expect("tables");
        assert!(!tables.is_empty(), "spanning={spanning}: the ruled grid is detected as a table");
        let (small, large) = (cost(200, spanning), cost(1_600, spanning));
        assert!(small > 0, "spanning={spanning}: the rule tests are counted");
        assert!(
            large <= 11 * small,
            "spanning={spanning}: 200 rows examined {small} rules, 1,600 examined {large}: {:.1}x",
            large as f64 / small as f64
        );
    }
}
