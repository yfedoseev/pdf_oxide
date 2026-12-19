//! A table of labels and three right-aligned year columns of figures, beside a
//! column of running text whose lines fall between the table's rows: each
//! label's figures are read on the label's row, not column by column after the
//! page. All text is invented.

mod common;

use common::run_page::read;

/// The table at the left, a column of running text at the right.
const TABLE: &str = "\
B0\t11\t100\t72\t720\tBoats built at the yard
B0\t9\t100\t219.98\t700\t2021
B0\t9\t100\t269.98\t700\t2022
B0\t9\t100\t319.98\t700\t2023
F1\t9\t100\t72\t686\tSmall sail boats
F1\t9\t100\t229.99\t686\t12
F1\t9\t100\t285.0\t686\t9
F1\t9\t100\t329.99\t686\t14
F1\t9\t100\t72\t673\tFishing boats
F1\t9\t100\t235.0\t673\t4
F1\t9\t100\t285.0\t673\t6
F1\t9\t100\t335.0\t673\t5
F1\t9\t100\t72\t660\tRowing boats
F1\t9\t100\t229.99\t660\t30
F1\t9\t100\t279.99\t660\t28
F1\t9\t100\t329.99\t660\t33
F1\t9\t100\t72\t647\tFerries
F1\t9\t100\t235.0\t647\t1
F1\t9\t100\t285.0\t647\t0
F1\t9\t100\t335.0\t647\t2
F1\t9\t100\t72\t634\tBarges
F1\t9\t100\t235.0\t634\t7
F1\t9\t100\t285.0\t634\t8
F1\t9\t100\t335.0\t634\t6
F1\t9\t100\t72\t621\tTug boats
F1\t9\t100\t235.0\t621\t2
F1\t9\t100\t285.0\t621\t3
F1\t9\t100\t335.0\t621\t2
F1\t9\t100\t380\t720\tThe yard has built boats on the
F1\t9\t100\t380\t707\triver bank for many years, and
F1\t9\t100\t380\t694\tthe table at the left shows how
F1\t9\t100\t380\t681\tmany of each kind left the yard
F1\t9\t100\t380\t668\tin each of the last three years.
F1\t9\t100\t380\t655\tMost were small sail boats for
F1\t9\t100\t380\t642\tthe lake, sold to the families
F1\t9\t100\t380\t629\twho spend the summer there.
";

#[test]
fn test_a_tables_year_figures_read_on_their_labels_rows_in_text() {
    let out = read(TABLE, "text");
    let lines: Vec<&str> = out.lines().map(str::trim).collect();
    for row in [
        "Small sail boats 12 9 14",
        "Fishing boats 4 6 5",
        "Rowing boats 30 28 33",
        "Ferries 1 0 2",
        "Barges 7 8 6",
        "Tug boats 2 3 2",
    ] {
        assert!(lines.contains(&row), "{row:?} is not read on its row: {out}");
    }
}
