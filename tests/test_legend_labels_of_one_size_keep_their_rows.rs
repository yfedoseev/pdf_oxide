//! A chart legend whose labels, all of one size, stand in two rows, the second
//! label of each row a point lower than the first: each label keeps the row it
//! stands on. A run of a row's own size is no script of the row above it. All
//! text is invented.

mod common;

use common::run_page::read;

/// A framed chart with a legend of two rows of two labels under it.
const LEGEND: &str = "\
F1\t10\t100\t72\t700\tHarvest by field over the last four seasons on the farm.
re\t100\t420\t400\t240
F1\t8\t100\t110\t400\tWheat \\(tons\\)
F1\t8\t100\t220\t399\tBarley \\(tons\\)
F1\t8\t100\t110\t389\tOats \\(tons\\)
F1\t8\t100\t220\t388\tRye \\(tons\\)
F1\t10\t100\t72\t360\tThe wheat field gave the most grain in the dry year.
";

#[test]
fn test_legend_labels_a_point_apart_keep_their_rows_in_the_text() {
    let out = read(LEGEND, "text");
    let lines: Vec<&str> = out.lines().map(str::trim).collect();
    assert!(lines.contains(&"Wheat (tons) Barley (tons)"), "the first row: {out}");
    assert!(lines.contains(&"Oats (tons) Rye (tons)"), "the second row: {out}");
}
