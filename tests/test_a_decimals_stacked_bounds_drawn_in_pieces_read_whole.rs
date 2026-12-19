//! A decimal with an upper and a lower bound stacked after it, each bound
//! drawn in pieces (sign and figures, point, figures) at a smaller size, the
//! upper raised and the lower lowered from the same left edge: each bound is
//! read whole, upper then lower, on the decimal's line, before the line goes
//! on. All text is invented.

mod common;

use common::run_page::read;

/// The decimal on a line between two lines of text.
const ALONE: &str = "\
F1\t12\t100\t72\t730\tResults for the small boats in the spring.
F1\t12\t100\t72\t700\tThe rate fell to 3
F1\t12\t100\t158.71\t700\t.
F1\t12\t100\t162.05\t700\t48
F1\t8\t100\t175.39\t705\t+0
F1\t8\t100\t184.51\t705\t.
F1\t8\t100\t186.73\t705\t52
F1\t8\t100\t175.39\t697\t-
F1\t8\t100\t178.05\t697\t0
F1\t8\t100\t182.5\t697\t.
F1\t8\t100\t184.72\t697\t27
F1\t12\t100\t196.13\t700\t%\\), the least of all the ports.
F1\t12\t100\t72\t670\tThe large boats kept a steady rate all season.
";

/// The same decimal on a full-width line over two columns of text.
const OVER_COLUMNS: &str = "\
F1\t11.96\t100\t72\t700\tThe rate fell to 3
F1\t11.96\t100\t158.42\t700\t.
F1\t11.96\t100\t161.74\t700\t48
F1\t7.97\t100\t175.04\t704.95\t+0
F1\t7.97\t100\t184.13\t704.95\t.
F1\t7.97\t100\t186.35\t704.95\t52
F1\t7.97\t100\t175.04\t697.07\t-
F1\t7.97\t100\t177.69\t697.07\t0
F1\t7.97\t100\t182.12\t697.07\t.
F1\t7.97\t100\t184.34\t697.07\t27
F1\t11.96\t100\t195.21\t700\t%\\), the least of all the ports along this stretch of the coast
F1\t10\t100\t72\t670\tWest side row 0 goes on with plain words
F1\t10\t100\t320\t670\tEast side row 0 goes on with words
F1\t10\t100\t72\t656\tWest side row 1 goes on with plain words
F1\t10\t100\t320\t656\tEast side row 1 goes on with words
F1\t10\t100\t72\t642\tWest side row 2 goes on with plain words
F1\t10\t100\t320\t642\tEast side row 2 goes on with words
F1\t10\t100\t72\t628\tWest side row 3 goes on with plain words
F1\t10\t100\t320\t628\tEast side row 3 goes on with words
F1\t10\t100\t72\t614\tWest side row 4 goes on with plain words
F1\t10\t100\t320\t614\tEast side row 4 goes on with words
F1\t10\t100\t72\t600\tWest side row 5 goes on with plain words
F1\t10\t100\t320\t600\tEast side row 5 goes on with words
F1\t10\t100\t72\t586\tWest side row 6 goes on with plain words
F1\t10\t100\t320\t586\tEast side row 6 goes on with words
F1\t10\t100\t72\t572\tWest side row 7 goes on with plain words
F1\t10\t100\t320\t572\tEast side row 7 goes on with words
F1\t10\t100\t72\t558\tWest side row 8 goes on with plain words
F1\t10\t100\t320\t558\tEast side row 8 goes on with words
F1\t10\t100\t72\t544\tWest side row 9 goes on with plain words
F1\t10\t100\t320\t544\tEast side row 9 goes on with words
F1\t10\t100\t72\t530\tWest side row 10 goes on with plain words
F1\t10\t100\t320\t530\tEast side row 10 goes on with words
F1\t10\t100\t72\t516\tWest side row 11 goes on with plain words
F1\t10\t100\t320\t516\tEast side row 11 goes on with words
F1\t10\t100\t72\t502\tWest side row 12 goes on with plain words
F1\t10\t100\t320\t502\tEast side row 12 goes on with words
F1\t10\t100\t72\t488\tWest side row 13 goes on with plain words
F1\t10\t100\t320\t488\tEast side row 13 goes on with words
";

/// The line holding the decimal reads `3.48`, then `+0.52`, then `-0.27`,
/// then the rest of the line.
fn bounds_in_order(out: &str) -> bool {
    let Some(line) = out.lines().find(|l| l.contains("fell to")) else {
        return false;
    };
    let Some(at) = line.find("3.48") else {
        return false;
    };
    let rest = &line[at..];
    let (upper, lower, end) = (rest.find("+0.52"), rest.find("-0.27"), rest.find("%), the least"));
    matches!((upper, lower, end), (Some(u), Some(l), Some(e)) if u < l && l < e)
}

#[test]
fn test_a_decimals_stacked_bounds_drawn_in_pieces_are_each_read_whole() {
    for surface in ["text", "md", "html"] {
        let out = read(ALONE, surface);
        assert!(bounds_in_order(&out), "{surface}: each bound whole, upper then lower: {out}");
    }
}

#[test]
#[ignore = "open: over two columns the lower bound leaves the decimal's line"]
fn test_a_decimals_stacked_bounds_read_whole_in_a_line_across_two_columns() {
    let out = read(OVER_COLUMNS, "text");
    assert!(bounds_in_order(&out), "each bound whole, upper then lower: {out}");
}
