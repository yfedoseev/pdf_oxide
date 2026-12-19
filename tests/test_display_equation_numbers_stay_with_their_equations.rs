//! A display equation's number, set at the right of its column, is read with
//! its equation: on the equation's line, or, for an equation of two lines,
//! between them; and an equation's row cut by a large operator reads as one
//! line with its number, before the text after it. All text is invented.

mod common;

use common::run_page::{before, read, reads};

/// Three displays, a raised exponent in two, each numbered at the margin.
const THREE_NUMBERED: &str = "\
F1\t10\t100\t72\t720\tThe three flows of the canal are written as follows.
F1\t10\t100\t200\t690\tK = g s + h
F1\t7\t100\t248.37\t694\t2
F1\t10\t100\t252.26\t690\t,
F1\t10\t100\t520\t690\t\\(1\\)
F1\t10\t100\t200\t664\tJ = m s - n v
F1\t10\t100\t254.74\t664\t,
F1\t10\t100\t520\t664\t\\(2\\)
F1\t10\t100\t200\t638\tL = p v - q |v|
F1\t7\t100\t257.73\t642\t2
F1\t10\t100\t261.62\t638\t,
F1\t10\t100\t520\t638\t\\(3\\)
F1\t10\t100\t72\t600\tEach flow is checked by the warden at dawn.
";

/// A display of subscripted terms in a column, numbered at the right.
const SUBSCRIPTED_TERMS: &str = "\
F1\t10\t100\t72\t720\tColumn text line 0 on the bridge
F1\t10\t100\t72\t708\tColumn text line 1 on the bridge
F1\t10\t100\t72\t696\tColumn text line 2 on the bridge
F1\t10\t100\t72\t684\tColumn text line 3 on the bridge
F1\t10\t100\t72\t672\tColumn text line 4 on the bridge
F1\t10\t100\t200\t650\te\\(v\\) = g
F1\t7\t100\t234.18\t647.5\tt
F1\t10\t100\t236.13\t650\t + k
F1\t7\t100\t252.53\t647.5\tu
F1\t10\t100\t256.42\t650\t + m
F1\t7\t100\t276.15\t647.5\ty
F1\t10\t100\t279.65\t650\t,
F1\t10\t100\t520\t650\t\\(1\\)
F1\t10\t100\t72\t620\tColumn text line 5 on the bridge
F1\t10\t100\t72\t608\tColumn text line 6 on the bridge
F1\t10\t100\t72\t596\tColumn text line 7 on the bridge
F1\t10\t100\t72\t584\tColumn text line 8 on the bridge
F1\t10\t100\t72\t572\tColumn text line 9 on the bridge
";

/// Two short displays in a column, each numbered at the right.
const IN_A_COLUMN: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
F1\t10\t100\t200\t690\tk = m F;
F1\t10\t100\t520\t690\t\\(4\\)
F1\t10\t100\t200\t666\te = d + c:
F1\t10\t100\t520\t666\t\\(5\\)
F1\t10\t100\t72\t630\tEach lock is opened twice a day by the keeper.
";

/// Two columns; the right one holds an equation of two lines, its number
/// at the column's edge between them.
const TWO_LINE_EQUATION: &str = "\
F1\t10\t100\t72\t700\tWest side row 0 with plain words
F1\t10\t100\t72\t688\tWest side row 1 with plain words
F1\t10\t100\t72\t676\tWest side row 2 with plain words
F1\t10\t100\t72\t664\tWest side row 3 with plain words
F1\t10\t100\t72\t652\tWest side row 4 with plain words
F1\t10\t100\t72\t640\tWest side row 5 with plain words
F1\t10\t100\t72\t628\tWest side row 6 with plain words
F1\t10\t100\t72\t616\tWest side row 7 with plain words
F1\t10\t100\t72\t604\tWest side row 8 with plain words
F1\t10\t100\t72\t592\tWest side row 9 with plain words
F1\t10\t100\t320\t700\tThe river carries water from the hills to the
F1\t10\t100\t320\t688\tsea, and the flow it carries over a year is
F1\t10\t100\t340\t668\tz = p + q + r + s
F1\t10\t100\t352\t654\t+ t + u + v
F1\t10\t100\t525\t661\t\\(7\\)
F1\t10\t100\t320\t632\twhere each letter is the flow of one month
F1\t10\t100\t320\t620\tof the year, taken at the mouth of the river.
";

/// The left column of two holds two displays, each row cut by a sum sign
/// set high with its limits over and under it.
const OPERATOR_ROWS: &str = "\
F1\t10\t100\t72\t700\tThe model of the river flow is fitted by
F1\t10\t100\t72\t688\tthe hydrologist to the daily levels so:
F1\t10\t100\t110\t666\tK = Kr
F1\t16\t100\t144.07\t669\tS
F1\t7\t100\t146.07\t683\tm
F1\t7\t100\t143.07\t658\tj=1
F1\t10\t100\t162.07\t666\tdH + e
F1\t10\t100\t270\t666\t\\(2\\)
F1\t10\t100\t72\t642\twhere the fitted terms come from the gauge
F1\t10\t100\t72\t630\tat the bridge over the river in the town.
F1\t10\t100\t110\t608\tN = Ns
F1\t16\t100\t146.84\t611\tS
F1\t7\t100\t148.84\t625\tm
F1\t7\t100\t145.84\t600\tj=1
F1\t10\t100\t164.84\t608\tdH + e
F1\t10\t100\t270\t608\t\\(3\\)
F1\t10\t100\t72\t584\tThe banks hold the water of the river after
F1\t10\t100\t72\t572\ta week of heavy rain in the hills above.
F1\t10\t100\t320\t700\trow 0 of the east column
F1\t10\t100\t320\t688\trow 1 of the east column
F1\t10\t100\t320\t676\trow 2 of the east column
F1\t10\t100\t320\t664\trow 3 of the east column
F1\t10\t100\t320\t652\trow 4 of the east column
F1\t10\t100\t320\t640\trow 5 of the east column
F1\t10\t100\t320\t628\trow 6 of the east column
F1\t10\t100\t320\t616\trow 7 of the east column
F1\t10\t100\t320\t604\trow 8 of the east column
F1\t10\t100\t320\t592\trow 9 of the east column
F1\t10\t100\t320\t580\trow 10 of the east column
F1\t10\t100\t320\t568\trow 11 of the east column
F1\t10\t100\t320\t556\trow 12 of the east column
F1\t10\t100\t320\t544\trow 13 of the east column
";

/// `raw` with markup, emphasis marks and white space left out.
fn bare(raw: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in raw.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if in_tag || c.is_whitespace() || matches!(c, '*' | '_' | '\\') => {},
            _ => out.push(c),
        }
    }
    out
}

/// Whether one line of `out`, its white space left out (and its markup, for
/// a surface that has markup), holds `needle`.
fn line_holds(out: &str, needle: &str) -> bool {
    out.lines().any(|l| {
        let squeezed: String = l.chars().filter(|c| !c.is_whitespace()).collect();
        squeezed.contains(needle) || bare(l).contains(needle)
    })
}

#[test]
fn test_display_equations_read_on_their_lines_with_their_numbers() {
    let out = read(THREE_NUMBERED, "text");
    assert!(line_holds(&out, "K=gs+h2,(1)"), "text: {out}");
    assert!(line_holds(&out, "J=ms-nv,(2)"), "text: {out}");
    assert!(line_holds(&out, "L=pv-q|v|2,(3)"), "text: {out}");
    let out = read(THREE_NUMBERED, "html");
    assert!(bare(&out).contains("J=ms-nv,(2)"), "html: {out}");
    assert!(bare(&out).contains("L=pv-q|v|2,(3)"), "html: {out}");
}

#[test]
fn test_a_display_equation_with_subscripted_terms_reads_on_its_line() {
    let out = read(SUBSCRIPTED_TERMS, "text");
    assert!(line_holds(&out, "e(v)=gt+ku+my,(1)"), "{out}");
}

#[test]
fn test_display_equation_numbers_stay_on_their_equation_lines() {
    let out = read(IN_A_COLUMN, "text");
    assert!(line_holds(&out, "k=mF;(4)"), "{out}");
    assert!(line_holds(&out, "e=d+c:(5)"), "{out}");
}

#[test]
#[ignore = "open: a number at the column's edge is read after the whole column"]
fn test_an_equation_number_at_a_column_edge_is_read_with_its_equation() {
    let out = read(TWO_LINE_EQUATION, "text");
    assert!(
        reads(&out, "z p q r s 7 t u v"),
        "the number is read between its equation's lines: {out}"
    );
}

#[test]
#[ignore = "open: a row's number beyond a large operator is read after the column"]
fn test_a_display_rows_halves_stay_one_line_across_its_large_operator() {
    for surface in ["text", "md", "html"] {
        let out = read(OPERATOR_ROWS, surface);
        assert!(before(&out, "dH e 2", "where the fitted"), "{surface}: {out}");
        assert!(before(&out, "dH e 3", "The banks hold"), "{surface}: {out}");
        assert!(before(&out, "3", "row 0 of the east column"), "{surface}: {out}");
    }
}
