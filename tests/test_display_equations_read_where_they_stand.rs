//! Display equations are read where they stand: after the line that
//! introduces them and before the text under them, in their own column, each
//! left-hand side with its own equation, and each equation's symbols, scripts,
//! large operators and limits on its own line. All text is invented.

mod common;

use common::run_page::{before, read, reads};

/// Two columns; the right one's paragraph ends `written as`, a display with a
/// large sign, its limits and a number follows it in that column.
const RIGHT_COLUMN: &str = "\
F1\t10\t100\t72\t700\tThe garden opens at nine every
F1\t10\t100\t72\t688\tmorning and closes at dusk when
F1\t10\t100\t72\t676\tthe gate keeper walks the paths
F1\t10\t100\t72\t664\tto check that every visitor has
F1\t10\t100\t72\t652\tleft the lawns and the orchard.
F1\t10\t100\t72\t640\tSome benches stand by the pond
F1\t10\t100\t72\t628\twhere the ducks wait for bread.
F1\t10\t100\t72\t616\tCan you see the old willow tree
F1\t10\t100\t72\t604\tmade famous by the painter who
F1\t10\t100\t72\t592\tlived in the building they follow.
F1\t10\t100\t320\t700\tThe water level in the pond is
F1\t10\t100\t320\t688\tmeasured each week by the staff
F1\t10\t100\t320\t676\tand the total volume is written as
F1\t18\t100\t340\t637\tS
F1\t7\t100\t338\t654\tn
F1\t7\t100\t336\t628\tk=1
F1\t10\t100\t356\t640\th
F1\t7\t100\t361.56\t638\tk
F1\t10\t100\t367.06\t640\tw
F1\t10\t100\t540\t640\t\\(4\\)
F1\t10\t100\t320\t614\twhere each depth is taken at noon
F1\t10\t100\t320\t602\tand each width at the same spot.
";

/// A column whose display has a large sign with limits over and under it.
const ONE_COLUMN: &str = "\
F1\t10\t100\t72\t700\tThe trains leave the station every hour and the
F1\t10\t100\t72\t688\tnumber of seats sold in a day is counted as
F1\t10\t100\t90\t650\tT
F1\t10\t100\t97\t650\t=
F1\t18\t100\t110\t647\tS
F1\t7\t100\t110\t665\t24
F1\t7\t100\t108\t637\th=1
F1\t10\t100\t126\t650\ts
F1\t7\t100\t131.0\t648\th
F1\t10\t100\t72\t618\twhere each hour has its own count of seats, and
F1\t10\t100\t72\t606\tthe evening trains are always the fullest ones.
";

/// Two displays a paragraph apart, each left-hand side a letter with a word
/// set over it and a word under it.
const TWO_DISPLAYS: &str = "\
F1\t10\t100\t72\t720\tThe total cost of the trip is split in two parts, the
F1\t10\t100\t72\t708\tfirst for the train and the second for the boat.
F1\t7\t100\t150\t690\ttrain
R3\t10\t100\t155\t680\tC
F1\t7\t100\t150\t672\tfare
F1\t10\t100\t172.22\t680\t= a + b t
F1\t10\t100\t520\t680\t\\(1\\)
F1\t10\t100\t72\t650\tHere a is the base fare and b the price per stop,
F1\t10\t100\t72\t638\tso a long trip costs more than a short one.
F1\t7\t100\t150\t620\tboat
R3\t10\t100\t155\t610\tD
F1\t7\t100\t150\t602\tfare
F1\t10\t100\t172.22\t610\t= c + d s
F1\t10\t100\t520\t610\t\\(2\\)
F1\t10\t100\t72\t585\twhere c and d are set by the ferry company.
";

/// Two displays: a name with a superscript, a sum with its limit and
/// subscripted terms; then subscripted terms in brackets.
const SUM_AND_SUBSCRIPTS: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
F1\t10\t100\t150\t690\tY
F1\t7\t100\t156.67\t694\tJ
F1\t10\t100\t160.17\t690\t = 
F1\t14\t100\t171.57\t688\tS
F1\t7\t100\t172.57\t679\ti
F1\t10\t100\t183.57\t690\tT
F1\t7\t100\t189.68\t687.5\ti
F1\t10\t100\t191.23\t690\t = \\(C
F1\t7\t100\t213.18\t687.5\ts
F1\t10\t100\t216.68\t690\t W
F1\t7\t100\t228.9\t687.5\td
F1\t10\t100\t232.79\t690\t\\)
F1\t10\t100\t150\t660\tY = f
F1\t7\t100\t170.85\t657.5\tj
F1\t10\t100\t172.4\t660\t u
F1\t7\t100\t180.74\t657.5\tj
F1\t10\t100\t182.29\t660\t = \\(P N P U\\)
F1\t10\t100\t72\t630\tEach lock is opened twice a day by the keeper.
";

/// Two displays whose left sides are letters with a superscript and a
/// subscript stacked at their ends.
const SCRIPTED_SYMBOLS: &str = "\
F1\t10\t100\t72\t720\tThe two counts of the market stalls are given by
R3\t10\t100\t200\t690\tV
F1\t7\t100\t206.67\t694\tc
F1\t7\t100\t206.67\t687.5\tj
F1\t10\t100\t212.67\t690\t= 4 h + 2
R3\t10\t100\t200\t660\tW
F1\t7\t100\t209.44\t664\td
F1\t7\t100\t209.44\t657.5\tq
F1\t10\t100\t215.44\t660\t= 5 h - 3
F1\t10\t100\t72\t620\twhere h is the count of rows of stalls in the square.
";

/// A display whose exponent carries a script of its own.
const NESTED_EXPONENT: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
F1\t10\t100\t150\t690\ty = D
F1\t7\t100\t173.62\t694\t3
F1\t5\t100\t177.51\t692\tj
F1\t7\t100\t179.12\t694\tx + 2
F1\t10\t100\t195.49\t690\tso D.
F1\t10\t100\t72\t660\tEach lock is opened twice a day by the keeper.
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
fn test_a_display_equation_is_read_after_the_line_that_introduces_it() {
    for surface in ["text", "md"] {
        let out = read(RIGHT_COLUMN, surface);
        assert!(
            before(&out, "is written as", "hk w") && before(&out, "hk w", "where each depth"),
            "{surface}: the equation follows the line that introduces it: {out}"
        );
    }
}

#[test]
fn test_the_other_columns_lines_read_in_order_beside_a_display_equation() {
    let out = read(RIGHT_COLUMN, "text");
    assert!(
        reads(&out, "made famous by the painter who lived in the building they follow"),
        "the other column reads in order: {out}"
    );
    assert!(before(&out, "they follow", "The water level"), "{out}");
}

#[test]
fn test_a_display_equation_with_limits_reads_where_it_stands_in_its_column() {
    for surface in ["text", "md"] {
        let out = read(ONE_COLUMN, surface);
        assert!(
            before(&out, "counted as", "S sh") && before(&out, "S sh", "where each hour"),
            "{surface}: the equation is read before the text under it: {out}"
        );
    }
}

#[test]
fn test_two_display_equations_keep_each_left_hand_side_with_its_own_equation() {
    let out = read(TWO_DISPLAYS, "text");
    assert!(
        before(&out, "train C a b t 1", "Here a is the base fare")
            && before(&out, "the base fare", "boat D c d s 2")
            && before(&out, "boat D c d s 2", "where c and d"),
        "each left-hand side is read with its own equation: {out}"
    );
}

#[test]
fn test_display_equations_with_a_sum_and_subscripts_read_on_one_line() {
    let out = read(SUM_AND_SUBSCRIPTS, "text");
    assert!(line_holds(&out, "YJ=STi=(CsWd)"), "{out}");
    assert!(line_holds(&out, "Y=fjuj=(PNPU)"), "{out}");
}

#[test]
fn test_an_equations_scripted_symbol_reads_whole() {
    let out = read(SCRIPTED_SYMBOLS, "text");
    assert!(line_holds(&out, "Vcj=4h+2"), "{out}");
    assert!(line_holds(&out, "Wdq=5h-3"), "{out}");
}

#[test]
fn test_a_nested_exponent_stays_on_its_display_line() {
    let out = read(NESTED_EXPONENT, "text");
    assert!(line_holds(&out, "y=D3jx+2soD."), "text: {out}");
    let out = read(NESTED_EXPONENT, "html");
    assert!(bare(&out).contains("y=D3jx+2soD."), "html: {out}");
}
