//! The lines around a display keep their reading: a word hyphenated at a line's
//! end rejoins its rest before the display, a rule heading followed on its line
//! by an italic sentence is read before the display under it, and a heading
//! ending in a letter with a subscript keeps the letter, its subscript and its
//! argument in one block. All text is invented.

mod common;

use common::run_page::{before, read};

/// A paragraph whose second line ends in a broken word, a display under it.
const HYPHENATED: &str = "\
F1\t10\t100\t72\t720\tThe water in the upper basin is held back by the gate and
F1\t10\t100\t72\t708\tthe keeper lets it through slowly so that the level con-
F1\t10\t100\t72\t696\ttinues to rise in the lower basin as follows:
F1\t10\t100\t200\t680\tL = U - G
F1\t10\t100\t72\t660\twhere G is the loss at the gate.
";

/// A bold rule heading and an italic sentence on one line, a display under it.
const RULE_HEADING: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
B0\t10\t100\t72\t700\tRule 2.
R3\t10\t100\t107.68\t700\tThe gate opens when the level is high.
F1\t10\t100\t200\t676\tG = H - L
F1\t10\t100\t72\t650\tEach lock is opened twice a day by the keeper.
";

/// A bold heading ending in a letter with a subscript and an argument.
const SUBSCRIPTED_HEADING: &str = "\
F1\t10\t100\t72\t730\tThe first part of the book covers the boats and the crews.
F1\t10\t100\t72\t718\tEach chapter ends with a short list of the tools used.
B0\t14\t100\t72\t690\t3. The rule for L
B0\t9\t100\t170.83\t687\tt
B0\t14\t100\t173.33\t690\t\\(R\\)
F1\t10\t100\t72\t665\tThis rule tells the crew when to raise the sail.
F1\t10\t100\t72\t653\tIt is used on every boat of the fleet.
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
fn test_a_hyphenated_word_before_a_display_rejoins_on_its_line() {
    let out = read(HYPHENATED, "text");
    assert!(line_holds(&out, "thelevelcontinuestorise"), "{out}");
    assert!(before(&out, "lower basin as follows", "L U G"), "{out}");
}

#[test]
fn test_a_rule_line_with_an_italic_tail_stays_before_its_display() {
    for surface in ["text", "md", "html"] {
        let out = read(RULE_HEADING, surface);
        assert!(bare(&out).contains("Rule2.Thegateopenswhenthelevelishigh."), "{surface}: {out}");
        assert!(before(&out, "level is high", "G H L"), "{surface}: {out}");
    }
}

#[test]
fn test_a_heading_ending_in_a_subscripted_name_keeps_it_in_the_text() {
    let out = read(SUBSCRIPTED_HEADING, "text");
    assert!(line_holds(&out, "3.TheruleforLt(R)"), "{out}");
}

#[test]
#[ignore = "open: the heading's subscript is cut out of the heading in html"]
fn test_a_heading_ending_in_a_subscripted_name_keeps_the_name_in_one_block() {
    let out = read(SUBSCRIPTED_HEADING, "html");
    assert!(line_holds(&out, "Lt(R)"), "html: {out}");
}
