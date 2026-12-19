//! Captions, figure labels and columns beside figures keep their reading: a
//! caption under a figure whose labels hold small stacked figures reads whole;
//! a caption line ending in a subscript keeps it while a column set close
//! beside, its lines between the caption's, continues its own broken word;
//! and a right column is read after the left one, not inside the labels of a
//! figure over the left column. All text is invented.

mod common;

use common::run_page::{before, read, reads};

/// A framed figure with three labels each holding a small stacked fraction,
/// its caption under it.
const FRACTION_LABELS: &str = "\
re\t100\t560\t400\t160
F1\t9\t100\t130\t690\trate
F1\t6\t100\t146.51\t693\t1
F1\t6\t100\t146.51\t687\t2
F1\t9\t100\t260\t650\trate
F1\t6\t100\t276.51\t653\t1
F1\t6\t100\t276.51\t647\t3
F1\t9\t100\t400\t600\trate
F1\t6\t100\t416.51\t603\t1
F1\t6\t100\t416.51\t597\t4
F1\t10\t100\t100\t540\tFigure 3. The garden shed and the hedge. Each bed is watered at dawn by hand.
F1\t10\t100\t72\t510\tBody text line 0 follows the figure on the page.
F1\t10\t100\t72\t498\tBody text line 1 follows the figure on the page.
F1\t10\t100\t72\t486\tBody text line 2 follows the figure on the page.
F1\t10\t100\t72\t474\tBody text line 3 follows the figure on the page.
";

/// A caption whose last line ends in a subscript, and beside it a column
/// whose lines fall between the caption's, one ending in a broken word.
const CAPTION_BESIDE_A_COLUMN: &str = "\
re\t72\t560\t200\t150
F1\t9\t100\t72\t540\tFigure 2. The garden plot seen
F1\t9\t100\t72\t528\tfrom the north wall, with the bed
F1\t9\t100\t72\t516\tof herbs on one side, the pond
F1\t9\t100\t72\t504\tin the corner shown as D
F1\t6\t100\t171.54\t502\t2
F1\t9\t100\t240\t545\tThe pond was dug in the first
F1\t9\t100\t240\t533\tyear and lined with clay from the
F1\t9\t100\t240\t521\tnearby field, so it holds water
F1\t9\t100\t240\t509\tthrough the summer. The gar-
F1\t9\t100\t240\t497\tdens around it were planted
F1\t9\t100\t240\t485\tlater with roses and lilies.
";

/// Scattered labels of a figure over the left column of two; the right
/// column starts at the page's top.
const FIGURE_LABELS: &str = "\
F1\t8\t100\t80\t740\tinlet
F1\t8\t100\t160\t725\tpump
F1\t8\t100\t230\t745\tvalve
F1\t8\t100\t110\t705\ttank
F1\t8\t100\t200\t700\toutlet
re\t72\t690\t220\t70
F1\t10\t100\t72\t670\tThe water enters at the inlet
F1\t10\t100\t72\t658\tand is lifted by the pump into
F1\t10\t100\t72\t646\tthe tank, from which it leaves
F1\t10\t100\t72\t634\tthrough the outlet to the town.
F1\t10\t100\t72\t622\tThe valve stops the flow when
F1\t10\t100\t72\t610\tthe tank is full of water.
F1\t10\t100\t320\t760\tThe valve is opened by hand at
F1\t10\t100\t320\t748\tdawn and closed again at dusk,
F1\t10\t100\t320\t736\tso the town has water all day.
F1\t10\t100\t320\t724\tA second tank is planned for
F1\t10\t100\t320\t712\tthe dry months of the summer.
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

const CAPTION: &str =
    "Figure 3. The garden shed and the hedge. Each bed is watered at dawn by hand.";

#[test]
fn test_a_caption_under_a_figure_with_fraction_labels_reads_whole() {
    let out = read(FRACTION_LABELS, "text");
    assert!(line_holds(&out, &bare(CAPTION)), "text: {out}");
    for surface in ["md", "html"] {
        let out = read(FRACTION_LABELS, surface);
        assert!(bare(&out).contains(&bare(CAPTION)), "{surface}: {out}");
    }
}

#[test]
fn test_a_subscript_ending_a_caption_line_stays_off_the_column_beside() {
    let out = read(CAPTION_BESIDE_A_COLUMN, "text");
    assert!(
        line_holds(&out, "inthecornershownasD\u{2082}"),
        "the subscript keeps its line: {out}"
    );
    let words: Vec<&str> = out.split_whitespace().collect();
    let continued = words.contains(&"gardens") || words.windows(2).any(|w| w == ["gar-", "dens"]);
    assert!(continued, "the broken word is continued by its own next line: {out}");
}

#[test]
fn test_a_right_column_is_read_after_the_left_column_not_inside_figure_labels() {
    for surface in ["text", "md", "html"] {
        let out = read(FIGURE_LABELS, surface);
        assert!(
            reads(&out, "The water enters at the inlet and is lifted by the pump"),
            "{surface}: the left column reads whole: {out}"
        );
        assert!(
            before(&out, "the tank is full of water", "The valve is opened by hand"),
            "{surface}: the right column follows the left: {out}"
        );
        assert!(before(&out, "outlet", "The water enters"), "{surface}: {out}");
    }
}
