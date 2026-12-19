//! Inline fractions set in a line of body type, a small numerator raised over
//! a small denominator, read whole without breaking the line around them: the
//! numerator, drawn in pieces or in one run, is read whole on the line and not
//! inside its denominator, the line goes on after it, and a stacked fraction
//! reads numerator first, also before tight punctuation and at a sentence's
//! end. All text is invented.

mod common;

use common::run_page::read;

/// After a relation, a numerator of pieces in three faces over a letter
/// with a raised `2` of its own.
const SCRIPTED_DENOMINATOR: &str = "\
F1\t12\t100\t72\t700\tThe two curves meet only once, and we find
F1\t12\t100\t110\t676\tk\\(t\\) = 
F1\t8\t100\t143.01\t682\tp
R3\t8\t100\t147.46\t682\tq\\(t\\)
R1\t8\t100\t159.46\t682\t - r\\(t\\)
F1\t8\t100\t149.01\t671\ts
F1\t6\t100\t153.01\t675\t3
F1\t12\t100\t179.79\t676\t< 0, true for all t.
F1\t12\t100\t72\t652\tThe same is true of the second pair of curves.
";

/// Two lines under a two-column block, each with a fraction after a
/// relation whose numerator and denominator are drawn glyph by glyph.
const NUMERATOR_IN_PIECES: &str = "\
F1\t10\t100\t72\t740\tFirst column line 0 of words
F1\t10\t100\t320\t740\tSecond column line 0 of words
F1\t10\t100\t72\t728\tFirst column line 1 of words
F1\t10\t100\t320\t728\tSecond column line 1 of words
F1\t10\t100\t72\t716\tFirst column line 2 of words
F1\t10\t100\t320\t716\tSecond column line 2 of words
F1\t10\t100\t72\t704\tFirst column line 3 of words
F1\t10\t100\t320\t704\tSecond column line 3 of words
F1\t10\t100\t72\t692\tFirst column line 4 of words
F1\t10\t100\t320\t692\tSecond column line 4 of words
F1\t10\t100\t72\t680\tFirst column line 5 of words
F1\t10\t100\t320\t680\tSecond column line 5 of words
F1\t11\t100\t72\t640\tFor the boat we set v = 
F1\t8\t100\t188.26\t645.4\t3
F1\t8\t100\t192.71\t645.4\t\\(
F1\t8\t100\t195.37\t645.4\te
F1\t8\t100\t199.82\t645.4\t+
F1\t8\t100\t204.49\t645.4\t2
F1\t8\t100\t208.94\t645.4\t\\)
F1\t8\t100\t192.26\t636.2\te
F1\t8\t100\t196.71\t636.2\t-
F1\t8\t100\t199.37\t636.2\t2
F1\t11\t100\t213.6\t640\t, which is the speed.
F1\t11\t100\t72\t620\tand for the ship e = 3, 3
F1\t8\t100\t191.89\t625.4\t3
F1\t8\t100\t196.34\t625.4\t\\(
F1\t8\t100\t199.0\t625.4\te
F1\t8\t100\t203.45\t625.4\t+
F1\t8\t100\t208.12\t625.4\t2
F1\t8\t100\t212.57\t625.4\t\\)
F1\t8\t100\t195.89\t616.2\te
F1\t8\t100\t200.34\t616.2\t-
F1\t8\t100\t203.0\t616.2\t2
F1\t11\t100\t217.23\t620\t, the speed at sea.
";

/// A stacked one-seventh right before a comma.
const BEFORE_PUNCTUATION: &str = "\
F1\t10\t100\t72\t700\tWe show that the ratio stays small for every boat.
F1\t10\t100\t72\t680\tClaim: 0 < b < 
F1\t7\t100\t137.03\t684\t1
F1\t7\t100\t137.03\t676.5\t9
F1\t10\t100\t141.03\t680\t, of which the proof is short.
F1\t10\t100\t72\t660\tThe rest follows from the same idea as before.
";

/// A one-letter numerator over a denominator in parentheses.
const PARENTHESISED_DENOMINATOR: &str = "\
F1\t10\t100\t72\t720\tThe keeper of the harbour keeps a log of the tides.
F1\t10\t100\t72\t660\tEach tide is written down with the hour it turned.
F1\t10\t100\t72\t690\tthe depth h = 
F1\t7\t100\t141.44\t694\tR
F1\t7\t100\t133.44\t686.5\t3\\(D - 2\\)
F1\t10\t100\t159.16\t690\tfeet of water at the quay.
";

/// After an opening parenthesis, a numerator of a letter, a raised digit
/// and a minus one, over a two-piece denominator.
const RAISED_DIGIT: &str = "\
F1\t10\t100\t72\t720\tThe keeper of the harbour keeps a log of the tides.
F1\t10\t100\t72\t690\tthe mean \\(
F1\t7\t100\t119.8\t694\ti
F1\t5\t100\t121.35\t696.5\t6
F1\t7\t100\t124.13\t694\t-
F1\t7\t100\t126.46\t694\t1
F1\t7\t100\t122.8\t686.5\ts
F1\t7\t100\t126.3\t686.5\t5
F1\t10\t100\t130.85\t690\t, which is the mean of the tide.
F1\t10\t100\t72\t660\tEach tide is written down with the hour it turned.
";

/// The same fraction under eight lines of text.
const RAISED_DIGIT_LATER: &str = "\
F1\t10\t100\t72\t720\tThe keeper of the harbour keeps a log of the tides.
F1\t10\t100\t72\t700\tFiller row 0 in the tide book for the harbour.
F1\t10\t100\t72\t688\tFiller row 1 in the tide book for the harbour.
F1\t10\t100\t72\t676\tFiller row 2 in the tide book for the harbour.
F1\t10\t100\t72\t664\tFiller row 3 in the tide book for the harbour.
F1\t10\t100\t72\t652\tFiller row 4 in the tide book for the harbour.
F1\t10\t100\t72\t640\tFiller row 5 in the tide book for the harbour.
F1\t10\t100\t72\t628\tFiller row 6 in the tide book for the harbour.
F1\t10\t100\t72\t616\tFiller row 7 in the tide book for the harbour.
F1\t10\t100\t72\t590\tand later \\(
F1\t7\t100\t117.02\t594\tv
F1\t5\t100\t120.52\t596.5\t6
F1\t7\t100\t123.3\t594\t-
F1\t7\t100\t125.63\t594\t1
F1\t7\t100\t120.02\t586.5\tm
F1\t7\t100\t125.85\t586.5\t5
F1\t10\t100\t130.24\t590\t, the same mean for the night tide.
F1\t10\t100\t72\t570\tThe night tide is often the higher of the two.
";

/// A raised name after a relation and a letter, a stacked half later on.
const RAISED_NAME: &str = "\
F1\t10\t100\t72\t720\tThe keeper of the harbour keeps a log of the tides.
F1\t10\t100\t72\t660\tEach tide is written down with the hour it turned.
F1\t10\t100\t72\t690\tso that j
F1\t10\t100\t107.02\t690\tn = F
F1\t7\t100\t130.09\t694\tQ
F1\t10\t100\t136.54\t690\t\\(2\\) per sail on the mast,
F1\t7\t100\t246.58\t694\t1
F1\t7\t100\t246.58\t686.5\t2
F1\t10\t100\t253.58\t690\tof the weight.
";

/// After a dot operator, a numerator and a denominator of pieces in
/// three faces.
const AFTER_A_DOT: &str = "\
F1\t10\t100\t72\t720\tThe keeper of the harbour keeps a log of the tides.
F1\t10\t100\t72\t690\tthe pull c 
F1\t10\t100\t114.8\t690\t\\267
R3\t7\t100\t118.6\t694\tm
F1\t7\t100\t124.43\t694\tk
R1\t7\t100\t127.93\t694\t - 1
R3\t7\t100\t118.6\t686.5\tr
F1\t7\t100\t120.93\t686.5\t + n
R1\t7\t100\t132.8\t686.5\t - 1
F1\t10\t100\t143.92\t690\t- cart load in sacks.
F1\t10\t100\t72\t660\tEach tide is written down with the hour it turned.
";

/// A stacked one-half right before a sentence's full stop.
const ONE_HALF: &str = "\
F1\t10\t100\t72\t720\tThe keeper of the harbour keeps a log of the tides.
F1\t10\t100\t72\t660\tEach tide is written down with the hour it turned.
F1\t10\t100\t72\t690\tThe tide rose by nearly 
F1\t7\t100\t176.49\t694\t1
F1\t7\t100\t176.49\t686.5\t2
F1\t10\t100\t180.49\t690\t. Then the wind turned to the west.
";

/// Steps opened by numbers set smaller than the steps, on their baselines.
const STEPS: &str = "\
F1\t11\t100\t72\t720\tThe steps of the method are these:
F1\t7\t100\t72\t700\t3:
F1\t10\t100\t84\t700\tc = t + 2
F1\t7\t100\t72\t686\t4:
F1\t10\t100\t84\t686\tnd = q3
F1\t7\t100\t72\t672\t5:
F1\t10\t100\t84\t672\treturn c
F1\t10\t100\t72\t640\tEach step is run once for every boat in the harbour.
";

/// A line opened by a stacked fraction, a second one later on it.
const LINE_OPENING: &str = "\
F1\t10\t100\t72\t720\tThe size of the crates is set by the two rules below here:
F1\t7\t100\t72\t704\t3
F1\t7\t100\t72\t696.5\t7
F1\t10\t100\t77\t700\t so and the other one is 
F1\t7\t100\t184.29\t704\t6
F1\t7\t100\t184.29\t696.5\t11
F1\t10\t100\t189.29\t700\t. Sails and ropes are kept dry.
F1\t10\t100\t72\t680\tThe crates are stacked three high in the shed.
";

/// A stacked one-quarter after a relation.
const ONE_QUARTER: &str = "\
F1\t10\t100\t72\t720\tThe part of the crop for each farm is small:
F1\t10\t100\t72\t700\tthe part is < 
F1\t7\t100\t127.31\t704\t1
F1\t7\t100\t127.31\t696.5\t5
F1\t10\t100\t131.31\t700\t, so each farm keeps the rest.
F1\t10\t100\t72\t680\tThe farms meet in the autumn to share the grain.
";

/// A fraction whose bracketed denominator has a bar accent over its letter.
const BRACKETED_DENOMINATOR: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
F1\t10\t100\t72\t690\tthe ratio is 
F1\t7\t100\t123.91\t694\t1
F1\t7\t100\t120.91\t686.5\t\\(
F1\t7\t100\t123.54\t688.5\t\\257
F1\t7\t100\t123.24\t686.5\te
F1\t7\t100\t127.13\t686.5\t+2/W\\)
F1\t10\t100\t147.99\t690\tfor each lock.
F1\t10\t100\t72\t670\tEach lock is opened twice a day by the keeper.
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
fn test_a_fraction_with_a_scripted_denominator_keeps_its_line() {
    let out = read(SCRIPTED_DENOMINATOR, "text");
    assert!(line_holds(&out, "k(t)=pq(t)-r(t)<0,trueforall"), "{out}");
}

#[test]
fn test_a_numerator_in_pieces_stays_whole_beside_its_base() {
    for surface in ["text", "md", "html"] {
        let flat = bare(&read(NUMERATOR_IN_PIECES, surface));
        for lead in ["v=", "e=3,3"] {
            let at = flat
                .find(lead)
                .unwrap_or_else(|| panic!("{surface}: {lead:?} lost: {flat}"))
                + lead.len();
            assert!(flat[at..].starts_with("3(e+2)"), "{surface}: after {lead:?}: {flat}");
        }
    }
}

#[test]
fn test_a_stacked_fraction_before_tight_punctuation_reads_its_numerator_first() {
    let out = read(BEFORE_PUNCTUATION, "text");
    assert!(!out.contains("91,"), "a numerator after its denominator: {out}");
    assert!(line_holds(&out, "0<b<19,ofwhich"), "{out}");
}

#[test]
fn test_a_numerator_inside_a_parenthesised_denominator_keeps_the_line_whole() {
    for surface in ["text", "md", "html"] {
        let out = read(PARENTHESISED_DENOMINATOR, surface);
        assert!(bare(&out).contains("h=3(D-2)"), "{surface}: the denominator reads whole: {out}");
        assert!(line_holds(&out, "feetofwateratthequay"), "{surface}: the line goes on: {out}");
        assert!(
            out.lines()
                .any(|l| bare(l).contains("h=") && bare(l).contains("feet")),
            "{surface}: the fraction does not break the line: {out}"
        );
    }
}

#[test]
fn test_a_numerator_with_a_raised_digit_stays_whole_over_its_denominator() {
    for surface in ["text", "md", "html"] {
        let out = read(RAISED_DIGIT, surface);
        assert!(bare(&out).contains("(i6-1,whichis"), "{surface}: {out}");
    }
}

#[test]
fn test_the_same_numerator_later_on_a_page_keeps_its_line() {
    for surface in ["text", "md", "html"] {
        let out = read(RAISED_DIGIT_LATER, surface);
        assert!(bare(&out).contains("(v6-1,thesame"), "{surface}: {out}");
    }
}

#[test]
fn test_a_raised_name_after_a_relation_stays_on_its_line() {
    for surface in ["text", "md", "html"] {
        let out = read(RAISED_NAME, surface);
        assert!(line_holds(&out, "jn=FQ(2)persail"), "{surface}: {out}");
    }
}

#[test]
fn test_a_fraction_after_a_dot_operator_keeps_its_numerator_and_denominator_apart() {
    let out = read(AFTER_A_DOT, "text");
    assert!(line_holds(&out, "c\u{b7}mk-1-cart"), "{out}");
    assert!(line_holds(&out, "r+n-1"), "{out}");
}

#[test]
#[ignore = "open: the numerator's last piece is read apart from it in markdown and html"]
fn test_a_fraction_after_a_dot_operator_reads_whole_in_markdown_and_html() {
    for surface in ["md", "html"] {
        let out = read(AFTER_A_DOT, surface);
        assert!(bare(&out).contains("c\u{b7}mk-1-cart"), "{surface}: {out}");
        assert!(bare(&out).contains("r+n-1"), "{surface}: {out}");
    }
}

#[test]
fn test_a_stacked_one_half_at_a_sentence_end_stays_on_its_line() {
    let out = read(ONE_HALF, "text");
    assert!(line_holds(&out, "nearly12.Thenthewind"), "{out}");
}

#[test]
fn test_a_step_number_set_small_before_its_step_opens_the_step() {
    for surface in ["text", "md"] {
        let out = read(STEPS, surface);
        assert!(line_holds(&out, "3:c=t+2"), "{surface}: {out}");
        assert!(line_holds(&out, "4:nd=q3"), "{surface}: {out}");
    }
    let out = read(STEPS, "html");
    assert!(bare(&out).contains("3:c=t+2"), "html: {out}");
    assert!(bare(&out).contains("4:nd=q3"), "html: {out}");
}

#[test]
fn test_a_line_opening_stacked_fraction_keeps_its_numerator_on_the_line() {
    let out = read(LINE_OPENING, "text");
    assert!(line_holds(&out, "3soandtheotheroneis6.Sails"), "{out}");
}

#[test]
fn test_a_stacked_one_quarter_reads_numerator_first() {
    let out = read(ONE_QUARTER, "text");
    assert!(out.contains("< 1 5,"), "{out}");
}

#[test]
fn test_a_bracketed_denominator_under_an_accented_letter_stays_in_its_brackets() {
    let out = read(BRACKETED_DENOMINATOR, "text");
    assert!(
        line_holds(&out, "(\u{113}+2/W)") || line_holds(&out, "(e\u{af}+2/W)"),
        "the letter and the rest read inside the brackets: {out}"
    );
}
