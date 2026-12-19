//! Sub- and superscripts set on a base stay on the base's line and read after
//! it: a subscript set back into its base, scripts stacked on one base, a
//! script drawn in pieces, a superscript between two pieces of a smaller row,
//! an exponent group beside a cases display, raised marks after names and
//! words. A script is not glued to the next word, not read on a line of its
//! own, and not moved to another line. All text is invented.

mod common;

use common::run_page::read;

/// An italic letter whose subscript is set back into its advance, then a
/// comma.
const SET_INTO_ITS_BASE: &str = "\
F1\t10\t100\t72\t700\tFor each harbour 
R3\t10\t100\t151.48\t700\tQ
F1\t7\t100\t158.46\t697.5\tj
F1\t10\t100\t160.86\t700\t, the count of boats is kept.
F1\t10\t100\t72\t686\tThe next harbour keeps its own count as well.
";

/// A line holding twice a letter with a superscript in pieces over a
/// subscript with a script of its own.
const STACKED_ON_A_SYMBOL: &str = "\
F1\t10\t100\t72\t712\tThe map below shows the two roads across the hills.
F1\t10\t100\t72\t700\twhich sits in the 
R3\t10\t100\t145.36\t700\tQ
F1\t7\t100\t153.14\t703.6\tK
F1\t7\t100\t157.81\t703.6\t-
F1\t7\t100\t160.14\t703.6\tka
F1\t7\t100\t153.14\t697.2\tN
F1\t5\t100\t158.19\t696.2\tU
F1\t10\t100\t168.53\t700\t Next we turn to the one that rests in the narrow gap 
R3\t10\t100\t401.43\t700\tQ
F1\t7\t100\t409.21\t703.6\tK
F1\t7\t100\t413.88\t703.6\t-
F1\t7\t100\t416.21\t703.6\tka
F1\t7\t100\t409.21\t697.2\tN
F1\t5\t100\t414.26\t696.2\tU
F1\t10\t100\t424.6\t700\t too.
F1\t10\t100\t72\t688\tand a new line carries on with the walk.
";

/// A paragraph holding twice an italic base with a superscript and a
/// subscript stacked at its end, and a bold word broken at a line's end.
const STACK_ON_A_BASE: &str = "\
F1\t12\t100\t72\t700\tThe keepers count the birds on the island each spring and the
F1\t12\t100\t72\t685\tnumbers go into a book kept at the lighthouse by the door.
F1\t12\t100\t72\t670\tthe count of type 
R3\t12\t100\t164.06\t670\tFy
F1\t8\t100\t177.39\t674.3\t3
F1\t8\t100\t177.39\t667\tj
F1\t12\t100\t183.39\t670\t is taken in May.
F1\t12\t100\t72\t655\tEach count is checked by a second keeper with a bold un-
F1\t12\t100\t72\t640\tfolded list of names that the keepers keep up to date.
F1\t12\t100\t72\t625\tThe book has a page for each year since the light opened.
F1\t12\t100\t72\t610\tthe count of type 
R3\t12\t100\t164.06\t610\tFy
F1\t8\t100\t177.39\t614.3\t3
F1\t8\t100\t177.39\t607\tj
F1\t12\t100\t183.39\t610\t is taken in May.
F1\t12\t100\t72\t595\tand the final row on the sheet stops here.
";

/// A norm, the space's name under it smaller, its `0` lowered and its `1`
/// raised between the name's two pieces.
const BETWEEN_PIECES: &str = "\
F1\t10\t100\t72\t720\tThe size of a vector in this space is written as follows.
F1\t12\t100\t200\t690\t|v|
F1\t8\t100\t213.24\t687.5\tG
F1\t6\t100\t219.46\t685\t0
F1\t6\t100\t219.96\t690.4\t1
F1\t8\t100\t223.46\t687.5\t\\(V\\)
F1\t12\t100\t239.46\t690\t= 5
F1\t10\t100\t72\t660\tThe value is always at least zero for every vector.
";

/// A display line with an exponent group of five pieces, the two cases'
/// lines set above and below it.
const EXPONENT_GROUP: &str = "\
F1\t10\t100\t72\t730\tFor each set we take the sign given by the rule below.
F1\t10\t100\t160\t698\t1 if the set is empty,
F1\t10\t100\t100\t690\tt\\(B\\) := \\(-2\\)
F1\t7\t100\t145.84\t694\t|
F1\t7\t100\t147.66\t694\tB
F1\t7\t100\t152.33\t694\tn{
F1\t7\t100\t158.56\t694\tq
F1\t7\t100\t162.45\t694\t}|
F1\t10\t100\t167.11\t690\tf
F1\t10\t100\t189.89\t690\t=
R3\t10\t100\t209.89\t696\tm
F1\t7\t100\t218.22\t694.2\t0
F1\t10\t100\t160\t682\t0 if it is not.
F1\t10\t100\t72\t650\tThis rule is the one used in all the tables of the book.
";

/// A two-row cases display whose first row has a superscript of five pieces
/// in two faces.
const CASES_SUPERSCRIPT: &str = "\
F1\t10\t100\t72\t720\tThe sign of each set of boats is chosen by these rules:
F1\t10\t100\t100\t684\tt\\(J\\) =
F1\t20\t100\t140\t684\t{
F1\t10\t100\t152\t690\t\\(-2\\)
F1\t7\t100\t167.55\t694\t|
R3\t7\t100\t169.37\t694\tJ
F1\t7\t100\t172.87\t694\tn
R3\t7\t100\t176.76\t694\t{g}
F1\t7\t100\t185.33\t694\t|
F1\t10\t100\t195.15\t690\tif J is full,
F1\t10\t100\t152\t676\t0
F1\t10\t100\t200\t676\tif J is empty.
F1\t10\t100\t72\t650\tBoth rules are used in the next part of the book.
";

/// A list of pairs whose letters carry subscript zeros.
const PAIRS: &str = "\
F1\t10\t100\t72\t720\tThe pairs of ports on the coast are linked as follows.
F1\t10\t100\t100\t700\tT\\(a, m
F1\t7\t100\t128.89\t697.5\t0
F1\t10\t100\t132.78\t700\t\\) = B\\(g, d\\) D\\(e, n
F1\t7\t100\t207.53\t697.5\t0
F1\t10\t100\t211.42\t700\t\\)
F1\t10\t100\t72\t680\tEach pair has a ferry that runs twice a day.
";

/// A norm with a superscript and a subscript, then a further superscript.
const NORM: &str = "\
F1\t10\t100\t72\t720\tThe weight of the load on each axle is bounded by
F1\t10\t100\t150\t700\t|u|
F1\t7\t100\t160.76\t704\t2
F1\t7\t100\t160.76\t697.5\t1
F1\t10\t100\t165.65\t700\t+ a,
F1\t10\t100\t185.61\t700\t1 + a
F1\t7\t100\t208.13\t704\t2
F1\t10\t100\t214.02\t700\t\\(T\\) for all trucks.
F1\t10\t100\t72\t680\tThe trucks are weighed at the gate of the yard.
";

/// A bracketed pair with a raised half and a subscript space name.
const BRACKETED_NORM: &str = "\
F1\t10\t100\t72\t720\tThe norm of the field over the whole plane is written
F1\t10\t100\t150\t700\t<u, v>
F1\t7\t100\t177.8\t704\t1/2
F1\t7\t100\t177.8\t697.5\tL3\\(P\\)
F1\t10\t100\t196.91\t700\tfor every pair of fields.
F1\t10\t100\t72\t680\tThe plane is split into small squares.
";

/// Two letters each with a superscript and a subscript stacked on it,
/// before their arguments.
const SCRIPT_PAIRS: &str = "\
F1\t10\t100\t72\t720\tThe two counts of the market are written as follows.
F1\t10\t100\t100\t700\tfirst i
F1\t7\t100\t121.11\t704\tf
F1\t7\t100\t121.11\t697.5\td
F1\t10\t100\t125.11\t700\t\\(n|g\\) and then w
F1\t7\t100\t197.19\t704\te
F1\t7\t100\t197.19\t697.5\tc
F1\t10\t100\t201.19\t700\t\\(p|h\\) for the stalls.
F1\t10\t100\t72\t680\tBoth counts are made on market day.
";

/// Two letters each with a superscript and a subscript stacked at one
/// point, in a body line.
const STACKED_PAIRS_IN_A_LINE: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
F1\t10\t100\t72\t690\tThe pairs t
F1\t7\t100\t119.24\t694\te
F1\t7\t100\t119.24\t687.5\t1
F1\t10\t100\t123.74\t690\t, t
F1\t7\t100\t132.08\t694\te
F1\t7\t100\t132.08\t687.5\t2
F1\t10\t100\t137.08\t690\tstay in the book of the warden.
F1\t10\t100\t72\t678\tThe book is read on each Friday.
";

/// A letter in another face a small gap after a word, with a subscript.
const LETTER_AFTER_A_WORD: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
F1\t10\t100\t72\t690\tthe depth of the pond
R4\t10\t100\t168.52\t690\th
F1\t7\t100\t174.08\t687.5\tk
F1\t10\t100\t180.38\t690\tis taken at the dock.
F1\t10\t100\t72\t670\tEach lock is opened twice a day by the keeper.
";

/// A title and two names, each with a raised affiliation mark.
const AFFILIATION: &str = "\
B0\t16\t100\t150\t740\tA Study of Coastal Boats
F1\t11\t100\t150\t715\tAnna Reed
F1\t7\t100\t205.03\t719.5\t3*
F1\t11\t100\t211.65\t715\t, Tom Fern
F1\t7\t100\t265.44\t719.5\t1
F1\t9\t100\t150\t700\t1 Harbour School, 2 River College
";

/// Names with raised marks, affiliations opened by small raised numbers.
const AUTHORS: &str = "\
B0\t16\t100\t150\t740\tBoats of the Northern Lakes
F1\t10\t100\t110\t715\tAnn Lake,
F1\t7\t100\t155.03\t718.6\t1,
F1\t7\t100\t160.87\t718.6\t*
F1\t10\t100\t166.59\t715\tTom Hill,
F1\t7\t100\t206.03\t718.6\t1, 2
F1\t6\t100\t140\t703.8\t1
F1\t9\t100\t145\t700\tLake School, Main Road 6, North Town
F1\t6\t100\t140\t692.8\t2
F1\t9\t100\t145\t689\tRiver College, Mill Lane 2, South Town
F1\t10\t100\t72\t660\tThe lakes line 0 are deep and cold all year round.
F1\t10\t100\t72\t648\tThe lakes line 1 are deep and cold all year round.
F1\t10\t100\t72\t636\tThe lakes line 2 are deep and cold all year round.
F1\t10\t100\t72\t624\tThe lakes line 3 are deep and cold all year round.
";

/// A paragraph whose words carry raised marks.
const FOOTNOTE_MARKS: &str = "\
F1\t11\t100\t72\t700\tThe old canal runs from the town to the river
F1\t8\t100\t287.2\t704\t*
F1\t11\t100\t290.31\t700\t and carries
F1\t8\t100\t347.77\t704\t1
F1\t11\t100\t352.22\t700\t small boats through ten locks.
F1\t11\t100\t72\t686\tEach lock has a keeper who lives in a house
F1\t8\t100\t288.44\t690\t2
F1\t11\t100\t292.89\t686\t beside the gate and opens
F1\t8\t100\t425.59\t690\t*
F1\t11\t100\t428.7\t686\t it by hand.
F1\t11\t100\t72\t672\tThe boats pay a small fee at the first lock in the book.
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
fn test_a_subscript_set_into_its_base_stays_with_it_before_punctuation() {
    let out = read(SET_INTO_ITS_BASE, "text");
    assert!(!out.contains("Q j,"), "the subscript stays with its base: {out}");
    assert!(out.contains("Qj, the count"), "{out}");
}

#[test]
fn test_a_scripts_stacked_on_a_symbol_keep_the_line_whole() {
    for surface in ["text", "md"] {
        let out = read(STACKED_ON_A_SYMBOL, surface);
        let line = out
            .lines()
            .find(|l| l.contains("Next we turn to"))
            .unwrap_or_else(|| panic!("{surface}: the line was lost: {out}"));
        assert!(
            line.contains("which sits in the") && line.contains("rests in the narrow gap"),
            "{surface}: the line is cut: {out}"
        );
        let flat = bare(line);
        assert!(flat.contains("QK-kaNUNext") && flat.contains("QK-kaNUtoo."), "{surface}: {out}");
    }
}

#[test]
fn test_a_superscript_and_subscript_stacked_on_one_base_stay_on_the_line() {
    let out = read(STACK_ON_A_BASE, "text");
    assert!(
        !out.lines().any(|l| l.trim() == "j"),
        "the subscript is no line of its own: {out}"
    );
    assert!(!out.split_whitespace().any(|w| w == "unj"), "not glued to the next word: {out}");
    let stacks = out
        .lines()
        .filter(|l| l.contains("Fy3j is taken in May"))
        .count();
    assert_eq!(stacks, 2, "each stack reads on its base's line: {out}");
}

#[test]
fn test_a_superscript_between_two_pieces_of_a_smaller_row_stays_in_it() {
    let out = read(BETWEEN_PIECES, "text");
    assert!(!out.contains("|v| 1"), "the superscript went up to the norm's line: {out}");
    let flat = bare(&out);
    assert!(flat.contains("G01(V)") || flat.contains("G10(V)"), "{out}");
}

#[test]
fn test_an_exponent_group_reads_whole_before_the_next_group() {
    let out = read(EXPONENT_GROUP, "text");
    assert!(line_holds(&out, "t(B):=(-2)|Bn{q}|f="), "{out}");
}

#[test]
fn test_a_superscript_of_pieces_in_a_cases_display_stays_whole() {
    let out = read(CASES_SUPERSCRIPT, "text");
    assert!(line_holds(&out, "(-2)|Jn{g}|ifJisfull"), "{out}");
}

#[test]
fn test_subscripts_after_letters_in_a_list_of_pairs_stay_with_their_letters() {
    for surface in ["text", "md"] {
        let out = read(PAIRS, surface);
        assert!(bare(&out).contains("T(a,m\u{2080})=B(g,d)D(e,n\u{2080})"), "{surface}: {out}");
    }
}

#[test]
fn test_a_superscript_pair_of_a_norm_stays_on_its_line() {
    for surface in ["text", "html"] {
        let out = read(NORM, surface);
        assert!(bare(&out).contains("|u|21+a,1+a2(T)forall"), "{surface}: {out}");
    }
}

#[test]
fn test_a_norm_subscript_after_a_closing_bracket_reads_with_its_base() {
    let out = read(BRACKETED_NORM, "text");
    assert!(line_holds(&out, "<u,v>1/2L3(P)forevery"), "{out}");
}

#[test]
fn test_a_script_pair_on_one_base_reads_without_a_space() {
    let out = read(SCRIPT_PAIRS, "text");
    assert!(out.contains("first ifd(n|g) and"), "{out}");
}

#[test]
#[ignore = "open: the second stacked pair's subscript is read at the line's end"]
fn test_a_second_script_pair_on_one_line_reads_whole() {
    let out = read(SCRIPT_PAIRS, "text");
    assert!(out.contains("then wec(p|h) for"), "{out}");
}

#[test]
#[ignore = "open: the second letter's subscript is read at the line's end"]
fn test_a_stacked_superscript_and_subscript_pair_keeps_the_line() {
    let out = read(STACKED_PAIRS_IN_A_LINE, "text");
    assert!(line_holds(&out, "te\u{2081},te\u{2082}stay"), "{out}");
}

#[test]
fn test_a_symbol_letter_after_a_word_keeps_its_space_and_its_subscript() {
    let out = read(LETTER_AFTER_A_WORD, "text");
    assert!(out.contains("pond hk is taken"), "{out}");
}

#[test]
fn test_an_affiliation_mark_reads_against_its_name_before_the_comma() {
    let out = read(AFFILIATION, "text");
    assert!(out.contains("Reed3*, Tom Fern"), "{out}");
}

#[test]
fn test_names_with_raised_marks_read_whole_and_affiliations_keep_their_numbers() {
    let out = read(AUTHORS, "text");
    assert!(line_holds(&out, "AnnLake,1,TomHill,1,2"), "{out}");
    let lines: Vec<&str> = out.lines().map(str::trim).collect();
    assert!(lines.contains(&"1 Lake School, Main Road 6, North Town"), "{out}");
    assert!(lines.contains(&"2 River College, Mill Lane 2, South Town"), "{out}");
}

#[test]
fn test_raised_marks_after_words_keep_the_paragraph_whole() {
    for surface in ["text", "md", "html"] {
        let flat = bare(&read(FOOTNOTE_MARKS, surface));
        assert!(flat.contains("totheriverandcarries1smallboats"), "{surface}: {flat}");
        assert!(flat.contains("inahouse2besidethegateandopensitbyhand"), "{surface}: {flat}");
    }
}
