//! The small pieces of inline and display mathematics are read on the line
//! they are drawn on, beside the glyph they belong to, in order:
//! - a zero-width negation slash negates the sign it is drawn over, not the
//!   glyph before it;
//! - a digit set a little under its letter's baseline is that letter's
//!   subscript;
//! - a raised and a lowered letter stacked with no base before them read in
//!   the order they are drawn;
//! - a letter with a stacked superscript and subscript pair stays on its
//!   line, and so does the relation after it;
//! - a raised exponent group drawn in several shows reads whole on its line;
//! - a tall radical sign reaching up toward the line above stays with its
//!   formula;
//! - a bar accent over a list item does not break the line it rises from;
//! - a tilde drawn over an equals sign keeps the relation on its line;
//! - a sheared Greek letter after a word keeps its gap and its subscript;
//! - the numerator and denominator of a fraction with no bar each read
//!   whole.
//!
//! The text faces give every glyph half an em, so places are easy to set
//! by hand.

#[path = "common/stream_page.rs"]
mod stream_page;

use pdf_oxide::PdfDocument;
use stream_page::{page, Font};

/// Printable ASCII letters, digits and signs, each code its own character.
const LETTERS: &[(u32, f32, &str)] = &[
    (97, 500.0, "a"),
    (98, 500.0, "b"),
    (99, 500.0, "c"),
    (100, 500.0, "d"),
    (101, 500.0, "e"),
    (102, 500.0, "f"),
    (103, 500.0, "g"),
    (104, 500.0, "h"),
    (105, 500.0, "i"),
    (106, 500.0, "j"),
    (107, 500.0, "k"),
    (108, 500.0, "l"),
    (109, 500.0, "m"),
    (110, 500.0, "n"),
    (111, 500.0, "o"),
    (112, 500.0, "p"),
    (113, 500.0, "q"),
    (114, 500.0, "r"),
    (115, 500.0, "s"),
    (116, 500.0, "t"),
    (117, 500.0, "u"),
    (118, 500.0, "v"),
    (119, 500.0, "w"),
    (120, 500.0, "x"),
    (121, 500.0, "y"),
    (122, 500.0, "z"),
    (65, 500.0, "A"),
    (66, 500.0, "B"),
    (67, 500.0, "C"),
    (68, 500.0, "D"),
    (69, 500.0, "E"),
    (70, 500.0, "F"),
    (71, 500.0, "G"),
    (72, 500.0, "H"),
    (73, 500.0, "I"),
    (74, 500.0, "J"),
    (75, 500.0, "K"),
    (76, 500.0, "L"),
    (77, 500.0, "M"),
    (78, 500.0, "N"),
    (79, 500.0, "O"),
    (80, 500.0, "P"),
    (81, 500.0, "Q"),
    (82, 500.0, "R"),
    (83, 500.0, "S"),
    (84, 500.0, "T"),
    (85, 500.0, "U"),
    (86, 500.0, "V"),
    (87, 500.0, "W"),
    (88, 500.0, "X"),
    (89, 500.0, "Y"),
    (90, 500.0, "Z"),
    (48, 500.0, "0"),
    (49, 500.0, "1"),
    (50, 500.0, "2"),
    (51, 500.0, "3"),
    (52, 500.0, "4"),
    (53, 500.0, "5"),
    (54, 500.0, "6"),
    (55, 500.0, "7"),
    (56, 500.0, "8"),
    (57, 500.0, "9"),
    (40, 500.0, "("),
    (41, 500.0, ")"),
    (91, 500.0, "["),
    (93, 500.0, "]"),
    (123, 500.0, "{"),
    (125, 500.0, "}"),
    (124, 500.0, "|"),
    (44, 500.0, ","),
    (46, 500.0, "."),
    (59, 500.0, ";"),
    (58, 500.0, ":"),
    (43, 500.0, "+"),
    (61, 500.0, "="),
    (47, 500.0, "/"),
    (45, 500.0, "-"),
    (32, 250.0, " "),
];

/// Mathematical signs, one code each.
const SIGNS: &[(u32, f32, &str)] = &[
    (1, 500.0, "\u{2225}"),
    (2, 0.0, "\u{338}"),
    (3, 778.0, "\u{223C}"),
    (4, 833.0, "\u{221A}"),
    (5, 620.0, "\u{3C9}"),
    (6, 778.0, "\u{2212}"),
    (7, 667.0, "\u{2229}"),
    (8, 833.0, "\u{2207}"),
    (9, 722.0, "\u{3A9}"),
    (10, 500.0, "\u{AF}"),
    (11, 778.0, "="),
    (12, 778.0, "+"),
];

const FONTS: &[Font] = &[
    Font {
        name: "T",
        face: "PlainText",
        cid: false,
        glyphs: LETTERS,
        flags: 34,
        italic: 0.0,
        ascent: 750.0,
        descent: -250.0,
        cap: 700.0,
        bbox: [-50.0, -250.0, 1000.0, 900.0],
    },
    Font {
        name: "I",
        face: "PlainText-Italic",
        cid: false,
        glyphs: LETTERS,
        flags: 98,
        italic: -14.0,
        ascent: 750.0,
        descent: -250.0,
        cap: 700.0,
        bbox: [-50.0, -250.0, 1000.0, 900.0],
    },
    Font {
        name: "S",
        face: "PlainSigns",
        cid: false,
        glyphs: SIGNS,
        flags: 4,
        italic: 0.0,
        ascent: 750.0,
        descent: -250.0,
        cap: 700.0,
        bbox: [-30.0, -960.0, 1100.0, 900.0],
    },
];

/// One show: `text` in font `font` at `size`, its origin at (x, y).
fn show(font: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    let text = text
        .replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)");
    format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

/// One show of sign codes, as hex.
fn signs(size: f32, x: f32, y: f32, codes: &[u8]) -> String {
    let hex: String = codes.iter().map(|c| format!("{c:02X}")).collect();
    format!("BT /S {size} Tf 1 0 0 1 {x} {y} Tm <{hex}> Tj ET\n")
}

fn text(stream: &str) -> String {
    PdfDocument::from_bytes(page(stream, FONTS, [0.0, 0.0, 612.0, 792.0]))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

#[test]
fn test_a_negation_slash_negates_the_sign_it_is_drawn_over() {
    // A double bar, a 2.22 pt move, a zero-width slash where `=` begins.
    let s = show("I", 10.0, 112.0, 500.0, "a")
        + "BT /S 10 Tf 1 0 0 1 120 500 Tm [<01> -222 <02>] TJ ET\n"
        + &signs(10.0, 127.22, 500.0, &[11])
        + &show("T", 10.0, 137.0, 500.0, "0");
    let t = text(&s);
    assert!(!t.contains("\u{2225}\u{338}"), "the double bar is not negated: {t:?}");
    assert!(
        t.contains("\u{2260} 0") || t.contains("=\u{338} 0"),
        "the slash and the sign it crosses read as one relation: {t:?}"
    );
}

#[test]
fn test_a_digit_set_under_its_letters_baseline_reads_as_its_subscript() {
    // `K`, a small `1` 1.44 pt lower, then `(A,`; the next line's first
    // letter starts 4.44 pt lower, left of them.
    let s = show("I", 10.0, 300.0, 500.0, "K")
        + &show("T", 7.0, 305.5, 498.56, "1")
        + &show("T", 10.0, 309.5, 500.0, "(")
        + &show("I", 10.0, 314.5, 500.0, "A,")
        + &show("I", 10.0, 260.0, 495.56, "R");
    let t = text(&s);
    assert!(t.contains("K\u{2081}(A,"), "the index is a subscript of its letter: {t:?}");
}

#[test]
fn test_a_stacked_pair_with_no_base_reads_in_drawing_order() {
    // After `boat`, a raised `a` and a lowered `g` 0.06 pt apart in x.
    let s = show("T", 10.0, 100.0, 500.0, "boat")
        + &show("I", 7.0, 121.5, 504.44, "a")
        + &show("I", 7.0, 121.56, 496.56, "g");
    let t = text(&s);
    assert!(t.contains("boat ag"), "drawing order: {t:?}");
    assert!(!t.contains("boat ga"), "the lowered letter does not lead: {t:?}");
}

/// `kar`, an `E` 2.5 pt lower in a smaller size with a `1` raised over a
/// `0` under it, then `(Ω) = ∇`.
fn letter_with_a_stacked_pair() -> String {
    show("T", 12.0, 100.0, 500.0, "kar")
        + &show("I", 8.0, 118.5, 497.5, "E")
        + &show("T", 6.0, 122.5, 501.0, "1")
        + &show("T", 6.0, 122.5, 494.5, "0")
        + &show("T", 12.0, 128.0, 500.0, "(")
        + &signs(12.0, 134.0, 500.0, &[9])
        + &show("T", 12.0, 142.7, 500.0, ")")
        + &signs(12.0, 151.0, 500.0, &[11])
        + &signs(12.0, 163.0, 500.0, &[8])
}

#[test]
fn test_a_letter_with_a_stacked_script_pair_stays_on_its_line() {
    let t = text(&letter_with_a_stacked_pair());
    assert!(
        t.lines()
            .any(|l| l.contains("karE") && l.contains("(\u{3A9}) =")),
        "the norm, the letter with its scripts and the relation are one line: {t:?}"
    );
}

#[test]
fn test_the_relation_after_a_stacked_pair_keeps_its_right_hand_side() {
    let t = text(&letter_with_a_stacked_pair());
    assert!(t.contains("= \u{2207}"), "the gradient stays after the equals sign: {t:?}");
}

#[test]
fn test_a_raised_exponent_group_in_several_shows_reads_whole_on_its_line() {
    // `s` with `(−1)|A∩{r}|` raised 4.08 pt in five shows; past `=`, an `m`
    // 6 pt up with its own subscript `O`.
    let up = 504.08;
    let s = show("T", 10.0, 200.0, 500.0, "s")
        + &show("T", 7.0, 205.0, up, "(")
        + &signs(7.0, 208.5, up, &[6])
        + &show("T", 7.0, 213.95, up, "1)|A")
        + &signs(7.0, 227.95, up, &[7])
        + &show("T", 7.0, 232.62, up, "{r}|")
        + &signs(10.0, 252.0, 500.0, &[11])
        + &show("I", 10.0, 264.0, 506.0, "m")
        + &show("I", 7.0, 269.0, 504.2, "O");
    let t = text(&s);
    assert!(t.contains("(\u{2212}1)|A\u{2229}{r}|"), "the exponent group reads whole: {t:?}");
    assert!(!t.contains("r}| mO"), "its end does not join the group to its right: {t:?}");
}

#[test]
#[ignore = "open: the root sign of a formula lands in the sentence above"]
fn test_a_tall_radical_stays_out_of_the_line_above() {
    // A sentence line 12 pt above a formula whose radical starts 8.24 pt
    // above the formula's baseline.
    let s = show("T", 10.0, 100.0, 512.0, "the river ran past the mill")
        + &show("I", 10.0, 150.0, 500.0, "x")
        + &signs(10.0, 158.0, 500.0, &[11])
        + &signs(12.0, 168.0, 508.24, &[4])
        + &show("I", 10.0, 178.0, 500.0, "y");
    let t = text(&s);
    assert!(t.contains("the river ran past the mill"), "the sentence line reads on: {t:?}");
    assert!(t.contains('\u{221A}'), "the radical is kept: {t:?}");
}

/// A lone `=` on a line above, to the right; under it `(K, L, M)` with a
/// bar 2.88 pt up over `M`, drawn before `M` and ending 1.06 pt past it,
/// and the sentence going on after the list on the line's baseline.
fn list_under_a_raised_bar() -> String {
    signs(10.9, 400.0, 514.0, &[11])
        + &show("T", 10.9, 100.0, 500.0, "(K, L, ")
        + &signs(10.9, 139.21, 502.88, &[10])
        + &show("T", 10.9, 138.15, 500.0, "M)")
        + &show("T", 10.9, 149.05, 500.0, " are the oars.")
}

#[test]
fn test_a_sentence_goes_on_after_a_list_under_a_raised_bar() {
    let t = text(&list_under_a_raised_bar());
    assert!(
        t.lines()
            .any(|l| l.contains("(K,") && l.contains("are the oars")),
        "the list and the sentence after it are one line: {t:?}"
    );
    assert!(t.find("(K,") < t.find("are the oars"), "the list comes first: {t:?}");
}

#[test]
fn test_the_line_above_a_raised_bar_stays_its_own_line() {
    let t = text(&list_under_a_raised_bar());
    assert!(t.lines().any(|l| l.trim() == "="), "the line above keeps its own line: {t:?}");
}

#[test]
fn test_a_tilde_drawn_over_an_equals_sign_keeps_the_relation_on_its_line() {
    // `the value of R(1)`, a tilde 3.3 pt above an `=` at the same x, then
    // `E` with a raised `1`, then `for each boat`.
    let s = show("T", 10.0, 100.0, 500.0, "the value of")
        + &show("T", 10.0, 165.0, 500.0, "R(1)")
        + &signs(10.0, 188.0, 503.3, &[3])
        + &signs(10.0, 188.0, 500.0, &[11])
        + &show("I", 10.0, 199.0, 500.0, "E")
        + &show("T", 7.0, 204.5, 503.6, "1")
        + &show("T", 10.0, 212.0, 500.0, "for each boat");
    let t = text(&s);
    assert!(
        t.lines()
            .any(|l| l.contains("of R(1)") && l.contains("E\u{B9}") && l.contains("for each boat")),
        "the relation, its right-hand side and the words after it are one line: {t:?}"
    );
}

#[test]
#[ignore = "open: a slanted symbol letter glues to the preceding word and parts from its index"]
fn test_a_sheared_greek_letter_after_a_word_keeps_its_gap_and_subscript() {
    // `ripple`, 1.22 pt, a sheared ω, and a small italic `i` 0.75 pt after it.
    let s = show("T", 10.0, 100.0, 500.0, "ripple")
        + "BT /S 1 Tf 10 0 3.4 10 131.22 500 Tm <05> Tj ET\n"
        + &show("I", 6.0, 138.17, 498.0, "i");
    let t = text(&s);
    assert!(
        t.contains("ripple \u{3C9}i"),
        "the word, a gap, the letter and its subscript: {t:?}"
    );
}

#[test]
#[ignore = "open: the upper and lower halves of an unruled fraction interleave"]
fn test_the_parts_of_a_fraction_with_no_bar_each_read_whole() {
    // `g−1` raised 4.3 pt over `r+1` lowered 3.7 pt, over one x span.
    let s = show("T", 10.9, 100.0, 500.0, "the ratio")
        + &show("I", 8.0, 152.0, 504.3, "g")
        + &signs(8.0, 156.0, 504.3, &[6])
        + &show("T", 8.0, 162.2, 504.3, "1")
        + &show("I", 8.0, 152.0, 496.3, "r")
        + &signs(8.0, 156.0, 496.3, &[12])
        + &show("T", 8.0, 162.2, 496.3, "1")
        + &show("T", 10.9, 172.0, 500.0, "is small");
    let t = text(&s);
    assert!(t.contains("g\u{2212}1"), "the numerator reads whole: {t:?}");
    assert!(t.contains("r+1"), "the denominator reads whole: {t:?}");
}
