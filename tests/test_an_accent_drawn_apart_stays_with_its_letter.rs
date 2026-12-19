//! An accent drawn as a glyph of its own over a letter is read with that
//! letter, in the letter's place on the line. A spacing acute centred over a
//! capital composes to the precomposed letter; a wide accent, no wider than
//! the broad capital it stands over, leaves the capital on its line, read in
//! place with the index after it. All text is invented.

mod common;

use common::run_page::read;

/// An acute centred over the capital that opens a word.
const ACUTE: &str = "\
F1\t12\t100\t102.33\t700\t\\264
F1\t12\t100\t100\t700\tUrsa
";

/// A body line whose capital has a wide accent scaled to its width over it.
const WIDE: &str = "\
F1\t11\t100\t72\t714\tThe rule for the weight of each crate in the hold of the ship
F1\t11\t100\t72\t700\twhich we write as 
F1\t11\t142.7\t161.24\t708\t~
R3\t11\t100\t161.24\t700\tM
F1\t8\t100\t170.4\t697.5\tk
F1\t11\t100\t175.4\t700\t, and the crates are weighed at the dock.
F1\t11\t100\t72\t686\tEvery crate has a number painted on its lid.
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

#[test]
fn test_latin_acute_over_a_capital_composes_to_the_precomposed_letter() {
    let out = read(ACUTE, "text");
    assert_eq!(out.trim(), "\u{00DA}rsa", "the accent and its capital make one letter");
}

#[test]
fn test_a_wide_accent_over_a_broad_capital_keeps_the_capital_on_its_line() {
    let out = read(WIDE, "text");
    let line = out
        .lines()
        .find(|l| l.contains("which we write as"))
        .unwrap_or_else(|| panic!("the line was lost: {out}"));
    assert!(
        bare(line).contains("writeasMk,andthecrates"),
        "the capital under the accent left its line: {out}"
    );
}
