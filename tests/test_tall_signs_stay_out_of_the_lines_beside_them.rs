//! A tall sign (a large bracket or brace) is no word of the lines beside it: a
//! display's tall bracket under a line of body text is not glued into that
//! line, and a tall brace left of a paragraph's first line does not open the
//! paragraph. All text is invented.

mod common;

use common::run_page::{before, read};

/// Two body lines, a display of two rows between tall parentheses, two more.
const DISPLAY: &str = "\
F1\t10\t100\t72\t720\tThe crates are packed by hand and each crate is marked
F1\t10\t100\t72\t708\twith the letter K. Its weight is written on the lid.
F1\t30\t100\t200\t680\t\\(
F1\t10\t100\t215\t688\ta + b
F1\t10\t100\t215\t672\tc + d
F1\t30\t100\t250\t680\t\\)
F1\t10\t100\t72\t645\tThe van takes them to the quay. Crates and sacks
F1\t10\t100\t72\t633\tcounts are kept in the office by the clerk.
";

/// A tall brace left of a three-line paragraph whose first line has a
/// subscript opening with a parenthesis.
const BRACE: &str = "\
F1\t10\t100\t72\t720\tThe rule is applied to each boat in turn as follows.
F1\t48\t100\t56\t668\t{
F1\t10\t100\t80\t690\tCarts in the market keep G
F1\t7\t100\t199.49\t687.5\t\\(c, s\\)
F1\t10\t100\t216.04\t690\t as their own count.
F1\t10\t100\t80\t678\tAll other carts are counted at the gate by the warden.
F1\t10\t100\t80\t666\tEach count is written in the log.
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
fn test_a_tall_sign_in_a_display_is_not_glued_into_the_line_before_it() {
    for surface in ["text", "md", "html"] {
        let out = read(DISPLAY, surface);
        assert!(bare(&out).contains("theletterK.Itsweight"), "{surface}: {out}");
        assert!(
            before(&out, "written on the lid", "The van takes them"),
            "{surface}: the lines keep their order: {out}"
        );
    }
    let out = read(DISPLAY, "text");
    assert!(line_holds(&out, "quay.Cratesandsacks"), "{out}");
}

#[test]
fn test_a_subscript_opening_with_a_parenthesis_reads_whole_beside_a_tall_sign() {
    let out = read(BRACE, "text");
    assert!(bare(&out).contains("G(c,s)astheir"), "{out}");
}

#[test]
#[ignore = "open: a tall brace left of a paragraph is read as the paragraph's first word"]
fn test_a_tall_sign_beside_a_paragraph_does_not_open_its_first_word() {
    for surface in ["text", "md", "html"] {
        let out = read(BRACE, surface);
        assert!(
            !bare(&out).contains("{Carts"),
            "{surface}: the paragraph opens with its own word: {out}"
        );
    }
}
