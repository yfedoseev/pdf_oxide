//! Body lines holding references, bracketed citations drawn as runs of their
//! own, and a large line set in the left margin between paragraphs read whole
//! and in order. All text is invented.

mod common;

use common::run_page::read;

/// A paragraph whose line holds an equation reference and a citation.
const REFERENCE: &str = "\
F1\t10\t100\t72\t720\tThe rule for the speed of the ferry is given in
F1\t10\t100\t72\t708\tthe first part, see \\(2.4\\). Other rules are in [17], page
F1\t10\t100\t72\t696\tcrate and sack counts come later in the book.
F1\t10\t100\t72\t684\tThe ferry runs all year round.
";

/// A full-width line drawn in several runs, its citations runs of their
/// own, between two-column blocks.
const CITATIONS_IN_PIECES: &str = "\
F1\t10\t100\t72\t740\tWest side row 0 in the survey
F1\t10\t100\t320\t740\tEast side row 0 in the survey
F1\t10\t100\t72\t728\tWest side row 1 in the survey
F1\t10\t100\t320\t728\tEast side row 1 in the survey
F1\t10\t100\t72\t716\tWest side row 2 in the survey
F1\t10\t100\t320\t716\tEast side row 2 in the survey
F1\t10\t100\t72\t704\tWest side row 3 in the survey
F1\t10\t100\t320\t704\tEast side row 3 in the survey
F1\t10\t100\t72\t680\t[a] The canal basin
F1\t10\t100\t156.49\t680\t P
F1\t10\t100\t165.94\t680\t was built by Hill
F1\t10\t100\t237.62\t680\t[3]
F1\t10\t100\t248.74\t680\t , Moss
F1\t10\t100\t280.97\t680\t[4]
F1\t10\t100\t292.09\t680\t , and others.
F1\t10\t100\t72\t660\tWest side row 4 in the survey
F1\t10\t100\t320\t660\tEast side row 4 in the survey
F1\t10\t100\t72\t648\tWest side row 5 in the survey
F1\t10\t100\t320\t648\tEast side row 5 in the survey
F1\t10\t100\t72\t636\tWest side row 6 in the survey
F1\t10\t100\t320\t636\tEast side row 6 in the survey
F1\t10\t100\t72\t624\tWest side row 7 in the survey
F1\t10\t100\t320\t624\tEast side row 7 in the survey
";

/// A large line set in the left margin between two paragraphs.
const MARGIN_LINE: &str = "\
F1\t10\t100\t80\t720\tPlain row 0 in the first half on the river barges.
F1\t10\t100\t80\t708\tPlain row 1 in the first half on the river barges.
F1\t10\t100\t80\t696\tPlain row 2 in the first half on the river barges.
F1\t10\t100\t80\t684\tPlain row 3 in the first half on the river barges.
F1\t20\t100\t32\t650\tnote:2025.0417 [boats.RV] 12 May 2025
F1\t10\t100\t80\t610\tPlain row 4 in the second half on the river barges.
F1\t10\t100\t80\t598\tPlain row 5 in the second half on the river barges.
F1\t10\t100\t80\t586\tPlain row 6 in the second half on the river barges.
F1\t10\t100\t80\t574\tPlain row 7 in the second half on the river barges.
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
fn test_a_body_line_with_an_equation_reference_reads_whole() {
    let out = read(REFERENCE, "text");
    assert!(line_holds(&out, "thefirstpart,see(2.4).Otherrulesarein[17],page"), "{out}");
}

#[test]
fn test_a_line_drawn_in_pieces_with_its_citations_reads_whole() {
    for surface in ["text", "md", "html"] {
        let out = read(CITATIONS_IN_PIECES, surface);
        assert!(
            line_holds(&out, "[a]ThecanalbasinPwasbuiltbyHill[3],Moss[4],andothers."),
            "{surface}: {out}"
        );
    }
}

#[test]
fn test_a_large_line_in_the_margin_reads_whole_as_one_block() {
    for surface in ["text", "md", "html"] {
        let out = read(MARGIN_LINE, surface);
        assert!(line_holds(&out, "note:2025.0417[boats.RV]12May2025"), "{surface}: {out}");
    }
}
