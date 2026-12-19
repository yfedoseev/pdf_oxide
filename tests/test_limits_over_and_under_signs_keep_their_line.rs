//! Limits set over and under a sign keep to the sign's line and their own
//! order: a limit drawn in pieces over a sign reads in its drawn order, limits
//! over and under two products in a body line do not cut the line, a limit
//! under a sign after a relation is read after the line, and a limit of two
//! pieces under a supremum reads whole. All text is invented.

mod common;

use common::run_page::read;

/// A sign at body size with a limit of three one-glyph pieces over it, the
/// middle one in another face.
const LIMIT_OVER_A_SIGN: &str = "\
F1\t10\t100\t72\t700\tThe totals of each week are listed below for the shop.
F1\t10\t100\t72\t670\tTotal sale:
F1\t14\t100\t122.13\t670\tS
F1\t7\t100\t127.13\t683\tm
R2\t7\t100\t132.96\t683\t=
F1\t7\t100\t137.16\t683\t1
F1\t10\t100\t136.13\t670\tpm for the whole year
F1\t10\t100\t72\t640\tEach month is counted from its first full week.
";

/// A body line holding two products, each with a limit over and one under.
const TWO_PRODUCTS: &str = "\
F1\t10\t100\t72\t712\tThe yield of the orchard over many years is the product
F1\t10\t100\t72\t700\twhere 
F1\t14\t100\t102.01\t697.5\tP
F1\t7\t100\t104.01\t709\tm
F1\t7\t100\t102.01\t690\tu=1
F1\t10\t100\t114.01\t700\ta times 
F1\t14\t100\t149.02\t697.5\tP
F1\t7\t100\t151.02\t709\tn
F1\t7\t100\t149.02\t690\tv=1
F1\t10\t100\t161.02\t700\tb = c as listed in the last table.
F1\t10\t100\t72\t688\tEach tree gives a little more fruit in a warm spring.
";

/// A maximum with a limit under it after a relation; under it a product of
/// two letters with a subscript each.
const UNDER_LIMIT: &str = "\
F1\t10\t100\t72\t720\tThe mass of the stack is the largest of its parts:
F1\t10\t100\t150\t700\tP = 
F1\t10\t100\t168.07\t700\tmax
F1\t7\t100\t170.07\t692\tj
F1\t10\t100\t188.07\t700\tc j, j R j
F1\t10\t100\t72\t680\tThe space of stacks is T
F1\t7\t100\t179.82\t677.5\tq
F1\t10\t100\t183.71\t680\t x N
F1\t7\t100\t201.49\t677.5\tj
F1\t10\t100\t203.04\t680\t-rail of the yard.
F1\t10\t100\t72\t665\tEach stack is weighed twice.
";

/// A bulleted line with a maximum over a limit set under it.
const LIMIT_IN_A_BULLET: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
F1\t10\t100\t80\t690\t\\225
F1\t10\t100\t92\t690\tt = max
F1\t7\t100\t113.07\t684\tp
F1\t10\t100\t127.07\t690\tF j 3 [K] wt of the dam
F1\t10\t100\t92\t676\tis found by the keeper each day.
";

/// Two displays of a supremum with a two-piece limit under it, then a line
/// with a subscript opening with a parenthesis.
const SUPREMUM: &str = "\
F1\t10\t100\t72\t730\tThe notes below describe the flow of water through the locks.
F1\t10\t100\t150\t690\tsup
F1\t7\t100\t148\t682\tu,
F1\t7\t100\t157\t682\tv
F1\t10\t100\t169.12\t690\t|u, v| > B
F1\t10\t100\t150\t660\tsup
F1\t7\t100\t148\t652\tu,
F1\t7\t100\t157\t652\tv
F1\t10\t100\t169.12\t660\t|u, v| > B
F1\t10\t100\t72\t630\tand the flow G
F1\t7\t100\t136.48\t627.5\t\\(B1\\)
F1\t10\t100\t150.7\t630\t < 7 at every gate.
F1\t10\t100\t72\t610\tEach lock is opened twice a day by the keeper.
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
fn test_a_limit_over_a_sign_is_read_in_its_drawn_order() {
    for surface in ["text", "md", "html"] {
        let out = read(LIMIT_OVER_A_SIGN, surface);
        assert!(bare(&out).contains("m=1"), "{surface}: the limit reads in order: {out}");
        assert!(line_holds(&out, "Totalsale:Spm"), "{surface}: {out}");
    }
}

#[test]
fn test_a_line_with_two_products_and_their_limits_reads_whole() {
    let out = read(TWO_PRODUCTS, "text");
    let line = out
        .lines()
        .find(|l| l.contains("where"))
        .unwrap_or_default();
    assert!(
        line.contains("where") && line.contains("times") && line.contains("as listed"),
        "the line reads whole: {out}"
    );
}

#[test]
fn test_an_under_limit_after_a_relation_is_read_after_the_line() {
    let out = read(UNDER_LIMIT, "text");
    assert!(line_holds(&out, "P=maxcj,jRj"), "{out}");
}

#[test]
fn test_a_two_letter_product_with_subscripts_reads_each_letter_with_its_script() {
    let out = read(UNDER_LIMIT, "text");
    assert!(bare(&out).contains("TqxNj-rail"), "{out}");
}

#[test]
#[ignore = "open: a limit under a sign in a bullet is read after the bullet's line"]
fn test_a_limit_under_a_sign_in_a_bullet_stays_on_its_line() {
    let out = read(LIMIT_IN_A_BULLET, "text");
    let line = out.lines().find(|l| l.contains("max")).unwrap_or_default();
    let flat = bare(line);
    let (sign, limit, rest) = (flat.find("max"), flat.find('p'), flat.find("wt"));
    assert!(
        matches!((sign, limit, rest), (Some(s), Some(q), Some(r)) if s < q && q < r),
        "the limit reads on the line after its sign: {out}"
    );
}

#[test]
fn test_an_under_limit_of_a_supremum_and_a_parenthesised_subscript_stay_whole() {
    let out = read(SUPREMUM, "text");
    assert_eq!(out.lines().filter(|l| bare(l).contains("|u,v|>B")).count(), 2, "{out}");
    assert_eq!(out.lines().filter(|l| bare(l) == "u,v").count(), 2, "{out}");
    assert!(line_holds(&out, "G(B1)<7"), "{out}");
}
